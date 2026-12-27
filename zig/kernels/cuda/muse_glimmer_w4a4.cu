// Muse Glimmer 1.5 prompt MLP as trained: NVFP4 rows x NVFP4 qmm.pack/frag weights (W4A4) on the block-scaled FP4 mma.

#include "muse_glimmer_w4a4_core.cuh"
#include "muse_glimmer_w4a4_quant.cuh"
#include "muse_glimmer_w4a4_head2.cuh"
#include "muse_glimmer_w4a4_fused_norm.cuh"
#include "muse_glimmer_w4a4_qkvg.cuh"
#include "muse_glimmer_w4a4_fsk.cuh"
#include "muse_glimmer_w4a4_g96.cuh"
#include "muse_glimmer_w4a4_pers.cuh"
#include "muse_glimmer_w4a4_head2_ks2.cuh"
#include "muse_glimmer_w4a4_g64.cuh"
#include "muse_glimmer_w4a4_lm.cuh"
#include "muse_glimmer_w4a4_p1p.cuh"
#include "muse_glimmer_w4a4_topk.cuh"
#include "muse_glimmer_w4a4_lm2_topk.cuh"
#include "muse_glimmer_w4a4_draft.cuh"

// Static scale rows (the serving package\x27s input_scale, g = 1 / input_scale), laid out by put() for the GEMMs.
extern "C" __global__ void __launch_bounds__(128)
    tf_mg4_quant(const __nv_bfloat16* __restrict__ x, int ldx, int M, int K, float g, uint8_t* __restrict__ codes,
                 uint8_t* __restrict__ scales) {
    tf_common::pdl_wait();  // a dependent decode launch reads the rows its predecessor wrote
    tf_common::pdl_launch();
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<long long>(M) * (K / 16)) return;
    const int row = static_cast<int>(i / (K / 16)), blk = static_cast<int>(i % (K / 16));
    uint2 w;
    const uint32_t sf = tf_mg4::block4(reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * ldx + blk * 16), g, w);
    tf_mg4::put(codes, scales, row, blk, K, w, sf);
}

// Dynamic per-token rows (the QAT recipe): g = 2688 / row amax, inv[row] = 1 / g; one block a row.
extern "C" __global__ void __launch_bounds__(256)
    tf_mg4_quant_row(const __nv_bfloat16* __restrict__ x, int ldx, int K, uint8_t* __restrict__ codes,
                     uint8_t* __restrict__ scales, float* __restrict__ inv) {
    tf_common::pdl_wait();
    tf_common::pdl_launch();
    const int row = blockIdx.x, nb = K / 16;
    const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * ldx);
    float amax = 0.0f;
    for (int c = threadIdx.x; c < K / 8; c += 256) {
        float f[8];
        tf_mg4::unpack8(src[c], f);
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = tf_mg4::max_nan(amax, fabsf(f[j]));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = tf_mg4::max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    __shared__ float red[8];
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
    __syncthreads();
    amax = red[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) amax = tf_mg4::max_nan(amax, red[w]);
    const float g = 2688.0f / fmaxf(amax, 1e-12f);
    if (threadIdx.x == 0) inv[row] = 1.0f / g;
    const int nb_up = (nb + 31) & ~31, kg = K / 64;
    for (int blk = threadIdx.x; blk < nb_up; blk += 256) {
        const bool act = blk < nb;
        uint2 w = make_uint2(0, 0);
        uint32_t sf = 0;
        if (act) sf = tf_mg4::block4(src + 2 * blk, g, w);
        tf_mg4::put_coal(codes, scales, row, blk >> 2, blk & 3, kg, w, sf, act);
    }
}

// One-pass one-term per-token rows using precomputed bit-exact row_amax (order-preserving uint32_t abs max).
extern "C" __global__ void __launch_bounds__(256)
    tf_mg4_quant_row_amax(const __nv_bfloat16* __restrict__ x, int ldx, int K,
                          const uint32_t* __restrict__ row_amax, uint8_t* __restrict__ codes,
                          uint8_t* __restrict__ scales, float* __restrict__ inv) {
    tf_common::pdl_wait();
    tf_common::pdl_launch();
    const int row = blockIdx.x, nb = K / 16, nb_up = (nb + 31) & ~31, kg = K / 64;
    const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * ldx);
    const float amax = __uint_as_float(row_amax[row]);
    const float g = 2688.0f / fmaxf(amax, 1e-12f);
    if (threadIdx.x == 0) inv[row] = 1.0f / g;
    for (int blk = threadIdx.x; blk < nb_up; blk += 256) {
        const bool act = blk < nb;
        uint2 w = make_uint2(0, 0);
        uint32_t sf = 0;
        if (act) sf = tf_mg4::block4(src + 2 * blk, g, w);
        tf_mg4::put_coal(codes, scales, row, blk >> 2, blk & 3, kg, w, sf, act);
    }
}

// Two-term per-token rows for gemm2: hi codes, then the residual\x27s on the same g, at 64-input steps 2s and 2s + 1.
extern "C" __global__ void __launch_bounds__(256)
    tf_mg4_quant_row2(const __nv_bfloat16* __restrict__ x, int ldx, int K, uint8_t* __restrict__ codes,
                      uint8_t* __restrict__ scales, float* __restrict__ inv) {
    tf_common::pdl_wait();
    tf_common::pdl_launch();
    const int row = blockIdx.x, nb = K / 16;
    const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * ldx);
    float amax = 0.0f;
    for (int c = threadIdx.x; c < K / 8; c += 256) {
        float f[8];
        tf_mg4::unpack8(src[c], f);
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = tf_mg4::max_nan(amax, fabsf(f[j]));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = tf_mg4::max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    __shared__ float red[8];
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
    __syncthreads();
    amax = red[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) amax = tf_mg4::max_nan(amax, red[w]);
    const float g = 2688.0f / fmaxf(amax, 1e-12f);
    if (threadIdx.x == 0) inv[row] = 1.0f / g;
    for (int blk = threadIdx.x; blk < nb; blk += 256) {
        float f[16];
        tf_mg4::unpack8(src[2 * blk], *reinterpret_cast<float(*)[8]>(f));
        tf_mg4::unpack8(src[2 * blk + 1], *reinterpret_cast<float(*)[8]>(f + 8));
        const int at = (blk >> 2) * 8 + (blk & 3);
        uint2 w;
        uint32_t sf = tf_mg4::block4f<true>(f, g, w);
        tf_mg4::put(codes, scales, row, at, 2 * K, w, sf);
        sf = tf_mg4::block4f<false>(f, g, w);
        tf_mg4::put(codes, scales, row, at + 4, 2 * K, w, sf);
    }
}

// One-pass two-term per-token rows using precomputed bit-exact row_amax (order-preserving uint32_t abs max).
extern "C" __global__ void __launch_bounds__(256)
    tf_mg4_quant_row2_amax(const __nv_bfloat16* __restrict__ x, int ldx, int K,
                           const uint32_t* __restrict__ row_amax, uint8_t* __restrict__ codes,
                           uint8_t* __restrict__ scales, float* __restrict__ inv) {
    const int row = blockIdx.x, nb = K / 16;
    const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * ldx);
    const float amax = __uint_as_float(row_amax[row]);
    const float g = 2688.0f / fmaxf(amax, 1e-12f);
    if (threadIdx.x == 0) inv[row] = 1.0f / g;
    for (int blk = threadIdx.x; blk < nb; blk += 256) {
        float f[16];
        tf_mg4::unpack8(src[2 * blk], *reinterpret_cast<float(*)[8]>(f));
        tf_mg4::unpack8(src[2 * blk + 1], *reinterpret_cast<float(*)[8]>(f + 8));
        const int at = (blk >> 2) * 8 + (blk & 3);
        uint2 w;
        uint32_t sf = tf_mg4::block4f<true>(f, g, w);
        tf_mg4::put(codes, scales, row, at, 2 * K, w, sf);
        sf = tf_mg4::block4f<false>(f, g, w);
        tf_mg4::put(codes, scales, row, at + 4, 2 * K, w, sf);
    }
}

// tf_add_rms_rows_bf16h_f32w then tf_mg4_quant_row2 in one launch, their bytes (h, codes, scales, inv; y if not null).
extern "C" __global__ void __launch_bounds__(tf_rms_tail::NT, 6)
    tf_mg4_add_rms_quant2(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ r,
                          const float* __restrict__ w, __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ y,
                          int width, float eps, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                          float* __restrict__ inv) {
    tf_mg4::add_rms_quant2<false>(x, nullptr, 0.f, r, w, h, y, width, eps, codes, scales, inv);
}

// Precompute exact BF16-domain SiLU(gt) = gt * sigmoid_rn(gt) across all 65536 BF16 bit patterns (256 KB LUT).
extern "C" __global__ void __launch_bounds__(256) tf_mg4_init_silu_lut(float* __restrict__ lut) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < 65536) {
        const float gt = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(i)));
        lut[i] = __fmul_rn(gt, tf_common::sigmoid_rn(gt));
    }
}

// tf_rms_rows_bf16 (o, wb, eps_b) ahead of tf_mg4_add_rms_quant2 in the same launch: the branch never reaches DRAM.
extern "C" __global__ void __launch_bounds__(tf_rms_tail::NT, 6)
    tf_mg4_rms_add_rms_quant2(const __nv_bfloat16* __restrict__ o, const float* __restrict__ wb, float eps_b,
                              const __nv_bfloat16* __restrict__ r, const float* __restrict__ w,
                              __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ y, int width, float eps,
                              uint8_t* __restrict__ codes, uint8_t* __restrict__ scales, float* __restrict__ inv) {
    tf_mg4::add_rms_quant2<true>(o, wb, eps_b, r, w, h, y, width, eps, codes, scales, inv);
}

// Fused FSK fixup (cols [z_col, width)) + tf_mg4_rms_add_rms_quant2 in one launch; bit-exact across M.
extern "C" __global__ void __launch_bounds__(512, 3)
    tf_mg4_rms_add_rms_quant2_fsk(const __nv_bfloat16* __restrict__ o, const float* __restrict__ partials,
                                  const float* __restrict__ fsk_inv, float fsk_alpha, int z_col, int splits,
                                  const float* __restrict__ wb, float eps_b, const __nv_bfloat16* __restrict__ r,
                                  const float* __restrict__ w, __nv_bfloat16* __restrict__ h,
                                  __nv_bfloat16* __restrict__ y, int width, float eps, uint8_t* __restrict__ codes,
                                  uint8_t* __restrict__ scales, float* __restrict__ inv) {
    tf_mg4::add_rms_quant2_fsk(o, partials, fsk_inv, fsk_alpha, z_col, splits, wb, eps_b, r, w, h, y, width, eps, codes,
                               scales, inv);
}

#define TF_MG4_ARGS                                                                                                   \
    const uint8_t *__restrict__ codes, const uint8_t *__restrict__ xs, const float *__restrict__ inv,                \
        const uint32_t *__restrict__ w, const uint8_t *__restrict__ ws, float alpha, const uint32_t *__restrict__ w2, \
        const uint8_t *__restrict__ ws2, float alpha2, __nv_bfloat16 *__restrict__ out, int M, int N, int K, int group
#define TF_MG4_PASS codes, xs, inv, w, ws, alpha, w2, ws2, alpha2, out, M, N, K, group

extern "C" __global__ void __launch_bounds__(tf_mg4::Wide::THREADS, 1) tf_mg4_gemm(TF_MG4_ARGS) {
    tf_mg4::gemm<tf_mg4::Wide, tf_mg4::BF16>(TF_MG4_PASS);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::Narrow::THREADS, 1) tf_mg4_gemm_narrow(TF_MG4_ARGS) {
    tf_mg4::gemm<tf_mg4::Narrow, tf_mg4::BF16>(TF_MG4_PASS);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::Wide::THREADS, 1) tf_mg4_gemm_swiglu(TF_MG4_ARGS) {
    tf_mg4::gemm<tf_mg4::Wide, tf_mg4::SWIGLU>(TF_MG4_PASS);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::Pair2Snake::THREADS, 2) tf_mg4_gemm2(TF_MG4_ARGS) {
    tf_mg4::gemm_pair2<tf_mg4::Pair2Snake, tf_mg4::BF16>(TF_MG4_PASS);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::Narrow2::THREADS, 1) tf_mg4_gemm2_narrow(TF_MG4_ARGS) {
    tf_mg4::gemm<tf_mg4::Narrow2, tf_mg4::BF16>(TF_MG4_PASS);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::Pair2Snake::THREADS, 2) tf_mg4_gemm2_swiglu(TF_MG4_ARGS) {
    tf_mg4::gemm_pair2<tf_mg4::Pair2Snake, tf_mg4::SWIGLU>(TF_MG4_PASS);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::Decode::THREADS, 1) tf_mg4_gemm_swiglu_decode(TF_MG4_ARGS) {
    tf_mg4::gemm<tf_mg4::Decode, tf_mg4::SWIGLU>(TF_MG4_PASS);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::Pair1::THREADS, 2) tf_mg4_gemm_p1(TF_MG4_ARGS) {
    tf_mg4::gemm<tf_mg4::Pair1, tf_mg4::BF16>(TF_MG4_PASS);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::Pair1Swi::THREADS, 2) tf_mg4_gemm_swiglu_p1(TF_MG4_ARGS) {
    tf_mg4::gemm<tf_mg4::Pair1Swi, tf_mg4::SWIGLU>(TF_MG4_PASS);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::Pair1Ks2::THREADS, 1) tf_mg4_gemm_p1_ks2(TF_MG4_ARGS) {
    tf_mg4::gemm<tf_mg4::Pair1Ks2, tf_mg4::BF16>(TF_MG4_PASS);
}
extern "C" __global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(tf_mg4::Pair1Ks2::THREADS, 1)
    tf_mg4_gemm_p1_ks2_pers_cl(TF_MG4_ARGS) {
    (void)w2; (void)ws2; (void)alpha2;
    tf_mg4::gemm_p1_ks2_pers_cl<false>(codes, xs, inv, w, ws, alpha, out, M, N, K, group);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::Pair1Ks2::THREADS, 1)
    tf_mg4_gemm_swiglu_p1_ks2_amax(TF_MG4_ARGS, uint32_t* __restrict__ row_amax) {
    tf_mg4::gemm<tf_mg4::Pair1Ks2, tf_mg4::SWIGLU, false, true>(TF_MG4_PASS, row_amax);
}

// Decode and verify two-term tiles, 1 to 256 rows (kernels.zig rows2Pre, gateUp2Rows).
#define TF_MG4_DEC2(name, G, OUT)                                                           \
    extern "C" __global__ void __launch_bounds__(tf_mg4::G::THREADS, 1) name(TF_MG4_ARGS) { \
        tf_mg4::gemm<tf_mg4::G, tf_mg4::OUT>(TF_MG4_PASS);                                  \
    }
TF_MG4_DEC2(tf_mg4_gemm2_swiglu_d16, Dec2Swi16, SWIGLU)
extern "C" __global__ void __launch_bounds__(tf_mg4::Dec2Swi64::THREADS, 2) tf_mg4_gemm2_swiglu_d64(TF_MG4_ARGS) {
    tf_mg4::gemm<tf_mg4::Dec2Swi64, tf_mg4::SWIGLU>(TF_MG4_PASS);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::Dec2Swi64::THREADS, 2)
    tf_mg4_gemm2_swiglu_d64_amax(TF_MG4_ARGS, uint32_t* __restrict__ row_amax) {
    tf_mg4::gemm<tf_mg4::Dec2Swi64, tf_mg4::SWIGLU, false, true>(TF_MG4_PASS, row_amax);
}
TF_MG4_DEC2(tf_mg4_gemm2_swiglu_d256, Dec2Swi256, SWIGLU)
TF_MG4_DEC2(tf_mg4_gemm2_d16, Dec2Out16, BF16)
TF_MG4_DEC2(tf_mg4_gemm2_d64, Dec2Out64, BF16)
TF_MG4_DEC2(tf_mg4_gemm2_d128_n64_ks2, Geo128_64_Ks2, BF16)
TF_MG4_DEC2(tf_mg4_gemm2_ks2, Pair2Ks2, BF16)
extern "C" __global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(tf_mg4::Pair2Ks2Keep::THREADS, 1)
    tf_mg4_gemm2_ks2_pers_cl(TF_MG4_ARGS) {
    (void)w2; (void)ws2; (void)alpha2;
    tf_mg4::gemm2_ks2_pers_cl<false>(codes, xs, inv, w, ws, alpha, out, M, N, K, group);
}
extern "C" __global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(tf_mg4::Geo96Swi::THREADS, 1)
    tf_mg4_gemm2_d96(TF_MG4_ARGS) {
    (void)w2; (void)ws2; (void)alpha2;
    tf_mg4::gemm2_d96_pers<false, false>(codes, xs, inv, w, ws, alpha, 0.0f, out, M, N, K, group);
}
#define TF_MG4_D64_SC(name, CL, CL_ATTR)                                                                             \
    extern "C" __global__ void CL_ATTR __launch_bounds__(tf_mg4::Geo64SwiKs2::THREADS, 1)                            \
        name(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs, const float* __restrict__ inv,       \
             const uint32_t* __restrict__ w, const uint8_t* __restrict__ ws, float alpha, float cap,                 \
             __nv_bfloat16* __restrict__ out, int M, int N, int K, int n_chunks) {                                   \
        tf_mg4::gemm2_d64_pers_sc<false, CL>(codes, xs, inv, w, ws, alpha, cap, out, M, N, K, n_chunks);             \
    }
TF_MG4_D64_SC(tf_mg4_gemm2_d64_pers_sc, false, )
TF_MG4_D64_SC(tf_mg4_gemm2_d64_pers_cl_sc, true, __cluster_dims__(2, 1, 1))
extern "C" __global__ void __launch_bounds__(tf_mg4::Geo96Swi::THREADS, 1)
    tf_mg4_gemm2_d96_sc(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                        const float* __restrict__ inv, const uint32_t* __restrict__ w, const uint8_t* __restrict__ ws,
                        float alpha, float cap, __nv_bfloat16* __restrict__ out, int M, int N, int K, int group) {
    tf_mg4::gemm2_d96<false, true>(codes, xs, inv, w, ws, alpha, cap, out, M, N, K, group);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::Pair2::THREADS, 2)
    tf_mg4_gemm2_sc(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs, const float* __restrict__ inv,
                    const uint32_t* __restrict__ w, const uint8_t* __restrict__ ws, float alpha, float cap,
                    __nv_bfloat16* __restrict__ out, int M, int N, int K, int group) {
    tf_mg4::gemm2_sc(codes, xs, inv, w, ws, alpha, cap, out, M, N, K, group);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::Dec2Out64W::THREADS, 2) tf_mg4_gemm2_d64w(TF_MG4_ARGS) {
    tf_mg4::gemm<tf_mg4::Dec2Out64W, tf_mg4::BF16>(TF_MG4_PASS);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::Dec2Out192N192::THREADS, 1) tf_mg4_gemm2_d192_n192(TF_MG4_ARGS) {
    (void)w2;
    (void)ws2;
    (void)alpha2;
    (void)group;
    tf_mg4::gemm2_d192_n192(codes, xs, inv, w, ws, alpha, out, M, N, K);
}

// Fused sigmoid output gate (when gate != null) + per-head (128-col) two-term NVFP4 quant; 1 warp = 1 head.
extern "C" __global__ void __launch_bounds__(256)
    tf_mg4_gate_quant2_head128(const __nv_bfloat16* __restrict__ att, const __nv_bfloat16* __restrict__ gate,
                               int gate_ld, int K, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                               float* __restrict__ inv_head) {
    tf_common::pdl_wait();
    tf_common::pdl_launch();
    const int row = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.y * 8 + warp, n_heads = K >> 7;
    if (head >= n_heads) return;
    const int col = head * 128 + lane * 4;
    const uint2 ra = *reinterpret_cast<const uint2*>(att + static_cast<size_t>(row) * K + col);
    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ra.x));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ra.y));
    float v[4];
    if (gate != nullptr) {
        const uint2 rg = *reinterpret_cast<const uint2*>(gate + static_cast<size_t>(row) * gate_ld + col);
        const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.x));
        const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rg.y));
        v[0] = __bfloat162float(__float2bfloat16_rn(__fmul_rn(a0.x, tf_common::sigmoid_rn(g0.x))));
        v[1] = __bfloat162float(__float2bfloat16_rn(__fmul_rn(a0.y, tf_common::sigmoid_rn(g0.y))));
        v[2] = __bfloat162float(__float2bfloat16_rn(__fmul_rn(a1.x, tf_common::sigmoid_rn(g1.x))));
        v[3] = __bfloat162float(__float2bfloat16_rn(__fmul_rn(a1.y, tf_common::sigmoid_rn(g1.y))));
    } else {
        v[0] = a0.x, v[1] = a0.y, v[2] = a1.x, v[3] = a1.y;
    }
    float bmax = tf_mg4::max_nan(tf_mg4::max_nan(fabsf(v[0]), fabsf(v[1])), tf_mg4::max_nan(fabsf(v[2]), fabsf(v[3])));
    bmax = tf_mg4::max_nan(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
    bmax = tf_mg4::max_nan(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
    float amax = bmax;
    amax = tf_mg4::max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = tf_mg4::max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = tf_mg4::max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
    const float g = 2688.0f / fmaxf(amax, 1e-12f);
    if (lane == 0) inv_head[static_cast<size_t>(row) * n_heads + head] = 1.0f / g;

    const nvfp4q::Scale sc_hi = nvfp4q::block_scale(bmax, g);
    const uint32_t hi_16 = tf_mg4::clear_neg_zero(tf_mg4::cvt_e2m1x2(v[0] * sc_hi.mul, v[1] * sc_hi.mul) |
                                                  (tf_mg4::cvt_e2m1x2(v[2] * sc_hi.mul, v[3] * sc_hi.mul) << 8));
    const uint32_t hi_lo = hi_16 | (__shfl_down_sync(0xffffffffu, hi_16, 1) << 16);
    const uint32_t hi_hi = __shfl_down_sync(0xffffffffu, hi_16, 2) | (__shfl_down_sync(0xffffffffu, hi_16, 3) << 16);
    const uint32_t hi_ox = __shfl_xor_sync(0xffffffffu, hi_lo, 4), hi_oy = __shfl_xor_sync(0xffffffffu, hi_hi, 4);
    uint32_t sh_p = (sc_hi.sf8 & 0xffu) | ((__shfl_xor_sync(0xffffffffu, sc_hi.sf8, 4) & 0xffu) << 8);
    sh_p |= (__shfl_xor_sync(0xffffffffu, sh_p, 8) << 16);

    const int r = row & 127, kg2 = K / 32, blk = head * 8 + (lane >> 2);
    const size_t b0 = (static_cast<size_t>(row >> 7) * kg2 + (blk >> 2) * 2) * 128 + r;
    const int ch = mma4::chunk<mma4::A4>(r, (blk & 3) >> 1);
    if ((lane & 7) == 0) reinterpret_cast<uint4*>(codes + b0 * 32)[ch] = make_uint4(hi_lo, hi_hi, hi_ox, hi_oy);
    if ((lane & 15) == 0) *reinterpret_cast<uint32_t*>(scales + b0 * 4) = sh_p;

    const float deq_hi = sc_hi.mul != 0.0f ? __fdiv_rn(1.0f, sc_hi.mul) : 0.0f;
    const float2 d0 = tf_mg4::cvt_e2m1x2_f32(hi_16 & 0xffu), d1 = tf_mg4::cvt_e2m1x2_f32((hi_16 >> 8) & 0xffu);
    v[0] = __fsub_rn(v[0], __fmul_rn(d0.x, deq_hi)), v[1] = __fsub_rn(v[1], __fmul_rn(d0.y, deq_hi));
    v[2] = __fsub_rn(v[2], __fmul_rn(d1.x, deq_hi)), v[3] = __fsub_rn(v[3], __fmul_rn(d1.y, deq_hi));
    float rmax = tf_mg4::max_nan(tf_mg4::max_nan(fabsf(v[0]), fabsf(v[1])), tf_mg4::max_nan(fabsf(v[2]), fabsf(v[3])));
    rmax = tf_mg4::max_nan(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
    rmax = tf_mg4::max_nan(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
    const nvfp4q::Scale sc_lo = nvfp4q::block_scale(rmax, g);
    const uint32_t lo_16 = tf_mg4::clear_neg_zero(tf_mg4::cvt_e2m1x2(v[0] * sc_lo.mul, v[1] * sc_lo.mul) |
                                                  (tf_mg4::cvt_e2m1x2(v[2] * sc_lo.mul, v[3] * sc_lo.mul) << 8));
    const uint32_t lo_lo = lo_16 | (__shfl_down_sync(0xffffffffu, lo_16, 1) << 16);
    const uint32_t lo_hi = __shfl_down_sync(0xffffffffu, lo_16, 2) | (__shfl_down_sync(0xffffffffu, lo_16, 3) << 16);
    const uint32_t lo_ox = __shfl_xor_sync(0xffffffffu, lo_lo, 4), lo_oy = __shfl_xor_sync(0xffffffffu, lo_hi, 4);
    uint32_t sl_p = (sc_lo.sf8 & 0xffu) | ((__shfl_xor_sync(0xffffffffu, sc_lo.sf8, 4) & 0xffu) << 8);
    sl_p |= (__shfl_xor_sync(0xffffffffu, sl_p, 8) << 16);
    const size_t b1 = b0 + 128;
    if ((lane & 7) == 0) reinterpret_cast<uint4*>(codes + b1 * 32)[ch] = make_uint4(lo_lo, lo_hi, lo_ox, lo_oy);
    if ((lane & 15) == 0) *reinterpret_cast<uint32_t*>(scales + b1 * 4) = sl_p;
}

extern "C" __global__ void __launch_bounds__(tf_mg4::Head2_64s3::THREADS, 2)
    tf_mg4_gemm2_head128_s3(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                            const float* __restrict__ inv_head, const uint32_t* __restrict__ w,
                            const uint8_t* __restrict__ ws, float alpha, __nv_bfloat16* __restrict__ out, int M, int N,
                            int K, int group) {
    tf_mg4::gemm2_head128<tf_mg4::Head2_64s3>(codes, xs, inv_head, w, ws, alpha, out, M, N, K, group);
}

extern "C" __global__ void __launch_bounds__(tf_mg4::Head2_64s4::THREADS, 2)
    tf_mg4_gemm2_head128_s4(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                            const float* __restrict__ inv_head, const uint32_t* __restrict__ w,
                            const uint8_t* __restrict__ ws, float alpha, __nv_bfloat16* __restrict__ out, int M, int N,
                            int K, int group) {
    tf_mg4::gemm2_head128<tf_mg4::Head2_64s4>(codes, xs, inv_head, w, ws, alpha, out, M, N, K, group);
}

extern "C" __global__ void __launch_bounds__(tf_mg4::Head2_128_192::THREADS, 1)
    tf_mg4_gemm2_head128_n192(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                              const float* __restrict__ inv_head, const uint32_t* __restrict__ w,
                              const uint8_t* __restrict__ ws, float alpha, __nv_bfloat16* __restrict__ out, int M, int N,
                              int K, int group) {
    tf_mg4::gemm2_head128<tf_mg4::Head2_128_192>(codes, xs, inv_head, w, ws, alpha, out, M, N, K, group);
}

#define TF_MG4_HEAD_FSK(name, fn, G, B)                                                                             \
    extern "C" __global__ void __launch_bounds__(tf_mg4::G::THREADS, B)                                             \
        name(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs, const float* __restrict__ inv_head, \
             const uint32_t* __restrict__ w, const uint8_t* __restrict__ ws, float alpha,                           \
             __nv_bfloat16* __restrict__ out, float* __restrict__ partials, int M, int N, int K, int z_col,         \
             int splits) {                                                                                          \
        fn(codes, xs, inv_head, w, ws, alpha, out, partials, M, N, K, z_col, splits);                               \
    }
TF_MG4_HEAD_FSK(tf_mg4_gemm2_head128_16_fsk, tf_mg4::gemm2_head128_ks2_fsk<tf_mg4::H16_64_Ks2>, H16_64_Ks2, 1)
TF_MG4_HEAD_FSK(tf_mg4_gemm2_head128_64_fsk, tf_mg4::gemm2_head128_ks2_fsk<tf_mg4::H64_64_Ks2>, H64_64_Ks2, 2)
TF_MG4_HEAD_FSK(tf_mg4_gemm2_head128_128_fsk, tf_mg4::gemm2_head128_fsk<tf_mg4::Head2_128_64>, Head2_128_64, 2)
TF_MG4_HEAD_FSK(tf_mg4_gemm2_head128_192_fsk, tf_mg4::gemm2_head128_fsk<tf_mg4::Head2_192_64>, Head2_192_64, 1)
TF_MG4_HEAD_FSK(tf_mg4_gemm2_head128_96_fsk, tf_mg4::gemm2_head128_96_fsk, Head96_128_Ks2, 1)

extern "C" __global__ void __launch_bounds__(tf_mg4::Pair2Snake::THREADS, 2)
    tf_mg4_gemm2_swiglu_amax(TF_MG4_ARGS, uint32_t* __restrict__ row_amax) {
    tf_mg4::gemm_pair2<tf_mg4::Pair2Snake, tf_mg4::SWIGLU, false, true>(TF_MG4_PASS, row_amax);
}

#define TF_MG4_Q2_ARGS                                                                                                \
    const uint8_t *__restrict__ codes, const uint8_t *__restrict__ xs, const float *__restrict__ inv,                 \
        const uint32_t *__restrict__ w, const uint8_t *__restrict__ ws, float alpha, const uint32_t *__restrict__ w2, \
        const uint8_t *__restrict__ ws2, float alpha2, float g_out, uint8_t *__restrict__ codes_out,                  \
        uint8_t *__restrict__ scales_out, int M, int N, int K, int group
#define TF_MG4_Q2_PASS codes, xs, inv, w, ws, alpha, w2, ws2, alpha2, g_out, codes_out, scales_out, M, N, K, group

extern "C" __global__ void __launch_bounds__(tf_mg4::Pair2Snake::THREADS, 2) tf_mg4_gemm2_swiglu_q2(TF_MG4_Q2_ARGS) {
    tf_mg4::gemm_pair2_swiglu_q2<tf_mg4::Pair2Snake, false>(TF_MG4_Q2_PASS);
}

extern "C" __global__ void __launch_bounds__(tf_mg4::Pair2Snake::THREADS, 2)
    tf_mg4_gemm2_rms_add_rms_quant2(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                    const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                    const uint8_t* __restrict__ ws, float alpha, __nv_bfloat16* __restrict__ o, int M,
                                    int N, int K, int group, const float* __restrict__ wb, float eps_b,
                                    const __nv_bfloat16* __restrict__ r, const float* __restrict__ w_next,
                                    __nv_bfloat16* __restrict__ h, float eps_next, uint8_t* __restrict__ codes_out,
                                    uint8_t* __restrict__ scales_out, float* __restrict__ inv_out,
                                    unsigned int* __restrict__ row_state, int K_early, int K_mid, int K_last) {
    tf_mg4::gemm_rms_add_rms_quant2<tf_mg4::Pair2Snake>(codes, xs, inv, w, ws, alpha, o, M, N, K, group, wb, eps_b, r,
                                                        w_next, h, eps_next, codes_out, scales_out, inv_out, row_state,
                                                        K_early, K_mid, K_last);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_mg4_rope_cs(const float* __restrict__ inv, float* __restrict__ cos_out, float* __restrict__ sin_out, int p0,
                   int M, const int* __restrict__ pos_arr) {
    tf_mg4::rope_cs_body(inv, cos_out, sin_out, p0, M, pos_arr);
}

extern "C" __global__ void __launch_bounds__(tf_mg4::Pair2Snake::THREADS, 2)
    tf_mg4_gemm2_qkvg_sliding(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                              const float* __restrict__ inv, const uint32_t* __restrict__ w,
                              const uint8_t* __restrict__ ws, float alpha, const float* __restrict__ q_norm,
                              const float* __restrict__ k_norm, const float* __restrict__ rope_cos,
                              const float* __restrict__ rope_sin, void* __restrict__ q_out,
                              __nv_bfloat16* __restrict__ gate_out, __nv_bfloat16* __restrict__ kr,
                              __nv_bfloat16* __restrict__ vr, int p0, int ring, int M, int H, int HK, int K, float eps,
                              int group, int q_fp8, const int* __restrict__ pos_arr,
                              const int* __restrict__ slot_arr) {
    tf_mg4::gemm2_qkvg<true, false>(codes, xs, inv, w, ws, alpha, q_norm, k_norm, rope_cos, rope_sin, q_out, gate_out,
                                    kr, vr, nullptr, 0, p0, ring, M, H, HK, K, eps, group, q_fp8, pos_arr, slot_arr, 0);
}

extern "C" __global__ void __launch_bounds__(tf_mg4::Pair2Snake::THREADS, 2)
    tf_mg4_gemm2_qkvg_full(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                           const float* __restrict__ inv, const uint32_t* __restrict__ w,
                           const uint8_t* __restrict__ ws, float alpha, const float* __restrict__ q_norm,
                           const float* __restrict__ k_norm, void* __restrict__ q_out,
                           __nv_bfloat16* __restrict__ gate_out, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
                           const int* __restrict__ pt, long long page_bytes, int p0, int M, int H, int HK, int K,
                           float eps, int group, int q_fp8, const int* __restrict__ pos_arr,
                           const int* __restrict__ slot_arr, int per_slot) {
    tf_mg4::gemm2_qkvg<false, false>(codes, xs, inv, w, ws, alpha, q_norm, k_norm, nullptr, nullptr, q_out, gate_out,
                                     kc, vc, pt, page_bytes, p0, 0, M, H, HK, K, eps, group, q_fp8, pos_arr, slot_arr,
                                     per_slot);
}

#define TF_MG4_SWI_Q2(name, G, B)                                                                                    \
    extern "C" __global__ void __launch_bounds__(tf_mg4::G::THREADS, B)                                              \
        name(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs, const float* __restrict__ inv,       \
             const uint32_t* __restrict__ w, const uint8_t* __restrict__ ws, float alpha,                            \
             const uint32_t* __restrict__ w2, const uint8_t* __restrict__ ws2, float alpha2, float g_out,            \
             uint8_t* __restrict__ codes_out, uint8_t* __restrict__ scales_out, int M, int N, int K, int group) {    \
        tf_mg4::gemm_swiglu_q2<tf_mg4::G>(codes, xs, inv, w, ws, alpha, w2, ws2, alpha2, g_out, codes_out,           \
                                          scales_out, M, N, K, group);                                               \
    }
TF_MG4_SWI_Q2(tf_mg4_gemm2_swiglu_d64_q2, Dec2Swi64, 2)
TF_MG4_SWI_Q2(tf_mg4_gemm2_swiglu_d16_q2, Dec2Swi16, 1)
#define TF_MG4_SWI_Q2_PERS(name, fn, G, CL_ATTR)                                                                     \
    extern "C" __global__ void CL_ATTR __launch_bounds__(tf_mg4::G::THREADS, 1)                                      \
        name(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs, const float* __restrict__ inv,       \
             const uint32_t* __restrict__ w, const uint8_t* __restrict__ ws, float alpha,                            \
             const uint32_t* __restrict__ w2, const uint8_t* __restrict__ ws2, float alpha2, float g_out,            \
             uint8_t* __restrict__ codes_out, uint8_t* __restrict__ scales_out, int M, int N, int K, int group,      \
             const float* __restrict__ silu_lut) {                                                                   \
        fn(codes, xs, inv, w, ws, alpha, w2, ws2, alpha2, g_out, codes_out, scales_out, M, N, K, group, silu_lut);   \
    }
TF_MG4_SWI_Q2_PERS(tf_mg4_gemm2_swiglu_d64_q2_pers, (tf_mg4::gemm2_swiglu_d64_q2_pers<false, false>), Geo64SwiKs2, )
TF_MG4_SWI_Q2_PERS(tf_mg4_gemm2_swiglu_d64_q2_cl, (tf_mg4::gemm2_swiglu_d64_q2_pers<false, true>), Geo64SwiKs2, __cluster_dims__(2, 1, 1))
TF_MG4_SWI_Q2_PERS(tf_mg4_gemm2_swiglu_d96_q2, tf_mg4::gemm2_swiglu_d96_q2_pers<false>, Geo96Swi, __cluster_dims__(2, 1, 1))

#define TF_MG4_DRAFT_Q(sfx, TWO)                                                                                     \
    extern "C" __global__ void __launch_bounds__(256, 4)                                                             \
        tf_mg4_draft_conv_quant##sfx(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ D,       \
                                     const __nv_bfloat16* __restrict__ base, int rows, int width, int block,         \
                                     int groups, int side, int taps, uint8_t* __restrict__ codes,                    \
                                     uint8_t* __restrict__ scales, float* __restrict__ inv) {                        \
        tf_mg4::draft_conv_quant<TWO>(X, D, base, rows, width, block, groups, side, taps, codes, scales, inv);       \
    }                                                                                                                \
    extern "C" __global__ void __launch_bounds__(256, 4)                                                             \
        tf_mg4_draft_conv_add_norm_quant##sfx(__nv_bfloat16* __restrict__ R, const __nv_bfloat16* __restrict__ Y_in, \
                                              const __nv_bfloat16* __restrict__ D,                                   \
                                              const __nv_bfloat16* __restrict__ base,                                \
                                              const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ X,    \
                                              int rows, int width, int block, int groups, int side, int taps,        \
                                              float eps, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,  \
                                              float* __restrict__ inv) {                                             \
        tf_mg4::draft_conv_add_norm_quant<TWO>(R, Y_in, D, base, w, X, rows, width, block, groups, side, taps, eps,  \
                                               codes, scales, inv);                                                  \
    }                                                                                                                \
    extern "C" __global__ void __launch_bounds__(256, 4)                                                             \
        tf_mg4_draft_tail_dual_norm_quant##sfx(const __nv_bfloat16* __restrict__ R,                                  \
                                               const __nv_bfloat16* __restrict__ Y_in,                               \
                                               const __nv_bfloat16* __restrict__ D,                                  \
                                               const __nv_bfloat16* __restrict__ base,                               \
                                               const __nv_bfloat16* __restrict__ w_sel,                              \
                                               const float* __restrict__ w_head, __nv_bfloat16* __restrict__ tk_sel, \
                                               int streams, int width, int block, int groups, int side, int taps,    \
                                               float eps, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales, \
                                               float* __restrict__ inv) {                                            \
        tf_mg4::draft_tail_dual_norm_quant<TWO>(R, Y_in, D, base, w_sel, w_head, tk_sel, streams, width, block,      \
                                                groups, side, taps, eps, codes, scales, inv);                        \
    }
TF_MG4_DRAFT_Q(1, false)
TF_MG4_DRAFT_Q(2, true)

// Batch-invariant Fixed-Zone Split-K two-term GEMMs and deterministic fixup.
#define TF_MG4_FSK(name, G, B)                                                                                    \
    extern "C" __global__ void __launch_bounds__(tf_mg4::G::THREADS, B)                                           \
        name(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs, const float* __restrict__ inv,    \
             const uint32_t* __restrict__ w, const uint8_t* __restrict__ ws, float alpha,                         \
             __nv_bfloat16* __restrict__ out, float* __restrict__ partials, int M, int N, int K, int z_col,       \
             int splits) {                                                                                        \
        tf_mg4::gemm2_fsk<tf_mg4::G>(codes, xs, inv, w, ws, alpha, out, partials, M, N, K, z_col, splits);        \
    }
TF_MG4_FSK(tf_mg4_gemm2_d16_fsk, Dec2Out16, 1)
TF_MG4_FSK(tf_mg4_gemm2_d64_fsk, Dec2Out64, 1)
extern "C" __global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(tf_mg4::Geo64OutKs1::THREADS, 2)
    tf_mg4_gemm2_d64_fsk_cl(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                            const float* __restrict__ inv, const uint32_t* __restrict__ w,
                            const uint8_t* __restrict__ ws, float alpha, __nv_bfloat16* __restrict__ out,
                            float* __restrict__ partials, int M, int N, int K, int z_col, int splits) {
    tf_mg4::gemm2_d64_fsk_cl<false>(codes, xs, inv, w, ws, alpha, out, partials, M, N, K, z_col, splits);
}
TF_MG4_FSK(tf_mg4_gemm2_d192_fsk, Dec2Out192, 1)
TF_MG4_FSK(tf_mg4_gemm2_fsk, Pair2, 2)
TF_MG4_FSK(tf_mg4_gemm_p1_fsk, Pair1, 2)
TF_MG4_FSK(tf_mg4_gemm_p1_ks2_fsk, Pair1Ks2, 1)

#define TF_MG4_TOPK(name, fn, G, B, CL_ATTR)                                                                         \
    extern "C" __global__ void CL_ATTR __launch_bounds__(tf_mg4::G::THREADS, B)                                      \
        name(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs, const float* __restrict__ inv,       \
             const uint32_t* __restrict__ w, const uint8_t* __restrict__ ws, float alpha, float cap,                 \
             float* __restrict__ pv, int* __restrict__ pi, int* __restrict__ pbad, int M, int N, int K,              \
             int n_chunks) {                                                                                         \
        fn(codes, xs, inv, w, ws, alpha, cap, pv, pi, pbad, M, N, K, n_chunks);                                      \
    }
TF_MG4_TOPK(tf_mg4_gemm_p1_topk16, (tf_mg4::gemm_p1_topk16<false, false>), Pair1Topk, 2, )
TF_MG4_TOPK(tf_mg4_gemm_p1_topk16_cl, (tf_mg4::gemm_p1_topk16<false, true>), Pair1Topk, 2, __cluster_dims__(2, 1, 1))
TF_MG4_TOPK(tf_mg4_gemm_p1_topk16_ks2, (tf_mg4::gemm_p1_topk16_ks2<false, false>), Pair1TopkKs2, 1, )
TF_MG4_TOPK(tf_mg4_gemm_p1_topk16_ks2_cl, (tf_mg4::gemm_p1_topk16_ks2<false, true>), Pair1TopkKs2, 1, __cluster_dims__(2, 1, 1))
TF_MG4_TOPK(tf_mg4_gemm2_d16_topk16, (tf_mg4::gemm2_d16_topk16<false>), Geo16LmKs2, 1, )

#define TF_MG4_SWI_P1(name, G, CL, CL_ATTR)                                                                          \
    extern "C" __global__ void CL_ATTR __launch_bounds__(tf_mg4::G::THREADS, 1)                                      \
        name(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs, const float* __restrict__ inv,       \
             const uint32_t* __restrict__ w, const uint8_t* __restrict__ ws, float alpha,                            \
             const uint32_t* __restrict__ w2, const uint8_t* __restrict__ ws2, float alpha2,                         \
             __nv_bfloat16* __restrict__ out, int M, int N, int K, int n_chunks, uint32_t* __restrict__ row_amax) {  \
        tf_mg4::gemm_swiglu_p1_amax<tf_mg4::G, false, CL>(codes, xs, inv, w, ws, alpha, w2, ws2, alpha2, out, M, N,  \
                                                          K, n_chunks, row_amax);                                    \
    }
TF_MG4_SWI_P1(tf_mg4_gemm_swiglu_p1_d64_amax, Geo64SwiP1Ks2, false, )
TF_MG4_SWI_P1(tf_mg4_gemm_swiglu_p1_d64_amax_cl, Geo64SwiP1Ks2, true, __cluster_dims__(2, 1, 1))
TF_MG4_SWI_P1(tf_mg4_gemm_swiglu_p1_d128_amax_cl, Geo128SwiP1Ks2, true, __cluster_dims__(2, 1, 1))

extern "C" __global__ void __launch_bounds__(256)
    tf_mg4_topk16_merge(const float* __restrict__ pv, const int* __restrict__ pi, const int* __restrict__ pbad,
                        int n_chunks, float* __restrict__ vals, uint32_t* __restrict__ ids) {
    tf_mg4::topk16_merge(pv, pi, pbad, n_chunks, vals, ids);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_mg4_fixup_fsk(const float* __restrict__ partials, const float* __restrict__ inv, float alpha,
                     __nv_bfloat16* __restrict__ out, int M, int N, int z_col, int splits) {
    tf_mg4::fixup_fsk(partials, inv, alpha, out, M, N, z_col, splits);
}

// Fused Pair2/persistent/cluster lm_head + softcap + argmax (bit-exact to Pair2 + argmaxSoftcap) and tile merge.
#define TF_MG4_LM_ARGMAX(name, fn, G, B, CL_ATTR)                                                                    \
    extern "C" __global__ void CL_ATTR __launch_bounds__(tf_mg4::G::THREADS, B)                                      \
        name(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs, const float* __restrict__ inv,       \
             const uint32_t* __restrict__ w, const uint8_t* __restrict__ ws, float alpha, float cap,                 \
             tf_mg4::TilePick* __restrict__ tp, int M, int N, int K, int n_chunks) {                                 \
        fn(codes, xs, inv, w, ws, alpha, cap, tp, M, N, K, n_chunks);                                                \
    }
TF_MG4_LM_ARGMAX(tf_mg4_gemm2_argmax_sc, tf_mg4::gemm2_argmax_sc, Pair2, 2, )
TF_MG4_LM_ARGMAX(tf_mg4_gemm2_argmax_sc_d64, (tf_mg4::gemm2_argmax_sc_d64<false, false>), Geo64SwiKs2, 1, )
TF_MG4_LM_ARGMAX(tf_mg4_gemm2_argmax_sc_d64_cl, (tf_mg4::gemm2_argmax_sc_d64<false, true>), Geo64SwiKs2, 1, __cluster_dims__(2, 1, 1))
TF_MG4_LM_ARGMAX(tf_mg4_gemm2_argmax_sc_d96, tf_mg4::gemm2_argmax_sc_d96_cl, Geo96Swi, 1, __cluster_dims__(2, 1, 1))
TF_MG4_LM_ARGMAX(tf_mg4_gemm2_argmax_sc_p2_cl, tf_mg4::gemm2_argmax_sc_p2_cl, Pair2Ks2Keep, 1, __cluster_dims__(2, 1, 1))

extern "C" __global__ void __launch_bounds__(256)
    tf_mg4_argmax_merge(const tf_mg4::TilePick* __restrict__ tp, uint32_t* __restrict__ picks, int n_tiles) {
    tf_mg4::argmax_merge(tp, picks, n_tiles);
}

// The gate-3 baselines: the same GEMMs with B fragments by frag_b1; the contract wants every output byte equal.
#define TF_MG4_B1(name, G, OUT, B)                                                              \
    extern "C" __global__ void __launch_bounds__(tf_mg4::G::THREADS, B) name(TF_MG4_ARGS) { \
        tf_mg4::gemm<tf_mg4::G, tf_mg4::OUT, true>(TF_MG4_PASS);                                \
    }
TF_MG4_B1(tf_mg4_gemm_b1, Wide, BF16, 1)
TF_MG4_B1(tf_mg4_gemm_narrow_b1, Narrow, BF16, 1)
TF_MG4_B1(tf_mg4_gemm_swiglu_b1, Wide, SWIGLU, 1)
TF_MG4_B1(tf_mg4_gemm2_b1, Pair2Snake, BF16, 2)
TF_MG4_B1(tf_mg4_gemm2_narrow_b1, Narrow2, BF16, 1)
TF_MG4_B1(tf_mg4_gemm2_swiglu_b1, Pair2Snake, SWIGLU, 2)
extern "C" __global__ void __launch_bounds__(tf_mg4::Pair2Snake::THREADS, 2)
    tf_mg4_gemm2_swiglu_amax_b1(TF_MG4_ARGS, uint32_t* __restrict__ row_amax) {
    tf_mg4::gemm<tf_mg4::Pair2Snake, tf_mg4::SWIGLU, true, true>(TF_MG4_PASS, row_amax);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::Pair2Snake::THREADS, 2) tf_mg4_gemm2_swiglu_q2_b1(TF_MG4_Q2_ARGS) {
    tf_mg4::gemm_pair2_swiglu_q2<tf_mg4::Pair2Snake, true>(TF_MG4_Q2_PASS);
}
