// Muse Glimmer 1.5 prompt MLP as trained: NVFP4 rows x NVFP4 qmm.pack/frag weights (W4A4) on the block-scaled FP4 mma.

#include "muse_glimmer_w4a4_core.cuh"
#include "muse_glimmer_w4a4_head2.cuh"
#include "muse_glimmer_w4a4_fsk.cuh"
#include "muse_glimmer_w4a4_g96.cuh"
#include "muse_glimmer_w4a4_topk.cuh"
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
    for (int blk = threadIdx.x; blk < nb; blk += 256) {
        uint2 w;
        const uint32_t sf = tf_mg4::block4(src + 2 * blk, g, w);
        tf_mg4::put(codes, scales, row, blk, K, w, sf);
    }
}

// One-pass one-term per-token rows using precomputed bit-exact row_amax (order-preserving uint32_t abs max).
extern "C" __global__ void __launch_bounds__(256)
    tf_mg4_quant_row_amax(const __nv_bfloat16* __restrict__ x, int ldx, int K,
                          const uint32_t* __restrict__ row_amax, uint8_t* __restrict__ codes,
                          uint8_t* __restrict__ scales, float* __restrict__ inv) {
    tf_common::pdl_wait();
    tf_common::pdl_launch();
    const int row = blockIdx.x, nb = K / 16;
    const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * ldx);
    const float amax = __uint_as_float(row_amax[row]);
    const float g = 2688.0f / fmaxf(amax, 1e-12f);
    if (threadIdx.x == 0) inv[row] = 1.0f / g;
    for (int blk = threadIdx.x; blk < nb; blk += 256) {
        uint2 w;
        const uint32_t sf = tf_mg4::block4(src + 2 * blk, g, w);
        tf_mg4::put(codes, scales, row, blk, K, w, sf);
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

namespace tf_mg4 {
// RMS: branch input normed as tf_rms_rows_bf16 (wb, eps_b); dynamic SMEM (width * 2 B), 6 blk/SM, bit-exact.
template <bool RMS>
__device__ __forceinline__ void add_rms_quant2(const __nv_bfloat16* __restrict__ x, const float* __restrict__ wb,
                                               float eps_b, const __nv_bfloat16* __restrict__ r,
                                               const float* __restrict__ w, __nv_bfloat16* __restrict__ h,
                                               __nv_bfloat16* __restrict__ y, int width, float eps,
                                               uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                               float* __restrict__ inv) {
    constexpr int NT = tf_rms_tail::NT;
    tf_common::pdl_wait();  // the previous kernel's rows first
    tf_common::pdl_launch();
    const int chunks = width / 8;
    extern __shared__ uint4 s_row[];  // width * 2 bytes (up to 16 KiB at width 8192)
    __shared__ float s_scalar;
    if constexpr (RMS) {
        const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(blockIdx.x) * width);
        float part = 0.f;
        for (int c = threadIdx.x; c < chunks; c += NT) {
            const uint4 op = xp[c];
            s_row[c] = op;
            float f[8];
            tf_common::unpack8(op, f);
#pragma unroll
            for (int i = 0; i < 8; ++i) part = __fmaf_rn(f[i], f[i], part);
        }
        const float rb = tf_rms_tail::inv_rms<false>(part, width, eps_b);
        if (threadIdx.x == 0) s_scalar = rb;
        __syncthreads();
    }
    {
        const float rb = RMS ? s_scalar : 1.0f;
        const int64_t at = static_cast<int64_t>(blockIdx.x) * width;
        const uint4* rp = reinterpret_cast<const uint4*>(r + at);
        uint4* hp_dst = reinterpret_cast<uint4*>(h + at);
        float part2 = 0.f;
        for (int c = threadIdx.x; c < chunks; c += NT) {
            float xv[8], rv[8];
            if constexpr (RMS) {
                float ov[8], bv[8];
                tf_common::unpack8(s_row[c], ov);
                load8w(wb + 8 * c, bv);
#pragma unroll
                for (int i = 0; i < 8; ++i) xv[i] = __fmul_rn(__fmul_rn(ov[i], rb), bv[i]);
                tf_common::unpack8(tf_common::pack8(xv), xv);
            } else {
                tf_common::unpack8(reinterpret_cast<const uint4*>(x + at)[c], xv);
            }
            tf_common::unpack8(rp[c], rv);
#pragma unroll
            for (int i = 0; i < 8; ++i) xv[i] = __fadd_rn(xv[i], rv[i]);
            const uint4 hp = tf_common::pack8(xv);
            hp_dst[c] = hp;
            s_row[c] = hp;
            tf_common::unpack8(hp, xv);
#pragma unroll
            for (int i = 0; i < 8; ++i) part2 = __fmaf_rn(xv[i], xv[i], part2);
        }
        const float ir = tf_rms_tail::inv_rms<false>(part2, width, eps);
        if (threadIdx.x == 0) s_scalar = ir;
        __syncthreads();
    }
    {
        const float inv_rms = s_scalar;
        uint4* yp_dst = y != nullptr ? reinterpret_cast<uint4*>(y + static_cast<int64_t>(blockIdx.x) * width) : nullptr;
        float amax = 0.f;
        for (int c = threadIdx.x; c < chunks; c += NT) {
            float hv[8], wv[8];
            tf_common::unpack8(s_row[c], hv);
            load8w(w + 8 * c, wv);
#pragma unroll
            for (int i = 0; i < 8; ++i) hv[i] = __fmul_rn(__fmul_rn(hv[i], inv_rms), wv[i]);
            const uint4 yp = tf_common::pack8(hv);
            if (yp_dst != nullptr) yp_dst[c] = yp;
            s_row[c] = yp;
            tf_common::unpack8(yp, hv);
#pragma unroll
            for (int i = 0; i < 8; ++i) amax = max_nan(amax, fabsf(hv[i]));
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) amax = max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        __shared__ float red[NT / 32];
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
        __syncthreads();
        if (threadIdx.x == 0) {
            float a = red[0];
#pragma unroll
            for (int k = 1; k < NT / 32; ++k) a = max_nan(a, red[k]);
            const float g = 2688.0f / fmaxf(a, 1e-12f);
            s_scalar = g;
            inv[blockIdx.x] = 1.0f / g;
        }
        __syncthreads();
    }
    const float g = s_scalar;
    const int row = blockIdx.x;
    const int nb = width / 16;
    for (int blk = threadIdx.x; blk < nb; blk += NT) {
        float f[16];
        tf_common::unpack8(s_row[2 * blk], *reinterpret_cast<float(*)[8]>(f));
        tf_common::unpack8(s_row[2 * blk + 1], *reinterpret_cast<float(*)[8]>(f + 8));
        const int at2 = (blk >> 2) * 8 + (blk & 3);
        uint2 q;
        uint32_t sf = tf_mg4::block4f<true>(f, g, q);
        tf_mg4::put(codes, scales, row, at2, 2 * width, q, sf);
        sf = tf_mg4::block4f<false>(f, g, q);
        tf_mg4::put(codes, scales, row, at2 + 4, 2 * width, q, sf);
    }
}
}  // namespace tf_mg4

// tf_add_rms_rows_bf16h_f32w then tf_mg4_quant_row2 in one launch, their bytes (h, codes, scales, inv; y if not null).
extern "C" __global__ void __launch_bounds__(tf_rms_tail::NT, 6)
    tf_mg4_add_rms_quant2(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ r,
                          const float* __restrict__ w, __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ y,
                          int width, float eps, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                          float* __restrict__ inv) {
    tf_mg4::add_rms_quant2<false>(x, nullptr, 0.f, r, w, h, y, width, eps, codes, scales, inv);
}

// tf_rms_rows_bf16 (o, wb, eps_b) ahead of tf_mg4_add_rms_quant2 in the same launch: the branch never reaches DRAM.
extern "C" __global__ void __launch_bounds__(tf_rms_tail::NT, 6)
    tf_mg4_rms_add_rms_quant2(const __nv_bfloat16* __restrict__ o, const float* __restrict__ wb, float eps_b,
                              const __nv_bfloat16* __restrict__ r, const float* __restrict__ w,
                              __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ y, int width, float eps,
                              uint8_t* __restrict__ codes, uint8_t* __restrict__ scales, float* __restrict__ inv) {
    tf_mg4::add_rms_quant2<true>(o, wb, eps_b, r, w, h, y, width, eps, codes, scales, inv);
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
extern "C" __global__ void __launch_bounds__(tf_mg4::Pair2::THREADS, 2) tf_mg4_gemm2(TF_MG4_ARGS) {
    tf_mg4::gemm<tf_mg4::Pair2, tf_mg4::BF16>(TF_MG4_PASS);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::Narrow2::THREADS, 1) tf_mg4_gemm2_narrow(TF_MG4_ARGS) {
    tf_mg4::gemm<tf_mg4::Narrow2, tf_mg4::BF16>(TF_MG4_PASS);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::Pair2::THREADS, 2) tf_mg4_gemm2_swiglu(TF_MG4_ARGS) {
    tf_mg4::gemm<tf_mg4::Pair2, tf_mg4::SWIGLU>(TF_MG4_PASS);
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
extern "C" __global__ void __launch_bounds__(tf_mg4::Dec2Out64W::THREADS, 2) tf_mg4_gemm2_d64w(TF_MG4_ARGS) {
    tf_mg4::gemm<tf_mg4::Dec2Out64W, tf_mg4::BF16>(TF_MG4_PASS);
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
    float amax = tf_mg4::max_nan(tf_mg4::max_nan(fabsf(v[0]), fabsf(v[1])), tf_mg4::max_nan(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = tf_mg4::max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float g = 2688.0f / fmaxf(amax, 1e-12f);
    if (lane == 0) inv_head[static_cast<size_t>(row) * n_heads + head] = 1.0f / g;

    float bmax = tf_mg4::max_nan(tf_mg4::max_nan(fabsf(v[0]), fabsf(v[1])), tf_mg4::max_nan(fabsf(v[2]), fabsf(v[3])));
    bmax = tf_mg4::max_nan(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
    bmax = tf_mg4::max_nan(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
    const nvfp4q::Scale sc_hi = nvfp4q::block_scale(bmax, g);
    uint32_t hi_16 = tf_mg4::clear_neg_zero(tf_mg4::cvt_e2m1x2(v[0] * sc_hi.mul, v[1] * sc_hi.mul) |
                                            (tf_mg4::cvt_e2m1x2(v[2] * sc_hi.mul, v[3] * sc_hi.mul) << 8));
    const uint32_t hi_lo = hi_16 | (__shfl_down_sync(0xffffffffu, hi_16, 1) << 16);
    const uint32_t hi_hi =
        __shfl_down_sync(0xffffffffu, hi_16, 2) | (__shfl_down_sync(0xffffffffu, hi_16, 3) << 16);

    const float deq_hi = sc_hi.mul != 0.0f ? __fdiv_rn(1.0f, sc_hi.mul) : 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t q = (hi_16 >> (4 * j)) & 15u;
        const float dv = nvfp4q::e2m1_mag(q) * deq_hi;
        v[j] -= (q & 8u) ? -dv : dv;
    }
    float rmax = tf_mg4::max_nan(tf_mg4::max_nan(fabsf(v[0]), fabsf(v[1])), tf_mg4::max_nan(fabsf(v[2]), fabsf(v[3])));
    rmax = tf_mg4::max_nan(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
    rmax = tf_mg4::max_nan(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
    const nvfp4q::Scale sc_lo = nvfp4q::block_scale(rmax, g);
    uint32_t lo_16 = tf_mg4::clear_neg_zero(tf_mg4::cvt_e2m1x2(v[0] * sc_lo.mul, v[1] * sc_lo.mul) |
                                            (tf_mg4::cvt_e2m1x2(v[2] * sc_lo.mul, v[3] * sc_lo.mul) << 8));
    const uint32_t lo_lo = lo_16 | (__shfl_down_sync(0xffffffffu, lo_16, 1) << 16);
    const uint32_t lo_hi =
        __shfl_down_sync(0xffffffffu, lo_16, 2) | (__shfl_down_sync(0xffffffffu, lo_16, 3) << 16);

    if ((lane & 3) == 0) {
        const int blk = head * 8 + (lane >> 2);
        const int at = (blk >> 2) * 8 + (blk & 3);
        tf_mg4::put(codes, scales, row, at, 2 * K, make_uint2(hi_lo, hi_hi), sc_hi.sf8);
        tf_mg4::put(codes, scales, row, at + 4, 2 * K, make_uint2(lo_lo, lo_hi), sc_lo.sf8);
    }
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

#define TF_MG4_HEAD_FSK(name, G, B)                                                                                 \
    extern "C" __global__ void __launch_bounds__(tf_mg4::G::THREADS, B)                                             \
        name(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs, const float* __restrict__ inv_head, \
             const uint32_t* __restrict__ w, const uint8_t* __restrict__ ws, float alpha,                           \
             __nv_bfloat16* __restrict__ out, float* __restrict__ partials, int M, int N, int K, int z_col,         \
             int splits) {                                                                                          \
        tf_mg4::gemm2_head128_fsk<tf_mg4::G>(codes, xs, inv_head, w, ws, alpha, out, partials, M, N, K, z_col,      \
                                             splits);                                                               \
    }
TF_MG4_HEAD_FSK(tf_mg4_gemm2_head128_64_fsk, Head2_64_64, 3)
TF_MG4_HEAD_FSK(tf_mg4_gemm2_head128_128_fsk, Head2_128_64, 2)
TF_MG4_HEAD_FSK(tf_mg4_gemm2_head128_192_fsk, Head2_192_64, 1)
extern "C" __global__ void __launch_bounds__(tf_mg4::Head96_64::THREADS, 2)
    tf_mg4_gemm2_head128_96_fsk(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                const float* __restrict__ inv_head, const uint32_t* __restrict__ w,
                                const uint8_t* __restrict__ ws, float alpha, __nv_bfloat16* __restrict__ out,
                                float* __restrict__ partials, int M, int N, int K, int z_col, int splits) {
    tf_mg4::gemm2_head128_96_fsk(codes, xs, inv_head, w, ws, alpha, out, partials, M, N, K, z_col, splits);
}

extern "C" __global__ void __launch_bounds__(tf_mg4::Pair2::THREADS, 2)
    tf_mg4_gemm2_swiglu_amax(TF_MG4_ARGS, uint32_t* __restrict__ row_amax) {
    tf_mg4::gemm<tf_mg4::Pair2, tf_mg4::SWIGLU, false, true>(TF_MG4_PASS, row_amax);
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
TF_MG4_SWI_Q2(tf_mg4_gemm2_swiglu_q2, Pair2, 2)
TF_MG4_SWI_Q2(tf_mg4_gemm2_swiglu_d64_q2, Dec2Swi64, 2)
TF_MG4_SWI_Q2(tf_mg4_gemm2_swiglu_d16_q2, Dec2Swi16, 1)
extern "C" __global__ void __launch_bounds__(tf_mg4::Geo96Swi::THREADS, 2)
    tf_mg4_gemm2_swiglu_d96_q2(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                               const float* __restrict__ inv, const uint32_t* __restrict__ w,
                               const uint8_t* __restrict__ ws, float alpha, const uint32_t* __restrict__ w2,
                               const uint8_t* __restrict__ ws2, float alpha2, float g_out,
                               uint8_t* __restrict__ codes_out, uint8_t* __restrict__ scales_out, int M, int N, int K,
                               int group) {
    tf_mg4::gemm2_swiglu_d96_q2(codes, xs, inv, w, ws, alpha, w2, ws2, alpha2, g_out, codes_out, scales_out, M, N, K,
                                group);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_mg4_draft_conv_quant1(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ D,
                             const __nv_bfloat16* __restrict__ base, int rows, int width, int block, int groups,
                             int side, int taps, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                             float* __restrict__ inv) {
    tf_mg4::draft_conv_quant1(X, D, base, rows, width, block, groups, side, taps, codes, scales, inv);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_mg4_draft_conv_add_norm_quant1(__nv_bfloat16* __restrict__ R, const __nv_bfloat16* __restrict__ Y_in,
                                      const __nv_bfloat16* __restrict__ D, const __nv_bfloat16* __restrict__ base,
                                      const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ X, int rows,
                                      int width, int block, int groups, int side, int taps, float eps,
                                      uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                      float* __restrict__ inv) {
    tf_mg4::draft_conv_add_norm_quant1(R, Y_in, D, base, w, X, rows, width, block, groups, side, taps, eps, codes,
                                       scales, inv);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_mg4_draft_tail_dual_norm_quant1(const __nv_bfloat16* __restrict__ R, const __nv_bfloat16* __restrict__ Y_in,
                                       const __nv_bfloat16* __restrict__ D, const __nv_bfloat16* __restrict__ base,
                                       const __nv_bfloat16* __restrict__ w_sel, const float* __restrict__ w_head,
                                       __nv_bfloat16* __restrict__ tk_sel, int streams, int width, int block,
                                       int groups, int side, int taps, float eps, uint8_t* __restrict__ codes,
                                       uint8_t* __restrict__ scales, float* __restrict__ inv) {
    tf_mg4::draft_tail_dual_norm_quant1(R, Y_in, D, base, w_sel, w_head, tk_sel, streams, width, block, groups, side,
                                        taps, eps, codes, scales, inv);
}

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
TF_MG4_FSK(tf_mg4_gemm2_d192_fsk, Dec2Out192, 1)
TF_MG4_FSK(tf_mg4_gemm2_fsk, Pair2, 2)
TF_MG4_FSK(tf_mg4_gemm_p1_fsk, Pair1, 2)
TF_MG4_FSK(tf_mg4_gemm_p1_ks2_fsk, Pair1Ks2, 1)

extern "C" __global__ void __launch_bounds__(tf_mg4::Pair1Topk::THREADS, 2)
    tf_mg4_gemm_p1_topk16(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                          const float* __restrict__ inv, const uint32_t* __restrict__ w,
                          const uint8_t* __restrict__ ws, float alpha, float cap, float* __restrict__ pv,
                          int* __restrict__ pi, int* __restrict__ pbad, int M, int N, int K, int n_chunks) {
    tf_mg4::gemm_p1_topk16(codes, xs, inv, w, ws, alpha, cap, pv, pi, pbad, M, N, K, n_chunks);
}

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

// Fused Pair2 lm_head + softcap + argmax (bit-exact to Pair2 + tf_round_bf16_argmax_softcap) and tile merge.
extern "C" __global__ void __launch_bounds__(tf_mg4::Pair2::THREADS, 2)
    tf_mg4_gemm2_argmax_sc(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                           const float* __restrict__ inv, const uint32_t* __restrict__ w,
                           const uint8_t* __restrict__ ws, float alpha, float cap,
                           tf_mg4::TilePick* __restrict__ tp, int M, int N, int K, int group) {
    tf_mg4::gemm2_argmax_sc(codes, xs, inv, w, ws, alpha, cap, tp, M, N, K, group);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::Geo96Lm::THREADS, 2)
    tf_mg4_gemm2_argmax_sc_d96(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                               const float* __restrict__ inv, const uint32_t* __restrict__ w,
                               const uint8_t* __restrict__ ws, float alpha, float cap,
                               tf_mg4::TilePick* __restrict__ tp, int M, int N, int K, int group) {
    tf_mg4::gemm2_argmax_sc_d96(codes, xs, inv, w, ws, alpha, cap, tp, M, N, K, group);
}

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
TF_MG4_B1(tf_mg4_gemm2_b1, Pair2, BF16, 2)
TF_MG4_B1(tf_mg4_gemm2_narrow_b1, Narrow2, BF16, 1)
TF_MG4_B1(tf_mg4_gemm2_swiglu_b1, Pair2, SWIGLU, 2)
extern "C" __global__ void __launch_bounds__(tf_mg4::Pair2::THREADS, 2)
    tf_mg4_gemm2_swiglu_amax_b1(TF_MG4_ARGS, uint32_t* __restrict__ row_amax) {
    tf_mg4::gemm<tf_mg4::Pair2, tf_mg4::SWIGLU, true, true>(TF_MG4_PASS, row_amax);
}
