// Muse Glimmer 1.5 prompt MLP as trained: NVFP4 rows x NVFP4 qmm.pack/frag weights (W4A4) on the block-scaled FP4 mma.

#include "muse_glimmer_w4a4_fused_norm.cuh"
#include "muse_glimmer_w4a4_qkvg.cuh"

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
// RMS: x is first normed as tf_rms_rows_bf16 (wb, eps_b); reverse row order + .cs on x/r/h keeps codes/scales L2-hot.
template <bool RMS>
__device__ __forceinline__ void add_rms_quant2(const __nv_bfloat16* __restrict__ x, const float* __restrict__ wb,
                                               float eps_b, const __nv_bfloat16* __restrict__ r,
                                               const float* __restrict__ w, __nv_bfloat16* __restrict__ h,
                                               __nv_bfloat16* __restrict__ y, int width, float eps,
                                               uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                               float* __restrict__ inv) {
    constexpr int NT = tf_rms_tail::NT, MOST = tf_rms_tail::MOST;
    tf_common::pdl_wait();  // the previous kernel's rows first
    tf_common::pdl_launch();
    const int row = static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
    const int64_t at = static_cast<int64_t>(row) * width;
    const int chunks = width / 8;
    float v[MOST][8];
    uint4 xp[MOST], rp[MOST];
#pragma unroll
    for (int j = 0; j < MOST; ++j) {
        const int c = threadIdx.x + j * NT;
        if (c < chunks) {
            xp[j] = ld_cs_u4(reinterpret_cast<const uint4*>(x + at) + c);
            rp[j] = ld_cs_u4(reinterpret_cast<const uint4*>(r + at) + c);
        }
    }
    if constexpr (RMS) {
        float part = 0.f;
#pragma unroll
        for (int j = 0; j < MOST; ++j)
            if (threadIdx.x + j * NT < chunks) {
                tf_common::unpack8(xp[j], v[j]);
#pragma unroll
                for (int i = 0; i < 8; ++i) part = __fmaf_rn(v[j][i], v[j][i], part);
            }
        const float rb = tf_rms_tail::inv_rms<false>(part, width, eps_b);
#pragma unroll
        for (int j = 0; j < MOST; ++j) {
            const int c = threadIdx.x + j * NT;
            if (c < chunks) {
                float bv[8], b[8];
                load8w(wb + 8 * c, bv);
#pragma unroll
                for (int i = 0; i < 8; ++i) b[i] = __fmul_rn(__fmul_rn(v[j][i], rb), bv[i]);
                xp[j] = tf_common::pack8(b);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < MOST; ++j) {
        const int c = threadIdx.x + j * NT;
        if (c < chunks) {
            float xv[8], rv[8];
            tf_common::unpack8(xp[j], xv);
            tf_common::unpack8(rp[j], rv);
#pragma unroll
            for (int i = 0; i < 8; ++i) v[j][i] = __fadd_rn(xv[i], rv[i]);
            const uint4 hp = tf_common::pack8(v[j]);
            st_cs_u4(reinterpret_cast<uint4*>(h + at) + c, hp);
            tf_common::unpack8(hp, v[j]);
        }
    }
    float part = 0.f;
#pragma unroll
    for (int j = 0; j < MOST; ++j)
        if (threadIdx.x + j * NT < chunks)
#pragma unroll
            for (int i = 0; i < 8; ++i) part = __fmaf_rn(v[j][i], v[j][i], part);
    const float inv_rms = tf_rms_tail::inv_rms<false>(part, width, eps);
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < MOST; ++j) {
        const int c = threadIdx.x + j * NT;
        if (c < chunks) {
            float wv[8];
            load8w(w + 8 * c, wv);
#pragma unroll
            for (int i = 0; i < 8; ++i) v[j][i] = __fmul_rn(__fmul_rn(v[j][i], inv_rms), wv[i]);
            const uint4 yp = tf_common::pack8(v[j]);
            if (y != nullptr) reinterpret_cast<uint4*>(y + at)[c] = yp;
            tf_common::unpack8(yp, v[j]);
#pragma unroll
            for (int i = 0; i < 8; ++i) amax = max_nan(amax, fabsf(v[j][i]));
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    __shared__ float red[NT / 32];
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
    __syncthreads();
    amax = red[0];
#pragma unroll
    for (int k = 1; k < NT / 32; ++k) amax = max_nan(amax, red[k]);
    const float g = 2688.0f / fmaxf(amax, 1e-12f);
    if (threadIdx.x == 0) inv[row] = 1.0f / g;
#pragma unroll
    for (int j = 0; j < MOST; ++j) {
        const int c = threadIdx.x + j * NT;
        float f[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            f[i] = v[j][i];
            f[8 + i] = __shfl_xor_sync(0xffffffffu, v[j][i], 1);
        }
        if (c < chunks && (c & 1) == 0) {
            const int blk = c / 2, at2 = (blk >> 2) * 8 + (blk & 3);
            uint2 q;
            uint32_t sf = tf_mg4::block4f<true>(f, g, q);
            tf_mg4::put(codes, scales, row, at2, 2 * width, q, sf);
            sf = tf_mg4::block4f<false>(f, g, q);
            tf_mg4::put(codes, scales, row, at2 + 4, 2 * width, q, sf);
        }
    }
}
}  // namespace tf_mg4

// tf_add_rms_rows_bf16h_f32w then tf_mg4_quant_row2 in one launch, their bytes (h, codes, scales, inv; y if not null).
extern "C" __global__ void __launch_bounds__(tf_rms_tail::NT)
    tf_mg4_add_rms_quant2(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ r,
                          const float* __restrict__ w, __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ y,
                          int width, float eps, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                          float* __restrict__ inv) {
    tf_mg4::add_rms_quant2<false>(x, nullptr, 0.f, r, w, h, y, width, eps, codes, scales, inv);
}

// tf_rms_rows_bf16 (o, wb, eps_b) ahead of tf_mg4_add_rms_quant2 in the same launch: the branch never reaches DRAM.
extern "C" __global__ void __launch_bounds__(tf_rms_tail::NT)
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
    tf_mg4::gemm_pair2<tf_mg4::Pair2, tf_mg4::BF16>(TF_MG4_PASS);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::Narrow2::THREADS, 1) tf_mg4_gemm2_narrow(TF_MG4_ARGS) {
    tf_mg4::gemm<tf_mg4::Narrow2, tf_mg4::BF16>(TF_MG4_PASS);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::Pair2::THREADS, 2) tf_mg4_gemm2_swiglu(TF_MG4_ARGS) {
    tf_mg4::gemm_pair2<tf_mg4::Pair2, tf_mg4::SWIGLU>(TF_MG4_PASS);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::Decode::THREADS, 1) tf_mg4_gemm_swiglu_decode(TF_MG4_ARGS) {
    tf_mg4::gemm<tf_mg4::Decode, tf_mg4::SWIGLU>(TF_MG4_PASS);
}

// Decode and verify two-term tiles, 1 to 256 rows (kernels.zig rows2Pre, gateUp2Rows).
#define TF_MG4_DEC2(name, G, OUT)                                                           \
    extern "C" __global__ void __launch_bounds__(tf_mg4::G::THREADS, 1) name(TF_MG4_ARGS) { \
        tf_mg4::gemm<tf_mg4::G, tf_mg4::OUT>(TF_MG4_PASS);                                  \
    }
TF_MG4_DEC2(tf_mg4_gemm2_swiglu_d16, Dec2Swi16, SWIGLU)
TF_MG4_DEC2(tf_mg4_gemm2_swiglu_d64, Dec2Swi64, SWIGLU)
TF_MG4_DEC2(tf_mg4_gemm2_swiglu_d256, Dec2Swi256, SWIGLU)
TF_MG4_DEC2(tf_mg4_gemm2_d16, Dec2Out16, BF16)
TF_MG4_DEC2(tf_mg4_gemm2_d64, Dec2Out64, BF16)

extern "C" __global__ void __launch_bounds__(tf_mg4::Pair2::THREADS, 2)
    tf_mg4_gemm2_swiglu_amax(TF_MG4_ARGS, uint32_t* __restrict__ row_amax) {
    tf_mg4::gemm_pair2<tf_mg4::Pair2, tf_mg4::SWIGLU, false, true>(TF_MG4_PASS, row_amax);
}

#define TF_MG4_Q2_ARGS                                                                                                \
    const uint8_t *__restrict__ codes, const uint8_t *__restrict__ xs, const float *__restrict__ inv,                 \
        const uint32_t *__restrict__ w, const uint8_t *__restrict__ ws, float alpha, const uint32_t *__restrict__ w2, \
        const uint8_t *__restrict__ ws2, float alpha2, uint8_t *__restrict__ codes_out,                               \
        uint8_t *__restrict__ scales_out, float g_out, int M, int N, int K, int group
#define TF_MG4_Q2_PASS codes, xs, inv, w, ws, alpha, w2, ws2, alpha2, codes_out, scales_out, g_out, M, N, K, group

extern "C" __global__ void __launch_bounds__(tf_mg4::Pair2::THREADS, 2) tf_mg4_gemm2_swiglu_q2(TF_MG4_Q2_ARGS) {
    tf_mg4::gemm_swiglu_q2<tf_mg4::Pair2, false>(TF_MG4_Q2_PASS);
}

extern "C" __global__ void __launch_bounds__(tf_mg4::Pair2::THREADS, 2)
    tf_mg4_gemm2_rms_add_rms_quant2(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                    const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                    const uint8_t* __restrict__ ws, float alpha, __nv_bfloat16* __restrict__ o, int M,
                                    int N, int K, int group, const float* __restrict__ wb, float eps_b,
                                    const __nv_bfloat16* __restrict__ r, const float* __restrict__ w_next,
                                    __nv_bfloat16* __restrict__ h, float eps_next, uint8_t* __restrict__ codes_out,
                                    uint8_t* __restrict__ scales_out, float* __restrict__ inv_out,
                                    unsigned int* __restrict__ row_state, int K_early, int K_mid, int K_last) {
    tf_mg4::gemm_rms_add_rms_quant2<tf_mg4::Pair2>(codes, xs, inv, w, ws, alpha, o, M, N, K, group, wb, eps_b, r,
                                                   w_next, h, eps_next, codes_out, scales_out, inv_out, row_state,
                                                   K_early, K_mid, K_last);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_mg4_rope_cs(const float* __restrict__ inv, float* __restrict__ cos_out, float* __restrict__ sin_out, int p0,
                   int M) {
    tf_mg4::rope_cs_body(inv, cos_out, sin_out, p0, M);
}

extern "C" __global__ void __launch_bounds__(tf_mg4::Pair2::THREADS, 2)
    tf_mg4_gemm2_qkvg_sliding(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                              const float* __restrict__ inv, const uint32_t* __restrict__ w,
                              const uint8_t* __restrict__ ws, float alpha, const float* __restrict__ q_norm,
                              const float* __restrict__ k_norm, const float* __restrict__ rope_cos,
                              const float* __restrict__ rope_sin, void* __restrict__ q_out,
                              __nv_bfloat16* __restrict__ gate_out, __nv_bfloat16* __restrict__ kr,
                              __nv_bfloat16* __restrict__ vr, int p0, int ring, int M, int H, int HK, int K, float eps,
                              int group, int q_fp8) {
    tf_mg4::gemm2_qkvg<true, false>(codes, xs, inv, w, ws, alpha, q_norm, k_norm, rope_cos, rope_sin, q_out, gate_out,
                                    kr, vr, nullptr, 0, p0, ring, M, H, HK, K, eps, group, q_fp8);
}

extern "C" __global__ void __launch_bounds__(tf_mg4::Pair2::THREADS, 2)
    tf_mg4_gemm2_qkvg_full(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                           const float* __restrict__ inv, const uint32_t* __restrict__ w,
                           const uint8_t* __restrict__ ws, float alpha, const float* __restrict__ q_norm,
                           const float* __restrict__ k_norm, void* __restrict__ q_out,
                           __nv_bfloat16* __restrict__ gate_out, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
                           const int* __restrict__ pt, long long page_bytes, int p0, int M, int H, int HK, int K,
                           float eps, int group, int q_fp8) {
    tf_mg4::gemm2_qkvg<false, false>(codes, xs, inv, w, ws, alpha, q_norm, k_norm, nullptr, nullptr, q_out, gate_out,
                                     kc, vc, pt, page_bytes, p0, 0, M, H, HK, K, eps, group, q_fp8);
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
extern "C" __global__ void __launch_bounds__(tf_mg4::Pair2::THREADS, 2) tf_mg4_gemm2_swiglu_q2_b1(TF_MG4_Q2_ARGS) {
    tf_mg4::gemm_swiglu_q2<tf_mg4::Pair2, true>(TF_MG4_Q2_PASS);
}
