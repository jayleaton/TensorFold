// Fused DFlash-2 drafter causal conv, residual add + RMS norm, and one-term per-token NVFP4 row quantization.
#pragma once

#include "muse_glimmer_w4a4_core.cuh"
#include "muse_glimmer_w4a4_quant.cuh"
#include "common/reduce.cuh"

namespace tf_mg4 {

// One 8-bf16 chunk of causal conv at row r, channel ch; bit-exact to tf_mg_draft_conv_vec8 and tf_rcd_conv.
__device__ __forceinline__ void conv_chunk8(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ d,
                                            const __nv_bfloat16* __restrict__ bs, int r, int ch, int width, int groups,
                                            int gsize, int lim, float (&y)[8]) {
    const int g = ch / gsize;
#pragma unroll
    for (int e = 0; e < 8; ++e) y[e] = 0.0f;
    for (int t = 0; t < lim; ++t) {
        const uint4 xv = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(r - t) * width + ch);
        const uint4 bv = *reinterpret_cast<const uint4*>(bs + static_cast<size_t>(t) * width + ch);
        float xf[8], bf[8];
        tf_common::unpack8(xv, xf);
        tf_common::unpack8(bv, bf);
        const float dv = __bfloat162float(d[t * groups + g]);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float prod = __bfloat162float(__float2bfloat16_rn(__fmul_rn(bf[e], xf[e])));
            const float sum = __bfloat162float(__float2bfloat16_rn(__fadd_rn(y[e], prod)));
            y[e] = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(dv, xf[e], sum)));
        }
    }
}

// Quantize one row staged in s_row[width / 8] using row amax; bit-exact to tf_mg4_quant_row / tf_mg4_quant_row2.
template <bool TWO>
__device__ __forceinline__ void quant_from_smem(const uint4* s_row, float amax, float* red, int row, int width,
                                                uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                                float* __restrict__ inv) {
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
    __syncthreads();
    amax = red[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) amax = max_nan(amax, red[w]);
    const float g = 2688.0f / fmaxf(amax, 1e-12f);
    if (threadIdx.x == 0) inv[row] = 1.0f / g;
    const int nb = width / 16, nb_up = (nb + 31) & ~31;
    if constexpr (!TWO) {
        const int kg = width / 64;
        for (int blk = threadIdx.x; blk < nb_up; blk += 256) {
            const bool act = blk < nb;
            uint2 wq = make_uint2(0, 0);
            uint32_t sf = 0;
            if (act) sf = block4(s_row + 2 * blk, g, wq);
            put_coal(codes, scales, row, blk >> 2, blk & 3, kg, wq, sf, act);
        }
    } else {
        const int kg2 = width / 32;
        for (int blk = threadIdx.x; blk < nb_up; blk += 256) {
            const bool act = blk < nb;
            uint2 q0 = make_uint2(0, 0), q1 = make_uint2(0, 0);
            uint32_t sf0 = 0, sf1 = 0;
            if (act) block4_2term_smem(s_row + 2 * blk, g, q0, sf0, q1, sf1);
            const int g2 = (blk >> 2) * 2, c = blk & 3;
            put_coal(codes, scales, row, g2, c, kg2, q0, sf0, act);
            put_coal(codes, scales, row, g2 + 1, c, kg2, q1, sf1, act);
        }
    }
}

// Fused conv_vec8(side) + quant1/quant2: 1 CTA/row, dynamic SMEM width*2 B, bit-exact to the two launches.
template <bool TWO>
__device__ __forceinline__ void draft_conv_quant(const __nv_bfloat16* __restrict__ X,
                                                 const __nv_bfloat16* __restrict__ D,
                                                 const __nv_bfloat16* __restrict__ base, int rows, int width,
                                                 int block, int groups, int side, int taps,
                                                 uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                                 float* __restrict__ inv) {
    tf_common::pdl_wait();
    tf_common::pdl_launch();
    const int r = blockIdx.x;
    if (r >= rows) return;
    extern __shared__ uint4 s_row[];
    __shared__ float red[8];
    const int chunks = width / 8;
    const int gsize = width / groups;
    const __nv_bfloat16* d = D + static_cast<size_t>(r) * 2 * taps * groups + static_cast<size_t>(side) * taps * groups;
    const __nv_bfloat16* bs = base + static_cast<size_t>(side) * taps * width;
    const int lim = min(taps, (r % block) + 1);
    float amax = 0.0f;
    for (int c = threadIdx.x; c < chunks; c += 256) {
        float y[8];
        conv_chunk8(X, d, bs, r, c * 8, width, groups, gsize, lim, y);
        const uint4 yp = tf_common::pack8(y);
        s_row[c] = yp;
        float yf[8];
        unpack8(yp, yf);
#pragma unroll
        for (int e = 0; e < 8; ++e) amax = max_nan(amax, fabsf(yf[e]));
    }
    quant_from_smem<TWO>(s_row, amax, red, r, width, codes, scales, inv);
}

// Fused optional conv_vec8(Y_in, side) + tf_rcd_add_norm(R, yc, w, X) + optional quant1/quant2; bit-exact.
template <bool TWO>
__device__ __forceinline__ void draft_conv_add_norm_quant(
    __nv_bfloat16* __restrict__ R, const __nv_bfloat16* __restrict__ Y_in, const __nv_bfloat16* __restrict__ D,
    const __nv_bfloat16* __restrict__ base, const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ X,
    int rows, int width, int block, int groups, int side, int taps, float eps, uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales, float* __restrict__ inv) {
    tf_common::pdl_wait();
    tf_common::pdl_launch();
    const int r = blockIdx.x;
    if (r >= rows) return;
    extern __shared__ uint4 s_row[];
    __shared__ float part[8];
    const int chunks = width / 8;
    const size_t row_off = static_cast<size_t>(r) * width;
    uint4* rp_g = reinterpret_cast<uint4*>(R + row_off);
    float ss = 0.0f;
    if (Y_in != nullptr) {
        const int gsize = width / groups;
        const __nv_bfloat16* d =
            D + static_cast<size_t>(r) * 2 * taps * groups + static_cast<size_t>(side) * taps * groups;
        const __nv_bfloat16* bs = base + static_cast<size_t>(side) * taps * width;
        const int lim = min(taps, (r % block) + 1);
        for (int c = threadIdx.x; c < chunks; c += 256) {
            float y[8], rv[8];
            conv_chunk8(Y_in, d, bs, r, c * 8, width, groups, gsize, lim, y);
            tf_common::unpack8(rp_g[c], rv);
#pragma unroll
            for (int e = 0; e < 8; ++e) rv[e] = __bfloat162float(__float2bfloat16_rn(__fadd_rn(rv[e], y[e])));
            const uint4 rp = tf_common::pack8(rv);
            rp_g[c] = rp;
            s_row[c] = rp;
#pragma unroll
            for (int e = 0; e < 8; ++e) ss = __fmaf_rn(rv[e], rv[e], ss);
        }
    } else {
        for (int c = threadIdx.x; c < chunks; c += 256) {
            const uint4 rp = rp_g[c];
            s_row[c] = rp;
            float rv[8];
            tf_common::unpack8(rp, rv);
#pragma unroll
            for (int e = 0; e < 8; ++e) ss = __fmaf_rn(rv[e], rv[e], ss);
        }
    }
    const float inv_r = tf_common::rms_scale(tf_common::block_sum_tree(ss, part, 8), width, eps);
    const uint4* w4 = reinterpret_cast<const uint4*>(w);
    uint4* xp_g = reinterpret_cast<uint4*>(X + row_off);
    const bool do_q = codes != nullptr;
    float amax = 0.0f;
    for (int c = threadIdx.x; c < chunks; c += 256) {
        float rv[8], wv[8], xv[8];
        tf_common::unpack8(s_row[c], rv);
        tf_common::unpack8(w4[c], wv);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            xv[e] = __fmul_rn(wv[e], __bfloat162float(__float2bfloat16_rn(__fmul_rn(rv[e], inv_r))));
        }
        const uint4 xp = tf_common::pack8(xv);
        xp_g[c] = xp;
        if (do_q) {
            s_row[c] = xp;
            float xf[8];
            unpack8(xp, xf);
#pragma unroll
            for (int e = 0; e < 8; ++e) amax = max_nan(amax, fabsf(xf[e]));
        }
    }
    if (do_q) quant_from_smem<TWO>(s_row, amax, part, r, width, codes, scales, inv);
}

// Fused drafter tail: conv(Y_in) + R -> pack rows 1..block-1 -> tk_sel (bf16 norm) + head (f32 norm) -> quant1/quant2.
template <bool TWO>
__device__ __forceinline__ void draft_tail_dual_norm_quant(
    const __nv_bfloat16* __restrict__ R, const __nv_bfloat16* __restrict__ Y_in,
    const __nv_bfloat16* __restrict__ D, const __nv_bfloat16* __restrict__ base,
    const __nv_bfloat16* __restrict__ w_sel, const float* __restrict__ w_head, __nv_bfloat16* __restrict__ tk_sel,
    int streams, int width, int block, int groups, int side, int taps, float eps, uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales, float* __restrict__ inv) {
    tf_common::pdl_wait();
    tf_common::pdl_launch();
    const int b = blockIdx.x;
    const int depth = block - 1;
    if (b >= streams * depth) return;
    const int r = (b / depth) * block + 1 + (b % depth);
    extern __shared__ uint4 s_row[];
    __shared__ float part[8];
    const int chunks = width / 8;
    const int gsize = width / groups;
    const __nv_bfloat16* d = D + static_cast<size_t>(r) * 2 * taps * groups + static_cast<size_t>(side) * taps * groups;
    const __nv_bfloat16* bs = base + static_cast<size_t>(side) * taps * width;
    const int lim = min(taps, (r % block) + 1);
    const uint4* rp_g = reinterpret_cast<const uint4*>(R + static_cast<size_t>(r) * width);
    float ss = 0.0f;
    for (int c = threadIdx.x; c < chunks; c += 256) {
        float y[8], rv[8];
        conv_chunk8(Y_in, d, bs, r, c * 8, width, groups, gsize, lim, y);
        tf_common::unpack8(rp_g[c], rv);
#pragma unroll
        for (int e = 0; e < 8; ++e) rv[e] = __bfloat162float(__float2bfloat16_rn(__fadd_rn(rv[e], y[e])));
        s_row[c] = tf_common::pack8(rv);
#pragma unroll
        for (int e = 0; e < 8; ++e) ss = __fmaf_rn(rv[e], rv[e], ss);
    }
    const float inv_sel = tf_common::rms_scale(tf_common::block_sum_tree(ss, part, 8), width, eps);
    const float inv_head = tf_rms_tail::inv_rms<true>(ss, width, eps);
    const uint4* ws4 = reinterpret_cast<const uint4*>(w_sel);
    uint4* sel_g = reinterpret_cast<uint4*>(tk_sel + static_cast<size_t>(b) * width);
    float amax = 0.0f;
    for (int c = threadIdx.x; c < chunks; c += 256) {
        float rv[8], wsv[8], whv[8], sv[8], hv[8];
        tf_common::unpack8(s_row[c], rv);
        tf_common::unpack8(ws4[c], wsv);
        load8w(w_head + 8 * c, whv);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            sv[e] = __fmul_rn(wsv[e], __bfloat162float(__float2bfloat16_rn(__fmul_rn(rv[e], inv_sel))));
            hv[e] = __fmul_rn(__fmul_rn(rv[e], inv_head), whv[e]);
        }
        sel_g[c] = tf_common::pack8(sv);
        const uint4 hp = tf_common::pack8(hv);
        s_row[c] = hp;
        float hf[8];
        unpack8(hp, hf);
#pragma unroll
        for (int e = 0; e < 8; ++e) amax = max_nan(amax, fabsf(hf[e]));
    }
    quant_from_smem<TWO>(s_row, amax, part, b, width, codes, scales, inv);
}

}  // namespace tf_mg4
