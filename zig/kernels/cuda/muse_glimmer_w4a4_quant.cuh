// Fused residual-norm + two-term NVFP4 quantization helpers for Muse Glimmer 1.5 W4A4.
#pragma once

#include "muse_glimmer_w4a4_core.cuh"

namespace tf_mg4 {

// 128-entry UE4M3 scale LUT (1024 B in SMEM): bit-exact to nvfp4q::block_scale + deq with zero fdiv in hot loops.
struct E4m3Lut {
    float mul[128];
    float deq[128];
};

__device__ __forceinline__ void init_e4m3_lut(E4m3Lut* lut, float g, int tid) {
    if (tid < 128) {
        const float sf = __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(tid), __NV_E4M3)));
        const float m = sf != 0.0f ? __fdiv_rn(g, sf) : 0.0f;
        lut->mul[tid] = m;
        lut->deq[tid] = m != 0.0f ? __fdiv_rn(1.0f, m) : 0.0f;
    }
}

// Coalesced 16B code + 4B scale store across 4 consecutive lanes (c = blk & 3); uniform across warp.
__device__ __forceinline__ void put_coal(uint8_t* codes, uint8_t* scales, int row, int blk_group, int c, int kg,
                                         uint2 q, uint32_t sf, bool active) {
    const uint32_t ox = __shfl_xor_sync(0xffffffffu, q.x, 1), oy = __shfl_xor_sync(0xffffffffu, q.y, 1);
    uint32_t sp = (sf & 0xffu) | ((__shfl_xor_sync(0xffffffffu, sf, 1) & 0xffu) << 8);
    sp |= (__shfl_xor_sync(0xffffffffu, sp, 2) << 16);
    if (active) {
        const int r = row & 127;
        const size_t base = (static_cast<size_t>(row >> 7) * kg + blk_group) * 128 + r;
        const int ch = mma4::chunk<mma4::A4>(r, c >> 1);
        if ((c & 1) == 0) reinterpret_cast<uint4*>(codes + base * 32)[ch] = make_uint4(q.x, q.y, ox, oy);
        if (c == 0) *reinterpret_cast<uint32_t*>(scales + base * 4) = sp;
    }
}

// Low-register two-term quantization from SMEM (8 floats live at once, 0 spills at lb(256, 6)); bit-exact to block4f.
__device__ __forceinline__ void block4_2term_smem(const uint4* src, float g, uint2& q_hi, uint32_t& sf_hi,
                                                  uint2& q_lo, uint32_t& sf_lo) {
    float amax = 0.0f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float f[8];
        tf_common::unpack8(src[h], f);
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = max_nan(amax, fabsf(f[j]));
    }
    const nvfp4q::Scale sc0 = nvfp4q::block_scale(amax, g);
    const float m0 = sc0.mul, deq0 = m0 != 0.0f ? __fdiv_rn(1.0f, m0) : 0.0f;
    uint32_t c[2] = {0u, 0u};
    float rmax = 0.0f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float f[8];
        tf_common::unpack8(src[h], f);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t b = clear_neg_zero(cvt_e2m1x2(f[2 * j] * m0, f[2 * j + 1] * m0));
            c[h] |= b << (8 * j);
            const float2 d = cvt_e2m1x2_f32(b);
            rmax = max_nan(rmax, fabsf(__fsub_rn(f[2 * j], __fmul_rn(d.x, deq0))));
            rmax = max_nan(rmax, fabsf(__fsub_rn(f[2 * j + 1], __fmul_rn(d.y, deq0))));
        }
    }
    q_hi = make_uint2(c[0], c[1]), sf_hi = sc0.sf8;
    const nvfp4q::Scale sc1 = nvfp4q::block_scale(rmax, g);
    const float m1 = sc1.mul;
    uint32_t lo[2] = {0u, 0u};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float f[8];
        tf_common::unpack8(src[h], f);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 d = cvt_e2m1x2_f32((c[h] >> (8 * j)) & 0xffu);
            const float r0 = __fsub_rn(f[2 * j], __fmul_rn(d.x, deq0));
            const float r1 = __fsub_rn(f[2 * j + 1], __fmul_rn(d.y, deq0));
            lo[h] |= cvt_e2m1x2(r0 * m1, r1 * m1) << (8 * j);
        }
        lo[h] = clear_neg_zero(lo[h]);
    }
    q_lo = make_uint2(lo[0], lo[1]), sf_lo = sc1.sf8;
}

// RMS: branch input normed as tf_rms_rows_bf16 (wb, eps_b); dynamic SMEM (width * 2 B), 6 blk/SM, bit-exact.
template <bool RMS>
__device__ __forceinline__ void add_rms_quant2(const __nv_bfloat16* __restrict__ x, const float* __restrict__ wb,
                                               float eps_b, const __nv_bfloat16* __restrict__ r,
                                               const float* __restrict__ w, __nv_bfloat16* __restrict__ h,
                                               __nv_bfloat16* __restrict__ y, int width, float eps,
                                               uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                               float* __restrict__ inv) {
    constexpr int NT = tf_rms_tail::NT;
    tf_common::pdl_wait();
    tf_common::pdl_launch();
    const int chunks = width / 8;
    extern __shared__ uint4 s_row[];
    float rb = 1.0f;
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
        rb = tf_rms_tail::inv_rms<false>(part, width, eps_b);
    }
    float inv_rms;
    {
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
        inv_rms = tf_rms_tail::inv_rms<false>(part2, width, eps);
    }
    float g;
    {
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
        float a = red[0];
#pragma unroll
        for (int k = 1; k < NT / 32; ++k) a = max_nan(a, red[k]);
        g = 2688.0f / fmaxf(a, 1e-12f);
        if (threadIdx.x == 0) inv[blockIdx.x] = 1.0f / g;
    }
    const int row = blockIdx.x, nb = width / 16, nb_up = (nb + 31) & ~31, kg2 = width / 32;
    for (int blk = threadIdx.x; blk < nb_up; blk += NT) {
        const bool act = blk < nb;
        uint2 q0 = make_uint2(0, 0), q1 = make_uint2(0, 0);
        uint32_t sf0 = 0, sf1 = 0;
        if (act) block4_2term_smem(s_row + 2 * blk, g, q0, sf0, q1, sf1);
        const int g2 = (blk >> 2) * 2, c = blk & 3;
        put_coal(codes, scales, row, g2, c, kg2, q0, sf0, act);
        put_coal(codes, scales, row, g2 + 1, c, kg2, q1, sf1, act);
    }
}

// 512-thread exact-order inv_rms over SMEM s_row (bit-exact to tf_rms_tail::inv_rms<false> at NT=256).
__device__ __forceinline__ float inv_rms_smem_exact256(const uint4* s_row, int chunks, int width, float eps,
                                                       float* red8) {
    if (threadIdx.x < 256) {
        float part = 0.f;
        for (int c = threadIdx.x; c < chunks; c += 256) {
            float f[8];
            tf_common::unpack8(s_row[c], f);
#pragma unroll
            for (int i = 0; i < 8; ++i) part = __fmaf_rn(f[i], f[i], part);
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) part = __fadd_rn(part, __shfl_xor_sync(0xffffffffu, part, m));
        if ((threadIdx.x & 31) == 0) red8[threadIdx.x >> 5] = part;
    }
    __syncthreads();
    float s = (threadIdx.x & 31) < 8 ? red8[threadIdx.x & 31] : 0.f;
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, m));
    s = __shfl_sync(0xffffffffu, s, 0);
    __syncthreads();
    return tf_common::rms_scale(s, width, eps);
}

// Fused FSK fixup + rms_add_rms_quant2 (NT=512, 3 blk/SM, 0 spills); bit-exact to fixup_fsk + rms_add_rms_quant2.
__device__ __forceinline__ void add_rms_quant2_fsk(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ partials, const float* __restrict__ fsk_inv,
    float fsk_alpha, int z_col, int splits, const float* __restrict__ wb, float eps_b,
    const __nv_bfloat16* __restrict__ r, const float* __restrict__ w, __nv_bfloat16* __restrict__ h,
    __nv_bfloat16* __restrict__ y, int width, float eps, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
    float* __restrict__ inv) {
    constexpr int NT = 512;
    tf_common::pdl_wait();
    tf_common::pdl_launch();
    const int row = blockIdx.x, chunks = width / 8, z_chunks = z_col / 8, split_w = width - z_col;
    extern __shared__ uint4 s_row[];
    __shared__ float red[16];
    float rb;
    {
        const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * width);
        const float iv = fsk_inv ? fsk_inv[row] : 1.0f;
        const size_t p_stride = static_cast<size_t>(gridDim.x) * split_w;
        for (int c = threadIdx.x; c < chunks; c += NT) {
            uint4 op;
            if (c < z_chunks) {
                op = xp[c];
            } else {
                const int col0 = (c - z_chunks) * 8;
                const size_t base = static_cast<size_t>(row) * split_w + col0;
                float f[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) f[i] = 0.f;
                for (int s = 0; s < splits; ++s) {
                    const float4 p0 = *reinterpret_cast<const float4*>(partials + static_cast<size_t>(s) * p_stride + base);
                    const float4 p1 = *reinterpret_cast<const float4*>(partials + static_cast<size_t>(s) * p_stride + base + 4);
                    f[0] = __fadd_rn(f[0], p0.x); f[1] = __fadd_rn(f[1], p0.y);
                    f[2] = __fadd_rn(f[2], p0.z); f[3] = __fadd_rn(f[3], p0.w);
                    f[4] = __fadd_rn(f[4], p1.x); f[5] = __fadd_rn(f[5], p1.y);
                    f[6] = __fadd_rn(f[6], p1.z); f[7] = __fadd_rn(f[7], p1.w);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) f[i] = __fmul_rn(__fmul_rn(f[i], fsk_alpha), iv);
                op = tf_common::pack8(f);
            }
            s_row[c] = op;
        }
        __syncthreads();
        rb = inv_rms_smem_exact256(s_row, chunks, width, eps_b, red);
    }
    float inv_rms;
    {
        const int64_t at = static_cast<int64_t>(row) * width;
        const uint4* rp = reinterpret_cast<const uint4*>(r + at);
        uint4* hp_dst = reinterpret_cast<uint4*>(h + at);
        for (int c = threadIdx.x; c < chunks; c += NT) {
            float ov[8], bv[8], rv[8], xv[8];
            tf_common::unpack8(s_row[c], ov);
            load8w(wb + 8 * c, bv);
#pragma unroll
            for (int i = 0; i < 8; ++i) xv[i] = __fmul_rn(__fmul_rn(ov[i], rb), bv[i]);
            tf_common::unpack8(tf_common::pack8(xv), xv);
            tf_common::unpack8(rp[c], rv);
#pragma unroll
            for (int i = 0; i < 8; ++i) xv[i] = __fadd_rn(xv[i], rv[i]);
            const uint4 hp = tf_common::pack8(xv);
            hp_dst[c] = hp;
            s_row[c] = hp;
        }
        __syncthreads();
        inv_rms = inv_rms_smem_exact256(s_row, chunks, width, eps, red);
    }
    float g;
    {
        uint4* yp_dst = y != nullptr ? reinterpret_cast<uint4*>(y + static_cast<int64_t>(row) * width) : nullptr;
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
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
        __syncthreads();
        float a = red[0];
#pragma unroll
        for (int k = 1; k < 16; ++k) a = max_nan(a, red[k]);
        g = 2688.0f / fmaxf(a, 1e-12f);
        if (threadIdx.x == 0) inv[row] = 1.0f / g;
    }
    const int nb = width / 16, nb_up = (nb + 31) & ~31, kg2 = width / 32;
    for (int blk = threadIdx.x; blk < nb_up; blk += NT) {
        const bool act = blk < nb;
        uint2 q0 = make_uint2(0, 0), q1 = make_uint2(0, 0);
        uint32_t sf0 = 0, sf1 = 0;
        if (act) block4_2term_smem(s_row + 2 * blk, g, q0, sf0, q1, sf1);
        const int g2 = (blk >> 2) * 2, c = blk & 3;
        put_coal(codes, scales, row, g2, c, kg2, q0, sf0, act);
        put_coal(codes, scales, row, g2 + 1, c, kg2, q1, sf1, act);
    }
}

}  // namespace tf_mg4
