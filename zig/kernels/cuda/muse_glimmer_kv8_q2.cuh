// SMEM-staged two-term NVFP4 epilogue helper for muse_glimmer_kv8_q2.cu (sm_12xa).
#pragma once

#include <cuda_bf16.h>
#include <stdint.h>

#include "common/act.cuh"
#include "common/l2_policy.cuh"
#include "mma4.cuh"
#include "nvfp4q.cuh"

namespace tf_mg_kv8 {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

static constexpr int Q2_SMEM_STRIDE_U2 = 130;  // 512 bf16 (128 u2) + 2 u2 pad = 1040 B/row (2-way bank-conflict)

__device__ __forceinline__ float q2_max_nan(float a, float b) { return (a > b || a != a) ? a : b; }

__device__ __forceinline__ float q2_max_nan_hw(float a, float b) {
    float r;
    asm("max.NaN.f32 %0, %1, %2;\n" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ uint32_t q2_cvt_e2m1x2(float a, float b) {
    uint32_t r;
    asm("{ .reg .b8 d; cvt.rn.satfinite.e2m1x2.f32 d, %2, %1; cvt.u32.u8 %0, d; }\n" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ uint32_t q2_clear_neg_zero(uint32_t w) {
    const uint32_t nz = (w | (w >> 1) | (w >> 2)) & 0x11111111u;
    return w & ~((~nz & 0x11111111u) << 3);
}

__device__ __forceinline__ float2 q2_cvt_f32x2_e2m1x2(uint32_t byte_u32) {
    uint32_t h2;
    asm("{ .reg .b8 s; cvt.u8.u32 s, %1; cvt.rn.f16x2.e2m1x2 %0, s; }\n" : "=r"(h2) : "r"(byte_u32));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

// Quantize 16 floats into two-term NVFP4 (hi + lo) under static g_out; matches tf_mg4::block4f bit-for-bit.
template <bool RES, bool HW_MAX = false>
__device__ __forceinline__ uint32_t q2_block4f(float (&f)[16], float g_out, uint2& w) {
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) amax = HW_MAX ? q2_max_nan_hw(amax, fabsf(f[j])) : q2_max_nan(amax, fabsf(f[j]));
    const nvfp4q::Scale sc = nvfp4q::block_scale(amax, g_out);
    uint32_t c0 = 0u, c1 = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        c0 |= q2_cvt_e2m1x2(f[2 * j] * sc.mul, f[2 * j + 1] * sc.mul) << (8 * j);
        c1 |= q2_cvt_e2m1x2(f[8 + 2 * j] * sc.mul, f[8 + 2 * j + 1] * sc.mul) << (8 * j);
    }
    c0 = q2_clear_neg_zero(c0);
    c1 = q2_clear_neg_zero(c1);
    w = make_uint2(c0, c1);
    if constexpr (RES) {
        const float deq = sc.mul != 0.0f ? __fdiv_rn(1.0f, sc.mul) : 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 d0 = q2_cvt_f32x2_e2m1x2((c0 >> (8 * j)) & 0xffu);
            const float2 d1 = q2_cvt_f32x2_e2m1x2((c1 >> (8 * j)) & 0xffu);
            f[2 * j] = __fsub_rn(f[2 * j], __fmul_rn(d0.x, deq));
            f[2 * j + 1] = __fsub_rn(f[2 * j + 1], __fmul_rn(d0.y, deq));
            f[8 + 2 * j] = __fsub_rn(f[8 + 2 * j], __fmul_rn(d1.x, deq));
            f[8 + 2 * j + 1] = __fsub_rn(f[8 + 2 * j + 1], __fmul_rn(d1.y, deq));
        }
    }
    return sc.sf8;
}

__device__ __forceinline__ void q2_unpack16(const uint4* src, float (&f)[16]) {
    const uint4 v0 = src[0], v1 = src[1];
    const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 p0 = __bfloat1622float2(h0[i]), p1 = __bfloat1622float2(h1[i]);
        f[2 * i] = p0.x;
        f[2 * i + 1] = p0.y;
        f[8 + 2 * i] = p1.x;
        f[8 + 2 * i + 1] = p1.y;
    }
}

// Quantize one [ROWS x 512] bf16 tile in SMEM into Pair2 two-term NVFP4 tiles; 1 thread = 1 (row, 64-elem kg).
template <int ROWS, bool EVL_OUT = false>
__device__ __forceinline__ void store_q2_smem(const uint2* __restrict__ smem_y, int row_base, int head0, int W_, int H_,
                                              float g_out, uint8_t* __restrict__ codes_out,
                                              uint8_t* __restrict__ scales_out, int out_row0 = 0) {
    const int tid = threadIdx.x;
    const int r_loc = tid & (ROWS - 1);
    const int kg_loc = tid >> (ROWS == 16 ? 4 : 5);
    const int row = row_base + r_loc;
    if (row >= W_) return;
    const int out_row = out_row0 + row;
    const uint4* src = reinterpret_cast<const uint4*>(smem_y + r_loc * Q2_SMEM_STRIDE_U2 + kg_loc * 16);
    const int r = out_row & 127;
    const int kg_total = H_ * 2;
    const int g_64 = head0 * 2 + kg_loc;
    const size_t base_hi = (static_cast<size_t>(out_row >> 7) * (2 * kg_total) + 2 * g_64) * 128 + r;
    const size_t base_lo = base_hi + 128;
    const int ch0 = mma4::chunk<mma4::A4>(r, 0);
    uint4* c_hi = reinterpret_cast<uint4*>(codes_out + base_hi * 32);
    uint4* c_lo = reinterpret_cast<uint4*>(codes_out + base_lo * 32);
    uint32_t sf_hi = 0u, sf_lo = 0u;
    const uint64_t pol = EVL_OUT ? tf_common::l2_evict_last_policy() : 0ull;
#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        float f[16];
        uint2 qh0, ql0, qh1, ql1;
        q2_unpack16(src + half * 4, f);
        sf_hi |= q2_block4f<true, EVL_OUT>(f, g_out, qh0) << (16 * half);
        sf_lo |= q2_block4f<false, EVL_OUT>(f, g_out, ql0) << (16 * half);
        q2_unpack16(src + half * 4 + 2, f);
        sf_hi |= q2_block4f<true, EVL_OUT>(f, g_out, qh1) << (16 * half + 8);
        sf_lo |= q2_block4f<false, EVL_OUT>(f, g_out, ql1) << (16 * half + 8);
        if constexpr (EVL_OUT) {
            tf_common::st_global_l2(&c_hi[ch0 ^ half], make_uint4(qh0.x, qh0.y, qh1.x, qh1.y), pol);
            tf_common::st_global_l2(&c_lo[ch0 ^ half], make_uint4(ql0.x, ql0.y, ql1.x, ql1.y), pol);
        } else {
            c_hi[ch0 ^ half] = make_uint4(qh0.x, qh0.y, qh1.x, qh1.y);
            c_lo[ch0 ^ half] = make_uint4(ql0.x, ql0.y, ql1.x, ql1.y);
        }
    }
    *reinterpret_cast<uint32_t*>(scales_out + base_hi * 4) = sf_hi;
    *reinterpret_cast<uint32_t*>(scales_out + base_lo * 4) = sf_lo;
}

__device__ __forceinline__ void q2_unpack16_gated(const uint4* ysrc, const uint4* gsrc, float (&f)[16]) {
    const uint4 y0 = ysrc[0], y1 = ysrc[1], g0 = gsrc[0], g1 = gsrc[1];
    const __nv_bfloat162* yh0 = reinterpret_cast<const __nv_bfloat162*>(&y0);
    const __nv_bfloat162* yh1 = reinterpret_cast<const __nv_bfloat162*>(&y1);
    const __nv_bfloat162* gh0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
    const __nv_bfloat162* gh1 = reinterpret_cast<const __nv_bfloat162*>(&g1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 yp0 = __bfloat1622float2(yh0[i]), gp0 = __bfloat1622float2(gh0[i]);
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(__fmul_rn(yp0.x, tf_common::sigmoid_fast(gp0.x)),
                                                        __fmul_rn(yp0.y, tf_common::sigmoid_fast(gp0.y)));
        const float2 p0 = __bfloat1622float2(o0);
        f[2 * i] = p0.x;
        f[2 * i + 1] = p0.y;
        const float2 yp1 = __bfloat1622float2(yh1[i]), gp1 = __bfloat1622float2(gh1[i]);
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(__fmul_rn(yp1.x, tf_common::sigmoid_fast(gp1.x)),
                                                        __fmul_rn(yp1.y, tf_common::sigmoid_fast(gp1.y)));
        const float2 p1 = __bfloat1622float2(o1);
        f[8 + 2 * i] = p1.x;
        f[8 + 2 * i + 1] = p1.y;
    }
}

// Coalesced gate load, sigmoid, BF16 rounding, and two-term NVFP4 quant from SMEM (bit-exact with gqa_gate_pack).
template <int ROWS, bool EVL_OUT = false>
__device__ __forceinline__ void store_q2_smem_gated(const uint2* __restrict__ smem_y,
                                                    const __nv_bfloat16* __restrict__ gate, int gate_ld, int row_base,
                                                    int head0, int W_, int H_, float g_out,
                                                    uint8_t* __restrict__ codes_out, uint8_t* __restrict__ scales_out,
                                                    int out_row0 = 0) {
    static_assert(ROWS == 16 || ROWS == 32, "store_q2_smem_gated expects 16 or 32 rows");
    const int tid = threadIdx.x;
    const int r_loc = tid >> 3;
    const int kg_loc = tid & 7;
    const int row = row_base + r_loc;
    if (row >= W_) return;
    const int out_row = out_row0 + row;
    const uint4* ysrc = reinterpret_cast<const uint4*>(smem_y + r_loc * Q2_SMEM_STRIDE_U2 + kg_loc * 16);
    const uint4* gsrc =
        reinterpret_cast<const uint4*>(gate + static_cast<int64_t>(row) * gate_ld + head0 * 128 + kg_loc * 64);
    const int r = out_row & 127;
    const int kg_total = H_ * 2;
    const int g_64 = head0 * 2 + kg_loc;
    const size_t base_hi = (static_cast<size_t>(out_row >> 7) * (2 * kg_total) + 2 * g_64) * 128 + r;
    const size_t base_lo = base_hi + 128;
    const int ch0 = mma4::chunk<mma4::A4>(r, 0);
    uint4* c_hi = reinterpret_cast<uint4*>(codes_out + base_hi * 32);
    uint4* c_lo = reinterpret_cast<uint4*>(codes_out + base_lo * 32);
    uint32_t sf_hi = 0u, sf_lo = 0u;
    const uint64_t pol = EVL_OUT ? tf_common::l2_evict_last_policy() : 0ull;
#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        float f[16];
        uint2 qh0, ql0, qh1, ql1;
        q2_unpack16_gated(ysrc + half * 4, gsrc + half * 4, f);
        sf_hi |= q2_block4f<true, EVL_OUT>(f, g_out, qh0) << (16 * half);
        sf_lo |= q2_block4f<false, EVL_OUT>(f, g_out, ql0) << (16 * half);
        q2_unpack16_gated(ysrc + half * 4 + 2, gsrc + half * 4 + 2, f);
        sf_hi |= q2_block4f<true, EVL_OUT>(f, g_out, qh1) << (16 * half + 8);
        sf_lo |= q2_block4f<false, EVL_OUT>(f, g_out, ql1) << (16 * half + 8);
        if constexpr (EVL_OUT) {
            tf_common::st_global_l2(&c_hi[ch0 ^ half], make_uint4(qh0.x, qh0.y, qh1.x, qh1.y), pol);
            tf_common::st_global_l2(&c_lo[ch0 ^ half], make_uint4(ql0.x, ql0.y, ql1.x, ql1.y), pol);
        } else {
            c_hi[ch0 ^ half] = make_uint4(qh0.x, qh0.y, qh1.x, qh1.y);
            c_lo[ch0 ^ half] = make_uint4(ql0.x, ql0.y, ql1.x, ql1.y);
        }
    }
    *reinterpret_cast<uint32_t*>(scales_out + base_hi * 4) = sf_hi;
    *reinterpret_cast<uint32_t*>(scales_out + base_lo * 4) = sf_lo;
}

#else

static constexpr int Q2_SMEM_STRIDE_U2 = 130;
template <int ROWS, bool EVL_OUT = false>
__device__ __forceinline__ void store_q2_smem(const uint2*, int, int, int, int, float, uint8_t*, uint8_t*, int = 0) {}
template <int ROWS, bool EVL_OUT = false>
__device__ __forceinline__ void store_q2_smem_gated(const uint2*, const __nv_bfloat16*, int, int, int, int, int, float,
                                                    uint8_t*, uint8_t*, int = 0) {}

#endif  // __CUDA_ARCH__ >= 1200

}  // namespace tf_mg_kv8
