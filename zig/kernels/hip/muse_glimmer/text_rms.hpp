#pragma once

// Packed bit-exact BF16/E4M3 RMS helpers and batched prompt-cache KV scatter/gather for muse_glimmer/text.hip.

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace mg_text {

using B = hip_bfloat16;
constexpr int kThreads = 256;
constexpr int kHidden = 6656;

__device__ __forceinline__ float bf(uint32_t bits16) { return __uint_as_float(bits16 << 16); }

__device__ __forceinline__ uint8_t f32_to_e4m3(float v) {
#if TF_DEVICE_WMMA_GFX12
    return static_cast<uint8_t>(__builtin_amdgcn_cvt_pk_fp8_f32(v, 0.f, 0, false) & 0xffu);
#else
    (void)v;
    return 0;
#endif
}

__device__ __forceinline__ uint32_t pk_bf16(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t ua = __float_as_uint(a), ub = __float_as_uint(b);
    ua += 0x7fffu + ((ua >> 16) & 1u);
    ub += 0x7fffu + ((ub >> 16) & 1u);
    return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
#else
    return static_cast<uint32_t>(B(a).data) | (static_cast<uint32_t>(B(b).data) << 16);
#endif
}

__device__ __forceinline__ float block_sum_1b(float v, float* red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) red[wave] = v;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) t += red[w];
    return t;
}

__device__ __forceinline__ float block_amax256_1b(float v, float* red) {
    float m = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) red[wave] = m;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) t = fmaxf(t, red[w]);
    return t;
}

// Register-held RMS + E4M3 quantization for kHidden rows: packed uint32_t BF16 + v_perm_b32 + packed cvt_pk_fp8_f32.
template <int P>
__device__ __forceinline__ void rms_q8_held(const B* __restrict__ xr, const float* __restrict__ w,
                                            uint8_t* __restrict__ qr, float* __restrict__ xsc, long long row,
                                            float eps, float* red0, float* red1) {
    static_assert(P % 2 == 0);
    constexpr int n = kThreads * P;
    uint32_t xv[P / 2];
    float sq = 0.f;
#pragma unroll
    for (int j = 0; j < P / 2; ++j) {
        const int i0 = threadIdx.x + (2 * j) * kThreads;
        const int i1 = threadIdx.x + (2 * j + 1) * kThreads;
        const uint32_t p = static_cast<uint32_t>(xr[i0].data) | (static_cast<uint32_t>(xr[i1].data) << 16);
        xv[j] = p;
        const float a = bf(p & 0xffffu), b = bf(p >> 16);
        sq += a * a;
        sq += b * b;
    }
    const float inv = rsqrtf(block_sum_1b(sq, red0) / static_cast<float>(n) + eps);
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < P / 2; ++j) {
        const int i0 = threadIdx.x + (2 * j) * kThreads;
        const int i1 = threadIdx.x + (2 * j + 1) * kThreads;
        const uint32_t xp = pk_bf16(bf(xv[j] & 0xffffu) * inv * (w ? w[i0] : 1.f),
                                    bf(xv[j] >> 16) * inv * (w ? w[i1] : 1.f));
        xv[j] = xp;
        amax = fmaxf(amax, fabsf(bf(xp & 0xffffu)));
        amax = fmaxf(amax, fabsf(bf(xp >> 16)));
    }
    const float m = block_amax256_1b(amax, red1);
    const float s = m > 0.f ? m / 448.f : 1.f;
    const float inv_s = 1.f / s;
    if (threadIdx.x == 0) xsc[row] = s;
#pragma unroll
    for (int j = 0; j < P / 2; ++j) {
        const int i0 = threadIdx.x + (2 * j) * kThreads;
        const int i1 = threadIdx.x + (2 * j + 1) * kThreads;
#if TF_DEVICE_WMMA_GFX12
        const uint32_t qp = __builtin_amdgcn_cvt_pk_fp8_f32(bf(xv[j] & 0xffffu) * inv_s,
                                                            bf(xv[j] >> 16) * inv_s, 0, false);
        qr[i0] = static_cast<uint8_t>(qp & 0xffu);
        qr[i1] = static_cast<uint8_t>((qp >> 8) & 0xffu);
#else
        qr[i0] = f32_to_e4m3(bf(xv[j] & 0xffffu) * inv_s);
        qr[i1] = f32_to_e4m3(bf(xv[j] >> 16) * inv_s);
#endif
    }
}

// Register-held sandwich post_add_rms (and optional E4M3 quantization) for rows of kThreads * P.
template <int P, bool Q8 = false>
__device__ __forceinline__ void post_add_held(const B* __restrict__ o, B* __restrict__ h, const float* __restrict__ pw,
                                              float peps, const float* __restrict__ nw, float neps, B* __restrict__ x,
                                              uint8_t* __restrict__ xq, float* __restrict__ xsc, long long row,
                                              float* red0, float* red1, float* red2) {
    static_assert(P % 2 == 0);
    constexpr int n = kThreads * P;
    const long long base = row * n;
    uint32_t ov[P / 2], hv[P / 2];
    float pv[P], nv[P];
#pragma unroll
    for (int j = 0; j < P / 2; ++j) {
        const int i0 = threadIdx.x + (2 * j) * kThreads;
        const int i1 = threadIdx.x + (2 * j + 1) * kThreads;
        ov[j] = static_cast<uint32_t>(o[base + i0].data) | (static_cast<uint32_t>(o[base + i1].data) << 16);
        hv[j] = static_cast<uint32_t>(h[base + i0].data) | (static_cast<uint32_t>(h[base + i1].data) << 16);
        pv[2 * j] = pw[i0];
        pv[2 * j + 1] = pw[i1];
        nv[2 * j] = nw[i0];
        nv[2 * j + 1] = nw[i1];
    }
    float sq = 0.f;
#pragma unroll
    for (int j = 0; j < P / 2; ++j) {
        const float a = bf(ov[j] & 0xffffu), b = bf(ov[j] >> 16);
        sq += a * a;
        sq += b * b;
    }
    const float inv = rsqrtf(block_sum_1b(sq, red0) / static_cast<float>(n) + peps);
    float sq2 = 0.f;
#pragma unroll
    for (int j = 0; j < P / 2; ++j) {
        const int i0 = threadIdx.x + (2 * j) * kThreads;
        const int i1 = threadIdx.x + (2 * j + 1) * kThreads;
        const uint32_t rp = pk_bf16(bf(ov[j] & 0xffffu) * inv * pv[2 * j], bf(ov[j] >> 16) * inv * pv[2 * j + 1]);
        const uint32_t vp = pk_bf16(bf(hv[j] & 0xffffu) + bf(rp & 0xffffu), bf(hv[j] >> 16) + bf(rp >> 16));
        h[base + i0].data = static_cast<uint16_t>(vp & 0xffffu);
        h[base + i1].data = static_cast<uint16_t>(vp >> 16);
        hv[j] = vp;
        const float v0 = bf(vp & 0xffffu), v1 = bf(vp >> 16);
        sq2 += v0 * v0;
        sq2 += v1 * v1;
    }
    const float inv2 = rsqrtf(block_sum_1b(sq2, red1) / static_cast<float>(n) + neps);
    if constexpr (Q8) {
        float amax = 0.f;
#pragma unroll
        for (int j = 0; j < P / 2; ++j) {
            const uint32_t xp = pk_bf16(bf(hv[j] & 0xffffu) * inv2 * nv[2 * j],
                                        bf(hv[j] >> 16) * inv2 * nv[2 * j + 1]);
            ov[j] = xp;
            amax = fmaxf(amax, fabsf(bf(xp & 0xffffu)));
            amax = fmaxf(amax, fabsf(bf(xp >> 16)));
        }
        const float m = block_amax256_1b(amax, red2);
        const float s = m > 0.f ? m / 448.f : 1.f;
        const float inv_s = 1.f / s;
        if (threadIdx.x == 0) xsc[row] = s;
#pragma unroll
        for (int j = 0; j < P / 2; ++j) {
            const int i0 = threadIdx.x + (2 * j) * kThreads;
            const int i1 = threadIdx.x + (2 * j + 1) * kThreads;
#if TF_DEVICE_WMMA_GFX12
            const uint32_t qp = __builtin_amdgcn_cvt_pk_fp8_f32(bf(ov[j] & 0xffffu) * inv_s,
                                                                bf(ov[j] >> 16) * inv_s, 0, false);
            xq[base + i0] = static_cast<uint8_t>(qp & 0xffu);
            xq[base + i1] = static_cast<uint8_t>((qp >> 8) & 0xffu);
#else
            xq[base + i0] = f32_to_e4m3(bf(ov[j] & 0xffffu) * inv_s);
            xq[base + i1] = f32_to_e4m3(bf(ov[j] >> 16) * inv_s);
#endif
        }
    } else {
#pragma unroll
        for (int j = 0; j < P / 2; ++j) {
            const int i0 = threadIdx.x + (2 * j) * kThreads;
            const int i1 = threadIdx.x + (2 * j + 1) * kThreads;
            const uint32_t xp = pk_bf16(bf(hv[j] & 0xffffu) * inv2 * nv[2 * j],
                                        bf(hv[j] >> 16) * inv2 * nv[2 * j + 1]);
            x[base + i0].data = static_cast<uint16_t>(xp & 0xffffu);
            x[base + i1].data = static_cast<uint16_t>(xp >> 16);
        }
    }
}

// Batched device-side scatter (way=0: stage -> pools) or gather (way=1: pools -> stage) for prompt-cache KV pages.
constexpr int kSnapCopyMax = 120;
struct SnapCopyItem {
    uint64_t dev;
    uint32_t off;
    uint32_t len;
};
struct SnapCopyBatch {
    int count;
    int way;
    SnapCopyItem items[kSnapCopyMax];
};
static_assert(sizeof(SnapCopyItem) == 16 && sizeof(SnapCopyBatch) == 8 + kSnapCopyMax * 16);

__device__ __forceinline__ void snap_copy_block(uint8_t* stage, const SnapCopyBatch& b) {
    const int idx = blockIdx.x;
    if (idx >= b.count) return;
    const SnapCopyItem it = b.items[idx];
    uint8_t* st = stage + it.off;
    uint8_t* dv = reinterpret_cast<uint8_t*>(it.dev);
    uint8_t* dst = b.way == 0 ? dv : st;
    const uint8_t* src = b.way == 0 ? st : dv;
    const uint32_t len = it.len;
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src) | len) & 15u) == 0u) {
        const uint32_t n4 = len >> 4;
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        for (uint32_t i = threadIdx.x; i < n4; i += kThreads) d4[i] = s4[i];
    } else {
        for (uint32_t i = threadIdx.x; i < len; i += kThreads) dst[i] = src[i];
    }
}

}  // namespace mg_text
