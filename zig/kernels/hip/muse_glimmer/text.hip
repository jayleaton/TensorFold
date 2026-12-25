// Muse Glimmer 1.5's text decoder on HIP: NVFP4 embedding gather, sandwich norms, QK norms and RoPE.

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#include "quant/e4m3_decode.hpp"
#define TF_NV4_NO_ENTRIES
#include "quant/nvfp4_wmma.hpp"

using B = hip_bfloat16;

namespace {

constexpr int kThreads = 256;
constexpr int kHeadDim = 128;
constexpr int kKvHeads = 2;
constexpr int kHidden = 6656;  // the decoder's width, kept in registers by the norm tails
static_assert(kHidden % kThreads == 0);

// An e2m1 nibble's exact value: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and the sign in bit 3.
__device__ __forceinline__ float e2m1(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    const float big = __uint_as_float((((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22));
    const float v = mag < 2u ? 0.5f * static_cast<float>(mag) : big;
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ float e4m3(uint8_t b) { return tf::rocm::e4m3_to_f32_branchless(b); }

__device__ __forceinline__ float bf(uint32_t bits16) { return __uint_as_float(bits16 << 16); }

using u32x4_mg = unsigned __attribute__((ext_vector_type(4)));

// Bit-exact match to hip_bfloat16::float_to_bfloat16 (RNE for finite, quiet NaN preserving sign/payload, Inf unchanged).
__device__ __forceinline__ uint16_t f2bf_mg(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((~u) & 0x7f800000u) return static_cast<uint16_t>((u + (((u >> 16) & 1u) + 0x7fffu)) >> 16);
    return static_cast<uint16_t>((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
}

// The block's sum of `v` (256 threads, wave32), returned to every thread.
__device__ __forceinline__ float block_sum(float v, float* red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __syncthreads();
    if (lane == 0) red[wave] = v;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) t += red[w];
    return t;
}

}  // namespace

// The embedding row of each id, dequantized (level x E4M3 scale x global) and rounded, then a weight-less RMSNorm.
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_embed_norm(const int* ids, const uint8_t* codes,
                                                                        const uint8_t* scales, float global, B* h,
                                                                        int n, float eps) {
    __shared__ float red[kThreads / 32];
    const long long row = blockIdx.x;
    const long long id = ids[row];
    const uint8_t* c = codes + id * (n / 2);
    const uint8_t* s = scales + id * (n / 16);
    B* out = h + row * n;
    float sq = 0.f;
    for (int i = threadIdx.x; i < n; i += kThreads) {
        const float v = float(B(e2m1((c[i >> 1] >> ((i & 1) * 4)) & 0xfu) * e4m3(s[i >> 4]) * global));
        out[i] = B(v);
        sq += v * v;
    }
    const float inv = rsqrtf(block_sum(sq, red) / static_cast<float>(n) + eps);
    for (int i = threadIdx.x; i < n; i += kThreads) out[i] = B(float(out[i]) * inv);
}

// out = x * rsqrt(mean(x^2) + eps) * w (w null: weight-less), rounded once; a block a row.
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_rms(const B* x, const float* w, B* out, int n, float eps) {
    __shared__ float red[kThreads / 32];
    const B* xr = x + static_cast<long long>(blockIdx.x) * n;
    B* yr = out + static_cast<long long>(blockIdx.x) * n;
    float sq = 0.f;
    for (int i = threadIdx.x; i < n; i += kThreads) {
        const float v = float(xr[i]);
        sq += v * v;
    }
    const float inv = rsqrtf(block_sum(sq, red) / static_cast<float>(n) + eps);
    for (int i = threadIdx.x; i < n; i += kThreads) yr[i] = B(float(xr[i]) * inv * (w ? w[i] : 1.f));
}

// The tail below for rows of kThreads * P: the row stays in registers, one round of loads, the looped sums' order.
template <int P>
__device__ __forceinline__ void post_add_held(const B* o, B* h, const float* pw, float peps, const float* nw,
                                              float neps, B* x, long long base, float* red) {
    constexpr int n = kThreads * P;
    float ov[P], hv[P], pv[P], nv[P];
#pragma unroll
    for (int j = 0; j < P; ++j) {
        const int i = threadIdx.x + j * kThreads;
        ov[j] = float(o[base + i]);
        hv[j] = float(h[base + i]);
        pv[j] = pw[i];
        nv[j] = nw[i];
    }
    float sq = 0.f;
#pragma unroll
    for (int j = 0; j < P; ++j) sq += ov[j] * ov[j];
    const float inv = rsqrtf(block_sum(sq, red) / static_cast<float>(n) + peps);
    float sq2 = 0.f;
#pragma unroll
    for (int j = 0; j < P; ++j) {
        const float r = float(B(ov[j] * inv * pv[j]));
        const float v = float(B(hv[j] + r));
        h[base + threadIdx.x + j * kThreads] = B(v);
        hv[j] = v;
        sq2 += v * v;
    }
    const float inv2 = rsqrtf(block_sum(sq2, red) / static_cast<float>(n) + neps);
#pragma unroll
    for (int j = 0; j < P; ++j) x[base + threadIdx.x + j * kThreads] = B(hv[j] * inv2 * nv[j]);
}

// A sublayer's tail: r = rms(o) * pw (peps), h += r rounded, x = rms(h) * nw (neps) for the next sublayer or the head.
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_post_add_rms(const B* o, B* h, const float* pw, float peps,
                                                                          const float* nw, float neps, B* x, int n) {
    __shared__ float red[kThreads / 32];
    const long long base = static_cast<long long>(blockIdx.x) * n;
    if (n == kHidden) return post_add_held<kHidden / kThreads>(o, h, pw, peps, nw, neps, x, base, red);
    float sq = 0.f;
    for (int i = threadIdx.x; i < n; i += kThreads) {
        const float v = float(o[base + i]);
        sq += v * v;
    }
    const float inv = rsqrtf(block_sum(sq, red) / static_cast<float>(n) + peps);
    float sq2 = 0.f;
    for (int i = threadIdx.x; i < n; i += kThreads) {
        const float r = float(B(float(o[base + i]) * inv * pw[i]));
        const float v = float(B(float(h[base + i]) + r));
        h[base + i] = B(v);
        sq2 += v * v;
    }
    const float inv2 = rsqrtf(block_sum(sq2, red) / static_cast<float>(n) + neps);
    for (int i = threadIdx.x; i < n; i += kThreads) x[base + i] = B(float(h[base + i]) * inv2 * nw[i]);
}

__device__ __forceinline__ uint32_t pack_i8_4_mg(float f0, float f1, float f2, float f3, float inv) {
    constexpr float kRnd = 12582912.f;
    const float c0 = fminf(127.f, fmaxf(-127.f, f0 * inv));
    const float c1 = fminf(127.f, fmaxf(-127.f, f1 * inv));
    const float c2 = fminf(127.f, fmaxf(-127.f, f2 * inv));
    const float c3 = fminf(127.f, fmaxf(-127.f, f3 * inv));
    const uint32_t q0 = __float_as_uint(c0 + kRnd);
    const uint32_t q1 = __float_as_uint(c1 + kRnd);
    const uint32_t q2 = __float_as_uint(c2 + kRnd);
    const uint32_t q3 = __float_as_uint(c3 + kRnd);
    const uint32_t lo = __builtin_amdgcn_perm(q1, q0, 0x00000400u);
    const uint32_t hi = __builtin_amdgcn_perm(q3, q2, 0x00000400u);
    return __builtin_amdgcn_perm(hi, lo, 0x05040100u);
}

// Fused tf_mg_post_add_rms + tf_mg_pre_quant_i8_128 for kHidden (6656): keeps o in registers and stages only h
// through 13.3 KiB LDS (8 WG/CU, one fewer barrier), bit-identical to post_add_held<26> then quant_i8_128.
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_post_add_rms_quant_i8_128(
    const B* __restrict__ o, B* __restrict__ h, const float* __restrict__ pw, float peps, const float* __restrict__ nw,
    float neps, B* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ xsc_t, int m) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int P = kHidden / kThreads;
    constexpr int V8 = kHidden / 8;
    __shared__ uint16_t sh[kHidden];
    __shared__ float red[kThreads / 32];
    const int r = blockIdx.x;
    const long long base = static_cast<long long>(r) * kHidden;
    const int tid = threadIdx.x, lane = tid & 31;

    const uint16_t* ob = reinterpret_cast<const uint16_t*>(o + base);
    uint16_t* hb_g = reinterpret_cast<uint16_t*>(h + base);
    uint16_t ov[P];
    float sq = 0.f;
#pragma unroll
    for (int j = 0; j < P; ++j) {
        const uint16_t u = ob[tid + j * kThreads];
        ov[j] = u;
        const float v = bf(u);
        sq += v * v;
    }
    const float inv = rsqrtf(block_sum(sq, red) / static_cast<float>(kHidden) + peps);

    float sq2 = 0.f;
#pragma unroll
    for (int j = 0; j < P; ++j) {
        const int idx = tid + j * kThreads;
        const float rv = bf(f2bf_mg(bf(ov[j]) * inv * pw[idx]));
        const uint16_t hb = f2bf_mg(bf(hb_g[idx]) + rv);
        sh[idx] = hb;
        const float v = bf(hb);
        sq2 += v * v;
    }
    const float inv2 = rsqrtf(block_sum(sq2, red) / static_cast<float>(kHidden) + neps);

    const u32x4_mg* sh4 = reinterpret_cast<const u32x4_mg*>(sh);
    u32x4_mg* h_out4 = reinterpret_cast<u32x4_mg*>(h + base);
    u32x4_mg* x_out4 = x ? reinterpret_cast<u32x4_mg*>(x + base) : nullptr;
    uint2* q_out = reinterpret_cast<uint2*>(xq + base);
    for (int i = tid; i < V8; i += kThreads) {
        const u32x4_mg hpack = sh4[i];
        h_out4[i] = hpack;
        const int elem0 = i * 8;
        const float4 nw0 = *reinterpret_cast<const float4*>(nw + elem0);
        const float4 nw1 = *reinterpret_cast<const float4*>(nw + elem0 + 4);
        const float nws[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};
        u32x4_mg xpack;
        float f[8];
        float am = 0.f;
        uint32_t bad = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint16_t b0 = f2bf_mg(bf(hpack[j] & 0xffffu) * inv2 * nws[2 * j]);
            const uint16_t b1 = f2bf_mg(bf(hpack[j] >> 16) * inv2 * nws[2 * j + 1]);
            xpack[j] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
            const float a0 = bf(b0), a1 = bf(b1);
            f[2 * j] = a0;
            f[2 * j + 1] = a1;
            bad |= static_cast<uint32_t>(a0 != a0) | static_cast<uint32_t>(a1 != a1);
            am = fmaxf(am, fmaxf(fabsf(a0), fabsf(a1)));
        }
        if (x_out4) x_out4[i] = xpack;
#pragma unroll
        for (int s = 8; s > 0; s >>= 1) {
            am = fmaxf(am, __shfl_xor(am, s, 16));
            bad |= __shfl_xor(bad, s, 16);
        }
        const int gidx = i >> 4;
        const bool fin = (bad == 0) && isfinite(am);
        const float sc = bad ? __uint_as_float(0x7fc00000u) : (am > 0.f ? am * (1.f / 127.f) : 1.f);
        const float qinv = (fin && am > 0.f) ? (127.f / am) : 0.f;
        if ((lane & 15) == 0) xsc_t[static_cast<long long>(gidx) * m + r] = sc;
        uint32_t b0 = 0, b1 = 0;
        if (fin && am > 0.f) {
            b0 = pack_i8_4_mg(f[0], f[1], f[2], f[3], qinv);
            b1 = pack_i8_4_mg(f[4], f[5], f[6], f[7], qinv);
        }
        q_out[i] = uint2{b0, b1};
    }
#else
    (void)o;
    (void)h;
    (void)pw;
    (void)peps;
    (void)nw;
    (void)neps;
    (void)x;
    (void)xq;
    (void)xsc_t;
    (void)m;
    __builtin_trap();
#endif
}

// Fused tf_mg_post_add_rms + tf_mg_pre_quant_rows (FP8 e4m3) for kHidden (6656): bit-identical to the two launches.
// Keeps o in registers and stages only h through 13.3 KiB LDS (8 WG/CU, one fewer barrier).
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_post_add_rms_quant_fp8(
    const B* __restrict__ o, B* __restrict__ h, const float* __restrict__ pw, float peps, const float* __restrict__ nw,
    float neps, B* __restrict__ x, uint8_t* __restrict__ xq, float* __restrict__ xsc) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int P = kHidden / kThreads;
    constexpr int V8 = kHidden / 8;
    __shared__ uint16_t sh[kHidden];
    __shared__ float red[kThreads / 32];
    const int r = blockIdx.x;
    const long long base = static_cast<long long>(r) * kHidden;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;

    const uint16_t* ob = reinterpret_cast<const uint16_t*>(o + base);
    uint16_t* hb_g = reinterpret_cast<uint16_t*>(h + base);
    uint16_t ov[P];
    float sq = 0.f;
#pragma unroll
    for (int j = 0; j < P; ++j) {
        const uint16_t u = ob[tid + j * kThreads];
        ov[j] = u;
        const float v = bf(u);
        sq += v * v;
    }
    const float inv = rsqrtf(block_sum(sq, red) / static_cast<float>(kHidden) + peps);

    float sq2 = 0.f;
#pragma unroll
    for (int j = 0; j < P; ++j) {
        const int idx = tid + j * kThreads;
        const float rv = bf(f2bf_mg(bf(ov[j]) * inv * pw[idx]));
        const uint16_t hb = f2bf_mg(bf(hb_g[idx]) + rv);
        sh[idx] = hb;
        const float v = bf(hb);
        sq2 += v * v;
    }
    const float inv2 = rsqrtf(block_sum(sq2, red) / static_cast<float>(kHidden) + neps);

    const u32x4_mg* sh4 = reinterpret_cast<const u32x4_mg*>(sh);
    u32x4_mg* hout4 = reinterpret_cast<u32x4_mg*>(h + base);
    u32x4_mg* xout4 = x ? reinterpret_cast<u32x4_mg*>(x + base) : nullptr;
    const float4* nw4 = reinterpret_cast<const float4*>(nw);
    u32x4_mg xreg[4];
    float am = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = tid + k * kThreads;
        if (i < V8) {
            const u32x4_mg hv = sh4[i];
            hout4[i] = hv;
            const float4 w0 = nw4[2 * i];
            const float4 w1 = nw4[2 * i + 1];
            const float ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            u32x4_mg xv;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint16_t b0 = f2bf_mg(bf(hv[j] & 0xffffu) * inv2 * ws[2 * j]);
                const uint16_t b1 = f2bf_mg(bf(hv[j] >> 16) * inv2 * ws[2 * j + 1]);
                xv[j] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
                am = fmaxf(am, fmaxf(fabsf(bf(b0)), fabsf(bf(b1))));
            }
            if (xout4) xout4[i] = xv;
            xreg[k] = xv;
        }
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) am = fmaxf(am, __shfl_xor(am, s, 32));
    __syncthreads();
    if (lane == 0) red[wave] = am;
    __syncthreads();
    am = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) am = fmaxf(am, red[w]);
    const float sc = am > 0.f ? am / 448.f : 1.f;
    const float qinv = 1.f / sc;
    if (tid == 0) xsc[r] = sc;

    uint2* qv = reinterpret_cast<uint2*>(xq + base);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = tid + k * kThreads;
        if (i < V8) {
            const u32x4_mg xv = xreg[k];
            unsigned lo = __builtin_amdgcn_cvt_pk_fp8_f32(bf(xv[0] & 0xffffu) * qinv, bf(xv[0] >> 16) * qinv, 0, false);
            lo = __builtin_amdgcn_cvt_pk_fp8_f32(bf(xv[1] & 0xffffu) * qinv, bf(xv[1] >> 16) * qinv, lo, true);
            unsigned hi = __builtin_amdgcn_cvt_pk_fp8_f32(bf(xv[2] & 0xffffu) * qinv, bf(xv[2] >> 16) * qinv, 0, false);
            hi = __builtin_amdgcn_cvt_pk_fp8_f32(bf(xv[3] & 0xffffu) * qinv, bf(xv[3] >> 16) * qinv, hi, true);
            qv[i] = make_uint2(lo, hi);
        }
    }
#else
    (void)o;
    (void)h;
    (void)pw;
    (void)peps;
    (void)nw;
    (void)neps;
    (void)x;
    (void)xq;
    (void)xsc;
    __builtin_trap();
#endif
}

// o or down with tf_mg_post_add_rms inside: after a ticket each, the last min(rows, grid) run the tail once all stored.
struct TailArgs {  // decode and verify rows only (at most 32): the 128-row tile leaves no LDS for the tail
    B* h;
    const float* pw;
    const float* nw;
    B* x;
    unsigned* ticket;  // [2], zero between launches
    float peps, neps;
};

struct SandwichTail {
    static constexpr bool on = true;
    using Args = TailArgs;
    __device__ static void run(const tf::rocm::Nv4Wmma& a, const Args& t) {
        __shared__ float red[kThreads / 32];
        __shared__ int slot;
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            slot = static_cast<int>(atomicAdd(t.ticket, 1u));
        }
        __syncthreads();
        const int grid = static_cast<int>(gridDim.x), tails = min(a.m, grid);
        const int mine = slot - (grid - tails);
        if (mine < 0) return;
        if (threadIdx.x == 0)  // the grid (at most 64 workgroups) is resident, so the rest arrive
            while (__hip_atomic_load(t.ticket, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < static_cast<unsigned>(grid))
                __builtin_amdgcn_s_sleep(1);
        __syncthreads();
        __threadfence();
        const B* o = static_cast<const B*>(a.mem[0].out);
        for (int r = mine; r < a.m; r += tails)
            post_add_held<kHidden / kThreads>(o, t.h, t.pw, t.peps, t.nw, t.neps, t.x, static_cast<long long>(r) * kHidden,
                                              red);
        __syncthreads();
        if (threadIdx.x == 0 && atomicAdd(t.ticket + 1, 1u) == static_cast<unsigned>(tails - 1)) {
            t.ticket[0] = 0;
            t.ticket[1] = 0;
        }
    }
};

// 4-wave deadlock-free tail: last arriving WG runs post_add_rms (no spin-wait), matching 8-wave sum order.
struct SandwichTail4 {
    static constexpr bool on = true;
    using Args = TailArgs;
    __device__ static void run(const tf::rocm::Nv4Wmma& a, const Args& t) {
        __shared__ float red[8];
        __shared__ int last;
        __syncthreads();
        if (threadIdx.x == 0) {
            last = __hip_atomic_fetch_add(t.ticket, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1;
        }
        __syncthreads();
        if (!last) return;
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        const int t4 = threadIdx.x, wave = t4 >> 5, lane = t4 & 31;
        const B* o = static_cast<const B*>(a.mem[0].out);
        for (int r = 0; r < a.m; ++r) {
            const long long base = static_cast<long long>(r) * kHidden;
            float sq0 = 0.f, sq1 = 0.f;
#pragma unroll 1
            for (int j = 0; j < kHidden / kThreads; ++j) {
                const int i0 = t4 + j * kThreads;
                const float v0 = float(o[base + i0]);
                const float v1 = float(o[base + i0 + 128]);
                sq0 += v0 * v0;
                sq1 += v1 * v1;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sq0 += __shfl_xor(sq0, off, 32);
                sq1 += __shfl_xor(sq1, off, 32);
            }
            if (lane == 0) {
                red[wave] = sq0;
                red[4 + wave] = sq1;
            }
            __syncthreads();
            float tot = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += red[w];
            const float inv = rsqrtf(tot / static_cast<float>(kHidden) + t.peps);
            float sq20 = 0.f, sq21 = 0.f;
#pragma unroll 1
            for (int j = 0; j < kHidden / kThreads; ++j) {
                const int i0 = t4 + j * kThreads;
                const int i1 = i0 + 128;
                const float r0 = float(B(float(o[base + i0]) * inv * t.pw[i0]));
                const float v0 = float(B(float(t.h[base + i0]) + r0));
                t.h[base + i0] = B(v0);
                sq20 += v0 * v0;
                const float r1 = float(B(float(o[base + i1]) * inv * t.pw[i1]));
                const float v1 = float(B(float(t.h[base + i1]) + r1));
                t.h[base + i1] = B(v1);
                sq21 += v1 * v1;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sq20 += __shfl_xor(sq20, off, 32);
                sq21 += __shfl_xor(sq21, off, 32);
            }
            __syncthreads();
            if (lane == 0) {
                red[wave] = sq20;
                red[4 + wave] = sq21;
            }
            __syncthreads();
            float tot2 = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot2 += red[w];
            const float inv2 = rsqrtf(tot2 / static_cast<float>(kHidden) + t.neps);
#pragma unroll 1
            for (int j = 0; j < kHidden / kThreads; ++j) {
                const int i0 = t4 + j * kThreads;
                const int i1 = i0 + 128;
                t.x[base + i0] = B(float(t.h[base + i0]) * inv2 * t.nw[i0]);
                t.x[base + i1] = B(float(t.h[base + i1]) * inv2 * t.nw[i1]);
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) __hip_atomic_store(t.ticket, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
};

extern "C" __global__ void __launch_bounds__(tf::rocm::kNv4R16Waves * 32) tf_mg_nv4_tail_r16(tf::rocm::Nv4Wmma a,
                                                                                            TailArgs t) {
    tf::rocm::nv4_wmma_lds<1, 1, 1, tf::rocm::kNv4R16Waves, tf::rocm::Nv4Exact, 2, SandwichTail4>(a, t);
}
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_nv4_tail_r32(tf::rocm::Nv4Wmma a, TailArgs t) {
    tf::rocm::nv4_wmma_lds<2, 1, 1, tf::rocm::kNv4LdsWaves, tf::rocm::Nv4Exact, 2, SandwichTail>(a, t);
}

// QK norms (q x qk_scale), RoPE where inv is set, the q and k rows out (k_out may be k); grid (rows, 34).
extern "C" __global__ void __launch_bounds__(kHeadDim) tf_mg_qk(const B* q, const B* k, const int* pos,
                                                                const float* inv, float qk_scale, float eps,
                                                                B* q_out, B* k_out) {
    __shared__ float red[4];
    __shared__ float y[kHeadDim];
    const int row = blockIdx.x, head = blockIdx.y, t = threadIdx.x;
    const bool is_q = head < 32;
    const long long at = is_q ? static_cast<long long>(row) * 32 * kHeadDim + head * kHeadDim + t
                              : static_cast<long long>(row) * kKvHeads * kHeadDim + (head - 32) * kHeadDim + t;
    const float x = is_q ? float(q[at]) : float(k[at]);
    float sq = x * x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor(sq, o, 32);
    if ((t & 31) == 0) red[t >> 5] = sq;
    __syncthreads();
    const float total = red[0] + red[1] + red[2] + red[3];
    const float scaled = x * rsqrtf(total / kHeadDim + eps) * (is_q ? qk_scale : 1.f);
    float out = scaled;
    if (inv) {
        y[t] = scaled;
        __syncthreads();
        const float f = static_cast<float>(pos[row]) * inv[t & 63];
        const float c = cosf(f), s = sinf(f);
        out = t < 64 ? scaled * c - y[t + 64] * s : scaled * c + y[t - 64] * s;
    }
    (is_q ? q_out : k_out)[at] = B(out);
}

// Fragment-order page indexing, matching attention.hpp's mg_attn::k_at / v_at (64 keys x 128 dims).
__device__ __forceinline__ int kv_k_at(int key, int d) {
    return (((key >> 4) * 8 + (d >> 4)) * 32 + ((d >> 3) & 1) * 16 + (key & 15)) * 8 + (d & 7);
}
__device__ __forceinline__ int kv_v_at(int key, int d) {
    return (((d >> 4) * 4 + (key >> 4)) * 32 + ((key >> 3) & 1) * 16 + (d & 15)) * 8 + (key & 7);
}

// tf_mg_qk, then normed K and V into the bf16 pages in attention.hpp's fragment order; grid (rows, 34).
struct QkKvArgs {
    const B* q;
    const B* k;
    const B* v;
    const int2* meta;  // (pos, seq) a row
    const float* inv;
    B* q_out;
    const unsigned* tables;
    B* kpool;
    B* vpool;
    float qk_scale, eps;
    int table_ld, wrap;
    unsigned count;
    int pad;
};

extern "C" __global__ void __launch_bounds__(kHeadDim) tf_mg_qk_kv(QkKvArgs a) {
    __shared__ float red[4];
    __shared__ float y[kHeadDim];
    const int row = blockIdx.x, head = blockIdx.y, t = threadIdx.x;
    const bool is_q = head < 32;
    const int kvh = head - 32;
    const long long at = is_q ? static_cast<long long>(row) * 32 * kHeadDim + head * kHeadDim + t
                              : static_cast<long long>(row) * kKvHeads * kHeadDim + kvh * kHeadDim + t;
    const int2 mt = a.meta[row];
    const float x = is_q ? float(a.q[at]) : float(a.k[at]);
    float sq = x * x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor(sq, o, 32);
    if ((t & 31) == 0) red[t >> 5] = sq;
    __syncthreads();
    const float total = red[0] + red[1] + red[2] + red[3];
    const float scaled = x * rsqrtf(total / kHeadDim + a.eps) * (is_q ? a.qk_scale : 1.f);
    float out = scaled;
    if (a.inv) {
        y[t] = scaled;
        __syncthreads();
        const float f = static_cast<float>(mt.x) * a.inv[t & 63];
        const float c = cosf(f), s = sinf(f);
        out = t < 64 ? scaled * c - y[t + 64] * s : scaled * c + y[t - 64] * s;
    }
    if (is_q) {
        a.q_out[at] = B(out);
        return;
    }
    int page = mt.x >> 6;
    if (a.wrap > 0) page %= a.wrap;
    const unsigned pg = a.tables[static_cast<long long>(mt.y) * a.table_ld + page];
    const long long base = (static_cast<long long>(kvh) * a.count + pg) * (64 * kHeadDim);
    const int slot = mt.x & 63;
    a.kpool[base + kv_k_at(slot, t)] = B(out);
    a.vpool[base + kv_v_at(slot, t)] = a.v[at];
}

// The head's tanh softcap in place: cap * tanh(x / cap).
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_softcap(B* x, long long n, float cap) {
    const long long i = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (i < n) x[i] = B(cap * tanhf(float(x[i]) / cap));
}

// Orthonormal 128-point Sylvester Walsh-Hadamard transform across a 128-thread block.
__device__ __forceinline__ float fwht128(float x, int t, float* s) {
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const float y = __shfl_xor(x, step, 32);
        x = (t & step) ? (y - x) : (x + y);
    }
    s[t] = x;
    __syncthreads();
    {
        const float y = s[t ^ 32];
        x = (t & 32) ? (y - x) : (x + y);
    }
    __syncthreads();
    s[t] = x;
    __syncthreads();
    {
        const float y = s[t ^ 64];
        x = (t & 64) ? (y - x) : (x + y);
    }
    __syncthreads();
    return x * 0.08838834764831844f;  // 1 / sqrt(128)
}

// Max |v| across a 128-thread block (4 waves), returned to every thread.
__device__ __forceinline__ float block_amax(float v, float* red, int t) {
    float m = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
    __syncthreads();
    if ((t & 31) == 0) red[t >> 5] = m;
    __syncthreads();
    return fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
}

// tf_mg_qk, WHT-128 on Q/K/V, then symmetric INT8 K and V into the pages with per-key f32 scales; grid (rows, 34).
struct QkKvI8Args {
    const B* q;
    const B* k;
    const B* v;
    const int2* meta;  // (pos, seq) a row
    const float* inv;
    B* q_out;
    const unsigned* tables;
    int8_t* kpool;
    int8_t* vpool;
    float* kscale;
    float* vscale;
    float qk_scale, eps;
    int table_ld, wrap;
    unsigned count;
    int pad;
};

extern "C" __global__ void __launch_bounds__(kHeadDim) tf_mg_qk_kv_i8_wht(QkKvI8Args a) {
    __shared__ float red[4];
    __shared__ float smem[kHeadDim];
    const int row = blockIdx.x, head = blockIdx.y, t = threadIdx.x;
    const bool is_q = head < 32;
    const int kvh = head - 32;
    const long long at = is_q ? static_cast<long long>(row) * 32 * kHeadDim + head * kHeadDim + t
                              : static_cast<long long>(row) * kKvHeads * kHeadDim + kvh * kHeadDim + t;
    const int2 mt = a.meta[row];
    const float x = is_q ? float(a.q[at]) : float(a.k[at]);
    float sq = x * x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor(sq, o, 32);
    if ((t & 31) == 0) red[t >> 5] = sq;
    __syncthreads();
    const float total = red[0] + red[1] + red[2] + red[3];
    const float scaled = x * rsqrtf(total / kHeadDim + a.eps) * (is_q ? a.qk_scale : 1.f);
    float out = scaled;
    if (a.inv) {
        smem[t] = scaled;
        __syncthreads();
        const float f = static_cast<float>(mt.x) * a.inv[t & 63];
        const float c = cosf(f), s = sinf(f);
        out = t < 64 ? scaled * c - smem[t + 64] * s : scaled * c + smem[t - 64] * s;
        __syncthreads();
    }
    out = fwht128(out, t, smem);
    if (is_q) {
        a.q_out[at] = B(out);
        return;
    }
    int page = mt.x >> 6;
    if (a.wrap > 0) page %= a.wrap;
    const unsigned pg = a.tables[static_cast<long long>(mt.y) * a.table_ld + page];
    const long long base = (static_cast<long long>(kvh) * a.count + pg) * (64 * kHeadDim);
    const int slot = mt.x & 63;

    const float kamax = block_amax(out, red, t);
    const float kinv = kamax > 0.f ? 127.f / kamax : 0.f;
    a.kpool[base + kv_k_at(slot, t)] = static_cast<int8_t>(static_cast<int>(rintf(fminf(fmaxf(out * kinv, -127.f), 127.f))));
    if (t == 0) a.kscale[base / kHeadDim + slot] = kamax / 127.f;

    const float vv = fwht128(float(a.v[at]), t, smem);
    const float vamax = block_amax(vv, red, t);
    const float vinv = vamax > 0.f ? 127.f / vamax : 0.f;
    a.vpool[base + kv_v_at(slot, t)] = static_cast<int8_t>(static_cast<int>(rintf(fminf(fmaxf(vv * vinv, -127.f), 127.f))));
    if (t == 0) a.vscale[base / kHeadDim + slot] = vamax / 127.f;
}

#if TF_DEVICE_WMMA_GFX12
namespace {

// In-wave32 orthonormal 128-point Sylvester WHT (4 dims per lane: lane, +32, +64, +96); bit-exact with fwht128.
__device__ __forceinline__ void fwht128_w32(float& x0, float& x1, float& x2, float& x3, int lane) {
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const float y0 = __shfl_xor(x0, step, 32);
        const float y1 = __shfl_xor(x1, step, 32);
        const float y2 = __shfl_xor(x2, step, 32);
        const float y3 = __shfl_xor(x3, step, 32);
        const bool hi = (lane & step) != 0;
        x0 = hi ? (y0 - x0) : (x0 + y0);
        x1 = hi ? (y1 - x1) : (x1 + y1);
        x2 = hi ? (y2 - x2) : (x2 + y2);
        x3 = hi ? (y3 - x3) : (x3 + y3);
    }
    const float a0 = x0 + x1, b0 = x0 - x1;
    const float a1 = x2 + x3, b1 = x2 - x3;
    x0 = (a0 + a1) * 0.08838834764831844f;
    x1 = (b0 + b1) * 0.08838834764831844f;
    x2 = (a0 - a1) * 0.08838834764831844f;
    x3 = (b0 - b1) * 0.08838834764831844f;
}

__device__ __forceinline__ float amax_w32(float x0, float x1, float x2, float x3) {
    float m0 = fabsf(x0), m1 = fabsf(x1), m2 = fabsf(x2), m3 = fabsf(x3);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        m0 = fmaxf(m0, __shfl_xor(m0, o, 32));
        m1 = fmaxf(m1, __shfl_xor(m1, o, 32));
        m2 = fmaxf(m2, __shfl_xor(m2, o, 32));
        m3 = fmaxf(m3, __shfl_xor(m3, o, 32));
    }
    return fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
}

}  // namespace
#endif

// Row-wise wave32 tf_mg_qk_kv for prefill (grid=(rows), 256 threads): cos/sin once a row, bit-exact with tf_mg_qk_kv.
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_qk_kv_row(QkKvArgs a) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ float rc[64], rs[64];
    const int row = blockIdx.x, tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int2 mt = a.meta[row];
    if (a.inv) {
        if (tid < 64) {
            const float f = static_cast<float>(mt.x) * a.inv[tid];
            rc[tid] = cosf(f);
            rs[tid] = sinf(f);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
    }
    const float c0 = a.inv ? rc[lane] : 1.f, s0 = a.inv ? rs[lane] : 0.f;
    const float c1 = a.inv ? rc[lane + 32] : 1.f, s1 = a.inv ? rs[lane + 32] : 0.f;
    const long long qbase = static_cast<long long>(row) * 32 * kHeadDim;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int h = wave + it * 8;
        const long long at = qbase + h * kHeadDim + lane;
        const float x0 = float(a.q[at]), x1 = float(a.q[at + 32]);
        const float x2 = float(a.q[at + 64]), x3 = float(a.q[at + 96]);
        float r0 = x0 * x0, r1 = x1 * x1, r2 = x2 * x2, r3 = x3 * x3;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            r0 += __shfl_xor(r0, o, 32);
            r1 += __shfl_xor(r1, o, 32);
            r2 += __shfl_xor(r2, o, 32);
            r3 += __shfl_xor(r3, o, 32);
        }
        const float total = ((r0 + r1) + r2) + r3;
        const float inv_rms = rsqrtf(total / kHeadDim + a.eps);
        const float sc0 = (x0 * inv_rms) * a.qk_scale, sc1 = (x1 * inv_rms) * a.qk_scale;
        const float sc2 = (x2 * inv_rms) * a.qk_scale, sc3 = (x3 * inv_rms) * a.qk_scale;
        a.q_out[at] = B(a.inv ? (sc0 * c0 - sc2 * s0) : sc0);
        a.q_out[at + 32] = B(a.inv ? (sc1 * c1 - sc3 * s1) : sc1);
        a.q_out[at + 64] = B(a.inv ? (sc2 * c0 + sc0 * s0) : sc2);
        a.q_out[at + 96] = B(a.inv ? (sc3 * c1 + sc1 * s1) : sc3);
    }
    if (wave < 2) {
        const int kvh = wave;
        const long long at = static_cast<long long>(row) * kKvHeads * kHeadDim + kvh * kHeadDim + lane;
        const float x0 = float(a.k[at]), x1 = float(a.k[at + 32]);
        const float x2 = float(a.k[at + 64]), x3 = float(a.k[at + 96]);
        float r0 = x0 * x0, r1 = x1 * x1, r2 = x2 * x2, r3 = x3 * x3;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            r0 += __shfl_xor(r0, o, 32);
            r1 += __shfl_xor(r1, o, 32);
            r2 += __shfl_xor(r2, o, 32);
            r3 += __shfl_xor(r3, o, 32);
        }
        const float total = ((r0 + r1) + r2) + r3;
        const float fac = rsqrtf(total / kHeadDim + a.eps);
        const float sc0 = x0 * fac, sc1 = x1 * fac, sc2 = x2 * fac, sc3 = x3 * fac;
        int page = mt.x >> 6;
        if (a.wrap > 0) page %= a.wrap;
        const unsigned pg = a.tables[static_cast<long long>(mt.y) * a.table_ld + page];
        const long long base = (static_cast<long long>(kvh) * a.count + pg) * (64 * kHeadDim);
        const int slot = mt.x & 63;
        a.kpool[base + kv_k_at(slot, lane)] = B(a.inv ? (sc0 * c0 - sc2 * s0) : sc0);
        a.kpool[base + kv_k_at(slot, lane + 32)] = B(a.inv ? (sc1 * c1 - sc3 * s1) : sc1);
        a.kpool[base + kv_k_at(slot, lane + 64)] = B(a.inv ? (sc2 * c0 + sc0 * s0) : sc2);
        a.kpool[base + kv_k_at(slot, lane + 96)] = B(a.inv ? (sc3 * c1 + sc1 * s1) : sc3);
        a.vpool[base + kv_v_at(slot, lane)] = a.v[at];
        a.vpool[base + kv_v_at(slot, lane + 32)] = a.v[at + 32];
        a.vpool[base + kv_v_at(slot, lane + 64)] = a.v[at + 64];
        a.vpool[base + kv_v_at(slot, lane + 96)] = a.v[at + 96];
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

// Row-wise wave32 tf_mg_qk_kv_i8_wht for prefill (grid=(rows), 256 threads): in-wave WHT, bit-exact with tf_mg_qk_kv_i8_wht.
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_qk_kv_i8_wht_row(QkKvI8Args a) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ float rc[64], rs[64];
    const int row = blockIdx.x, tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int2 mt = a.meta[row];
    if (a.inv) {
        if (tid < 64) {
            const float f = static_cast<float>(mt.x) * a.inv[tid];
            rc[tid] = cosf(f);
            rs[tid] = sinf(f);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
    }
    const float c0 = a.inv ? rc[lane] : 1.f, s0 = a.inv ? rs[lane] : 0.f;
    const float c1 = a.inv ? rc[lane + 32] : 1.f, s1 = a.inv ? rs[lane + 32] : 0.f;
    const long long qbase = static_cast<long long>(row) * 32 * kHeadDim;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int h = wave + it * 8;
        const long long at = qbase + h * kHeadDim + lane;
        const float x0 = float(a.q[at]), x1 = float(a.q[at + 32]);
        const float x2 = float(a.q[at + 64]), x3 = float(a.q[at + 96]);
        float r0 = x0 * x0, r1 = x1 * x1, r2 = x2 * x2, r3 = x3 * x3;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            r0 += __shfl_xor(r0, o, 32);
            r1 += __shfl_xor(r1, o, 32);
            r2 += __shfl_xor(r2, o, 32);
            r3 += __shfl_xor(r3, o, 32);
        }
        const float total = ((r0 + r1) + r2) + r3;
        const float inv_rms = rsqrtf(total / kHeadDim + a.eps);
        float o0 = (x0 * inv_rms) * a.qk_scale, o1 = (x1 * inv_rms) * a.qk_scale;
        float o2 = (x2 * inv_rms) * a.qk_scale, o3 = (x3 * inv_rms) * a.qk_scale;
        if (a.inv) {
            const float t0 = o0 * c0 - o2 * s0, t2 = o2 * c0 + o0 * s0;
            const float t1 = o1 * c1 - o3 * s1, t3 = o3 * c1 + o1 * s1;
            o0 = t0;
            o1 = t1;
            o2 = t2;
            o3 = t3;
        }
        fwht128_w32(o0, o1, o2, o3, lane);
        a.q_out[at] = B(o0);
        a.q_out[at + 32] = B(o1);
        a.q_out[at + 64] = B(o2);
        a.q_out[at + 96] = B(o3);
    }
    if (wave < 2) {
        const int kvh = wave;
        const long long at = static_cast<long long>(row) * kKvHeads * kHeadDim + kvh * kHeadDim + lane;
        const float x0 = float(a.k[at]), x1 = float(a.k[at + 32]);
        const float x2 = float(a.k[at + 64]), x3 = float(a.k[at + 96]);
        float r0 = x0 * x0, r1 = x1 * x1, r2 = x2 * x2, r3 = x3 * x3;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            r0 += __shfl_xor(r0, o, 32);
            r1 += __shfl_xor(r1, o, 32);
            r2 += __shfl_xor(r2, o, 32);
            r3 += __shfl_xor(r3, o, 32);
        }
        const float total = ((r0 + r1) + r2) + r3;
        const float fac = rsqrtf(total / kHeadDim + a.eps);
        float o0 = x0 * fac, o1 = x1 * fac, o2 = x2 * fac, o3 = x3 * fac;
        if (a.inv) {
            const float t0 = o0 * c0 - o2 * s0, t2 = o2 * c0 + o0 * s0;
            const float t1 = o1 * c1 - o3 * s1, t3 = o3 * c1 + o1 * s1;
            o0 = t0;
            o1 = t1;
            o2 = t2;
            o3 = t3;
        }
        fwht128_w32(o0, o1, o2, o3, lane);
        int page = mt.x >> 6;
        if (a.wrap > 0) page %= a.wrap;
        const unsigned pg = a.tables[static_cast<long long>(mt.y) * a.table_ld + page];
        const long long base = (static_cast<long long>(kvh) * a.count + pg) * (64 * kHeadDim);
        const int slot = mt.x & 63;
        const float kamax = amax_w32(o0, o1, o2, o3);
        const float kinv = kamax > 0.f ? 127.f / kamax : 0.f;
        const auto q8 = [](float v) { return static_cast<int8_t>(static_cast<int>(rintf(fminf(fmaxf(v, -127.f), 127.f)))); };
        a.kpool[base + kv_k_at(slot, lane)] = q8(o0 * kinv);
        a.kpool[base + kv_k_at(slot, lane + 32)] = q8(o1 * kinv);
        a.kpool[base + kv_k_at(slot, lane + 64)] = q8(o2 * kinv);
        a.kpool[base + kv_k_at(slot, lane + 96)] = q8(o3 * kinv);
        if (lane == 0) a.kscale[base / kHeadDim + slot] = kamax / 127.f;

        float v0 = float(a.v[at]), v1 = float(a.v[at + 32]);
        float v2 = float(a.v[at + 64]), v3 = float(a.v[at + 96]);
        fwht128_w32(v0, v1, v2, v3, lane);
        const float vamax = amax_w32(v0, v1, v2, v3);
        const float vinv = vamax > 0.f ? 127.f / vamax : 0.f;
        a.vpool[base + kv_v_at(slot, lane)] = q8(v0 * vinv);
        a.vpool[base + kv_v_at(slot, lane + 32)] = q8(v1 * vinv);
        a.vpool[base + kv_v_at(slot, lane + 64)] = q8(v2 * vinv);
        a.vpool[base + kv_v_at(slot, lane + 96)] = q8(v3 * vinv);
        if (lane == 0) a.vscale[base / kHeadDim + slot] = vamax / 127.f;
    }
#else
    (void)a;
    __builtin_trap();
#endif
}
