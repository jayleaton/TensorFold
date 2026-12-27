// Muse Glimmer 1.5's text decoder on HIP: NVFP4 embedding gather, sandwich norms, QK norms and RoPE.

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#include "quant/e4m3_decode.hpp"
#define TF_NV4_NO_ENTRIES
#include "quant/nvfp4_wmma.hpp"
#include "muse_glimmer/text_rms.hpp"

using B = hip_bfloat16;

namespace {

constexpr int kThreads = mg_text::kThreads;
constexpr int kHeadDim = 128;
constexpr int kKvHeads = 2;
constexpr int kHidden = mg_text::kHidden;  // the decoder's width, kept in registers by the norm tails
static_assert(kHidden % kThreads == 0);

using mg_text::bf;
using mg_text::block_amax256_1b;
using mg_text::block_sum_1b;
using mg_text::f32_to_e4m3;
using mg_text::post_add_held;

// An e2m1 nibble's exact value: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and the sign in bit 3.
__device__ __forceinline__ float e2m1(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    const float big = __uint_as_float((((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22));
    const float v = mag < 2u ? 0.5f * static_cast<float>(mag) : big;
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ float e4m3(uint8_t b) { return tf::rocm::e4m3_to_f32_branchless(b); }

using u32x4_mg = unsigned __attribute__((ext_vector_type(4)));

// Bit-exact match to hip_bfloat16::float_to_bfloat16 (RNE for finite, quiet NaN preserving sign/payload, Inf unchanged).
__device__ __forceinline__ uint16_t f2bf_mg(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((~u) & 0x7f800000u) return static_cast<uint16_t>((u + (((u >> 16) & 1u) + 0x7fffu)) >> 16);
    return static_cast<uint16_t>((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
}

// The block's sum of `v` (256 threads, wave32), returned to every thread (reusable `red` via leading barrier).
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

__device__ __forceinline__ float wave_sum32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}

__device__ __forceinline__ float wave_max32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
    return v;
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
    const float inv = rsqrtf(block_sum_1b(sq, red) / static_cast<float>(n) + eps);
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
    const float inv = rsqrtf(block_sum_1b(sq, red) / static_cast<float>(n) + eps);
    for (int i = threadIdx.x; i < n; i += kThreads) yr[i] = B(float(xr[i]) * inv * (w ? w[i] : 1.f));
}

// Fused tf_mg_rms + E4M3 quantization (xq, xsc), bit-identical to tf_mg_rms followed by tf_nv4_quant_x.
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_rms_q8(const B* x, const float* w, uint8_t* xq, float* xsc,
                                                                    int n, float eps) {
    __shared__ float red0[kThreads / 32], red1[kThreads / 32];
    const long long row = blockIdx.x;
    const B* xr = x + row * n;
    uint8_t* qr = xq + row * n;
    if (n == kHidden) {
        mg_text::rms_q8_held<kHidden / kThreads>(xr, w, qr, xsc, row, eps, red0, red1);
        return;
    }
    float sq = 0.f;
    for (int i = threadIdx.x; i < n; i += kThreads) sq += float(xr[i]) * float(xr[i]);
    const float inv = rsqrtf(block_sum_1b(sq, red0) / static_cast<float>(n) + eps);
    float amax = 0.f;
    for (int i = threadIdx.x; i < n; i += kThreads) amax = fmaxf(amax, fabsf(float(B(float(xr[i]) * inv * (w ? w[i] : 1.f)))));
    const float m = block_amax256_1b(amax, red1);
    const float s = m > 0.f ? m / 448.f : 1.f;
    const float inv_s = 1.f / s;
    if (threadIdx.x == 0) xsc[row] = s;
    for (int i = threadIdx.x; i < n; i += kThreads) qr[i] = f32_to_e4m3(float(B(float(xr[i]) * inv * (w ? w[i] : 1.f))) * inv_s);
}

// A sublayer's tail: r = rms(o) * pw (peps), h += r rounded, x = rms(h) * nw (neps) for the next sublayer or the head.
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_post_add_rms(const B* o, B* h, const float* pw, float peps,
                                                                          const float* nw, float neps, B* x, int n) {
    __shared__ float red0[kThreads / 32], red1[kThreads / 32];
    const long long row = blockIdx.x;
    if (n == kHidden)
        return post_add_held<kHidden / kThreads, false>(o, h, pw, peps, nw, neps, x, nullptr, nullptr, row, red0, red1, nullptr);
    const long long base = row * n;
    float sq = 0.f;
    for (int i = threadIdx.x; i < n; i += kThreads) sq += float(o[base + i]) * float(o[base + i]);
    const float inv = rsqrtf(block_sum_1b(sq, red0) / static_cast<float>(n) + peps);
    float sq2 = 0.f;
    for (int i = threadIdx.x; i < n; i += kThreads) {
        const float v = float(B(float(h[base + i]) + float(B(float(o[base + i]) * inv * pw[i]))));
        h[base + i] = B(v);
        sq2 += v * v;
    }
    const float inv2 = rsqrtf(block_sum_1b(sq2, red1) / static_cast<float>(n) + neps);
    for (int i = threadIdx.x; i < n; i += kThreads) x[base + i] = B(float(h[base + i]) * inv2 * nw[i]);
}

// Fused tf_mg_post_add_rms + E4M3 quantization (xq, xsc), bit-identical to post_add_rms followed by quant_x.
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_post_add_rms_q8(const B* o, B* h, const float* pw,
                                                                             float peps, const float* nw, float neps,
                                                                             uint8_t* xq, float* xsc, int n) {
    __shared__ float red0[kThreads / 32], red1[kThreads / 32], red2[kThreads / 32];
    const long long row = blockIdx.x;
    if (n == kHidden)
        return post_add_held<kHidden / kThreads, true>(o, h, pw, peps, nw, neps, nullptr, xq, xsc, row, red0, red1, red2);
    const long long base = row * n;
    float sq = 0.f;
    for (int i = threadIdx.x; i < n; i += kThreads) sq += float(o[base + i]) * float(o[base + i]);
    const float inv = rsqrtf(block_sum_1b(sq, red0) / static_cast<float>(n) + peps);
    float sq2 = 0.f;
    for (int i = threadIdx.x; i < n; i += kThreads) {
        const float v = float(B(float(h[base + i]) + float(B(float(o[base + i]) * inv * pw[i]))));
        h[base + i] = B(v);
        sq2 += v * v;
    }
    const float inv2 = rsqrtf(block_sum_1b(sq2, red1) / static_cast<float>(n) + neps);
    float amax = 0.f;
    for (int i = threadIdx.x; i < n; i += kThreads) amax = fmaxf(amax, fabsf(float(B(float(h[base + i]) * inv2 * nw[i]))));
    const float m = block_amax256_1b(amax, red2);
    const float s = m > 0.f ? m / 448.f : 1.f;
    const float inv_s = 1.f / s;
    if (threadIdx.x == 0) xsc[row] = s;
    for (int i = threadIdx.x; i < n; i += kThreads) xq[base + i] = f32_to_e4m3(float(B(float(h[base + i]) * inv2 * nw[i])) * inv_s);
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
        __shared__ float red[2 * (kThreads / 32)];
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
        for (int r = mine; r < a.m; r += tails) {
            post_add_held<kHidden / kThreads, false>(o, t.h, t.pw, t.peps, t.nw, t.neps, t.x, nullptr, nullptr, r, red,
                                                     red + kThreads / 32, nullptr);
            __syncthreads();
        }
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

// tf_mg_qk, then normed K and V into bf16 pages in attention.hpp's fragment order; 4 heads/block (0 LDS, 0 barriers).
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
    int rows;
};

__device__ __forceinline__ void qk_head_w32(const B* q, const B* k, const int2* meta, const float* inv,
                                            float qk_scale, float eps, int rows, int& row, int& h, bool& is_q,
                                            long long& base_at, int2& mt, float& v0, float& v1, float& v2, float& v3) {
    const int lane = threadIdx.x & 31, g = blockIdx.x * 4 + (threadIdx.x >> 5), q_total = rows * 32;
    is_q = g < q_total;
    row = is_q ? (g >> 5) : ((g - q_total) >> 1);
    h = is_q ? (g & 31) : ((g - q_total) & 1);
    base_at = static_cast<long long>(row) * (is_q ? 32 : kKvHeads) * kHeadDim + h * kHeadDim;
    mt = meta[row];
    const B* src = (is_q ? q : k) + base_at;
    v0 = float(src[lane]); v1 = float(src[lane + 32]); v2 = float(src[lane + 64]); v3 = float(src[lane + 96]);
    const float total =
        ((wave_sum32(v0 * v0) + wave_sum32(v1 * v1)) + wave_sum32(v2 * v2)) + wave_sum32(v3 * v3);
    const float inv_rms = rsqrtf(total / kHeadDim + eps), qks = is_q ? qk_scale : 1.f;
    v0 = (v0 * inv_rms) * qks; v1 = (v1 * inv_rms) * qks; v2 = (v2 * inv_rms) * qks; v3 = (v3 * inv_rms) * qks;
    if (inv) {
        const float f0 = static_cast<float>(mt.x) * inv[lane], f1 = static_cast<float>(mt.x) * inv[lane + 32];
        const float c0 = cosf(f0), sn0 = sinf(f0), c1 = cosf(f1), sn1 = sinf(f1);
        const float o0 = v0 * c0 - v2 * sn0, o2 = v2 * c0 + v0 * sn0;
        const float o1 = v1 * c1 - v3 * sn1, o3 = v3 * c1 + v1 * sn1;
        v0 = o0; v1 = o1; v2 = o2; v3 = o3;
    }
}

extern "C" __global__ void __launch_bounds__(kHeadDim) tf_mg_qk_kv(QkKvArgs a) {
    const int lane = threadIdx.x & 31;
    if (blockIdx.x * 4 + (threadIdx.x >> 5) >= a.rows * (32 + kKvHeads)) return;
    int row, h; bool is_q; long long base_at; int2 mt; float v0, v1, v2, v3;
    qk_head_w32(a.q, a.k, a.meta, a.inv, a.qk_scale, a.eps, a.rows, row, h, is_q, base_at, mt, v0, v1, v2, v3);
    if (is_q) {
        B* dst = a.q_out + base_at;
        dst[lane] = B(v0); dst[lane + 32] = B(v1); dst[lane + 64] = B(v2); dst[lane + 96] = B(v3);
        return;
    }
    int page = mt.x >> 6;
    if (a.wrap > 0) page %= a.wrap;
    const unsigned pg = a.tables[static_cast<long long>(mt.y) * a.table_ld + page];
    const long long base = (static_cast<long long>(h) * a.count + pg) * (64 * kHeadDim);
    const int slot = mt.x & 63;
    a.kpool[base + kv_k_at(slot, lane)] = B(v0); a.kpool[base + kv_k_at(slot, lane + 32)] = B(v1);
    a.kpool[base + kv_k_at(slot, lane + 64)] = B(v2); a.kpool[base + kv_k_at(slot, lane + 96)] = B(v3);
    const B* vsrc = a.v + base_at;
    a.vpool[base + kv_v_at(slot, lane)] = vsrc[lane]; a.vpool[base + kv_v_at(slot, lane + 32)] = vsrc[lane + 32];
    a.vpool[base + kv_v_at(slot, lane + 64)] = vsrc[lane + 64]; a.vpool[base + kv_v_at(slot, lane + 96)] = vsrc[lane + 96];
}

// The head's tanh softcap in place: cap * tanh(x / cap).
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_softcap(B* x, long long n, float cap) {
    const long long i = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (i < n) x[i] = B(cap * tanhf(float(x[i]) / cap));
}

// Orthonormal 128-point Sylvester Walsh-Hadamard transform in one 32-lane subgroup (0 LDS, 0 barriers).
__device__ __forceinline__ void fwht128_w32(float& v0, float& v1, float& v2, float& v3, int lane) {
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const bool hi = (lane & step) != 0;
        const float y0 = __shfl_xor(v0, step, 32), y1 = __shfl_xor(v1, step, 32);
        const float y2 = __shfl_xor(v2, step, 32), y3 = __shfl_xor(v3, step, 32);
        v0 = hi ? (y0 - v0) : (v0 + y0);
        v1 = hi ? (y1 - v1) : (v1 + y1);
        v2 = hi ? (y2 - v2) : (v2 + y2);
        v3 = hi ? (y3 - v3) : (v3 + y3);
    }
    { const float a0 = v0, a1 = v1, a2 = v2, a3 = v3; v0 = a0 + a1; v1 = a0 - a1; v2 = a2 + a3; v3 = a2 - a3; }
    { const float a0 = v0, a1 = v1, a2 = v2, a3 = v3; v0 = a0 + a2; v2 = a0 - a2; v1 = a1 + a3; v3 = a1 - a3; }
    v0 *= 0.08838834764831844f;
    v1 *= 0.08838834764831844f;
    v2 *= 0.08838834764831844f;
    v3 *= 0.08838834764831844f;
}

__device__ __forceinline__ int8_t quant_i8(float v, float inv) {
    return static_cast<int8_t>(static_cast<int>(rintf(fminf(fmaxf(v * inv, -127.f), 127.f))));
}

// tf_mg_qk + WHT-128 + INT8 K/V pages; grid (ceil(rows * 34 / 4)), 128t (4 heads/block, 0 LDS, 0 barriers).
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
    int rows;
};

extern "C" __global__ void __launch_bounds__(kHeadDim) tf_mg_qk_kv_i8_wht(QkKvI8Args a) {
    const int lane = threadIdx.x & 31;
    if (blockIdx.x * 4 + (threadIdx.x >> 5) >= a.rows * (32 + kKvHeads)) return;
    int row, h; bool is_q; long long base_at; int2 mt; float v0, v1, v2, v3;
    qk_head_w32(a.q, a.k, a.meta, a.inv, a.qk_scale, a.eps, a.rows, row, h, is_q, base_at, mt, v0, v1, v2, v3);
    fwht128_w32(v0, v1, v2, v3, lane);
    if (is_q) {
        B* dst = a.q_out + base_at;
        dst[lane] = B(v0); dst[lane + 32] = B(v1); dst[lane + 64] = B(v2); dst[lane + 96] = B(v3);
        return;
    }
    int page = mt.x >> 6;
    if (a.wrap > 0) page %= a.wrap;
    const unsigned pg = a.tables[static_cast<long long>(mt.y) * a.table_ld + page];
    const long long base = (static_cast<long long>(h) * a.count + pg) * (64 * kHeadDim);
    const int slot = mt.x & 63;

    const float kamax = wave_max32(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    const float kinv = kamax > 0.f ? 127.f / kamax : 0.f;
    a.kpool[base + kv_k_at(slot, lane)] = quant_i8(v0, kinv);
    a.kpool[base + kv_k_at(slot, lane + 32)] = quant_i8(v1, kinv);
    a.kpool[base + kv_k_at(slot, lane + 64)] = quant_i8(v2, kinv);
    a.kpool[base + kv_k_at(slot, lane + 96)] = quant_i8(v3, kinv);
    if (lane == 0) a.kscale[base / kHeadDim + slot] = kamax / 127.f;

    const B* vsrc = a.v + base_at;
    float w0 = float(vsrc[lane]), w1 = float(vsrc[lane + 32]), w2 = float(vsrc[lane + 64]), w3 = float(vsrc[lane + 96]);
    fwht128_w32(w0, w1, w2, w3, lane);
    const float vamax = wave_max32(fmaxf(fmaxf(fabsf(w0), fabsf(w1)), fmaxf(fabsf(w2), fabsf(w3))));
    const float vinv = vamax > 0.f ? 127.f / vamax : 0.f;
    a.vpool[base + kv_v_at(slot, lane)] = quant_i8(w0, vinv);
    a.vpool[base + kv_v_at(slot, lane + 32)] = quant_i8(w1, vinv);
    a.vpool[base + kv_v_at(slot, lane + 64)] = quant_i8(w2, vinv);
    a.vpool[base + kv_v_at(slot, lane + 96)] = quant_i8(w3, vinv);
    if (lane == 0) a.vscale[base / kHeadDim + slot] = vamax / 127.f;
}

extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_snap_copy(uint8_t* stage, mg_text::SnapCopyBatch b) {
    mg_text::snap_copy_block(stage, b);
}

// Max |e2m1(nibble) * e4m3(scale)| over one 16-weight NVFP4 group (8 packed code bytes + 1 E4M3 scale byte).
__device__ __forceinline__ float nvfp4_group_amax16(uint64_t c8, uint8_t sc_byte) {
    const float s = fabsf(e4m3(sc_byte));
    if (s == 0.f) return 0.f;
    const uint32_t lo = static_cast<uint32_t>(c8) & 0x77777777u;
    const uint32_t hi = static_cast<uint32_t>(c8 >> 32) & 0x77777777u;
    uint32_t m4 = 0u;
#pragma unroll
    for (int sh = 0; sh < 32; sh += 4) {
        m4 = max(m4, (lo >> sh) & 7u);
        m4 = max(m4, (hi >> sh) & 7u);
    }
    return m4 != 0u ? e2m1(m4) * s : 0.f;
}

// Per-column (mode 0: .col INT8, mode 1: .fp8_col power-of-two FP8 fold) or per-G=128 (mode 2: .g128) NVFP4 weight scales.
// mode 0/1: grid ((n + 7) / 8), block 256 (1 wave32 per column); mode 2: grid ((n * (k / 128) + 255) / 256), block 256.
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_col_scale(const uint8_t* __restrict__ codes,
                                                                       const uint8_t* __restrict__ scales,
                                                                       float* __restrict__ out,
                                                                       int n, int k, int mode) {
    const int k_g = k >> 4;
    const uint64_t* c64 = reinterpret_cast<const uint64_t*>(codes);
    if (mode == 2) {
        const int ng = k >> 7;
        const long long idx = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
        if (idx >= static_cast<long long>(n) * ng) return;
        const int col = static_cast<int>(idx % n);
        const int gi = static_cast<int>(idx / n);
        const long long row_g = static_cast<long long>(col) * k_g + gi * 8;
        float amax = 0.f;
#pragma unroll
        for (int gg = 0; gg < 8; ++gg) amax = fmaxf(amax, nvfp4_group_amax16(c64[row_g + gg], scales[row_g + gg]));
        out[idx] = amax > 0.f ? (amax / 127.0f) : 1.0f;
        return;
    }
    const int col = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (col >= n) return;
    const int lane = threadIdx.x & 31;
    const long long row_g = static_cast<long long>(col) * k_g;
    float amax = 0.f;
    for (int g = lane; g < k_g; g += 32) {
        amax = fmaxf(amax, nvfp4_group_amax16(c64[row_g + g], scales[row_g + g]));
    }
    amax = wave_max32(amax);
    if (lane == 0) {
        if (amax > 0.f) {
            if (mode == 1) {
                int exp = 0;
                const double mant = frexp(static_cast<double>(amax) / 448.0, &exp);
                const int p = (mant == 0.5) ? (exp - 1) : exp;
                out[col] = ldexpf(1.0f, p);
            } else {
                out[col] = amax / 127.0f;
            }
        } else {
            out[col] = 1.0f;
        }
    }
}

// Exact OCP E4M3FN -> BF16 widening (3 mantissa bits fit in BF16's 7 bits without rounding).
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_e4m3_to_bf16(const uint8_t* __restrict__ src,
                                                                          uint16_t* __restrict__ dst,
                                                                          long long n) {
    const long long i = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (i < n) dst[i] = static_cast<uint16_t>(__float_as_uint(e4m3(src[i])) >> 16);
}

#include "muse_glimmer/text_qk_row.hpp"
