#pragma once

// Fused cross-CTA sandwich post_add_rms + E4M3 quantization tail for 52-CTA (N=6656) BLK256 NVFP4 FP8 WMMA.
// Reuses the GEMM kernel's dead LDS (100 bytes), uses zero-invalidate GFX12 agent-scope stores/loads, and matches
// tf_mg_post_add_rms_q8 bit-for-bit across M=1..48.

namespace tf {
namespace rocm {

struct Nv4Fp8PostQ8 {
    uint16_t* h;       // (m, 6656) bf16 residual stream, updated in place
    const float* pw;   // (6656) post-sublayer RMS weight
    const float* nw;   // (6656) next-sublayer RMS weight
    uint8_t* xq;       // (m, 6656) e4m3 output for next projection (disjoint from a.x)
    float* xsc;        // (m) f32 per-row scales for next projection (disjoint from a.xsc)
    uint32_t* ticket;  // [2] device counters, zero before launch and self-reset by the last tail CTA
    float peps;
    float neps;
};
static_assert(sizeof(Nv4Fp8PostQ8) == 56, "launches/nvfp4_fp8.zig mirrors this ABI");

#if TF_DEVICE_WMMA_GFX12

__device__ __forceinline__ uint32_t nv4f_pk_bf16(float a, float b) {
    uint32_t ua = __float_as_uint(a), ub = __float_as_uint(b);
    ua += 0x7fffu + ((ua >> 16) & 1u);
    ub += 0x7fffu + ((ub >> 16) & 1u);
    return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
}

template <int BLOCK_THREADS>
__device__ __forceinline__ void nv4f_post_add_q8_tail(const Nv4Fp8Args& a, const Nv4Fp8PostQ8* post, void* lds_scratch) {
    constexpr int kThreads = 256;
    constexpr int kHidden = 6656;
    constexpr int kP = kHidden / kThreads;  // 26
    static_assert(BLOCK_THREADS >= kThreads && kP % 2 == 0);

    const Nv4Fp8PostQ8& t = *post;
    const int tid = static_cast<int>(threadIdx.x);
    int* slot_lds = reinterpret_cast<int*>(lds_scratch);
    float* red0 = reinterpret_cast<float*>(lds_scratch) + 1;
    float* red1 = red0 + 8;
    float* red2 = red1 + 8;

    // Drain every wave's global stores to `o` out to L2 before CTA arrival increments `ticket[0]`.
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    nv4f_lds_sync();
    if (tid == 0) {
        slot_lds[0] = static_cast<int>(__hip_atomic_fetch_add(t.ticket, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT));
    }
    nv4f_lds_sync();
    const int slot = slot_lds[0];
    const int grid = static_cast<int>(gridDim.x);
    const int tails = a.m < grid ? a.m : grid;
    const int mine = slot - (grid - tails);
    if (mine < 0) return;

    if (tails > 1) {
        if (tid == 0) {
            while (__hip_atomic_load(t.ticket, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < static_cast<unsigned>(grid)) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
        nv4f_lds_sync();
    }

    const uint16_t* o = static_cast<const uint16_t*>(a.mem[0].out);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const bool active = (BLOCK_THREADS == kThreads) || (tid < kThreads);

    for (int r = mine; r < a.m; r += tails) {
        const long long base = static_cast<long long>(r) * kHidden;
        uint32_t ov[kP / 2];
        uint32_t hv[kP / 2];
        if (active) {
            float sq = 0.f;
#pragma unroll
            for (int j = 0; j < kP / 2; ++j) {
                const int i0 = tid + (2 * j) * kThreads;
                const int i1 = tid + (2 * j + 1) * kThreads;
                const uint16_t o0 = __hip_atomic_load(o + base + i0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                const uint16_t o1 = __hip_atomic_load(o + base + i1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                const uint32_t op = static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16);
                ov[j] = op;
                hv[j] = static_cast<uint32_t>(t.h[base + i0]) | (static_cast<uint32_t>(t.h[base + i1]) << 16);
                const float fa = nv4f_bf2f(static_cast<uint16_t>(op & 0xffffu));
                const float fb = nv4f_bf2f(static_cast<uint16_t>(op >> 16));
                sq += fa * fa;
                sq += fb * fb;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
            if (lane == 0) red0[wave] = sq;
        }
        nv4f_lds_sync();

        if (active) {
            float tot = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += red0[w];
            const float inv = rsqrtf(tot / static_cast<float>(kHidden) + t.peps);
            float sq2 = 0.f;
#pragma unroll
            for (int j = 0; j < kP / 2; ++j) {
                const int i0 = tid + (2 * j) * kThreads;
                const int i1 = tid + (2 * j + 1) * kThreads;
                const uint32_t rp = nv4f_pk_bf16(nv4f_bf2f(static_cast<uint16_t>(ov[j] & 0xffffu)) * inv * t.pw[i0],
                                                 nv4f_bf2f(static_cast<uint16_t>(ov[j] >> 16)) * inv * t.pw[i1]);
                const uint32_t vp = nv4f_pk_bf16(nv4f_bf2f(static_cast<uint16_t>(hv[j] & 0xffffu)) +
                                                     nv4f_bf2f(static_cast<uint16_t>(rp & 0xffffu)),
                                                 nv4f_bf2f(static_cast<uint16_t>(hv[j] >> 16)) +
                                                     nv4f_bf2f(static_cast<uint16_t>(rp >> 16)));
                t.h[base + i0] = static_cast<uint16_t>(vp & 0xffffu);
                t.h[base + i1] = static_cast<uint16_t>(vp >> 16);
                hv[j] = vp;
                const float v0 = nv4f_bf2f(static_cast<uint16_t>(vp & 0xffffu));
                const float v1 = nv4f_bf2f(static_cast<uint16_t>(vp >> 16));
                sq2 += v0 * v0;
                sq2 += v1 * v1;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq2 += __shfl_xor(sq2, off, 32);
            if (lane == 0) red1[wave] = sq2;
        }
        nv4f_lds_sync();

        if (active) {
            float tot2 = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot2 += red1[w];
            const float inv2 = rsqrtf(tot2 / static_cast<float>(kHidden) + t.neps);
            float amax = 0.f;
#pragma unroll
            for (int j = 0; j < kP / 2; ++j) {
                const int i0 = tid + (2 * j) * kThreads;
                const int i1 = tid + (2 * j + 1) * kThreads;
                const uint32_t xp = nv4f_pk_bf16(nv4f_bf2f(static_cast<uint16_t>(hv[j] & 0xffffu)) * inv2 * t.nw[i0],
                                                 nv4f_bf2f(static_cast<uint16_t>(hv[j] >> 16)) * inv2 * t.nw[i1]);
                ov[j] = xp;
                amax = fmaxf(amax, fabsf(nv4f_bf2f(static_cast<uint16_t>(xp & 0xffffu))));
                amax = fmaxf(amax, fabsf(nv4f_bf2f(static_cast<uint16_t>(xp >> 16))));
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
            if (lane == 0) red2[wave] = amax;
        }
        nv4f_lds_sync();

        if (active) {
            float mx = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) mx = fmaxf(mx, red2[w]);
            const float s = mx > 0.f ? mx / 448.f : 1.f;
            const float inv_s = 1.f / s;
            if (tid == 0) t.xsc[r] = s;
#pragma unroll
            for (int j = 0; j < kP / 2; ++j) {
                const int i0 = tid + (2 * j) * kThreads;
                const int i1 = tid + (2 * j + 1) * kThreads;
                const uint32_t qp = __builtin_amdgcn_cvt_pk_fp8_f32(
                    nv4f_bf2f(static_cast<uint16_t>(ov[j] & 0xffffu)) * inv_s,
                    nv4f_bf2f(static_cast<uint16_t>(ov[j] >> 16)) * inv_s, 0, false);
                t.xq[base + i0] = static_cast<uint8_t>(qp & 0xffu);
                t.xq[base + i1] = static_cast<uint8_t>((qp >> 8) & 0xffu);
            }
        }
        if (r + tails < a.m) nv4f_lds_sync();
    }

    if (tails == 1) {
        if (tid == 0) __hip_atomic_store(t.ticket, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else if (tid == 0 && __hip_atomic_fetch_add(t.ticket + 1, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT) ==
                               static_cast<unsigned>(tails - 1)) {
        __hip_atomic_store(t.ticket, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(t.ticket + 1, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}

#endif

}  // namespace rocm
}  // namespace tf
