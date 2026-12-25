// 3-stage cp.async BF16 mma.m16n8k16 Split-K GEMM for Muse Glimmer DFlash-2 candidate_selector.hidden_projection.
#pragma once

#include <cuda_bf16.h>
#include <stddef.h>
#include <stdint.h>

#include "muse_glimmer_draft.cuh"

namespace tf_mg_draft {

constexpr int BF16_BM = 64, BF16_BN = 64, BF16_BK = 64, BF16_STAGES = 3, BF16_THREADS = 128;
constexpr int BF16_SMEM = BF16_STAGES * (BF16_BM * BF16_BK + BF16_BN * BF16_BK) * 2;  // 49152 B

__device__ __forceinline__ int swz8(int row, int c) { return c ^ (row & 7); }

__device__ __forceinline__ void cp_async16_z(uint32_t dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

// Grid (ceil(M/64), ceil(N/64), splits): FP32 partials[split_id, M, N], or direct BF16 out when splits == 1.
__device__ __forceinline__ void bf16_mm_sk(const bf16* __restrict__ X, const bf16* __restrict__ W,
                                           float* __restrict__ partials, bf16* __restrict__ out, int M, int N, int K,
                                           int splits) {
    extern __shared__ __align__(16) unsigned char smem[];
    constexpr int STAGE_BYTES = (BF16_BM * BF16_BK + BF16_BN * BF16_BK) * 2;
    constexpr int A_BYTES = BF16_BM * BF16_BK * 2;
    const int m0 = blockIdx.x * BF16_BM, n0 = blockIdx.y * BF16_BN, split_id = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1, g = lane >> 2, t = lane & 3;
    const int steps = K / BF16_BK;
    const int step_beg = (split_id * steps) / splits;
    const int step_end = ((split_id + 1) * steps) / splits;
    const int nsteps = step_end - step_beg;
    const uint32_t sbase = smem_of(smem);

    auto issue = [&](int s, int k_step) {
        const uint32_t sa = sbase + s * STAGE_BYTES;
        const uint32_t sb = sa + A_BYTES;
        const int k_off = k_step * BF16_BK;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = u * BF16_THREADS + tid;
            const int r = idx >> 3, c = idx & 7;
            const int sw = swz8(r, c);
            const int mr = m0 + r;
            const int mr_c = mr < M ? mr : (M - 1);
            cp_async16_z(sa + (r * 8 + sw) * 16, X + static_cast<size_t>(mr_c) * K + k_off + c * 8, mr < M ? 16 : 0);
            const int nc = n0 + r;
            const int nc_c = nc < N ? nc : (N - 1);
            cp_async16_z(sb + (r * 8 + sw) * 16, W + static_cast<size_t>(nc_c) * K + k_off + c * 8, nc < N ? 16 : 0);
        }
    };

#pragma unroll
    for (int s = 0; s < BF16_STAGES - 1; ++s) {
        if (s < nsteps) issue(s, step_beg + s);
        cp_async_commit();
    }

    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    for (int step = 0; step < nsteps; ++step) {
        cp_async_wait<BF16_STAGES - 2>();
        __syncthreads();
        const int s = step % BF16_STAGES;
        const uint32_t sa = sbase + s * STAGE_BYTES;
        const uint32_t sb = sa + A_BYTES;
#pragma unroll
        for (int k = 0; k < BF16_BK / 16; ++k) {
            uint32_t a[2][4], b[4][2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int r = wm * 32 + i * 16 + (lane & 15);
                qmm_frag::ldmatrix4(a[i], sa + (r * 8 + swz8(r, 2 * k + (lane >> 4))) * 16);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int nr = wn * 32 + j * 8 + (lane & 7);
                qmm_frag::ldmatrix2(b[j], sb + (nr * 8 + swz8(nr, 2 * k + ((lane >> 3) & 1))) * 16);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) mma(acc[i][j], a[i], b[j][0], b[j][1]);
        }
        const int next = step + BF16_STAGES - 1;
        if (next < nsteps) issue(next % BF16_STAGES, step_beg + next);
        cp_async_commit();
    }
    cp_async_wait<0>();

    if (splits == 1 && out != nullptr) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r0 = m0 + wm * 32 + i * 16 + g, r1 = r0 + 8;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = n0 + wn * 32 + j * 8 + t * 2;
                if (c < N) {
                    if (r0 < M)
                        *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(r0) * N + c) =
                            __floats2bfloat162_rn(acc[i][j][0], acc[i][j][1]);
                    if (r1 < M)
                        *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(r1) * N + c) =
                            __floats2bfloat162_rn(acc[i][j][2], acc[i][j][3]);
                }
            }
        }
    } else {
        float* dst = partials + static_cast<size_t>(split_id) * M * N;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r0 = m0 + wm * 32 + i * 16 + g, r1 = r0 + 8;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = n0 + wn * 32 + j * 8 + t * 2;
                if (c < N) {
                    if (r0 < M)
                        *reinterpret_cast<float2*>(dst + static_cast<size_t>(r0) * N + c) =
                            make_float2(acc[i][j][0], acc[i][j][1]);
                    if (r1 < M)
                        *reinterpret_cast<float2*>(dst + static_cast<size_t>(r1) * N + c) =
                            make_float2(acc[i][j][2], acc[i][j][3]);
                }
            }
        }
    }
}

// Deterministic ascending-split reduction for bf16_mm_sk partials [splits, M, N] -> out [M, N] bf16.
__device__ __forceinline__ void bf16_sk_fixup(const float* __restrict__ partials, bf16* __restrict__ out, int M, int N,
                                              int splits) {
    const int pairs = (M * N) / 2;
    const int tid = blockIdx.x * 256 + threadIdx.x;
    if (tid >= pairs) return;
    const size_t stride = static_cast<size_t>(M) * N;
    const float* base = partials + static_cast<size_t>(tid) * 2;
    float s0 = 0.0f, s1 = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float2 v = *reinterpret_cast<const float2*>(base + s * stride);
        s0 += v.x;
        s1 += v.y;
    }
    *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(tid) * 2) = __floats2bfloat162_rn(s0, s1);
}

}  // namespace tf_mg_draft
