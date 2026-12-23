// Fused attention chunk merge + per-256-K E4M3 quantization for Muse Glimmer o_proj (gfx12).
#pragma once

#include "muse_glimmer/attention_abi.hpp"

namespace mg_attn {

// grid (16 blocks of 2 heads, rows), 256 threads: fused merge128 + per-256-K E4M3 quantization for o_proj.
template <class F, bool WHT = false>
__device__ __forceinline__ void merge256_q8(const MergeQ8Args& a) {
    const int blk = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    const int hl = tid >> 7, d = tid & 127, h = blk * 2 + hl;
    const int P = a.meta[row].pos;
    const int n = row_chunks(P, a.window) - (F::merge_drop_last ? 1 : 0);
    const long long slot = (static_cast<long long>(row) * kHeads + h) * a.max_chunks;
    float v = 0.f;
    if (n == 1 && a.part_ml[slot * 2] > -INFINITY) {
        v = a.part_o[slot * kD + d] / a.part_ml[slot * 2 + 1];
    } else {
        float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
        for (int j = 0; j < n; j += 4) m0 = fmaxf(m0, a.part_ml[(slot + j) * 2]);
        for (int j = 1; j < n; j += 4) m1 = fmaxf(m1, a.part_ml[(slot + j) * 2]);
        for (int j = 2; j < n; j += 4) m2 = fmaxf(m2, a.part_ml[(slot + j) * 2]);
        for (int j = 3; j < n; j += 4) m3 = fmaxf(m3, a.part_ml[(slot + j) * 2]);
        const float M = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
        float L[4] = {0.f, 0.f, 0.f, 0.f}, O[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int gq = 0; gq < 4; ++gq) {
            for (int j = gq; j < n; j += 4) {
                const float e = __builtin_amdgcn_exp2f(a.part_ml[(slot + j) * 2] - M);
                L[gq] = fmaf(a.part_ml[(slot + j) * 2 + 1], e, L[gq]);
                O[gq] = fmaf(a.part_o[(slot + j) * kD + d], e, O[gq]);
            }
        }
        v = (((O[0] + O[1]) + O[2]) + O[3]) / (((L[0] + L[1]) + L[2]) + L[3]);
    }
    if constexpr (WHT) {
        __shared__ float so[2][kD];
#pragma unroll
        for (int step = 1; step < 32; step <<= 1) {
            const float y = __shfl_xor(v, step, 32);
            v = (d & step) ? (y - v) : (v + y);
        }
        so[hl][d] = v;
        __syncthreads();
        {
            const float y = so[hl][d ^ 32];
            v = (d & 32) ? (y - v) : (v + y);
        }
        __syncthreads();
        so[hl][d] = v;
        __syncthreads();
        {
            const float y = so[hl][d ^ 64];
            v = (d & 64) ? (y - v) : (v + y);
        }
        v *= 0.08838834764831844f;
    }
    if (a.gate) v *= 1.f / (1.f + __expf(-static_cast<float>(a.gate[static_cast<long long>(row) * a.g_ld + h * kD + d])));
    __shared__ float smax[8];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    if ((tid & 31) == 0) smax[tid >> 5] = amax;
    __syncthreads();
    float m = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) m = fmaxf(m, smax[w]);
    const float s = m > 0.f ? m / 448.f : 1.f;
    const float inv_s = 1.f / s;
    if (tid == 0) a.xsc[static_cast<long long>(blk) * gridDim.y + row] = s;
    a.xq[static_cast<long long>(row) * (kHeads * kD) + blk * 256 + tid] =
        static_cast<uint8_t>(__builtin_amdgcn_cvt_pk_fp8_f32(v * inv_s, 0.f, 0, false) & 0xffu);
}

}  // namespace mg_attn
