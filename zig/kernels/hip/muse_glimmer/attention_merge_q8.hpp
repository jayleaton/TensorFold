// Fast wave32 attention chunk merges: 1-wave merge128 (0 LDS/barriers) and 2-wave merge256_q8 (1 barrier).
#pragma once

#include "muse_glimmer/attention_abi.hpp"

namespace mg_attn {

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

// One wave (32 lanes) merges one head (128 dims = 4 contiguous floats/lane), optional 0-LDS WHT-128 and sigmoid gate.
template <class F, bool WHT>
__device__ __forceinline__ void merge_head4(const float* part_o, const float* part_ml, const RowMeta* meta,
                                            const __bf16* gate, int g_ld, int window, int max_chunks, int row, int h,
                                            int lane, float (&v)[4]) {
    const int d0 = lane * 4;
    const int P = meta[row].pos;
    const int n = row_chunks(P, window) - (F::merge_drop_last ? 1 : 0);
    const long long slot = (static_cast<long long>(row) * kHeads + h) * max_chunks;
    v[0] = 0.f;
    v[1] = 0.f;
    v[2] = 0.f;
    v[3] = 0.f;
    if (n == 1 && part_ml[slot * 2] > -INFINITY) {
        const float4 po = *reinterpret_cast<const float4*>(part_o + slot * kD + d0);
        const float l = part_ml[slot * 2 + 1];
        v[0] = po.x / l;
        v[1] = po.y / l;
        v[2] = po.z / l;
        v[3] = po.w / l;
    } else {
        float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
        for (int j = 0; j < n; j += 4) m0 = fmaxf(m0, part_ml[(slot + j) * 2]);
        for (int j = 1; j < n; j += 4) m1 = fmaxf(m1, part_ml[(slot + j) * 2]);
        for (int j = 2; j < n; j += 4) m2 = fmaxf(m2, part_ml[(slot + j) * 2]);
        for (int j = 3; j < n; j += 4) m3 = fmaxf(m3, part_ml[(slot + j) * 2]);
        const float M = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
        float L[4] = {0.f, 0.f, 0.f, 0.f};
        float O0[4] = {0.f, 0.f, 0.f, 0.f}, O1[4] = {0.f, 0.f, 0.f, 0.f};
        float O2[4] = {0.f, 0.f, 0.f, 0.f}, O3[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int gq = 0; gq < 4; ++gq) {
            for (int j = gq; j < n; j += 4) {
                const float e = __builtin_amdgcn_exp2f(part_ml[(slot + j) * 2] - M);
                L[gq] = fmaf(part_ml[(slot + j) * 2 + 1], e, L[gq]);
                const float4 po = *reinterpret_cast<const float4*>(part_o + (slot + j) * kD + d0);
                O0[gq] = fmaf(po.x, e, O0[gq]);
                O1[gq] = fmaf(po.y, e, O1[gq]);
                O2[gq] = fmaf(po.z, e, O2[gq]);
                O3[gq] = fmaf(po.w, e, O3[gq]);
            }
        }
        const float lt = ((L[0] + L[1]) + L[2]) + L[3];
        v[0] = (((O0[0] + O0[1]) + O0[2]) + O0[3]) / lt;
        v[1] = (((O1[0] + O1[1]) + O1[2]) + O1[3]) / lt;
        v[2] = (((O2[0] + O2[1]) + O2[2]) + O2[3]) / lt;
        v[3] = (((O3[0] + O3[1]) + O3[2]) + O3[3]) / lt;
    }
    if constexpr (WHT) {
        {
            const float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
            v[0] = a0 + a1;
            v[1] = a0 - a1;
            v[2] = a2 + a3;
            v[3] = a2 - a3;
        }
        {
            const float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
            v[0] = a0 + a2;
            v[2] = a0 - a2;
            v[1] = a1 + a3;
            v[3] = a1 - a3;
        }
#pragma unroll
        for (int msk = 1; msk < 32; msk <<= 1) {
            const bool hi = (lane & msk) != 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float y = __shfl_xor(v[k], msk, 32);
                v[k] = hi ? (y - v[k]) : (v[k] + y);
            }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] *= 0.08838834764831844f;
    }
    if (gate) {
        const uint2 gv = *reinterpret_cast<const uint2*>(gate + static_cast<long long>(row) * g_ld + h * kD + d0);
        const uint16_t* g16 = reinterpret_cast<const uint16_t*>(&gv);
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] *= 1.f / (1.f + __expf(-bf16_bits_to_f32(g16[k])));
    }
}

// grid (32 heads, rows), 32 threads (1 wave/head): bit-exact chunk merge, 0 LDS and 0 barriers even with WHT.
template <class F, bool WHT = false>
__device__ __forceinline__ void merge128(const MergeArgs& a) {
    const int h = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    float v[4];
    merge_head4<F, WHT>(a.part_o, a.part_ml, a.meta, a.gate, a.g_ld, a.window, a.max_chunks, row, h, lane, v);
    __bf16 ov[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) ov[k] = static_cast<__bf16>(v[k]);
    *reinterpret_cast<uint2*>(a.out + static_cast<long long>(row) * a.o_ld + h * kD + lane * 4) =
        *reinterpret_cast<const uint2*>(ov);
}

// grid (16 blocks of 2 heads, rows [+1 pad]), 64 threads (2 waves): bit-exact merge + 0-LDS WHT + per-256-K E4M3 quant.
template <class F, bool WHT = false>
__device__ __forceinline__ void merge256_q8(const MergeQ8Args& a) {
    const int blk = blockIdx.x, row = blockIdx.y;
    if (row >= a.rows) return;
    const int hl = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = blk * 2 + hl, d0 = lane * 4;
    float v[4];
    merge_head4<F, WHT>(a.part_o, a.part_ml, a.meta, a.gate, a.g_ld, a.window, a.max_chunks, row, h, lane, v);
    __shared__ float smax[2];
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    if (lane == 0) smax[hl] = amax;
    __syncthreads();
    const float m = fmaxf(smax[0], smax[1]);
    const float s = m > 0.f ? m / 448.f : 1.f;
    const float inv_s = 1.f / s;
    if (threadIdx.x == 0) a.xsc[static_cast<long long>(blk) * a.rows + row] = s;
    unsigned p = __builtin_amdgcn_cvt_pk_fp8_f32(v[0] * inv_s, v[1] * inv_s, 0, false);
    p = __builtin_amdgcn_cvt_pk_fp8_f32(v[2] * inv_s, v[3] * inv_s, p, true);
    *reinterpret_cast<uint32_t*>(a.xq + static_cast<long long>(row) * (kHeads * kD) + blk * 256 + hl * kD + d0) = p;
}

}  // namespace mg_attn
