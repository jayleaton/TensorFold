// Single-chunk fused decode/verify + optional inverse WHT-128 + sigmoid(gate) + per-256-K E4M3 quantization.
#pragma once

#include "muse_glimmer/attention.hpp"

namespace mg_attn {

#if TF_DEVICE_WMMA_GFX12

// Single-chunk fused finalize + optional inverse WHT-128 + sigmoid(gate) + per-256-K E4M3 quantization.
// Bit-exact with store_partial + merge256_q8 when row_chunks == 1: 0 LDS, 0 barriers.
template <bool WHT>
__device__ __forceinline__ void store_q8_1chunk(const DecodeQ8Args& a, int row, int kvh, f32x8 (&o)[8], float m, float l) {
    const int lane = threadIdx.x & 31, c16 = lane & 15, hi = lane >> 4;
    l += swap16(l);
    if (m > -INFINITY) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) o[j][i] = o[j][i] / l;
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = f32x8{};
    }
    if constexpr (WHT) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const float x0 = o[j][i], x1 = o[j][i + 1];
                o[j][i] = x0 + x1;
                o[j][i + 1] = x0 - x1;
            }
#pragma unroll
            for (int i = 0; i < 8; i += 4) {
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const float x0 = o[j][i + k], x1 = o[j][i + k + 2];
                    o[j][i + k] = x0 + x1;
                    o[j][i + k + 2] = x0 - x1;
                }
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float x0 = o[j][k], x1 = o[j][k + 4];
                o[j][k] = x0 + x1;
                o[j][k + 4] = x0 - x1;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float y = swap16(o[j][i]);
                o[j][i] = hi ? (y - o[j][i]) : (o[j][i] + y);
            }
        }
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            const f32x8 x0 = o[j], x1 = o[j + 1];
            o[j] = x0 + x1;
            o[j + 1] = x0 - x1;
        }
#pragma unroll
        for (int j = 0; j < 8; j += 4) {
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const f32x8 x0 = o[j + k], x1 = o[j + k + 2];
                o[j + k] = x0 + x1;
                o[j + k + 2] = x0 - x1;
            }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const f32x8 x0 = o[k], x1 = o[k + 4];
            o[k] = x0 + x1;
            o[k + 4] = x0 - x1;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) o[j][i] *= 0.08838834764831844f;
    }
    const long long h = kvh * kG + c16;
    float amax = 0.f;
    if (a.gate) {
        const __bf16* gr = a.gate + static_cast<long long>(row) * a.g_ld + h * kD + 8 * hi;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const bf16x8 g = *reinterpret_cast<const bf16x8*>(gr + 16 * j);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                o[j][i] *= sigmoid(static_cast<float>(g[i]));
                amax = fmaxf(amax, fabsf(o[j][i]));
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(o[j][i]));
    }
    amax = fmaxf(amax, swap16(amax));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    const float s = amax > 0.f ? amax / 448.f : 1.f;
    const float inv_s = 1.f / s;
    const int blk = kvh * 8 + (c16 >> 1);
    if (hi == 0 && (c16 & 1) == 0) a.xsc[static_cast<long long>(blk) * a.rows + row] = s;
    uint8_t* xqr = a.xq + static_cast<long long>(row) * (kHeads * kD) + h * kD + 8 * hi;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        unsigned p0 = __builtin_amdgcn_cvt_pk_fp8_f32(o[j][0] * inv_s, o[j][1] * inv_s, 0, false);
        p0 = __builtin_amdgcn_cvt_pk_fp8_f32(o[j][2] * inv_s, o[j][3] * inv_s, p0, true);
        unsigned p1 = __builtin_amdgcn_cvt_pk_fp8_f32(o[j][4] * inv_s, o[j][5] * inv_s, 0, false);
        p1 = __builtin_amdgcn_cvt_pk_fp8_f32(o[j][6] * inv_s, o[j][7] * inv_s, p1, true);
        *reinterpret_cast<uint2*>(xqr + 16 * j) = uint2{p0, p1};
    }
}

// grid (1, 2, groups), 512 threads: single-chunk verify directly to E4M3 (xq, xsc), skipping part_o/part_ml and merge256_q8.
template <class F, CacheFmt C>
__device__ __forceinline__ void verify_q8(const DecodeQ8Args& a) {
    __shared__ u32x4 sK[1024];
    __shared__ u32x4 sS[C != CacheFmt::Bf16 ? 32 : 1];
    constexpr int W = kVerifyWaves;
    const int kvh = blockIdx.y, wave = threadIdx.x >> 5;
    const int2 g = a.groups[blockIdx.z];
    const RowMeta first = a.meta[g.x];
    const int glo = row_lo(first.pos, a.window);
    const int plast = a.meta[g.x + g.y - 1].pos;
    const bool live = wave < g.y;
    const int row = g.x + min(wave, g.y - 1);
    const int P = a.meta[row].pos, lo = row_lo(P, a.window), tl = last_tile<F>(P);
    const unsigned* table = a.tables + static_cast<long long>(first.seq) * a.table_ld;
    bf16x8 qf[8];
    load_q(a.q, a.q_ld, row, kvh, qf);
    f32x8 o[8];
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) o[jj] = f32x8{};
    float m = -INFINITY, l = 0.f;
    const int t0 = glo >> 6, t1 = plast >> 6;
    typename StageOf<C, W * 32>::type st;
    long long base = page_base(page_of(table, a.wrap, t0 * 64), a.count, kvh);
    fetch_tile<C>(st, a, base);
    for (int t = t0; t <= t1; ++t) {
        __syncthreads();
        stash_tile<C>(st, sK, sS);
        __syncthreads();
        const long long vbase = base;
        if (t < t1) {
            base = page_base(page_of(table, a.wrap, (t + 1) * 64), a.count, kvh);
            fetch_tile<C>(st, a, base);
        }
        const int k0 = t * 64;
        if (!live || k0 + 63 < lo || k0 > P || t > tl) continue;
        lds_tile<C, F>(a, qf, o, m, l, k0, lo, P, sK, vbase, sS);
    }
    if (live) store_q8_1chunk<C == CacheFmt::I8>(a, row, kvh, o, m, l);
}

#endif  // TF_DEVICE_WMMA_GFX12

}  // namespace mg_attn
