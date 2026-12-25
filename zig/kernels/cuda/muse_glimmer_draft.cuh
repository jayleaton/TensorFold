// Muse Glimmer 1.5's DFlash-2 drafter: tf_rcd_attn_part's partials from bf16 mma, tf_fn_df2_topk16_part's by a bound.
#pragma once

#include <cuda_bf16.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "common/qmm_frag.cuh"
#include "common/vec.cuh"

namespace tf_mg_draft {

using bf16 = __nv_bfloat16;

// A stream: its layer ring (K, then V a ring further), its block's first position, its lowest visible one, its window.
struct Segment {
    unsigned long long ring;
    int anchor, from, span, rows;
};

// The planted controls' faults: window a key low, block rows hidden, ties to higher id, sender stuck at anchor.
enum Fault { NONE, FLOOR, NO_BLOCK, TIES, WRONG_SENDER };

// 16 block rows of 4 query heads on one 128-key chunk; K, then V in its place; Q, then the weights in its place.
constexpr int D = 128, BLOCK = 16, CHUNK = 128, GROUP = 4, THREADS = 256;
constexpr int KV_BYTES = CHUNK * D * 2, Q_BYTES = GROUP * BLOCK * D * 2, TOP_BYTES = GROUP * BLOCK * 2 * 4;
constexpr int SMEM = KV_BYTES + Q_BYTES + TOP_BYTES;

__device__ __forceinline__ int swz(int row, int chunk) { return chunk ^ (row & 15); }
__device__ __forceinline__ int swz8(int row, int chunk) { return chunk ^ (row & 7); }

__device__ __forceinline__ void cp_async16_z(uint32_t dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldmatrix2_trans(uint32_t& b0, uint32_t& b1, uint32_t p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(p));
}
__device__ __forceinline__ uint32_t smem_of(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

// Grid (kv_heads, streams, cap): PM a chunk's max score, PL its weights' sum, PO their fp32 value sums.
template <int FAULT = NONE>
__device__ __forceinline__ void attn_part(const bf16* __restrict__ Q, const Segment* __restrict__ segs,
                                          float* __restrict__ PM, float* __restrict__ PL, float* __restrict__ PO,
                                          int kv_heads, int cap, float scale) {
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned char* kv = smem;
    unsigned char* qp = smem + KV_BYTES;
    float* tops = reinterpret_cast<float*>(qp + Q_BYTES);
    const int hk = blockIdx.x, s = blockIdx.y, z = blockIdx.z, tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5, h = warp >> 1, half = warp & 1, g = lane >> 2, t = lane & 3;
    const int heads = kv_heads * GROUP;
    const Segment sg = segs[s];
    const int end = sg.anchor + (FAULT == NO_BLOCK ? 0 : BLOCK);
    auto low = [&](int r) { return max(max(sg.anchor + r + (FAULT == FLOOR ? 0 : 1) - sg.span, sg.from), 0); };
    auto slot = [&](int head, int r) { return (((size_t)s * heads + hk * GROUP + head) * BLOCK + r) * cap + z; };
    const int base = (low(0) / CHUNK + z) * CHUNK, k0 = max(low(0), base), k1 = min(end, base + CHUNK);
    if (k0 >= k1) {
        if (tid < GROUP * BLOCK) {
            PM[slot(tid / BLOCK, tid % BLOCK)] = -INFINITY;
            PL[slot(tid / BLOCK, tid % BLOCK)] = 0.0f;
        }
        return;
    }
    const uint4* ring = reinterpret_cast<const uint4*>(sg.ring);
    auto load = [&](size_t plane) {
        for (int i = tid; i < CHUNK * 16; i += THREADS) {
            const int key = base + i / 16, c = i % 16;
            const bool live = key >= k0 && key < k1;
            const size_t at = plane + ((size_t)(live ? key % sg.rows : 0) * kv_heads + hk) * 16 + c;
            reinterpret_cast<uint4*>(kv)[(key - base) * 16 + swz(key - base, c)] = live ? ring[at] : make_uint4(0, 0, 0, 0);
        }
    };
    load(0);
    for (int i = tid; i < GROUP * BLOCK * 16; i += THREADS) {
        const int row = i / 16, c = i % 16;
        reinterpret_cast<uint4*>(qp)[row * 16 + swz(row, c)] =
            reinterpret_cast<const uint4*>(Q)[(((size_t)s * BLOCK + row % BLOCK) * heads + hk * GROUP + row / BLOCK) * 16 + c];
    }
    __syncthreads();
    // scores: a warp takes one head's 16 rows on 64 of the keys
    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[j][e] = 0.0f;
    const int arow = h * BLOCK + (lane & 15);
#pragma unroll
    for (int k = 0; k < D / 16; ++k) {
        uint32_t a[4];
        qmm_frag::ldmatrix4(a, smem_of(qp + (arow * 16 + swz(arow, k * 2 + (lane >> 4))) * 16));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int key = half * 64 + j * 8 + (lane & 7);
            uint32_t b[2];
            qmm_frag::ldmatrix2(b, smem_of(kv + (key * 16 + swz(key, k * 2 + ((lane >> 3) & 1))) * 16));
            mma(acc[j], a, b[0], b[1]);
        }
    }
    float top[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int lo = low(g + u * 8);
        float m = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int key = base + half * 64 + j * 8 + t * 2 + e;
                float& v = acc[j][2 * u + e];
                v = key >= lo && key < end ? v * scale : -INFINITY;
                m = fmaxf(m, v);
            }
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        top[u] = m;
        if (t == 0) tops[((h * BLOCK + g + u * 8) * 2) + half] = m;
    }
    __syncthreads();
    // weights over the keys in Q's place, V in K's
    float mass[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int row = h * BLOCK + g + u * 8;
        const float m = fmaxf(top[u], tops[row * 2 + (half ^ 1)]);
        top[u] = m;
        mass[u] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const bf16 w0 = __float2bfloat16_rn(m > -INFINITY ? expf(acc[j][2 * u] - m) : 0.0f);
            const bf16 w1 = __float2bfloat16_rn(m > -INFINITY ? expf(acc[j][2 * u + 1] - m) : 0.0f);
            mass[u] += __bfloat162float(w0) + __bfloat162float(w1);
            bf16* p = reinterpret_cast<bf16*>(qp + (row * 16 + swz(row, half * 8 + j)) * 16) + t * 2;
            p[0] = w0;
            p[1] = w1;
        }
        mass[u] += __shfl_xor_sync(0xffffffffu, mass[u], 1);
        mass[u] += __shfl_xor_sync(0xffffffffu, mass[u], 2);
    }
    load((size_t)sg.rows * kv_heads * 16);
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 2; ++u)
        if (t == 0) tops[(h * BLOCK + g + u * 8) * 2 + half] = mass[u];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[j][e] = 0.0f;
    // values: a warp takes one head's 16 rows on 64 of the dims
#pragma unroll
    for (int k = 0; k < CHUNK / 16; ++k) {
        uint32_t a[4];
        qmm_frag::ldmatrix4(a, smem_of(qp + (arow * 16 + swz(arow, k * 2 + (lane >> 4))) * 16));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int key = k * 16 + (lane & 15);
            uint32_t b0, b1;
            ldmatrix2_trans(b0, b1, smem_of(kv + (key * 16 + swz(key, half * 8 + j)) * 16));
            mma(acc[j], a, b0, b1);
        }
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int r = g + u * 8;
        const size_t at = slot(h, r);
        if (half == 0 && t == 0) {
            PM[at] = top[u];
            PL[at] = tops[(h * BLOCK + r) * 2] + tops[(h * BLOCK + r) * 2 + 1];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j)
            *reinterpret_cast<float2*>(PO + at * D + half * 64 + j * 8 + t * 2) = make_float2(acc[j][2 * u], acc[j][2 * u + 1]);
    }
}

// 64-key 2-stage cp.async single-pass online-softmax attention (SMEM1 = 41984 B, 2 blk/SM on sm_12x).
constexpr int CHUNK1 = 64, KV1_BYTES = CHUNK1 * D * 2, P1_BYTES = GROUP * BLOCK * CHUNK1 * 2;
constexpr int SMEM1 = 2 * KV1_BYTES + P1_BYTES + 2 * TOP_BYTES;

// Grid (kv_heads, streams, 1): single-pass pipelined cp.async block attention directly to O.
template <int FAULT = NONE>
__device__ __forceinline__ void attn_1pass(const bf16* __restrict__ Q, const Segment* __restrict__ segs,
                                           bf16* __restrict__ O, int kv_heads, float scale) {
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t sbase = smem_of(smem);
    const int hk = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5, h = warp >> 1, half = warp & 1, g = lane >> 2, t = lane & 3;
    const int heads = kv_heads * GROUP;
    const Segment sg = segs[s];
    const int end = sg.anchor + (FAULT == NO_BLOCK ? 0 : BLOCK);
    const int sg_rows = sg.rows;
    auto low = [&](int r) { return max(max(sg.anchor + r + (FAULT == FLOOR ? 0 : 1) - sg.span, sg.from), 0); };
    const int lo0 = low(0);
    const int lo_r[2] = {low(g), low(g + 8)};
    const int base0 = (lo0 / CHUNK1) * CHUNK1;
    const int n_tiles = (end > lo0) ? ((end - base0 + CHUNK1 - 1) / CHUNK1) : 0;

    // Load Q once into kv0 (16 KiB), then into per-warp register fragments qa[8][4].
    for (int i = tid; i < GROUP * BLOCK * 16; i += THREADS) {
        const int row = i >> 4, c = i & 15;
        reinterpret_cast<uint4*>(smem)[row * 16 + swz(row, c)] =
            reinterpret_cast<const uint4*>(Q)[(((size_t)s * BLOCK + (row & 15)) * heads + hk * GROUP + (row >> 4)) * 16 + c];
    }
    __syncthreads();
    const int arow = h * BLOCK + (lane & 15);
    uint32_t qa[D / 16][4];
#pragma unroll
    for (int k = 0; k < D / 16; ++k) {
        qmm_frag::ldmatrix4(qa[k], sbase + (arow * 16 + swz(arow, k * 2 + (lane >> 4))) * 16);
    }
    __syncthreads();

    float run_m[2] = {-INFINITY, -INFINITY};
    float run_l[2] = {0.0f, 0.0f};
    float out_acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) out_acc[j][e] = 0.0f;

    const uint4* ring = reinterpret_cast<const uint4*>(sg.ring);
    const size_t v_plane = (size_t)sg_rows * kv_heads * 16;
    auto issue_kv = [&](uint32_t dst_off, int tile_base, size_t plane) {
        const int k0 = max(lo0, tile_base), k1 = min(end, tile_base + CHUNK1);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = u * THREADS + tid;
            const int r = i >> 4, c = i & 15;
            const int key = tile_base + r;
            const bool live = key >= k0 && key < k1;
            const size_t at = plane + ((size_t)(live ? key % sg_rows : 0) * kv_heads + hk) * 16 + c;
            cp_async16_z(dst_off + (r * 16 + swz(r, c)) * 16, ring + at, live ? 16 : 0);
        }
        cp_async_commit();
    };

    float* tops = reinterpret_cast<float*>(smem + 2 * KV1_BYTES + P1_BYTES);
    if (n_tiles > 0) issue_kv(sbase, base0, 0);
    for (int ti = 0; ti < n_tiles; ++ti) {
        const int base = base0 + ti * CHUNK1;
        cp_async_wait<0>();
        __syncthreads();
        issue_kv(sbase + KV1_BYTES, base, v_plane);

        float acc[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[j][e] = 0.0f;
#pragma unroll
        for (int k = 0; k < D / 16; ++k) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int key = half * 32 + j * 8 + (lane & 7);
                uint32_t b[2];
                qmm_frag::ldmatrix2(b, sbase + (key * 16 + swz(key, k * 2 + ((lane >> 3) & 1))) * 16);
                mma(acc[j], qa[k], b[0], b[1]);
            }
        }
        float top[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            float m = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int key = base + half * 32 + j * 8 + t * 2 + e;
                    float& v = acc[j][2 * u + e];
                    v = key >= lo_r[u] && key < end ? v * scale : -INFINITY;
                    m = fmaxf(m, v);
                }
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            top[u] = m;
            if (t == 0) tops[(h * BLOCK + g + u * 8) * 2 + half] = m;
        }
        __syncthreads();

#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int row = h * BLOCK + g + u * 8;
            const float mc = fmaxf(top[u], tops[row * 2 + (half ^ 1)]);
            const float m_new = fmaxf(run_m[u], mc);
            const float alpha = (run_l[u] == 0.0f) ? 0.0f : expf(__fsub_rn(run_m[u], m_new));
            run_m[u] = m_new;
            run_l[u] = __fmul_rn(run_l[u], alpha);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                out_acc[j][2 * u] = __fmul_rn(out_acc[j][2 * u], alpha);
                out_acc[j][2 * u + 1] = __fmul_rn(out_acc[j][2 * u + 1], alpha);
            }
            float ms = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const bf16 w0 = __float2bfloat16_rn(m_new > -INFINITY ? expf(__fsub_rn(acc[j][2 * u], m_new)) : 0.0f);
                const bf16 w1 = __float2bfloat16_rn(m_new > -INFINITY ? expf(__fsub_rn(acc[j][2 * u + 1], m_new)) : 0.0f);
                ms += __bfloat162float(w0) + __bfloat162float(w1);
                bf16* p = reinterpret_cast<bf16*>(smem + 2 * KV1_BYTES + (row * 8 + swz8(row, half * 4 + j)) * 16) + t * 2;
                p[0] = w0;
                p[1] = w1;
            }
            ms += __shfl_xor_sync(0xffffffffu, ms, 1);
            ms += __shfl_xor_sync(0xffffffffu, ms, 2);
            if (t == 0) tops[128 + row * 2 + half] = ms;
        }
        cp_async_wait<0>();
        __syncthreads();
        if (ti + 1 < n_tiles) issue_kv(sbase, base + CHUNK1, 0);

#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int row = h * BLOCK + g + u * 8;
            run_l[u] = __fadd_rn(run_l[u], __fadd_rn(tops[128 + row * 2], tops[128 + row * 2 + 1]));
        }
#pragma unroll
        for (int k = 0; k < CHUNK1 / 16; ++k) {
            uint32_t a[4];
            qmm_frag::ldmatrix4(a, sbase + 2 * KV1_BYTES + (arow * 8 + swz8(arow, k * 2 + (lane >> 4))) * 16);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int key = k * 16 + (lane & 15);
                uint32_t b0, b1;
                ldmatrix2_trans(b0, b1, sbase + KV1_BYTES + (key * 16 + swz(key, half * 8 + j)) * 16);
                mma(out_acc[j], a, b0, b1);
            }
        }
    }

#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int r = g + u * 8;
        const float l = run_l[u];
        const size_t base_out = ((size_t)(s * BLOCK + r) * heads + (hk * GROUP + h)) * D + half * 64;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v0 = (l == 0.0f) ? 0.0f : __fdiv_rn(out_acc[j][2 * u], l);
            const float v1 = (l == 0.0f) ? 0.0f : __fdiv_rn(out_acc[j][2 * u + 1], l);
            *reinterpret_cast<__nv_bfloat162*>(O + base_out + j * 8 + t * 2) = __floats2bfloat162_rn(v0, v1);
        }
    }
}

constexpr int TOPK = 16, TOPK_CHUNKS = 16, TOPK_LOADS = 8;

struct TopkArgs {
    uint32_t rows, vocab, k, stride;
};

template <int FAULT = NONE>
__device__ __forceinline__ bool beats(float a, int i, float b, int j) {
    return a > b || (a == b && (FAULT == TIES ? i > j : i < j));
}

// tf_fn_df2_topk16_part's winners: 16 thread groups' maxima bound the 16th best; only tokens at the bound are ranked.
template <int FAULT = NONE>
__device__ __forceinline__ void topk_part(const uint16_t* __restrict__ logits, TopkArgs a, float* __restrict__ pv,
                                          int* __restrict__ pi, int* __restrict__ pbad) {
    __shared__ float hv[THREADS], gm[TOPK];
    __shared__ int hi[THREADS], count, bad;
    const int row = blockIdx.x, chunk = blockIdx.y, t = threadIdx.x;
    const int span = (a.vocab + TOPK_CHUNKS - 1) / TOPK_CHUNKS, lo = chunk * span, end = min((int)a.vocab, lo + span);
    const size_t at = ((size_t)row * TOPK_CHUNKS + chunk) * TOPK;
    const uint16_t* x = logits + (size_t)row * a.stride;
    const int first = lo & ~7;
    uint4 held[TOPK_LOADS];
    float best = -INFINITY;
    int nonfinite = 0;
    if (t == 0) count = bad = 0;
    auto value = [&](int j, int e) {
        const uint32_t w = (&held[j].x)[e >> 1];
        return (e & 1) ? w & 0xffff0000u : w << 16;
    };
#pragma unroll
    for (int j = 0; j < TOPK_LOADS; ++j) {
        const int tok = first + (j * THREADS + t) * 8;
        if (tok >= end) continue;
        held[j] = *reinterpret_cast<const uint4*>(x + tok);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (tok + e < lo || tok + e >= end) continue;
            const uint32_t v = value(j, e);
            nonfinite |= (v & 0x7f800000u) == 0x7f800000u;
            best = fmaxf(best, __uint_as_float(v));
        }
    }
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, d));
    if ((t & 15) == 0) gm[t >> 4] = best;
    __syncthreads();
    if (nonfinite) bad = 1;
    float bound = gm[t & 15];
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) bound = fminf(bound, __shfl_xor_sync(0xffffffffu, bound, d));
#pragma unroll
    for (int j = 0; j < TOPK_LOADS; ++j) {
        const int tok = first + (j * THREADS + t) * 8;
        if (tok >= end) continue;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float v = __uint_as_float(value(j, e));
            if (tok + e < lo || tok + e >= end || !(v >= bound)) continue;
            const int n = atomicAdd(&count, 1);
            if (n < THREADS) {
                hv[n] = v;
                hi[n] = tok + e;
            }
        }
    }
    __syncthreads();
    const int n = count;
    if (t == 0) pbad[row * TOPK_CHUNKS + chunk] = bad;
    if (bad) return;
    if (n <= THREADS) {
        if (t >= n) {
            if (t < TOPK) {
                pv[at + t] = -INFINITY;
                pi[at + t] = 0x7fffffff;
            }
            return;
        }
        int rank = 0;
        for (int i = 0; i < n; ++i) rank += beats<FAULT>(hv[i], hi[i], hv[t], hi[t]);
        if (rank < TOPK) {
            pv[at + rank] = hv[t];
            pi[at + rank] = hi[t];
        }
        return;
    }
    // ties past the list: the block takes its winners one at a time
    float last = INFINITY;
    int last_i = -1;
    for (int k = 0; k < TOPK; ++k) {
        float v = -INFINITY;
        int id = 0x7fffffff;
        for (int j = 0; j < TOPK_LOADS; ++j) {
            const int tok = first + (j * THREADS + t) * 8;
            for (int e = 0; e < 8 && tok < end; ++e) {
                if (tok + e < lo || tok + e >= end) continue;
                const float w = __uint_as_float(value(j, e));
                if (beats(last, last_i, w, tok + e) && beats(w, tok + e, v, id)) {
                    v = w;
                    id = tok + e;
                }
            }
        }
        hv[t] = v;
        hi[t] = id;
        __syncthreads();
        for (int d = THREADS / 2; d > 0; d >>= 1) {
            if (t < d && beats(hv[t + d], hi[t + d], hv[t], hi[t])) {
                hv[t] = hv[t + d];
                hi[t] = hi[t + d];
            }
            __syncthreads();
        }
        last = hv[0];
        last_i = hi[0];
        if (t == 0) {
            pv[at + k] = last;
            pi[at + k] = last_i;
        }
        __syncthreads();
    }
}

constexpr int SEL_RANK = 256;

// Grid (streams, depth), block 256: edges[((s*depth+d)*16+p)*16+c] = pred[ptok].hid[row].succ[ctok] (NAN if OOB).
template <int FAULT = NONE>
__device__ __forceinline__ void sel_edges(const int32_t* __restrict__ ids, const uint32_t* __restrict__ top_ids,
                                          const bf16* __restrict__ hid, const bf16* __restrict__ pred_cb,
                                          const bf16* __restrict__ succ_cb, float* __restrict__ edges, int depth,
                                          int block, int vocab) {
    __shared__ float sh_h[SEL_RANK];
    __shared__ float2 sh_p[TOPK][SEL_RANK / 2];
    __shared__ uint32_t sh_s[TOPK][SEL_RANK / 2 + 1];  // +1 uint32 pad eliminates 16-way bank conflicts
    __shared__ int sh_pbad[TOPK], sh_sbad[TOPK];

    const int s = blockIdx.x, d = blockIdx.y, tid = threadIdx.x;
    const int row = s * depth + d;
    const int p = tid >> 4;  // 0..15 (sender)
    const int c = tid & 15;  // 0..15 (candidate)

    sh_h[tid] = __bfloat162float(hid[(size_t)row * SEL_RANK + tid]);
    __syncthreads();

    const int p_active = (d == 0 || FAULT == WRONG_SENDER) ? 1 : TOPK;
    if (p < p_active) {
        const uint32_t ptok = (d == 0 || FAULT == WRONG_SENDER) ? static_cast<uint32_t>(ids[s * block])
                                                                : top_ids[(size_t)(row - 1) * TOPK + p];
        const bool ok = ptok < static_cast<uint32_t>(vocab);
        if (c == 0) sh_pbad[p] = ok ? 0 : 1;
        if (ok) {
            const uint4* pr = reinterpret_cast<const uint4*>(pred_cb + (size_t)ptok * SEL_RANK);
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int ch = u * TOPK + c;
                const uint4 v = pr[ch];
                float pf[8];
                tf_common::unpack8(v, pf);
                const int base = ch * 8;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    sh_p[p][ch * 4 + e] =
                        make_float2(pf[2 * e] * sh_h[base + 2 * e], pf[2 * e + 1] * sh_h[base + 2 * e + 1]);
                }
            }
        }
    }

    {
        const uint32_t ctok = top_ids[(size_t)row * TOPK + p];
        const bool ok = ctok < static_cast<uint32_t>(vocab);
        if (c == 0) sh_sbad[p] = ok ? 0 : 1;
        if (ok) {
            const uint4* sr = reinterpret_cast<const uint4*>(succ_cb + (size_t)ctok * SEL_RANK);
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int ch = u * TOPK + c;
                const uint4 v = sr[ch];
                sh_s[p][ch * 4 + 0] = v.x;
                sh_s[p][ch * 4 + 1] = v.y;
                sh_s[p][ch * 4 + 2] = v.z;
                sh_s[p][ch * 4 + 3] = v.w;
            }
        }
    }
    __syncthreads();

    const int p_idx = (d == 0 || FAULT == WRONG_SENDER) ? 0 : p;
    const size_t out_idx = ((size_t)row * TOPK + p) * TOPK + c;
    if (sh_pbad[p_idx] || sh_sbad[c]) {
        edges[out_idx] = NAN;
        return;
    }
    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 8
    for (int k = 0; k < SEL_RANK / 2; ++k) {
        const float2 a = sh_p[p_idx][k];
        const uint32_t b = sh_s[c][k];
        const float b0 = __uint_as_float(b << 16);
        const float b1 = __uint_as_float(b & 0xffff0000u);
        acc0 = fmaf(a.x, b0, acc0);
        acc1 = fmaf(a.y, b1, acc1);
    }
    edges[out_idx] = acc0 + acc1;
}

}  // namespace tf_mg_draft
