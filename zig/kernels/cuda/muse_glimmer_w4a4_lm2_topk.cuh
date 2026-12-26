// Fused two-term W4A4 d16 lm_head + optional softcap + exact top-16 partial for DFlash-2 drafter (S=1, M<=16).
#pragma once

#include "muse_glimmer_w4a4_topk.cuh"

namespace tf_mg4 {

struct StageMem16LmKs2 {
    uint4 a[2][2][16][2];
    uint32_t sa[2][2][16];
    uint2 b[2][2][256];
    uint32_t sb[2][2][64];
};

struct Geo16LmKs2 {
    static constexpr int BM = 16, BN = 128, WM = 1, WN = 4, STAGES = 6, KS = 2, PAIR = 2;
    static constexpr int WARPS = 4, THREADS = 160, MT = 1, NT = 4, NB = 2;
    using Stage = StageMem16LmKs2;
    static constexpr int BYTES = sizeof(Stage), BAR = STAGES * BYTES;
    static_assert(BYTES == 11520 && BAR == 69120);
};

constexpr int TOPK16_TILE_LD = 136;
constexpr int TOPK16_TILE_BYTES = 16 * TOPK16_TILE_LD * 2;
struct TopkState16 {
    uint64_t mbar[16];
    uint16_t tv[16 * 16];
    uint32_t ti[16 * 16];
    uint16_t min_v[16];
    uint32_t min_i[16];
    float raw_th[16];
    uint8_t bad[16];
};
constexpr int TOPK16_LM2_SMEM = Geo16LmKs2::BAR + TOPK16_TILE_BYTES + static_cast<int>(sizeof(TopkState16));
static_assert(TOPK16_TILE_BYTES == 4352 && TOPK16_LM2_SMEM == 75312 && TOPK16_LM2_SMEM <= 101376);

// Scan 16 rows (2x8) of BF16 logits in tile[16][TOPK16_TILE_LD] and update TopkState16 top-16 winners (128 threads).
__device__ __noinline__ void topk_scan_16(TopkState16* ts, const uint16_t* tile, int m0, int n0, int M, int N,
                                          float cap, int tid) {
    const int rr = tid >> 4, k = tid & 15;
    const uint32_t hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const int col0 = n0 + k * 8;
#pragma unroll 1
    for (int sub = 0; sub < 2; ++sub) {
        const int r_loc = sub * 8 + rr, row = m0 + r_loc;
        if (row < M && ts->bad[r_loc] == 0u) {
            const float mv = bf16_u16_f32(ts->min_v[r_loc]);
            const uint32_t mi = ts->min_i[r_loc];
            const float rth = cap > 0.0f ? ts->raw_th[r_loc] : -INFINITY;
            bool hit = false, bad = false;
            uint8_t skip = 0u;
            const uint4 vec = *reinterpret_cast<const uint4*>(tile + r_loc * TOPK16_TILE_LD + k * 8);
            uint16_t bv8[8];
            *reinterpret_cast<uint4*>(bv8) = vec;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int col = col0 + e;
                if (col < N) {
                    uint16_t b = bv8[e];
                    if (cap > 0.0f) {
                        const float x = bf16_u16_f32(b);
                        if (x < rth) {
                            skip |= static_cast<uint8_t>(1u << e);
                            continue;
                        }
                        b = f32_bf16_u16(softcap_bf16(x, cap));
                        bv8[e] = b;
                    }
                    if ((b & 0x7f80u) == 0x7f80u) {
                        bad = true;
                    } else if (topk_beats(bf16_u16_f32(b), static_cast<uint32_t>(col), mv, mi)) {
                        hit = true;
                    } else {
                        skip |= static_cast<uint8_t>(1u << e);
                    }
                } else {
                    skip |= static_cast<uint8_t>(1u << e);
                }
            }
            if (__any_sync(hmask, bad)) {
                if (k == 0) ts->bad[r_loc] = 1u;
            } else if (__any_sync(hmask, hit)) {
                float cur_v = bf16_u16_f32(ts->tv[r_loc * 16 + k]);
                uint32_t cur_i = ts->ti[r_loc * 16 + k];
                uint8_t used = skip;
#pragma unroll 1
                for (int iter = 0; iter < 16; ++iter) {
                    float bv = -INFINITY;
                    uint32_t bi = 0x7fffffffu;
                    int le = -1;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (used & (1u << e)) continue;
                        const int col = col0 + e;
                        const float v = bf16_u16_f32(bv8[e]);
                        if (topk_beats(v, static_cast<uint32_t>(col), bv, bi)) {
                            bv = v;
                            bi = static_cast<uint32_t>(col);
                            le = e;
                        }
                    }
                    const uint32_t my_i = bi;
#pragma unroll
                    for (int d = 1; d < 16; d <<= 1) {
                        const float ov = __shfl_xor_sync(hmask, bv, d, 16);
                        const uint32_t oi = __shfl_xor_sync(hmask, bi, d, 16);
                        if (topk_beats(ov, oi, bv, bi)) {
                            bv = ov;
                            bi = oi;
                        }
                    }
                    const float min_v = __shfl_sync(hmask, cur_v, 15, 16);
                    const uint32_t min_i = __shfl_sync(hmask, cur_i, 15, 16);
                    if (bi == 0x7fffffffu || !topk_beats(bv, bi, min_v, min_i)) break;
                    const float prev_v = __shfl_up_sync(hmask, cur_v, 1, 16);
                    const uint32_t prev_i = __shfl_up_sync(hmask, cur_i, 1, 16);
                    const bool b_cur = topk_beats(bv, bi, cur_v, cur_i);
                    const bool b_prev = (k > 0) && topk_beats(bv, bi, prev_v, prev_i);
                    if (b_prev) {
                        cur_v = prev_v;
                        cur_i = prev_i;
                    } else if (b_cur) {
                        cur_v = bv;
                        cur_i = bi;
                    }
                    if (my_i == bi && le >= 0) used |= static_cast<uint8_t>(1u << le);
                }
                ts->tv[r_loc * 16 + k] = f32_bf16_u16(cur_v);
                ts->ti[r_loc * 16 + k] = cur_i;
                if (k == 15) {
                    ts->min_v[r_loc] = f32_bf16_u16(cur_v);
                    ts->min_i[r_loc] = cur_i;
                    if (cap > 0.0f && cur_v > -INFINITY) ts->raw_th[r_loc] = softcap_raw_thresh(cur_v, cap);
                }
            }
        }
    }
}

// Persistent-chunk two-term Geo16LmKs2 GEMM + optional softcap(cap > 0) + exact top-16 into chunk buffers (0 spills).
template <bool B1 = false>
__device__ __forceinline__ void gemm2_d16_topk16(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                                 const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                                 const uint8_t* __restrict__ ws, float alpha, float cap,
                                                 float* __restrict__ pv, int* __restrict__ pi, int* __restrict__ pbad,
                                                 int M, int N, int K, int n_chunks) {
    using G = Geo16LmKs2;
    constexpr int BM = G::BM, BN = G::BN, STAGES = G::STAGES, NT = G::NT, NB = G::NB, BYTES = G::BYTES;
    using Stage = typename G::Stage;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    Stage* st = reinterpret_cast<Stage*>(smem_raw);
    uint16_t* tile = reinterpret_cast<uint16_t*>(smem_raw + G::BAR);
    TopkState16* ts = reinterpret_cast<TopkState16*>(smem_raw + G::BAR + TOPK16_TILE_BYTES);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int rows_t = (M + BM - 1) / BM, rt_idx = blockIdx.x % rows_t, chunk = blockIdx.x / rows_t;
    const int m0 = rt_idx * BM, n_tiles = (N + BN - 1) / BN;
    const int tile_beg = (chunk * n_tiles) / n_chunks, tile_end = ((chunk + 1) * n_tiles) / n_chunks;
    const uint32_t base = shared_of(smem_raw);
    const uint32_t full = base + G::BAR + TOPK16_TILE_BYTES, empty = full + STAGES * 8;
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(full + s * 8, 1);
            mbar_init(empty + s * 8, G::WARPS);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (tid < 128) {
        ts->tv[tid] = 0xff80u;
        ts->tv[tid + 128] = 0xff80u;
        ts->ti[tid] = 0x7fffffffu;
        ts->ti[tid + 128] = 0x7fffffffu;
        if (tid < BM) {
            ts->min_v[tid] = 0xff80u;
            ts->min_i[tid] = 0x7fffffffu;
            ts->raw_th[tid] = -INFINITY;
            ts->bad[tid] = 0u;
        }
    }
    __syncthreads();
    tf_common::pdl_wait();
    const int KG = K / 64, nsteps = KG / 2, NBt = (N + 63) / 64;
    if (warp == G::WARPS) {
        constexpr int A_PIECES = 8, total_pieces = A_PIECES + 2 * NB;
        const int rt = m0 >> 7, rm = m0 & 127;
        const uint8_t* a_src = nullptr;
        uint32_t dst = 0, stride = 0, xfer = 0;
        uint64_t pol = 0;
        int bt = 0, sc = 0;
        if (lane < total_pieces) {
            if (lane < A_PIECES) {
                const bool is_sa = lane >= 4;
                const int idx = is_sa ? lane - 4 : lane, chunk_b = is_sa ? 512 : 4096;
                stride = chunk_b * 4;
                xfer = is_sa ? BM * 4 : BM * 32;
                a_src = (is_sa ? xs : codes) + static_cast<size_t>(rt) * KG * (chunk_b * 2) +
                        static_cast<size_t>(idx) * chunk_b + static_cast<size_t>(rm) * (is_sa ? 4 : 32);
                dst = (is_sa ? offsetof(Stage, sa) : offsetof(Stage, a)) + idx * xfer;
                pol = tf_common::l2_evict_last_policy();
            } else {
                const int bi = lane - A_PIECES;
                bt = bi % NB;
                sc = bi / NB;
                stride = sc ? 512 : 4096;
                xfer = stride;
                dst = sc ? offsetof(Stage, sb) + bt * 512 : offsetof(Stage, b) + bt * 4096;
                pol = tf_common::l2_evict_first_policy();
            }
        }
        const uint8_t* b_root = sc ? ws : reinterpret_cast<const uint8_t*>(w);
        int gstep = 0;
        for (int tile_id = tile_beg; tile_id < tile_end; ++tile_id) {
            const int wtile = min(tile_id * NB + bt, NBt - 1);
            const uint8_t* b_src = b_root + static_cast<size_t>(wtile) * KG * (sc ? 256 : 2048);
            const uint8_t* src = lane < A_PIECES ? a_src : b_src;
            for (int step = 0; step < nsteps; ++step, ++gstep) {
                const int s = gstep % STAGES;
                if (gstep >= STAGES) mbar_wait(empty + s * 8, (gstep / STAGES - 1) & 1);
                const uint32_t bar = full + s * 8;
                if (lane == 0) mbar_expect(bar, BYTES);
                __syncwarp();
                if (lane < total_pieces)
                    bulk(base + s * BYTES + dst, src + static_cast<size_t>(step) * stride, xfer, bar, pol);
            }
        }
        for (int ds = gstep > STAGES ? gstep - STAGES : 0; ds < gstep; ++ds)
            mbar_wait(full + (ds % STAGES) * 8, (ds / STAGES) & 1);
        return;
    }
    const int wn = warp, lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lchunk = lane >> 4;
#if !TF_QMM_FRAG
    const uint32_t sel = 0x6420u + (t >> 1) * 0x1111u;
    const int sh = 4 * (t & 1);
#endif
    const int ch = mma4::chunk<mma4::A4>(lrow, lchunk), sidx = g + (t & 1) * 8;
    for (int tile_id = tile_beg; tile_id < tile_end; ++tile_id) {
        const int g_beg = (tile_id - tile_beg) * nsteps;
        float acc[NT][4];
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[j][e] = 0.0f;
        for (int step = 0; step < nsteps; ++step) {
            const int gstep = g_beg + step, s = gstep % STAGES;
            mbar_wait(full + s * 8, (gstep / STAGES) & 1);
            const Stage& p = st[s];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                uint2 b[NT];
                uint32_t sb[NT];
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const int nt_idx = wn * NT + j;
#if TF_QMM_FRAG
                    b[j] = p.b[nt_idx >> 3][u][(nt_idx & 7) * 32 + g * 4 + t];
#else
                    b[j] = B1 ? frag_b1(&p.b[nt_idx >> 3][u][(nt_idx & 7) * 32], g, t)
                              : frag_b2(&p.b[nt_idx >> 3][u][(nt_idx & 7) * 32], g, sel, sh);
#endif
                    sb[j] = p.sb[nt_idx >> 3][u][(nt_idx & 7) * 8 + g];
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint32_t a[4];
                    qmm_frag::ldmatrix4(a, &p.a[u][h][lrow][ch]);
                    const uint32_t sa = p.sa[u][h][sidx];
#pragma unroll
                    for (int j = 0; j < NT; ++j) mma4::mma_fp4(acc[j], a, b[j].x, b[j].y, sa, sb[j]);
                }
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive(empty + s * 8);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r_loc = g + h * 8, row = m0 + r_loc;
            const float iv = (row < M && inv) ? inv[row] : 1.0f;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int c_loc = (wn * NT + j) * 8 + t * 2;
                const __nv_bfloat162 pk =
                    __floats2bfloat162_rn(acc[j][2 * h] * alpha * iv, acc[j][2 * h + 1] * alpha * iv);
                *reinterpret_cast<uint32_t*>(tile + r_loc * TOPK16_TILE_LD + c_loc) =
                    *reinterpret_cast<const uint32_t*>(&pk);
            }
        }
        asm volatile("bar.sync 1, 128;\n" ::: "memory");
        topk_scan_16(ts, tile, m0, tile_id * BN, M, N, cap, tid);
        asm volatile("bar.sync 1, 128;\n" ::: "memory");
    }
    for (int idx = tid; idx < BM * 16; idx += 128) {
        const int r_loc = idx >> 4, kk = idx & 15, row = m0 + r_loc;
        if (row < M) {
            const size_t at = (static_cast<size_t>(row) * n_chunks + chunk) * 16 + kk;
            pv[at] = bf16_u16_f32(ts->tv[idx]);
            pi[at] = static_cast<int>(ts->ti[idx]);
            if (kk == 0) pbad[static_cast<size_t>(row) * n_chunks + chunk] = static_cast<int>(ts->bad[r_loc]);
        }
    }
    asm volatile("bar.sync 1, 128;\n" ::: "memory");
    tf_common::pdl_launch();
}

}  // namespace tf_mg4
