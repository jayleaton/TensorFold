// Fused Pair1 one-term W4A4 lm_head + optional softcap + top-16 partial & merge for DFlash-2 drafter.
#pragma once

#include "muse_glimmer_w4a4_fsk.cuh"

namespace tf_mg4 {

using Pair1Topk = Geo<128, 128, 1, 8, 3, 1, 1, true, true, false>;
using Pair1TopkKs2 = Geo<128, 128, 1, 8, 4, 2, 1, true, true, true>;
constexpr int TOPK_TILE_LD = 136;
constexpr int TOPK_TILE_BYTES = 128 * TOPK_TILE_LD * 2;
constexpr int TOPK_KS2_TILE_BYTES = 32 * TOPK_TILE_LD * 2;
struct TopkState {
    uint64_t mbar[8];  // [0..2]=full, [3..5]=empty, [6]=epi_done (Ks2: [0..3]=full, [4..7]=empty)
    int meta[16];      // [0]=rt, [1]=chunk, [2]=tile_beg, [3]=tile_end, [4]=cur_tile
    uint16_t tv[128 * 16];
    uint32_t ti[128 * 16];
    uint16_t min_v[128];
    uint32_t min_i[128];
    float raw_th[128];
    uint8_t bad[128];
};
constexpr int TOPK_SMEM = TOPK_TILE_BYTES + static_cast<int>(sizeof(TopkState));
constexpr int TOPK_KS2_SMEM = Pair1TopkKs2::BAR + TOPK_KS2_TILE_BYTES + static_cast<int>(sizeof(TopkState));
constexpr int TOPK_KS2_CL_SMEM = TOPK_KS2_SMEM + 16;
static_assert(TOPK_TILE_BYTES == 34816 && TOPK_TILE_BYTES >= Pair1Topk::BAR && TOPK_SMEM == 48640 &&
              TOPK_SMEM <= 49152 && TOPK_KS2_SMEM == 96256 && TOPK_KS2_CL_SMEM == 96272 && TOPK_KS2_CL_SMEM <= 101376);

__device__ __forceinline__ float bf16_u16_f32(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }
__device__ __forceinline__ uint16_t f32_bf16_u16(float f) { return static_cast<uint16_t>(__float_as_uint(f) >> 16); }
__device__ __forceinline__ bool topk_beats(float av, uint32_t ai, float bv, uint32_t bi) {
    return av > bv || (av == bv && ai < bi);
}

// Scan 32 rows (2x16) of BF16 logits in tile[32][TOPK_TILE_LD] and update TopkState top-16 winners.
__device__ __noinline__ void topk_scan_32(TopkState* ts, const uint16_t* tile, int row_off, int m0, int n0, int M,
                                          int N, float cap, int tid) {
    const int rr = tid >> 4, k = tid & 15;
    const uint32_t hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const int col0 = n0 + k * 8;
#pragma unroll 1
    for (int sub = 0; sub < 2; ++sub) {
        const int r_sub = sub * 16 + rr, r_loc = row_off + r_sub, row = m0 + r_loc;
        if (row < M && ts->bad[r_loc] == 0u) {
            const float mv = bf16_u16_f32(ts->min_v[r_loc]);
            const uint32_t mi = ts->min_i[r_loc];
            const float rth = cap > 0.0f ? ts->raw_th[r_loc] : -INFINITY;
            bool hit = false, bad = false;
            uint8_t skip = 0u;
            const uint4 vec = *reinterpret_cast<const uint4*>(tile + r_sub * TOPK_TILE_LD + k * 8);
            uint16_t bv8[8];
            *reinterpret_cast<uint4*>(bv8) = vec;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int col = col0 + e;
                if (col < N) {
                    uint16_t b = bv8[e];
                    if (cap > 0.0f) {
                        const float x = bf16_u16_f32(b);
                        if (x < rth) { skip |= static_cast<uint8_t>(1u << e); continue; }
                        b = f32_bf16_u16(softcap_bf16(x, cap));
                        bv8[e] = b;
                    }
                    if ((b & 0x7f80u) == 0x7f80u) bad = true;
                    else if (topk_beats(bf16_u16_f32(b), static_cast<uint32_t>(col), mv, mi)) hit = true;
                    else skip |= static_cast<uint8_t>(1u << e);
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
                        if (topk_beats(v, static_cast<uint32_t>(col), bv, bi)) { bv = v; bi = static_cast<uint32_t>(col); le = e; }
                    }
                    const uint32_t my_i = bi;
#pragma unroll
                    for (int d = 1; d < 16; d <<= 1) {
                        const float ov = __shfl_xor_sync(hmask, bv, d, 16);
                        const uint32_t oi = __shfl_xor_sync(hmask, bi, d, 16);
                        if (topk_beats(ov, oi, bv, bi)) { bv = ov; bi = oi; }
                    }
                    const float min_v = __shfl_sync(hmask, cur_v, 15, 16);
                    const uint32_t min_i = __shfl_sync(hmask, cur_i, 15, 16);
                    if (bi == 0x7fffffffu || !topk_beats(bv, bi, min_v, min_i)) break;
                    const float prev_v = __shfl_up_sync(hmask, cur_v, 1, 16);
                    const uint32_t prev_i = __shfl_up_sync(hmask, cur_i, 1, 16);
                    const bool b_cur = topk_beats(bv, bi, cur_v, cur_i);
                    const bool b_prev = (k > 0) && topk_beats(bv, bi, prev_v, prev_i);
                    if (b_prev) { cur_v = prev_v; cur_i = prev_i; }
                    else if (b_cur) { cur_v = bv; cur_i = bi; }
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

// Persistent-chunk Pair1 GEMM + optional softcap(cap > 0) + exact top-16 into chunk buffers (2 blocks/SM).
template <bool B1 = false, bool CL = false>
__device__ __forceinline__ void gemm_p1_topk16(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                               const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                               const uint8_t* __restrict__ ws, float alpha, float cap,
                                               float* __restrict__ pv, int* __restrict__ pi, int* __restrict__ pbad,
                                               int M, int N, int K, int n_chunks) {
    using G = Pair1Topk;
    constexpr int BM = G::BM, BN = G::BN, STAGES = G::STAGES, MT = G::MT, NT = G::NT, NB = G::NB, BYTES = G::BYTES;
    using Stage = typename G::Stage;
    extern __shared__ __align__(128) unsigned char smem_raw[];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    if (tid == 0) {
        const uint32_t full0 = shared_of(smem_raw) + TOPK_TILE_BYTES;
        const uint32_t empty0 = full0 + STAGES * 8, epi0 = empty0 + STAGES * 8;
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(full0 + s * 8, 1);
            mbar_init(empty0 + s * 8, G::WARPS);
        }
        mbar_init(epi0, G::WARPS);
        if constexpr (CL) mbar_init(epi0 + 8, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        const int rows_t = (M + BM - 1) / BM;
        const int rt0 = CL ? (blockIdx.x & 1) : (blockIdx.x % rows_t);
        const int chunk0 = CL ? (blockIdx.x >> 1) : (blockIdx.x / rows_t);
        const int n_tiles = (N + BN - 1) / BN;
        const int tb0 = (chunk0 * n_tiles) / n_chunks;
        const int te0 = ((chunk0 + 1) * n_tiles) / n_chunks;
        TopkState* ts0 = reinterpret_cast<TopkState*>(smem_raw + TOPK_TILE_BYTES);
        ts0->meta[0] = rt0;
        ts0->meta[1] = chunk0;
        ts0->meta[2] = tb0;
        ts0->meta[3] = te0;
        ts0->meta[4] = tb0;
    }
    if (tid < 256) {
        TopkState* ts0 = reinterpret_cast<TopkState*>(smem_raw + TOPK_TILE_BYTES);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int idx = u * 256 + tid;
            ts0->tv[idx] = 0xff80u;
            ts0->ti[idx] = 0x7fffffffu;
        }
        if (tid < BM) {
            ts0->min_v[tid] = 0xff80u;
            ts0->min_i[tid] = 0x7fffffffu;
            ts0->raw_th[tid] = -INFINITY;
            ts0->bad[tid] = 0u;
        }
    }
    if constexpr (CL) {
        asm volatile("barrier.cluster.arrive.aligned;\n barrier.cluster.wait.aligned;\n" ::: "memory");
    } else {
        __syncthreads();
    }
    tf_common::pdl_wait();

    if (warp == G::WARPS) {
        constexpr int PIECES = 2 + 2 * NB;
        const TopkState* ts0 = reinterpret_cast<const TopkState*>(smem_raw + TOPK_TILE_BYTES);
        const int rt = ts0->meta[0], tile_beg = ts0->meta[2], tile_end = ts0->meta[3];
        const int KG = K / 64, NBt = (N + 63) / 64;
        const uint32_t base = shared_of(smem_raw);
        const uint32_t full = base + TOPK_TILE_BYTES, empty = full + STAGES * 8, epi_done = empty + STAGES * 8;
        const uint8_t* a_base = (lane == 0 ? codes : xs) + static_cast<size_t>(rt) * KG * (lane == 0 ? 4096 : 512);
        const uint32_t a_dst = lane == 0 ? offsetof(Stage, a) : offsetof(Stage, sa);
        const uint32_t a_stride = lane == 0 ? 4096u : 512u;
        const int bt = (lane - 2) % NB, sc = (lane - 2) / NB;
        const uint32_t b_dst = sc ? offsetof(Stage, sb) + bt * 256 : offsetof(Stage, b) + bt * 2048;
        const uint32_t b_stride = sc ? 256u : 2048u;
        const uint8_t* b_root = sc ? ws : reinterpret_cast<const uint8_t*>(w);
        const uint64_t pol_a = tf_common::l2_evict_last_policy();
        const uint64_t pol_b = (!CL && G::EVICT_B) ? tf_common::l2_evict_first_policy() : l2_evict_normal();
        int gstep = 0;
        for (int tile_id = tile_beg; tile_id < tile_end; ++tile_id) {
            const int tidx = tile_id - tile_beg;
            if (tidx > 0) {
                if constexpr (CL) {
                    if (lane == 0) {
                        uint32_t remote;
                        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n"
                                     : "=r"(remote)
                                     : "r"(epi_done + 8), "r"(static_cast<uint32_t>(rt ^ 1)));
                        asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];\n" ::"r"(remote)
                                     : "memory");
                        mbar_wait(epi_done + 8, (tidx - 1) & 1);
                    }
                    __syncwarp();
                }
                mbar_wait(epi_done, (tidx - 1) & 1);
            }
            const int wtile = min(tile_id * 2 + bt, NBt - 1);
            const uint8_t* b_base = b_root + static_cast<size_t>(wtile) * KG * b_stride;
            for (int step = 0; step < KG; ++step, ++gstep) {
                const int s = gstep % STAGES;
                if (gstep >= STAGES) mbar_wait(empty + s * 8, (gstep / STAGES - 1) & 1);
                const uint32_t bar = full + s * 8;
                if (lane == 0) mbar_expect(bar, BYTES);
                __syncwarp();
                if (lane < PIECES) {
                    const uint8_t* src = lane < 2 ? a_base + static_cast<size_t>(step) * a_stride
                                                  : b_base + static_cast<size_t>(step) * b_stride;
                    const uint32_t dst = lane < 2 ? a_dst : b_dst;
                    const uint32_t xfer = lane < 2 ? a_stride : b_stride;
                    bulk(base + s * BYTES + dst, src, xfer, bar, lane < 2 ? pol_a : pol_b);
                }
            }
        }
        const int drain = gstep > STAGES ? gstep - STAGES : 0;
        for (int ds = drain; ds < gstep; ++ds) mbar_wait(full + (ds % STAGES) * 8, (ds / STAGES) & 1);
        return;
    }

    for (;;) {
        {
            const TopkState* ts_chk = reinterpret_cast<const TopkState*>(smem_raw + TOPK_TILE_BYTES);
            if (ts_chk->meta[4] >= ts_chk->meta[3]) break;
        }
        {
            float acc[MT][NT][4];
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < NT; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
            {
                const TopkState* ts_k = reinterpret_cast<const TopkState*>(smem_raw + TOPK_TILE_BYTES);
                const int KG = K / 64;
                const int g_beg = (ts_k->meta[4] - ts_k->meta[2]) * KG;
                const int g_end = g_beg + KG;
                const Stage* st = reinterpret_cast<const Stage*>(smem_raw);
                const uint32_t full = shared_of(smem_raw) + TOPK_TILE_BYTES, empty = full + STAGES * 8;
                const int lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lchunk = lane >> 4;
#if !TF_QMM_FRAG
                const uint32_t sel = 0x6420u + (t >> 1) * 0x1111u;
                const int sh = 4 * (t & 1);
#endif
                for (int gstep = g_beg; gstep < g_end; ++gstep) {
                    const int s = gstep % STAGES;
                    mbar_wait(full + s * 8, (gstep / STAGES) & 1);
                    const Stage& p = st[s];
                    uint2 b[NT];
                    uint32_t sb[NT];
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        const int nt = G::template frag<BF16>(warp, j);
#if TF_QMM_FRAG
                        b[j] = p.b[nt >> 3][0][(nt & 7) * 32 + g * 4 + t];
#else
                        b[j] = B1 ? frag_b1(&p.b[nt >> 3][0][(nt & 7) * 32], g, t)
                                  : frag_b2(&p.b[nt >> 3][0][(nt & 7) * 32], g, sel, sh);
#endif
                        sb[j] = p.sb[nt >> 3][0][(nt & 7) * 8 + g];
                    }
                    uint32_t a[2][4], sa[2];
                    qmm_frag::ldmatrix4(a[0], &p.a[0][0][lrow][mma4::chunk<mma4::A4>(lrow, lchunk)]);
                    sa[0] = p.sa[0][0][g + (t & 1) * 8];
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        const int cur = i & 1;
                        if (i + 1 < MT) {
                            const int nxt = cur ^ 1, nr0 = (i + 1) * 16, nr = nr0 + lrow;
                            qmm_frag::ldmatrix4(a[nxt], &p.a[0][0][nr][mma4::chunk<mma4::A4>(nr, lchunk)]);
                            sa[nxt] = p.sa[0][0][nr0 + g + (t & 1) * 8];
                        }
#pragma unroll
                        for (int j = 0; j < NT; ++j) mma4::mma_fp4(acc[i][j], a[cur], b[j].x, b[j].y, sa[cur], sb[j]);
                    }
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                    __syncwarp();
                    if (lane == 0) mbar_arrive(empty + s * 8);
                }
            }

            // Compute warps done with st[0..2]; producer waits on epi_done -> overlay tile[128][136].
            asm volatile("bar.sync 1, 256;\n" ::: "memory");
            const TopkState* ts_w = reinterpret_cast<const TopkState*>(smem_raw + TOPK_TILE_BYTES);
            const int m0 = ts_w->meta[0] * BM;
            uint16_t* tile = reinterpret_cast<uint16_t*>(smem_raw);
#pragma unroll
            for (int i = 0; i < MT; ++i) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r_loc = i * 16 + g + h * 8, row = m0 + r_loc;
                    const float sc = row < M ? alpha * (inv ? inv[row] : 1.0f) : 0.0f;
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        const int col_loc = G::template frag<BF16>(warp, j) * 8 + t * 2;
                        const __nv_bfloat162 pk =
                            __floats2bfloat162_rn(acc[i][j][2 * h] * sc, acc[i][j][2 * h + 1] * sc);
                        *reinterpret_cast<uint32_t*>(tile + r_loc * TOPK_TILE_LD + col_loc) =
                            *reinterpret_cast<const uint32_t*>(&pk);
                    }
                }
            }
        }
        asm volatile("bar.sync 1, 256;\n" ::: "memory");

        TopkState* ts = reinterpret_cast<TopkState*>(smem_raw + TOPK_TILE_BYTES);
        uint16_t* tile = reinterpret_cast<uint16_t*>(smem_raw);
        const int m0 = ts->meta[0] * BM, n0 = ts->meta[4] * BN;
#pragma unroll 1
        for (int qtr = 0; qtr < 4; ++qtr)
            topk_scan_32(ts, tile + qtr * 32 * TOPK_TILE_LD, qtr * 32, m0, n0, M, N, cap, tid);
        if (tid == 0) ts->meta[4] += 1;
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
        if (lane == 0) mbar_arrive(shared_of(smem_raw) + TOPK_TILE_BYTES + 2 * STAGES * 8);
    }

    TopkState* ts = reinterpret_cast<TopkState*>(smem_raw + TOPK_TILE_BYTES);
    const int m0 = ts->meta[0] * BM, chunk = ts->meta[1];
    for (int idx = tid; idx < BM * 16; idx += 256) {
        const int r_loc = idx >> 4, k = idx & 15, row = m0 + r_loc;
        if (row < M) {
            const size_t at = (static_cast<size_t>(row) * n_chunks + chunk) * 16 + k;
            pv[at] = bf16_u16_f32(ts->tv[idx]);
            pi[at] = static_cast<int>(ts->ti[idx]);
            if (k == 0) pbad[static_cast<size_t>(row) * n_chunks + chunk] = static_cast<int>(ts->bad[r_loc]);
        }
    }
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    tf_common::pdl_launch();
}

// Persistent-chunk Pair1Ks2 (KS=2, 4 stages, 1 blk/SM, optional 2-CTA cluster lock) GEMM + softcap + top-16.
template <bool B1 = false, bool CL = false>
__device__ __forceinline__ void gemm_p1_topk16_ks2(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                                   const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                                   const uint8_t* __restrict__ ws, float alpha, float cap,
                                                   float* __restrict__ pv, int* __restrict__ pi, int* __restrict__ pbad,
                                                   int M, int N, int K, int n_chunks) {
    using G = Pair1TopkKs2;
    constexpr int BM = G::BM, BN = G::BN, STAGES = G::STAGES, MT = G::MT, NT = G::NT, NB = G::NB, BYTES = G::BYTES;
    constexpr int STATE_OFF = G::BAR + TOPK_KS2_TILE_BYTES;
    constexpr int PEER_OFF = STATE_OFF + static_cast<int>(sizeof(TopkState));
    using Stage = typename G::Stage;
    extern __shared__ __align__(128) unsigned char smem_raw[];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int rank = blockIdx.x & 1;
    if (tid == 0) {
        const uint32_t full0 = shared_of(smem_raw) + STATE_OFF;
        const uint32_t empty0 = full0 + STAGES * 8;
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(full0 + s * 8, 1);
            mbar_init(empty0 + s * 8, G::WARPS);
        }
        if constexpr (CL) mbar_init(shared_of(smem_raw) + PEER_OFF, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        const int rows_t = (M + BM - 1) / BM, rt_pairs = (rows_t + 1) >> 1, n_tiles = (N + BN - 1) / BN;
        const int cl_id = blockIdx.x >> 1;
        const int rt0 = CL ? (cl_id % rt_pairs) * 2 + rank : blockIdx.x % rows_t;
        const int chunk0 = CL ? cl_id / rt_pairs : blockIdx.x / rows_t;
        const int tb0 = (chunk0 * n_tiles) / n_chunks, te0 = ((chunk0 + 1) * n_tiles) / n_chunks;
        TopkState* ts0 = reinterpret_cast<TopkState*>(smem_raw + STATE_OFF);
        ts0->meta[0] = rt0; ts0->meta[1] = chunk0; ts0->meta[2] = tb0; ts0->meta[3] = te0; ts0->meta[4] = tb0;
    }
    if (tid < 256) {
        TopkState* ts0 = reinterpret_cast<TopkState*>(smem_raw + STATE_OFF);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int idx = u * 256 + tid;
            ts0->tv[idx] = 0xff80u;
            ts0->ti[idx] = 0x7fffffffu;
        }
        if (tid < BM) {
            ts0->min_v[tid] = 0xff80u;
            ts0->min_i[tid] = 0x7fffffffu;
            ts0->raw_th[tid] = -INFINITY;
            ts0->bad[tid] = 0u;
        }
    }
    if constexpr (CL) cluster_sync(); else __syncthreads();
    tf_common::pdl_wait();

    if (warp == G::WARPS) {
        constexpr int PIECES = 2 + 2 * NB;
        const TopkState* ts0 = reinterpret_cast<const TopkState*>(smem_raw + STATE_OFF);
        const int rt = min(ts0->meta[0], (M - 1) >> 7), tile_beg = ts0->meta[2], tile_end = ts0->meta[3];
        const int KG = K / 64, steps = KG / 2, NBt = (N + 63) / 64;
        const uint32_t base = shared_of(smem_raw), full = base + STATE_OFF, empty = full + STAGES * 8;
        const uint32_t peer = base + PEER_OFF;
        const uint32_t a_stride = lane == 0 ? 4096u : 512u, a_xfer = 2u * a_stride;
        const uint8_t* a_base = (lane == 0 ? codes : xs) + static_cast<size_t>(rt) * KG * a_stride;
        const uint32_t a_dst = lane == 0 ? offsetof(Stage, a) : offsetof(Stage, sa);
        const int bt = (lane - 2) % NB, sc = (lane - 2) / NB;
        const uint32_t b_stride = sc ? 256u : 2048u, b_xfer = 2u * b_stride;
        const uint32_t b_dst = sc ? offsetof(Stage, sb) + bt * 512u : offsetof(Stage, b) + bt * 4096u;
        const uint8_t* b_root = sc ? ws : reinterpret_cast<const uint8_t*>(w);
        const uint64_t pol_a = tf_common::l2_evict_last_policy();
        const uint64_t pol_b = (!CL && G::EVICT_B) ? tf_common::l2_evict_first_policy() : l2_evict_normal();
        int gstep = 0;
        for (int tile_id = tile_beg; tile_id < tile_end; ++tile_id) {
            const int tidx = tile_id - tile_beg;
            if constexpr (CL) {
                if (tidx > 0) {
                    if (lane == 0) { mbar_arrive_peer(peer, static_cast<uint32_t>(rank ^ 1)); mbar_wait(peer, (tidx - 1) & 1); }
                    __syncwarp();
                }
            }
            const int wtile = min(tile_id * 2 + bt, NBt - 1);
            const uint8_t* b_base = b_root + static_cast<size_t>(wtile) * KG * b_stride;
            for (int step = 0; step < steps; ++step, ++gstep) {
                const int s = gstep % STAGES;
                if (gstep >= STAGES) mbar_wait(empty + s * 8, (gstep / STAGES - 1) & 1);
                const uint32_t bar = full + s * 8;
                if (lane == 0) mbar_expect(bar, BYTES);
                __syncwarp();
                if (lane < PIECES) {
                    const uint8_t* src = lane < 2 ? a_base + static_cast<size_t>(step) * a_xfer
                                                  : b_base + static_cast<size_t>(step) * b_xfer;
                    bulk(base + s * BYTES + (lane < 2 ? a_dst : b_dst), src, lane < 2 ? a_xfer : b_xfer, bar,
                         lane < 2 ? pol_a : pol_b);
                }
            }
        }
        const int drain = gstep > STAGES ? gstep - STAGES : 0;
        for (int ds = drain; ds < gstep; ++ds) mbar_wait(full + (ds % STAGES) * 8, (ds / STAGES) & 1);
        return;
    }

    TopkState* ts = reinterpret_cast<TopkState*>(smem_raw + STATE_OFF);
    uint16_t* tile = reinterpret_cast<uint16_t*>(smem_raw + G::BAR);
    const int rt = ts->meta[0], tile_beg = ts->meta[2], tile_end = ts->meta[3], m0 = rt * BM;
    const int steps = K / 128;
    const Stage* st = reinterpret_cast<const Stage*>(smem_raw);
    const uint32_t full = shared_of(smem_raw) + STATE_OFF, empty = full + STAGES * 8;
    const int lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lchunk = lane >> 4;
#if !TF_QMM_FRAG
    const uint32_t sel = 0x6420u + (t >> 1) * 0x1111u;
    const int sh = 4 * (t & 1);
#endif
    int gstep = 0;
    for (int tile_id = tile_beg; tile_id < tile_end; ++tile_id) {
        float acc[MT][NT][4];
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NT; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
        for (int step = 0; step < steps; ++step, ++gstep) {
            const int s = gstep % STAGES;
            mbar_wait(full + s * 8, (gstep / STAGES) & 1);
            const Stage& p = st[s];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint2 b[NT];
                uint32_t sb[NT];
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const int nt = G::template frag<BF16>(warp, j);
#if TF_QMM_FRAG
                    b[j] = p.b[nt >> 3][ks][(nt & 7) * 32 + g * 4 + t];
#else
                    b[j] = B1 ? frag_b1(&p.b[nt >> 3][ks][(nt & 7) * 32], g, t)
                              : frag_b2(&p.b[nt >> 3][ks][(nt & 7) * 32], g, sel, sh);
#endif
                    sb[j] = p.sb[nt >> 3][ks][(nt & 7) * 8 + g];
                }
                uint32_t a[2][4], sa[2];
                qmm_frag::ldmatrix4(a[0], &p.a[0][ks][lrow][mma4::chunk<mma4::A4>(lrow, lchunk)]);
                sa[0] = p.sa[0][ks][g + (t & 1) * 8];
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    const int cur = i & 1;
                    if (i + 1 < MT) {
                        const int nxt = cur ^ 1, nr0 = (i + 1) * 16, nr = nr0 + lrow;
                        qmm_frag::ldmatrix4(a[nxt], &p.a[0][ks][nr][mma4::chunk<mma4::A4>(nr, lchunk)]);
                        sa[nxt] = p.sa[0][ks][nr0 + g + (t & 1) * 8];
                    }
#pragma unroll
                    for (int j = 0; j < NT; ++j) mma4::mma_fp4(acc[i][j], a[cur], b[j].x, b[j].y, sa[cur], sb[j]);
                }
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive(empty + s * 8);
        }
        const int n0 = tile_id * BN;
#pragma unroll
        for (int qtr = 0; qtr < 4; ++qtr) {
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int i = qtr * 2 + sub;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r_sub = sub * 16 + g + h * 8, r_loc = qtr * 32 + r_sub, row = m0 + r_loc;
                    const float sc = row < M ? alpha * (inv ? inv[row] : 1.0f) : 0.0f;
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        const int col_loc = G::template frag<BF16>(warp, j) * 8 + t * 2;
                        const __nv_bfloat162 pk =
                            __floats2bfloat162_rn(acc[i][j][2 * h] * sc, acc[i][j][2 * h + 1] * sc);
                        *reinterpret_cast<uint32_t*>(tile + r_sub * TOPK_TILE_LD + col_loc) =
                            *reinterpret_cast<const uint32_t*>(&pk);
                    }
                }
            }
            asm volatile("bar.sync 1, 256;\n" ::: "memory");
            topk_scan_32(ts, tile, qtr * 32, m0, n0, M, N, cap, tid);
            asm volatile("bar.sync 1, 256;\n" ::: "memory");
        }
    }

    const int chunk = ts->meta[1];
    for (int idx = tid; idx < BM * 16; idx += 256) {
        const int r_loc = idx >> 4, k = idx & 15, row = m0 + r_loc;
        if (row < M) {
            const size_t at = (static_cast<size_t>(row) * n_chunks + chunk) * 16 + k;
            pv[at] = bf16_u16_f32(ts->tv[idx]);
            pi[at] = static_cast<int>(ts->ti[idx]);
            if (k == 0) pbad[static_cast<size_t>(row) * n_chunks + chunk] = static_cast<int>(ts->bad[r_loc]);
        }
    }
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    tf_common::pdl_launch();
}

// Merge arbitrary n_chunks * 16 chunk winners per row into sorted top-16 (vals, ids); exact match to topk16_merge.
__device__ __forceinline__ void topk16_merge(const float* __restrict__ pv, const int* __restrict__ pi,
                                             const int* __restrict__ pbad, int n_chunks, float* __restrict__ vals,
                                             uint32_t* __restrict__ ids) {
    tf_common::pdl_wait();
    __shared__ float hv[256];
    __shared__ uint32_t hi[256];
    const int row = blockIdx.x, t = threadIdx.x;
    int bad_loc = 0;
    for (int c = t; c < n_chunks; c += 256) bad_loc |= pbad[static_cast<size_t>(row) * n_chunks + c];
    if (__syncthreads_or(bad_loc)) {
        if (t < 16) {
            vals[static_cast<size_t>(row) * 16 + t] = -INFINITY;
            ids[static_cast<size_t>(row) * 16 + t] = 0xffffffffu;
        }
        tf_common::pdl_launch();
        return;
    }
    const int total = n_chunks * 16;
    const float* rv = pv + static_cast<size_t>(row) * total;
    const int* ri = pi + static_cast<size_t>(row) * total;
    float last_v = INFINITY;
    uint32_t last_i = 0u;
    bool has_last = false;
    for (int k = 0; k < 16; ++k) {
        float bv = -INFINITY;
        uint32_t bi = 0x7fffffffu;
        for (int idx = t; idx < total; idx += 256) {
            const float v = rv[idx];
            const uint32_t id = static_cast<uint32_t>(ri[idx]);
            if (has_last && !topk_beats(last_v, last_i, v, id)) continue;
            if (topk_beats(v, id, bv, bi)) {
                bv = v;
                bi = id;
            }
        }
        hv[t] = bv;
        hi[t] = bi;
        __syncthreads();
        for (int d = 128; d > 0; d >>= 1) {
            if (t < d && topk_beats(hv[t + d], hi[t + d], hv[t], hi[t])) {
                hv[t] = hv[t + d];
                hi[t] = hi[t + d];
            }
            __syncthreads();
        }
        last_v = hv[0];
        last_i = hi[0];
        has_last = true;
        if (t == 0) {
            vals[static_cast<size_t>(row) * 16 + k] = last_v;
            ids[static_cast<size_t>(row) * 16 + k] = last_i;
        }
        __syncthreads();
    }
    tf_common::pdl_launch();
}

}  // namespace tf_mg4
