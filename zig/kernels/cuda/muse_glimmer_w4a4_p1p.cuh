// Persistent and 2-CTA cluster-locked one-term W4A4 SwiGLU + fused row_amax for DFlash-2 drafter.
#pragma once

#include "muse_glimmer_w4a4_pers.cuh"

namespace tf_mg4 {

struct StageMem64P1Ks2 {
    uint4 a[2][64][2];
    uint32_t sa[2][64];
    uint2 b[2][2][256];
    uint32_t sb[2][2][64];
};

struct Geo64SwiP1Ks2 {
    static constexpr int BM = 64, BN = 128, WM = 2, WN = 4, STAGES = 7, KS = 2, PAIR = 1;
    static constexpr int WARPS = 8, THREADS = 288, MT = 2, NT = 4, NB = 2;
    using Stage = StageMem64P1Ks2;
    static constexpr int BYTES = sizeof(Stage), BAR = STAGES * BYTES;
    static constexpr int SMEM = BAR + 2 * STAGES * 8 + 16;
    static constexpr int AMAX_OFF = SMEM, TOT_SMEM = AMAX_OFF + WN * BM * 4;
    __device__ static constexpr int frag(int wn, int j) { return j < 2 ? wn * 2 + j : 8 + wn * 2 + j - 2; }
    static_assert(BYTES == KS * (BM * 36 + NB * 2304), "StageMem64P1Ks2 matches bulk transfer bytes");
};

struct StageMem128P1Ks2 {
    uint4 a[2][128][2];
    uint32_t sa[2][128];
    uint2 b[2][2][256];
    uint32_t sb[2][2][64];
};

struct Geo128SwiP1Ks2 {
    static constexpr int BM = 128, BN = 128, WM = 2, WN = 4, STAGES = 5, KS = 2, PAIR = 1;
    static constexpr int WARPS = 8, THREADS = 288, MT = 4, NT = 4, NB = 2;
    using Stage = StageMem128P1Ks2;
    static constexpr int BYTES = sizeof(Stage), BAR = STAGES * BYTES;
    static constexpr int SMEM = BAR + 2 * STAGES * 8 + 16;
    static constexpr int AMAX_OFF = SMEM, TOT_SMEM = AMAX_OFF + WN * BM * 4;
    __device__ static constexpr int frag(int wn, int j) { return j < 2 ? wn * 2 + j : 8 + wn * 2 + j - 2; }
    static_assert(BYTES == KS * (BM * 36 + NB * 2304), "StageMem128P1Ks2 matches bulk transfer bytes");
};

static_assert(Geo64SwiP1Ks2::TOT_SMEM == 97920 && Geo64SwiP1Ks2::TOT_SMEM <= 101376);
static_assert(Geo128SwiP1Ks2::TOT_SMEM == 94304 && Geo128SwiP1Ks2::TOT_SMEM <= 101376);

// Persistent one-term KS=2 TMA producer loop (optional 2-CTA peer lockstep per output tile).
template <class G, bool CL>
__device__ __forceinline__ void p1_swi_producer(const Operands& o, int m0, int rank, int tile_beg, int tile_end,
                                                uint32_t base, uint32_t full, uint32_t empty, uint32_t peer) {
    constexpr int BM = G::BM, STAGES = G::STAGES, NB = G::NB, BYTES = G::BYTES;
    using Stage = typename G::Stage;
    const int lane = threadIdx.x & 31, KG = o.K / 64, nsteps = KG / 2, NBt = (o.N + 63) / 64;
    const int rt_a = min(m0 >> 7, (o.M - 1) >> 7), rm0 = m0 & 127;
    constexpr int b_off = (BM == 128 ? 2 : 4), total_pieces = b_off + 2 * NB;
    const uint8_t* a_src = nullptr;
    uint32_t dst = 0, stride = 0, xfer = 0;
    uint64_t pol = 0;
    int bt = 0, sc = 0;
    if (lane < total_pieces) {
        if (lane < b_off) {
            if constexpr (BM == 128) {
                const bool is_sa = lane == 1;
                stride = is_sa ? 1024 : 8192;
                xfer = stride;
                a_src = (is_sa ? o.xs : o.codes) + static_cast<size_t>(rt_a) * KG * (is_sa ? 512 : 4096);
                dst = is_sa ? offsetof(Stage, sa) : offsetof(Stage, a);
            } else {
                const bool is_sa = lane >= 2;
                const int kk = lane & 1, row_b = is_sa ? 4 : 32, plane_b = is_sa ? 512 : 4096;
                stride = plane_b * 2;
                xfer = BM * row_b;
                a_src = (is_sa ? o.xs : o.codes) + static_cast<size_t>(rt_a) * KG * plane_b +
                        static_cast<size_t>(kk) * plane_b + static_cast<size_t>(rm0) * row_b;
                dst = (is_sa ? offsetof(Stage, sa) : offsetof(Stage, a)) + kk * (BM * row_b);
            }
            pol = tf_common::l2_evict_last_policy();
        } else {
            const int bi = lane - b_off;
            bt = bi % NB;
            sc = bi / NB;
            stride = sc ? 512 : 4096;
            xfer = stride;
            dst = sc ? offsetof(Stage, sb) + bt * 512 : offsetof(Stage, b) + bt * 4096;
            pol = l2_evict_normal();
        }
    }
    const bool second = bt >= 1;
    const uint8_t* b_root = sc ? (second ? o.ws2 : o.ws) : reinterpret_cast<const uint8_t*>(second ? o.w2 : o.w);
    int gstep = 0;
    for (int tile_id = tile_beg; tile_id < tile_end; ++tile_id) {
        const int tidx = tile_id - tile_beg;
        if constexpr (CL) {
            if (tidx > 0) {
                if (lane == 0) {
                    mbar_arrive_peer(peer, static_cast<uint32_t>(rank ^ 1));
                    mbar_wait(peer, (tidx - 1) & 1);
                }
                __syncwarp();
            }
        }
        const int wtile = min(tile_id, NBt - 1);
        const uint8_t* b_src = b_root + static_cast<size_t>(wtile) * KG * (sc ? 256 : 2048);
        const uint8_t* src = lane < b_off ? a_src : b_src;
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
}

// Persistent one-term SwiGLU + bit-exact per-row abs max (optional 2-CTA cluster lock).
template <class G, bool B1 = false, bool CL = false>
__device__ __forceinline__ void gemm_swiglu_p1_amax(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                                    const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                                    const uint8_t* __restrict__ ws, float alpha,
                                                    const uint32_t* __restrict__ w2, const uint8_t* __restrict__ ws2,
                                                    float alpha2, __nv_bfloat16* __restrict__ out, int M, int N, int K,
                                                    int n_chunks, uint32_t* __restrict__ row_amax) {
    constexpr int BM = G::BM, STAGES = G::STAGES, MT = G::MT, NT = G::NT;
    using Stage = typename G::Stage;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    Stage* st = reinterpret_cast<Stage*>(smem_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp / 4, wn = warp % 4, nsteps = K / 128;
    const int rows_t = (M + BM - 1) / BM, rt_pairs = (rows_t + 1) >> 1;
    const int cl_id = blockIdx.x >> 1, rank = blockIdx.x & 1;
    const int rt = CL ? (cl_id % rt_pairs) * 2 + rank : blockIdx.x % rows_t;
    const int chunk = CL ? cl_id / rt_pairs : blockIdx.x / rows_t;
    const int m0 = rt * BM, n_tiles = (N + 63) / 64;
    const int tile_beg = (chunk * n_tiles) / n_chunks, tile_end = ((chunk + 1) * n_tiles) / n_chunks;
    const uint32_t base = shared_of(smem_raw), full = base + G::BAR, empty = full + STAGES * 8;
    const uint32_t peer = empty + STAGES * 8;
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(full + s * 8, 1);
            mbar_init(empty + s * 8, G::WARPS);
        }
        if constexpr (CL) mbar_init(peer, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if constexpr (CL)
        cluster_sync();
    else
        __syncthreads();
    tf_common::pdl_wait();
    if (warp == G::WARPS) {
        p1_swi_producer<G, CL>(Operands{codes, xs, w, ws, w2, ws2, M, N, K}, m0, rank, tile_beg, tile_end, base, full,
                               empty, peer);
        return;
    }
    const int lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lchunk = lane >> 4;
#if !TF_QMM_FRAG
    const uint32_t sel = 0x6420u + (t >> 1) * 0x1111u;
    const int sh = 4 * (t & 1);
#endif
    uint32_t rm_chunk[MT][2];
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        rm_chunk[i][0] = 0u;
        rm_chunk[i][1] = 0u;
    }
    for (int tile_id = tile_beg; tile_id < tile_end; ++tile_id) {
        const int tidx = tile_id - tile_beg;
        float acc[MT][NT][4];
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NT; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
        for (int step = 0; step < nsteps; ++step) {
            const int gstep = tidx * nsteps + step, s = gstep % STAGES;
            mbar_wait(full + s * 8, (gstep / STAGES) & 1);
            const Stage& p = st[s];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                uint2 b[NT];
                uint32_t sb[NT];
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const int nt = G::frag(wn, j);
#if TF_QMM_FRAG
                    b[j] = p.b[nt >> 3][u][(nt & 7) * 32 + g * 4 + t];
#else
                    b[j] = B1 ? frag_b1(&p.b[nt >> 3][u][(nt & 7) * 32], g, t)
                              : frag_b2(&p.b[nt >> 3][u][(nt & 7) * 32], g, sel, sh);
#endif
                    sb[j] = p.sb[nt >> 3][u][(nt & 7) * 8 + g];
                }
                uint32_t a[2][4], sa[2];
                const int r0_0 = wm * (BM / 2), r_0 = r0_0 + lrow;
                qmm_frag::ldmatrix4(a[0], &p.a[u][r_0][mma4::chunk<mma4::A4>(r_0, lchunk)]);
                sa[0] = p.sa[u][r0_0 + g + (t & 1) * 8];
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    const int cur = i & 1;
                    if (i + 1 < MT) {
                        const int nxt = cur ^ 1, nr0 = wm * (BM / 2) + (i + 1) * 16, nr = nr0 + lrow;
                        qmm_frag::ldmatrix4(a[nxt], &p.a[u][nr][mma4::chunk<mma4::A4>(nr, lchunk)]);
                        sa[nxt] = p.sa[u][nr0 + g + (t & 1) * 8];
                    }
#pragma unroll
                    for (int j = 0; j < NT; ++j) mma4::mma_fp4(acc[i][j], a[cur], b[j].x, b[j].y, sa[cur], sb[j]);
                }
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncwarp();
            if (lane == 0) mbar_arrive(empty + s * 8);
        }
        const int n0 = tile_id * 64;
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r_loc = wm * (BM / 2) + i * 16 + g + h * 8, row = m0 + r_loc;
                if (row < M) {
                    const float iv = inv ? inv[row] : 1.0f;
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int col = n0 + (wn * 2 + j) * 8 + t * 2;
                        if (col >= N) continue;
                        float v[2];
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const float gt = __bfloat162float(__float2bfloat16_rn(acc[i][j][2 * h + e] * alpha * iv));
                            const float u =
                                __bfloat162float(__float2bfloat16_rn(acc[i][j + 2][2 * h + e] * alpha2 * iv));
                            v[e] = __fmul_rn(__fmul_rn(gt, tf_common::sigmoid_rn(gt)), u);
                        }
                        const __nv_bfloat162 out2 = __floats2bfloat162_rn(v[0], v[1]);
                        *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(row) * N + col) = out2;
                        const uint32_t raw = *reinterpret_cast<const uint32_t*>(&out2);
                        const uint32_t a0 = raw & 0x7fffu, a1 = (raw >> 16) & 0x7fffu;
                        const uint32_t u2 = a0 > a1 ? a0 : a1;
                        if (u2 > rm_chunk[i][h]) rm_chunk[i][h] = u2;
                    }
                }
            }
    }
    uint32_t* s_max = reinterpret_cast<uint32_t*>(smem_raw + G::AMAX_OFF);
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r_loc = wm * (BM / 2) + i * 16 + g + h * 8;
            uint32_t rm = rm_chunk[i][h];
            const uint32_t o1 = __shfl_xor_sync(0xffffffffu, rm, 1);
            if (o1 > rm) rm = o1;
            const uint32_t o2 = __shfl_xor_sync(0xffffffffu, rm, 2);
            if (o2 > rm) rm = o2;
            if (t == 0) s_max[wn * BM + r_loc] = rm;
        }
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    if (tid < BM && m0 + tid < M) {
        uint32_t m = s_max[tid];
#pragma unroll
        for (int w_i = 1; w_i < 4; ++w_i) {
            const uint32_t v = s_max[w_i * BM + tid];
            if (v > m) m = v;
        }
        const uint32_t out_m = (m > 0x7f80u) ? 0x7fc00000u : (m << 16);
        if (out_m != 0u) atomicMax(row_amax + m0 + tid, out_m);
    }
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    tf_common::pdl_launch();
}

constexpr int P1KS2_PERS_SMEM = Pair1Ks2::SMEM + 16;
static_assert(P1KS2_PERS_SMEM == 92256 && P1KS2_PERS_SMEM <= 101376);

// Persistent 2-CTA cluster-locked one-term KS=2 BF16 GEMM (M=129..256, 0 spills); bit-exact to gemm_p1_ks2.
template <bool B1 = false>
__device__ __forceinline__ void gemm_p1_ks2_pers_cl(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                                    const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                                    const uint8_t* __restrict__ ws, float alpha,
                                                    __nv_bfloat16* __restrict__ out, int M, int N, int K,
                                                    int n_chunks) {
    using G = Pair1Ks2;
    constexpr int BM = G::BM, BN = G::BN, STAGES = G::STAGES, MT = G::MT, NT = G::NT, NB = G::NB;
    constexpr int WM = G::WM, WN = G::WN, WARPS = G::WARPS, BYTES = G::BYTES;
    using Stage = typename G::Stage;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    Stage* st = reinterpret_cast<Stage*>(smem_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp / WN, wn = warp % WN, KG = K / 64, nsteps = KG / 2, NBt = (N + 63) / 64;
    const int rows_t = (M + BM - 1) / BM, rt_pairs = (rows_t + 1) >> 1;
    const int cl_id = blockIdx.x >> 1, rank = blockIdx.x & 1;
    const int rt = (cl_id % rt_pairs) * 2 + rank, chunk = cl_id / rt_pairs, m0 = rt * BM;
    const int n_tiles = (N + BN - 1) / BN;
    const int tile_beg = (chunk * n_tiles) / n_chunks, tile_end = ((chunk + 1) * n_tiles) / n_chunks;
    const uint32_t base = shared_of(smem_raw), full = base + G::BAR, empty = full + STAGES * 8;
    const uint32_t peer = empty + STAGES * 8;
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(full + s * 8, 1);
            mbar_init(empty + s * 8, WARPS);
        }
        mbar_init(peer, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    cluster_sync();
    tf_common::pdl_wait();
    if (warp == WARPS) {
        constexpr int total_pieces = 2 + 2 * NB;
        const int rt_a = min(rt, (M - 1) >> 7);
        const uint8_t* a_src = nullptr;
        uint32_t dst = 0, stride = 0, xfer = 0;
        uint64_t pol = 0;
        int bt = 0, sc = 0;
        if (lane < total_pieces) {
            if (lane < 2) {
                const bool is_sa = lane == 1;
                stride = is_sa ? 1024 : 8192;
                xfer = stride;
                a_src = (is_sa ? xs : codes) + static_cast<size_t>(rt_a) * KG * (is_sa ? 512 : 4096);
                dst = is_sa ? offsetof(Stage, sa) : offsetof(Stage, a);
                pol = tf_common::l2_evict_last_policy();
            } else {
                const int bi = lane - 2;
                bt = bi % NB;
                sc = bi / NB;
                stride = sc ? 512 : 4096;
                xfer = stride;
                dst = sc ? offsetof(Stage, sb) + bt * 512 : offsetof(Stage, b) + bt * 4096;
                pol = l2_evict_normal();
            }
        }
        const uint8_t* b_root = sc ? ws : reinterpret_cast<const uint8_t*>(w);
        int gstep = 0;
        for (int tile_id = tile_beg; tile_id < tile_end; ++tile_id) {
            const int tidx = tile_id - tile_beg;
            if (tidx > 0) {
                if (lane == 0) {
                    mbar_arrive_peer(peer, static_cast<uint32_t>(rank ^ 1));
                    mbar_wait(peer, (tidx - 1) & 1);
                }
                __syncwarp();
            }
            const int wtile = min(tile_id * NB + bt, NBt - 1);
            const uint8_t* b_src = b_root + static_cast<size_t>(wtile) * KG * (sc ? 256 : 2048);
            const uint8_t* src = lane < 2 ? a_src : b_src;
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
    const int lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lchunk = lane >> 4;
#if !TF_QMM_FRAG
    const uint32_t sel = 0x6420u + (t >> 1) * 0x1111u;
    const int sh = 4 * (t & 1);
#endif
    for (int tile_id = tile_beg; tile_id < tile_end; ++tile_id) {
        const int tidx = tile_id - tile_beg;
        float acc[MT][NT][4];
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NT; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
        for (int step = 0; step < nsteps; ++step) {
            const int gstep = tidx * nsteps + step, s = gstep % STAGES;
            mbar_wait(full + s * 8, (gstep / STAGES) & 1);
            const Stage& p = st[s];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                uint2 b[NT];
                uint32_t sb[NT];
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const int nt = wn * NT + j;
#if TF_QMM_FRAG
                    b[j] = p.b[nt >> 3][u][(nt & 7) * 32 + g * 4 + t];
#else
                    b[j] = B1 ? frag_b1(&p.b[nt >> 3][u][(nt & 7) * 32], g, t)
                              : frag_b2(&p.b[nt >> 3][u][(nt & 7) * 32], g, sel, sh);
#endif
                    sb[j] = p.sb[nt >> 3][u][(nt & 7) * 8 + g];
                }
                uint32_t a[2][4], sa[2];
                const int r0_0 = wm * (BM / WM), r_0 = r0_0 + lrow;
                qmm_frag::ldmatrix4(a[0], &p.a[0][u][r_0][mma4::chunk<mma4::A4>(r_0, lchunk)]);
                sa[0] = p.sa[0][u][r0_0 + g + (t & 1) * 8];
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    const int cur = i & 1;
                    if (i + 1 < MT) {
                        const int nxt = cur ^ 1, nr0 = wm * (BM / WM) + (i + 1) * 16, nr = nr0 + lrow;
                        qmm_frag::ldmatrix4(a[nxt], &p.a[0][u][nr][mma4::chunk<mma4::A4>(nr, lchunk)]);
                        sa[nxt] = p.sa[0][u][nr0 + g + (t & 1) * 8];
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
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * (BM / WM) + i * 16 + g + h * 8;
                if (row >= M) continue;
                const float iv = inv ? inv[row] : 1.0f;
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const int col = n0 + (wn * NT + j) * 8 + t * 2;
                    if (col >= N) continue;
                    *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(row) * N + col) =
                        __floats2bfloat162_rn(acc[i][j][2 * h] * alpha * iv, acc[i][j][2 * h + 1] * alpha * iv);
                }
            }
    }
    tf_common::pdl_launch();
}

}  // namespace tf_mg4
