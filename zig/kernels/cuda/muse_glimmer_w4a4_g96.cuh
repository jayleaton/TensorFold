// Symmetric BM=96 KS=2 two-term NVFP4 GEMM tiles (Geo96Ks2) for Muse Glimmer 1.5 verify (M in 129..192, 1 block/SM).
#pragma once

#include "muse_glimmer_w4a4_fsk.cuh"

namespace tf_mg4 {

template <int NB>
struct StageMem96Ks2 {
    uint4 a[2][2][96][2];
    uint32_t sa[2][2][96];
    uint2 b[NB][2][256];
    uint32_t sb[NB][2][64];
};

template <int STAGES_, bool EVICT_B_>
struct Geo96Ks2 {
    static constexpr int BM = 96, BN = 128, WM = 2, WN = 4, STAGES = STAGES_, KS = 2, PAIR = 2;
    static constexpr bool COPY = true, DB_A = true, EVICT_B = EVICT_B_;
    static constexpr int WARPS = WM * WN, THREADS = (WARPS + 1) * 32;
    static constexpr int MT = BM / WM / 16, NT = BN / WN / 8, NB = BN / 64;
    using Stage = StageMem96Ks2<NB>;
    static constexpr int BYTES = sizeof(Stage), BAR = STAGES * BYTES;
    static constexpr int SMEM = BAR + 2 * STAGES * 8;
    template <int OUT>
    __device__ static constexpr int frag(int wn, int j) {
        return OUT != BF16 ? (j < NT / 2 ? wn * (NT / 2) + j : (NB / 2) * 8 + wn * (NT / 2) + j - NT / 2) : wn * NT + j;
    }
    static_assert(BYTES == KS * (PAIR * BM * 36 + NB * 2304), "StageMem96Ks2 matches bulk transfer bytes");
};

using Geo96Swi = Geo96Ks2<4, false>;
using Geo96Lm = Geo96Ks2<4, false>;
using Head96_128_Ks2 = Geo96Ks2<4, false>;
static_assert(Geo96Swi::SMEM == 92224 && Geo96Swi::THREADS == 288);
static_assert(Geo96Lm::SMEM == 92224 && Geo96Lm::THREADS == 288);
static_assert(Head96_128_Ks2::SMEM == 92224 && Head96_128_Ks2::THREADS == 288);

// Two-term BM=96 KS=2 mainloop over K-steps [0, K/128); spans 128-row A tiles via 8 or 16 TMA pieces; false on COPY.
template <class G, int OUT, bool B1 = false>
__device__ __forceinline__ bool mainloop96_ks2(const Operands& o, int m0, int n0, float (&acc)[G::MT][G::NT][4]) {
    constexpr int BM = G::BM, STAGES = G::STAGES, PAIR = G::PAIR, NB = G::NB, BYTES = G::BYTES;
    constexpr int MT = G::MT, NT = G::NT, WM = G::WM, WN = G::WN;
    using Stage = typename G::Stage;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    Stage* st = reinterpret_cast<Stage*>(smem_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp / WN, wn = warp % WN, KG = o.K / 64, nsteps = KG / 2, NBt = (o.N + 63) / 64;
#if !TF_QMM_FRAG
    const uint32_t sel = 0x6420u + (t >> 1) * 0x1111u;
    const int sh = 4 * (t & 1);
#endif
    const uint32_t base = shared_of(smem_raw), full = base + G::BAR, empty = full + STAGES * 8;
    const int lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lchunk = lane >> 4;
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(full + s * 8, 1);
            mbar_init(empty + s * 8, G::WARPS);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    tf_common::pdl_wait();

    if (warp == G::WARPS) {
        const int max_rt = (o.M - 1) >> 7;
        const int rt0 = min(m0 >> 7, max_rt), rm0 = m0 & 127;
        const int n0_rows = min(BM, 128 - rm0), n1_rows = BM - n0_rows;
        const int rt1 = min((m0 >> 7) + 1, max_rt);
        const int b_off = n1_rows > 0 ? 16 : 8, total_pieces = b_off + 2 * NB;
        const uint8_t* src = nullptr;
        uint32_t dst = 0, stride = 0, xfer = 0;
        uint64_t pol = 0;
        if (lane < total_pieces) {
            if (lane < b_off) {
                const bool p1 = lane >= 8;
                const int l = p1 ? lane - 8 : lane;
                const bool is_sa = l >= 4;
                const int idx = is_sa ? l - 4 : l, kk = idx >> 1, h = idx & 1;
                const int row_b = is_sa ? 4 : 32, plane_b = is_sa ? 512 : 4096;
                stride = plane_b * 4;
                xfer = (p1 ? n1_rows : n0_rows) * row_b;
                src = (is_sa ? o.xs : o.codes) + static_cast<size_t>(p1 ? rt1 : rt0) * KG * (plane_b * 2) +
                      static_cast<size_t>(kk * 2 + h) * plane_b + (p1 ? 0 : static_cast<size_t>(rm0) * row_b);
                dst = (is_sa ? offsetof(Stage, sa) : offsetof(Stage, a)) + idx * (BM * row_b) +
                      (p1 ? n0_rows * row_b : 0);
                pol = tf_common::l2_evict_last_policy();
            } else {
                const int bi = lane - b_off, bt = bi % NB, sc = bi / NB;
                const bool second = OUT != BF16 && bt >= NB / 2;
                const int tile = min(n0 / 64 + (OUT != BF16 ? bt % (NB / 2) : bt), NBt - 1);
                stride = sc ? 512 : 4096;
                xfer = stride;
                src = (sc ? (second ? o.ws2 : o.ws) : reinterpret_cast<const uint8_t*>(second ? o.w2 : o.w)) +
                      static_cast<size_t>(tile) * KG * (sc ? 256 : 2048);
                dst = sc ? offsetof(Stage, sb) + bt * 512 : offsetof(Stage, b) + bt * 4096;
                pol = G::EVICT_B ? tf_common::l2_evict_first_policy() : l2_evict_normal();
            }
        }
        for (int step = 0; step < nsteps; ++step) {
            const int s = step % STAGES;
            if (step >= STAGES) mbar_wait(empty + s * 8, (step / STAGES - 1) & 1);
            const uint32_t bar = full + s * 8;
            if (lane == 0) mbar_expect(bar, BYTES);
            __syncwarp();
            if (lane < total_pieces)
                bulk(base + s * BYTES + dst, src + static_cast<size_t>(step) * stride, xfer, bar, pol);
        }
        for (int step = nsteps > STAGES ? nsteps - STAGES : 0; step < nsteps; ++step)
            mbar_wait(full + (step % STAGES) * 8, (step / STAGES) & 1);
        return false;
    }

#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    for (int step = 0; step < nsteps; ++step) {
        const int s = step % STAGES;
        mbar_wait(full + s * 8, (step / STAGES) & 1);
        const Stage& p = st[s];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint2 b[NT];
            uint32_t sb[NT];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int nt = G::template frag<OUT>(wn, j);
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
            qmm_frag::ldmatrix4(a[0], &p.a[u][0][r_0][mma4::chunk<mma4::A4>(r_0, lchunk)]);
            sa[0] = p.sa[u][0][r0_0 + g + (t & 1) * 8];
#pragma unroll
            for (int idx = 0; idx < MT * PAIR; ++idx) {
                const int i = idx / PAIR, cur = idx & 1;
                if (idx + 1 < MT * PAIR) {
                    const int ni = (idx + 1) / PAIR, nh = (idx + 1) % PAIR, nxt = cur ^ 1;
                    const int nr0 = wm * (BM / WM) + ni * 16, nr = nr0 + lrow;
                    qmm_frag::ldmatrix4(a[nxt], &p.a[u][nh][nr][mma4::chunk<mma4::A4>(nr, lchunk)]);
                    sa[nxt] = p.sa[u][nh][nr0 + g + (t & 1) * 8];
                }
#pragma unroll
                for (int j = 0; j < NT; ++j) mma4::mma_fp4(acc[i][j], a[cur], b[j].x, b[j].y, sa[cur], sb[j]);
            }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(empty + s * 8);
    }
    return true;
}

// Fused gate|up + SwiGLU + two-term NVFP4 quant on Geo96Swi (BM=96, KS=2, 1 block/SM); bit-exact across M.
template <bool B1 = false>
__device__ __forceinline__ void gemm2_swiglu_d96_q2(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                                    const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                                    const uint8_t* __restrict__ ws, float alpha,
                                                    const uint32_t* __restrict__ w2, const uint8_t* __restrict__ ws2,
                                                    float alpha2, float g_out, uint8_t* __restrict__ codes_out,
                                                    uint8_t* __restrict__ scales_out, int M, int N, int K, int group) {
    using G = Geo96Swi;
    constexpr int BM = G::BM, WM = G::WM, WN = G::WN, MT = G::MT, NT = G::NT, NB = G::NB, LD = 72, C_THR = 256;
    static_assert(BM * LD * 2 <= G::SMEM, "96x64 SwiGLU tile fits in Geo96Swi SMEM");
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp / WN, wn = warp % WN;
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, N, BM, 64, group);
    const int m0 = at.x, n0 = at.y;
    float acc[MT][NT][4];
    if (!mainloop96_ks2<G, SWIGLU, B1>(Operands{codes, xs, w, ws, w2, ws2, M, N, K}, m0, n0, acc)) return;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    __nv_bfloat16* s_y = reinterpret_cast<__nv_bfloat16*>(smem_raw);
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r_loc = wm * (BM / WM) + i * 16 + g + h * 8;
            const int row = m0 + r_loc;
            if (row < M) {
                const float iv = inv ? inv[row] : 1.0f;
#pragma unroll
                for (int j = 0; j < NT / 2; ++j) {
                    const int col_loc = (G::template frag<SWIGLU>(wn, j) % (NB * 4)) * 8 + t * 2;
                    if (n0 + col_loc >= N) continue;
                    float v[2];
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float gt = __bfloat162float(__float2bfloat16_rn(acc[i][j][2 * h + e] * alpha * iv));
                        const float u =
                            __bfloat162float(__float2bfloat16_rn(acc[i][j + NT / 2][2 * h + e] * alpha2 * iv));
                        v[e] = __fmul_rn(__fmul_rn(gt, tf_common::sigmoid_rn(gt)), u);
                    }
                    *reinterpret_cast<__nv_bfloat162*>(s_y + r_loc * LD + col_loc) = __floats2bfloat162_rn(v[0], v[1]);
                }
            }
        }
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    const int kg2 = N / 32;
    for (int b = threadIdx.x; b < BM * 4; b += C_THR) {
        const int r_loc = b >> 2, c = b & 3;
        const int row = m0 + r_loc, blk = (n0 >> 4) + c;
        const bool act = row < M && blk * 16 < N;
        uint2 hi = make_uint2(0, 0), lo = make_uint2(0, 0);
        uint32_t sf_hi = 0, sf_lo = 0;
        if (act) {
            const uint4* src = reinterpret_cast<const uint4*>(s_y + r_loc * LD + c * 16);
            float f[16];
            unpack8(src[0], *reinterpret_cast<float(*)[8]>(f));
            unpack8(src[1], *reinterpret_cast<float(*)[8]>(f + 8));
            sf_hi = block4f<true>(f, g_out, hi);
            sf_lo = block4f<false>(f, g_out, lo);
        }
        const int g2 = (blk >> 2) * 2;
        put_coal(codes_out, scales_out, row, g2, c, kg2, hi, sf_hi, act);
        put_coal(codes_out, scales_out, row, g2 + 1, c, kg2, lo, sf_lo, act);
    }
    tf_common::pdl_launch();
}

// Fused Geo96Lm lm_head + softcap(cap) + per-tile argmax (KS=2, 1 block/SM, bit-exact to gemm2_argmax_sc).
template <bool B1 = false>
__device__ __forceinline__ void gemm2_argmax_sc_d96(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                                    const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                                    const uint8_t* __restrict__ ws, float alpha, float cap,
                                                    TilePick* __restrict__ tp, int M, int N, int K, int group) {
    using G = Geo96Lm;
    (void)group;
    float acc[G::MT][G::NT][4];
    {
        const int rows_t0 = (M + G::BM - 1) / G::BM;
        const int m0_init = (blockIdx.x % rows_t0) * G::BM;
        const int n0_init = (blockIdx.x / rows_t0) * G::BN;
        if (!mainloop96_ks2<G, BF16, B1>(Operands{codes, xs, w, ws, nullptr, nullptr, M, N, K}, m0_init, n0_init, acc))
            return;
    }
    argmax_sc_epilogue<G>(acc, inv, alpha, cap, tp, M, N);
}

// Batch-invariant 2-zone FSK per-head (128-col) two-term NVFP4 GEMM on Head96_128_Ks2 (1 stage = 1 full head).
template <bool B1 = false>
__device__ __forceinline__ void gemm2_head128_96_fsk(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                                     const float* __restrict__ inv_head, const uint32_t* __restrict__ w,
                                                     const uint8_t* __restrict__ ws, float alpha,
                                                     __nv_bfloat16* __restrict__ out, float* __restrict__ partials,
                                                     int M, int N, int K, int z_col, int splits) {
    using G = Head96_128_Ks2;
    constexpr int BM = G::BM, BN = G::BN, STAGES = G::STAGES, MT = G::MT, NT = G::NT, NB = G::NB;
    constexpr int WM = G::WM, WN = G::WN, WARPS = G::WARPS, BYTES = G::BYTES;
    using Stage = typename G::Stage;
    const int rows_t = (M + BM - 1) / BM;
    const int grp = blockIdx.x / rows_t, m0 = (blockIdx.x % rows_t) * BM;
    const int KG = K / 64, NBt = (N + 63) / 64, n_heads = K / 128;
    const int c0 = z_col / BN, c1 = (N - z_col + BN - 1) / BN;
    const bool is_split = grp >= c0;
    int n0, split_id = 0, h_beg = 0, h_end = n_heads;
    if (!is_split) {
        n0 = grp * BN;
    } else {
        const int u = grp - c0;
        split_id = u / c1;
        n0 = z_col + (u % c1) * BN;
        h_beg = (n_heads * split_id) / splits;
        h_end = (n_heads * (split_id + 1)) / splits;
    }
    const int nheads_run = h_end - h_beg;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    Stage* st = reinterpret_cast<Stage*>(smem_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp / WN, wn = warp % WN;
#if !TF_QMM_FRAG
    const uint32_t sel = 0x6420u + (t >> 1) * 0x1111u;
    const int sh = 4 * (t & 1);
#endif
    const uint32_t base = shared_of(smem_raw), full = base + G::BAR, empty = full + STAGES * 8;
    const int lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lchunk = lane >> 4;
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(full + s * 8, 1);
            mbar_init(empty + s * 8, WARPS);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    tf_common::pdl_wait();

    if (warp == WARPS) {
        const int max_rt = (M - 1) >> 7;
        const int rt0 = min(m0 >> 7, max_rt), rm0 = m0 & 127;
        const int n0_rows = min(BM, 128 - rm0), n1_rows = BM - n0_rows;
        const int rt1 = min((m0 >> 7) + 1, max_rt);
        const int b_off = n1_rows > 0 ? 16 : 8, total_pieces = b_off + 2 * NB;
        const uint8_t* src = nullptr;
        uint32_t dst = 0, stride = 0, xfer = 0;
        uint64_t pol = 0;
        if (lane < total_pieces) {
            if (lane < b_off) {
                const bool p1 = lane >= 8;
                const int l = p1 ? lane - 8 : lane;
                const bool is_sa = l >= 4;
                const int idx = is_sa ? l - 4 : l, kk = idx >> 1, h = idx & 1;
                const int row_b = is_sa ? 4 : 32, plane_b = is_sa ? 512 : 4096;
                stride = plane_b * 4;
                xfer = (p1 ? n1_rows : n0_rows) * row_b;
                src = (is_sa ? xs : codes) + static_cast<size_t>(p1 ? rt1 : rt0) * KG * (plane_b * 2) +
                      static_cast<size_t>(kk * 2 + h) * plane_b + (p1 ? 0 : static_cast<size_t>(rm0) * row_b);
                dst = (is_sa ? offsetof(Stage, sa) : offsetof(Stage, a)) + idx * (BM * row_b) +
                      (p1 ? n0_rows * row_b : 0);
                pol = tf_common::l2_evict_last_policy();
            } else {
                const int bi = lane - b_off, bt = bi % NB, sc = bi / NB;
                const int tile = min(n0 / 64 + bt, NBt - 1);
                stride = sc ? 512 : 4096;
                xfer = stride;
                src = (sc ? ws : reinterpret_cast<const uint8_t*>(w)) +
                      static_cast<size_t>(tile) * KG * (sc ? 256 : 2048);
                dst = sc ? offsetof(Stage, sb) + bt * 512 : offsetof(Stage, b) + bt * 4096;
                pol = l2_evict_normal();
            }
        }
        for (int hi = 0; hi < nheads_run; ++hi) {
            const int s = hi % STAGES;
            if (hi >= STAGES) mbar_wait(empty + s * 8, (hi / STAGES - 1) & 1);
            const uint32_t bar = full + s * 8;
            if (lane == 0) mbar_expect(bar, BYTES);
            __syncwarp();
            if (lane < total_pieces)
                bulk(base + s * BYTES + dst, src + static_cast<size_t>(h_beg + hi) * stride, xfer, bar, pol);
        }
        for (int hi = nheads_run > STAGES ? nheads_run - STAGES : 0; hi < nheads_run; ++hi)
            mbar_wait(full + (hi % STAGES) * 8, (hi / STAGES) & 1);
        return;
    }

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    for (int hi = 0; hi < nheads_run; ++hi) {
        const int s = hi % STAGES;
        mbar_wait(full + s * 8, (hi / STAGES) & 1);
        const Stage& p = st[s];
        const int kh = h_beg + hi;
        uint2 b0[NT], b1[NT];
        uint32_t sb0[NT], sb1[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int nt_idx = wn * NT + j;
#if TF_QMM_FRAG
            b0[j] = p.b[nt_idx >> 3][0][(nt_idx & 7) * 32 + g * 4 + t];
            b1[j] = p.b[nt_idx >> 3][1][(nt_idx & 7) * 32 + g * 4 + t];
#else
            b0[j] = B1 ? frag_b1(&p.b[nt_idx >> 3][0][(nt_idx & 7) * 32], g, t)
                       : frag_b2(&p.b[nt_idx >> 3][0][(nt_idx & 7) * 32], g, sel, sh);
            b1[j] = B1 ? frag_b1(&p.b[nt_idx >> 3][1][(nt_idx & 7) * 32], g, t)
                       : frag_b2(&p.b[nt_idx >> 3][1][(nt_idx & 7) * 32], g, sel, sh);
#endif
            sb0[j] = p.sb[nt_idx >> 3][0][(nt_idx & 7) * 8 + g];
            sb1[j] = p.sb[nt_idx >> 3][1][(nt_idx & 7) * 8 + g];
        }
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            float sub[NT][4];
#pragma unroll
            for (int j = 0; j < NT; ++j) sub[j][0] = sub[j][1] = sub[j][2] = sub[j][3] = 0.0f;
            const int r0 = wm * (BM / WM) + i * 16, r = r0 + lrow;
            const int ch = mma4::chunk<mma4::A4>(r, lchunk), sidx = r0 + g + (t & 1) * 8;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t a[4];
                qmm_frag::ldmatrix4(a, &p.a[0][h][r][ch]);
                const uint32_t sa = p.sa[0][h][sidx];
#pragma unroll
                for (int j = 0; j < NT; ++j) mma4::mma_fp4(sub[j], a, b0[j].x, b0[j].y, sa, sb0[j]);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t a[4];
                qmm_frag::ldmatrix4(a, &p.a[1][h][r][ch]);
                const uint32_t sa = p.sa[1][h][sidx];
#pragma unroll
                for (int j = 0; j < NT; ++j) mma4::mma_fp4(sub[j], a, b1[j].x, b1[j].y, sa, sb1[j]);
            }
            const int gr0 = m0 + r0 + g, gr1 = gr0 + 8;
            const float sc0 = (gr0 < M) ? inv_head[static_cast<size_t>(gr0) * n_heads + kh] : 0.0f;
            const float sc1 = (gr1 < M) ? inv_head[static_cast<size_t>(gr1) * n_heads + kh] : 0.0f;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                acc[i][j][0] = __fmaf_rn(sub[j][0], sc0, acc[i][j][0]);
                acc[i][j][1] = __fmaf_rn(sub[j][1], sc0, acc[i][j][1]);
                acc[i][j][2] = __fmaf_rn(sub[j][2], sc1, acc[i][j][2]);
                acc[i][j][3] = __fmaf_rn(sub[j][3], sc1, acc[i][j][3]);
            }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(empty + s * 8);
    }
    if (!is_split) {
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int r0 = m0 + wm * (BM / WM) + i * 16 + g, r1 = r0 + 8;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int c = n0 + (wn * NT + j) * 8 + t * 2;
                if (r0 < M && c < N)
                    *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(r0) * N + c) =
                        __floats2bfloat162_rn(acc[i][j][0] * alpha, acc[i][j][1] * alpha);
                if (r1 < M && c < N)
                    *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(r1) * N + c) =
                        __floats2bfloat162_rn(acc[i][j][2] * alpha, acc[i][j][3] * alpha);
            }
        }
    } else {
        const int split_w = N - z_col;
        float* dst_base = partials + static_cast<size_t>(split_id) * M * split_w;
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int r0 = m0 + wm * (BM / WM) + i * 16 + g, r1 = r0 + 8;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int c = n0 + (wn * NT + j) * 8 + t * 2;
                if (r0 < M && c < N)
                    *reinterpret_cast<float2*>(dst_base + static_cast<size_t>(r0) * split_w + (c - z_col)) =
                        make_float2(acc[i][j][0], acc[i][j][1]);
                if (r1 < M && c < N)
                    *reinterpret_cast<float2*>(dst_base + static_cast<size_t>(r1) * split_w + (c - z_col)) =
                        make_float2(acc[i][j][2], acc[i][j][3]);
            }
        }
    }
    tf_common::pdl_launch();
}

using Dec2Out192N192 = Geo<192, 192, 2, 8, 4, 1, 2, false, true, true>;
using Geo128_64_Ks2 = Geo<128, 64, 4, 2, 4, 2, 2, true, true, true>;
using Pair2Ks2 = Geo<128, 128, 2, 4, 3, 2, 2, true, true, true>;
static_assert(Dec2Out192N192::SMEM == 83008 && Dec2Out192N192::THREADS == 512);
static_assert(Geo128_64_Ks2::SMEM == 92224 && Geo128_64_Ks2::THREADS == 288);
static_assert(Pair2Ks2::SMEM == 82992 && Pair2Ks2::THREADS == 288);

// Two-term BF16 GEMM on Geo96Swi (BM=96, BN=128, KS=2, 1 block/SM, 0 spills), optional fused softcap(cap).
template <bool B1 = false, bool SC = false>
__device__ __forceinline__ void gemm2_d96(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                          const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                          const uint8_t* __restrict__ ws, float alpha, float cap,
                                          __nv_bfloat16* __restrict__ out, int M, int N, int K, int group) {
    using G = Geo96Swi;
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, N, G::BM, G::BN, group);
    float acc[G::MT][G::NT][4];
    if (!mainloop96_ks2<G, BF16, B1>(Operands{codes, xs, w, ws, nullptr, nullptr, M, N, K}, at.x, at.y, acc)) return;
    tf_common::pdl_launch();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp / G::WN, wn = warp % G::WN;
#pragma unroll
    for (int i = 0; i < G::MT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = at.x + wm * (G::BM / G::WM) + i * 16 + g + h * 8;
            if (row >= M) continue;
            const float iv = inv ? inv[row] : 1.0f;
#pragma unroll
            for (int j = 0; j < G::NT; ++j) {
                const int col = at.y + G::template frag<BF16>(wn, j) * 8 + t * 2;
                if (col >= N) continue;
                float v0 = acc[i][j][2 * h] * alpha * iv, v1 = acc[i][j][2 * h + 1] * alpha * iv;
                if constexpr (SC) {
                    v0 = softcap_bf16(bf16_rn(v0), cap);
                    v1 = softcap_bf16(bf16_rn(v1), cap);
                }
                *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(row) * N + col) =
                    __floats2bfloat162_rn(v0, v1);
            }
        }
}

// Two-term BF16 GEMM + fused softcap(cap) on Pair2 (BM=128, BN=128, 2 blocks/SM, 0 spills); bit-exact to gemm2+sc.
template <bool B1 = false>
__device__ __forceinline__ void gemm2_sc(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                         const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                         const uint8_t* __restrict__ ws, float alpha, float cap,
                                         __nv_bfloat16* __restrict__ out, int M, int N, int K, int group) {
    using G = Pair2;
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, N, G::BM, G::BN, group);
    float acc[G::MT][G::NT][4];
    if (!mainloop_range<G, B1>(Operands{codes, xs, w, ws, nullptr, nullptr, M, N, K}, at.x, at.y, 0, K / 64, acc))
        return;
    tf_common::pdl_launch();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp / G::WN, wn = warp % G::WN;
#pragma unroll
    for (int i = 0; i < G::MT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = at.x + wm * (G::BM / G::WM) + i * 16 + g + h * 8;
            if (row >= M) continue;
            const float iv = inv ? inv[row] : 1.0f;
#pragma unroll
            for (int j = 0; j < G::NT; ++j) {
                const int col = at.y + G::template frag<BF16>(wn, j) * 8 + t * 2;
                if (col >= N) continue;
                const float v0 = softcap_bf16(bf16_rn(acc[i][j][2 * h] * alpha * iv), cap);
                const float v1 = softcap_bf16(bf16_rn(acc[i][j][2 * h + 1] * alpha * iv), cap);
                *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(row) * N + col) =
                    __floats2bfloat162_rn(v0, v1);
            }
        }
}

// Single-wave 192x192 two-term BF16 GEMM (M <= 192, 512 threads, 0 spills); bit-exact to Narrow2 and Pair2.
template <bool B1 = false>
__device__ __forceinline__ void gemm2_d192_n192(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                                const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                                const uint8_t* __restrict__ ws, float alpha,
                                                __nv_bfloat16* __restrict__ out, int M, int N, int K) {
    using G = Dec2Out192N192;
    constexpr int BM = G::BM, BN = G::BN, WM = G::WM, WN = G::WN, MT = G::MT, NT = G::NT;
    const int n0 = blockIdx.x * BN;
    float acc[MT][NT][4];
    if (!mainloop_range<G, B1>(Operands{codes, xs, w, ws, nullptr, nullptr, M, N, K}, 0, n0, 0, K / 64, acc)) return;
    tf_common::pdl_launch();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp / WN, wn = warp % WN;
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = wm * (BM / WM) + i * 16 + g + h * 8;
            if (row >= M) continue;
            const float iv = inv ? inv[row] : 1.0f;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int col = n0 + G::template frag<BF16>(wn, j) * 8 + t * 2;
                if (col >= N) continue;
                *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(row) * N + col) =
                    __floats2bfloat162_rn(acc[i][j][2 * h] * alpha * iv, acc[i][j][2 * h + 1] * alpha * iv);
            }
        }
}

}  // namespace tf_mg4
