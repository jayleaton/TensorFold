// Per-head (128-col) two-term NVFP4 GEMM for Muse Glimmer 1.5 attention o_proj.
#pragma once

#include "muse_glimmer_w4a4_core.cuh"

namespace tf_mg4 {

using Head2_64s3 = Geo<64, 128, 2, 4, 3, 1, 2>;
using Head2_64s4 = Geo<64, 128, 2, 4, 4, 1, 2>;
using Head2_128_192 = Geo<128, 192, 2, 4, 3, 1, 2>;
using Head2_64_64 = Geo<64, 64, 2, 2, 4, 1, 2, false, false, false>;
using Head2_128_64 = Geo<128, 64, 4, 2, 4, 1, 2, false, false, false>;
using Head2_192_64 = Geo<192, 64, 6, 2, 5, 1, 2, true, true, true>;
static_assert(Head2_64s3::SMEM == 27696 && Head2_64s4::SMEM == 36928 && Head2_128_192::SMEM == 48432);
static_assert(Head2_64_64::SMEM == 27712 && Head2_128_64::SMEM == 46144 && Head2_192_64::SMEM == 80720 &&
              Head2_64_64::THREADS == 128 && Head2_128_64::THREADS == 256 && Head2_192_64::THREADS == 416);

// Per-head (128-col) two-term NVFP4 GEMM: scales each 128-input head's two-term sub-sum by inv_head[row, head].
template <class G, bool B1 = false>
__device__ __forceinline__ void gemm2_head128(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                              const float* __restrict__ inv_head, const uint32_t* __restrict__ w,
                                              const uint8_t* __restrict__ ws, float alpha,
                                              __nv_bfloat16* __restrict__ out, int M, int N, int K, int group) {
    static_assert(G::PAIR == 2 && G::KS == 1 && !G::COPY && G::BM <= 128, "head128");
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, N, G::BM, G::BN, group);
    const int m0 = at.x, n0 = at.y;
    constexpr int BM = G::BM, STAGES = G::STAGES, PAIR = G::PAIR;
    constexpr int MT = G::MT, NT = G::NT, NB = G::NB, BYTES = G::BYTES, WM = G::WM, WN = G::WN;
    using Stage = typename G::Stage;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    Stage* st = reinterpret_cast<Stage*>(smem_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp / WN, wn = warp % WN;
    const int KG = K / 64, NBt = (N + 63) / 64, steps = KG, n_heads = K / 128;
    const int rt = m0 >> 7, rm = m0 & 127;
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
    constexpr int A_PIECES = BM == 128 ? 2 : 2 * PAIR;
    constexpr int PIECES = A_PIECES + 2 * NB;
    const uint8_t* src = nullptr;
    uint32_t dst = 0, stride = 0, xfer = 0;
    uint64_t pol = 0;
    if (warp == 0 && lane < PIECES) {
        if (lane < A_PIECES) {
            if constexpr (BM == 128) {
                stride = (lane == 0 ? 4096 : 512) * PAIR;
                xfer = stride;
                src = (lane == 0 ? codes : xs) + static_cast<size_t>(rt) * KG * stride;
                dst = lane == 0 ? offsetof(Stage, a) : offsetof(Stage, sa);
            } else {
                const bool is_sa = lane >= PAIR;
                const int uh = is_sa ? lane - PAIR : lane, chunk = is_sa ? 512 : 4096;
                stride = chunk * PAIR;
                xfer = is_sa ? BM * 4 : BM * 32;
                src = (is_sa ? xs : codes) + static_cast<size_t>(rt) * KG * stride + static_cast<size_t>(uh) * chunk +
                      static_cast<size_t>(rm) * (is_sa ? 4 : 32);
                dst = (is_sa ? offsetof(Stage, sa) : offsetof(Stage, a)) + uh * xfer;
            }
            pol = tf_common::l2_evict_last_policy();
        } else {
            const int bt = (lane - A_PIECES) % NB, sc = (lane - A_PIECES) / NB;
            const int tile = min(n0 / 64 + bt, NBt - 1);
            stride = sc ? 256 : 2048;
            xfer = stride;
            src = (sc ? ws : reinterpret_cast<const uint8_t*>(w)) + static_cast<size_t>(tile) * KG * stride;
            dst = sc ? offsetof(Stage, sb) + bt * 256 : offsetof(Stage, b) + bt * 2048;
            pol = G::EVICT_B ? tf_common::l2_evict_first_policy() : l2_evict_normal();
        }
    }
    auto issue = [&](int s, int step) {
        const uint32_t bar = full + s * 8;
        if (lane == 0) mbar_expect(bar, BYTES);
        __syncwarp();
        if (lane < PIECES) bulk(base + s * BYTES + dst, src + static_cast<size_t>(step) * stride, xfer, bar, pol);
    };
    if (warp == 0) {
#pragma unroll
        for (int s = 0; s < STAGES - 1; ++s)
            if (s < steps) issue(s, s);
    }
    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    float sub[MT][NT][4];
    for (int step = 0; step < steps; ++step) {
        if ((step & 1) == 0) {
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < NT; ++j) sub[i][j][0] = sub[i][j][1] = sub[i][j][2] = sub[i][j][3] = 0.0f;
        }
        const int s = step % STAGES;
        mbar_wait(full + s * 8, (step / STAGES) & 1);
        const Stage& p = st[s];
        uint2 b[NT];
        uint32_t sb[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int nt_idx = G::template frag<BF16>(wn, j);
#if TF_QMM_FRAG
            b[j] = p.b[nt_idx >> 3][0][(nt_idx & 7) * 32 + g * 4 + t];
#else
            b[j] = B1 ? frag_b1(&p.b[nt_idx >> 3][0][(nt_idx & 7) * 32], g, t)
                      : frag_b2(&p.b[nt_idx >> 3][0][(nt_idx & 7) * 32], g, sel, sh);
#endif
            sb[j] = p.sb[nt_idx >> 3][0][(nt_idx & 7) * 8 + g];
        }
        if constexpr (BM == 192) {
            const int wr0 = wm * (BM / WM);
            const bool in_hi = wr0 >= 128;
            const int r_base = in_hi ? (wr0 - 128) : wr0;
            auto load_a = [&](uint32_t (&da)[4], uint32_t& dsa, int i, int h) {
                const int r0 = r_base + i * 16, r = r0 + lrow;
                if (in_hi) {
                    qmm_frag::ldmatrix4(da, &p.a1[h][r][mma4::chunk<mma4::A4>(r, lchunk)]);
                    dsa = p.sa1[h][r0 + g + (t & 1) * 8];
                } else {
                    qmm_frag::ldmatrix4(da, &p.a0[h][r][mma4::chunk<mma4::A4>(r, lchunk)]);
                    dsa = p.sa0[h][r0 + g + (t & 1) * 8];
                }
            };
            uint32_t a[2][4], sa[2];
            load_a(a[0], sa[0], 0, 0);
#pragma unroll
            for (int idx = 0; idx < MT * PAIR; ++idx) {
                const int i = idx / PAIR, cur = idx & 1;
                if (idx + 1 < MT * PAIR) load_a(a[cur ^ 1], sa[cur ^ 1], (idx + 1) / PAIR, (idx + 1) % PAIR);
#pragma unroll
                for (int j = 0; j < NT; ++j) mma4::mma_fp4(sub[i][j], a[cur], b[j].x, b[j].y, sa[cur], sb[j]);
            }
        } else {
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int r0 = wm * (BM / WM) + i * 16;
                const int r = r0 + lrow;
#pragma unroll
                for (int h = 0; h < PAIR; ++h) {
                    uint32_t a[4];
                    qmm_frag::ldmatrix4(a, &p.a[0][h][r][mma4::chunk<mma4::A4>(r, lchunk)]);
                    const uint32_t sa = p.sa[0][h][r0 + g + (t & 1) * 8];
#pragma unroll
                    for (int j = 0; j < NT; ++j) mma4::mma_fp4(sub[i][j], a, b[j].x, b[j].y, sa, sb[j]);
                }
            }
        }
        if ((step & 1) == 1) {
            const int kh = step >> 1;
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int r0 = m0 + wm * (BM / WM) + i * 16 + g;
                const int r1 = r0 + 8;
                const float sc0 = (r0 < M) ? inv_head[static_cast<size_t>(r0) * n_heads + kh] : 0.0f;
                const float sc1 = (r1 < M) ? inv_head[static_cast<size_t>(r1) * n_heads + kh] : 0.0f;
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    acc[i][j][0] = __fmaf_rn(sub[i][j][0], sc0, acc[i][j][0]);
                    acc[i][j][1] = __fmaf_rn(sub[i][j][1], sc0, acc[i][j][1]);
                    acc[i][j][2] = __fmaf_rn(sub[i][j][2], sc1, acc[i][j][2]);
                    acc[i][j][3] = __fmaf_rn(sub[i][j][3], sc1, acc[i][j][3]);
                }
            }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(empty + s * 8);
        const int next = step + STAGES - 1;
        if (warp == 0 && next < steps) {
            const int ns = next % STAGES;
            if (step >= 1) mbar_wait(empty + ns * 8, ((step - 1) / STAGES) & 1);
            issue(ns, next);
        }
    }
    tf_common::pdl_launch();
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int r0 = m0 + wm * (BM / WM) + i * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int nt_idx = G::template frag<BF16>(wn, j);
            const int c = n0 + nt_idx * 8 + t * 2;
            if (r0 < M && c < N)
                *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(r0) * N + c) =
                    __floats2bfloat162_rn(acc[i][j][0] * alpha, acc[i][j][1] * alpha);
            if (r1 < M && c < N)
                *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(r1) * N + c) =
                    __floats2bfloat162_rn(acc[i][j][2] * alpha, acc[i][j][3] * alpha);
        }
    }
}

// Batch-invariant 2-zone Fixed-Zone Split-K per-head (128-col) two-term NVFP4 GEMM for o_proj.
template <class G, bool B1 = false>
__device__ __forceinline__ void gemm2_head128_fsk(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                                  const float* __restrict__ inv_head, const uint32_t* __restrict__ w,
                                                  const uint8_t* __restrict__ ws, float alpha,
                                                  __nv_bfloat16* __restrict__ out, float* __restrict__ partials, int M,
                                                  int N, int K, int z_col, int splits) {
    static_assert(G::PAIR == 2 && G::KS == 1 && (G::BM <= 128 || G::BM == 192), "head128_fsk");
    constexpr int BM = G::BM, BN = G::BN, STAGES = G::STAGES, PAIR = G::PAIR;
    constexpr int MT = G::MT, NT = G::NT, NB = G::NB, BYTES = G::BYTES, WM = G::WM, WN = G::WN;
    using Stage = typename G::Stage;
    const int rows_t = (M + BM - 1) / BM;
    const int grp = blockIdx.x / rows_t;
    const int rt_blk = blockIdx.x % rows_t;
    const int m0 = rt_blk * BM;
    const int KG = K / 64, NBt = (N + 63) / 64, n_heads = K / 128;
    const int c0 = z_col / BN;
    const int c1 = (N - z_col + BN - 1) / BN;
    const bool is_split = grp >= c0;
    int n0, split_id = 0, step_beg = 0, step_end = KG;
    if (!is_split) {
        n0 = grp * BN;
    } else {
        const int u = grp - c0;
        split_id = u / c1;
        n0 = z_col + (u % c1) * BN;
        const int h_beg = (n_heads * split_id) / splits;
        const int h_end = (n_heads * (split_id + 1)) / splits;
        step_beg = h_beg * 2;
        step_end = h_end * 2;
    }
    const int nsteps = step_end - step_beg;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    Stage* st = reinterpret_cast<Stage*>(smem_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp / WN, wn = warp % WN;
    const int rt = m0 >> 7, rm = m0 & 127;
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
    constexpr int A_PIECES = BM == 128 ? 2 : (BM == 192 ? 6 : 2 * PAIR);
    constexpr int PROD = G::COPY ? G::WARPS : 0, PIECES = A_PIECES + 2 * NB;
    const uint8_t* src = nullptr;
    uint32_t dst = 0, stride = 0, xfer = 0;
    uint64_t pol = 0;
    if (warp == PROD && lane < PIECES) {
        if (lane < A_PIECES) {
            if constexpr (BM == 128) {
                stride = (lane == 0 ? 4096 : 512) * PAIR;
                xfer = stride;
                src = (lane == 0 ? codes : xs) + static_cast<size_t>(rt) * KG * stride;
                dst = lane == 0 ? offsetof(Stage, a) : offsetof(Stage, sa);
            } else if constexpr (BM == 192) {
                const int tr1 = min(1, (M - 1) >> 7);
                if (lane == 0) {
                    stride = 8192;
                    xfer = 8192;
                    src = codes;
                    dst = offsetof(Stage, a0);
                } else if (lane == 1) {
                    stride = 1024;
                    xfer = 1024;
                    src = xs;
                    dst = offsetof(Stage, sa0);
                } else if (lane < 4) {
                    const int h = lane - 2;
                    stride = 8192;
                    xfer = 2048;
                    src = codes + static_cast<size_t>(tr1) * KG * 8192 + static_cast<size_t>(h) * 4096;
                    dst = offsetof(Stage, a1) + h * 2048;
                } else {
                    const int h = lane - 4;
                    stride = 1024;
                    xfer = 256;
                    src = xs + static_cast<size_t>(tr1) * KG * 1024 + static_cast<size_t>(h) * 512;
                    dst = offsetof(Stage, sa1) + h * 256;
                }
            } else {
                const bool is_sa = lane >= PAIR;
                const int uh = is_sa ? lane - PAIR : lane, chunk = is_sa ? 512 : 4096;
                stride = chunk * PAIR;
                xfer = is_sa ? BM * 4 : BM * 32;
                src = (is_sa ? xs : codes) + static_cast<size_t>(rt) * KG * stride + static_cast<size_t>(uh) * chunk +
                      static_cast<size_t>(rm) * (is_sa ? 4 : 32);
                dst = (is_sa ? offsetof(Stage, sa) : offsetof(Stage, a)) + uh * xfer;
            }
            pol = tf_common::l2_evict_last_policy();
        } else {
            const int bt = (lane - A_PIECES) % NB, sc = (lane - A_PIECES) / NB;
            const int tile = min(n0 / 64 + bt, NBt - 1);
            stride = sc ? 256 : 2048;
            xfer = stride;
            src = (sc ? ws : reinterpret_cast<const uint8_t*>(w)) + static_cast<size_t>(tile) * KG * stride;
            dst = sc ? offsetof(Stage, sb) + bt * 256 : offsetof(Stage, b) + bt * 2048;
            pol = G::EVICT_B ? tf_common::l2_evict_first_policy() : l2_evict_normal();
        }
    }
    auto issue = [&](int s, int step) {
        const uint32_t bar = full + s * 8;
        if (lane == 0) mbar_expect(bar, BYTES);
        __syncwarp();
        if (lane < PIECES)
            bulk(base + s * BYTES + dst, src + static_cast<size_t>(step_beg + step) * stride, xfer, bar, pol);
    };
    if constexpr (G::COPY) {
        if (warp == PROD) {
            for (int step = 0; step < nsteps; ++step) {
                const int s = step % STAGES;
                if (step >= STAGES) mbar_wait(empty + s * 8, (step / STAGES - 1) & 1);
                issue(s, step);
            }
            for (int step = nsteps > STAGES ? nsteps - STAGES : 0; step < nsteps; ++step)
                mbar_wait(full + (step % STAGES) * 8, (step / STAGES) & 1);
            return;
        }
    } else if (warp == 0) {
#pragma unroll
        for (int s = 0; s < STAGES - 1; ++s)
            if (s < nsteps) issue(s, s);
    }
    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    float sub[MT][NT][4];
    for (int step = 0; step < nsteps; ++step) {
        if ((step & 1) == 0) {
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < NT; ++j) sub[i][j][0] = sub[i][j][1] = sub[i][j][2] = sub[i][j][3] = 0.0f;
        }
        const int s = step % STAGES;
        mbar_wait(full + s * 8, (step / STAGES) & 1);
        const Stage& p = st[s];
        uint2 b[NT];
        uint32_t sb[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int nt_idx = G::template frag<BF16>(wn, j);
#if TF_QMM_FRAG
            b[j] = p.b[nt_idx >> 3][0][(nt_idx & 7) * 32 + g * 4 + t];
#else
            b[j] = B1 ? frag_b1(&p.b[nt_idx >> 3][0][(nt_idx & 7) * 32], g, t)
                      : frag_b2(&p.b[nt_idx >> 3][0][(nt_idx & 7) * 32], g, sel, sh);
#endif
            sb[j] = p.sb[nt_idx >> 3][0][(nt_idx & 7) * 8 + g];
        }
        if constexpr (BM == 192) {
            const int wr0 = wm * (BM / WM);
            const bool in_hi = wr0 >= 128;
            const int r_base = in_hi ? (wr0 - 128) : wr0;
            auto load_a = [&](uint32_t (&da)[4], uint32_t& dsa, int i, int h) {
                const int r0 = r_base + i * 16, r = r0 + lrow;
                if (in_hi) {
                    qmm_frag::ldmatrix4(da, &p.a1[h][r][mma4::chunk<mma4::A4>(r, lchunk)]);
                    dsa = p.sa1[h][r0 + g + (t & 1) * 8];
                } else {
                    qmm_frag::ldmatrix4(da, &p.a0[h][r][mma4::chunk<mma4::A4>(r, lchunk)]);
                    dsa = p.sa0[h][r0 + g + (t & 1) * 8];
                }
            };
            uint32_t a[2][4], sa[2];
            load_a(a[0], sa[0], 0, 0);
#pragma unroll
            for (int idx = 0; idx < MT * PAIR; ++idx) {
                const int i = idx / PAIR, cur = idx & 1;
                if (idx + 1 < MT * PAIR) load_a(a[cur ^ 1], sa[cur ^ 1], (idx + 1) / PAIR, (idx + 1) % PAIR);
#pragma unroll
                for (int j = 0; j < NT; ++j) mma4::mma_fp4(sub[i][j], a[cur], b[j].x, b[j].y, sa[cur], sb[j]);
            }
        } else {
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int r0 = wm * (BM / WM) + i * 16;
                const int r = r0 + lrow;
#pragma unroll
                for (int h = 0; h < PAIR; ++h) {
                    uint32_t a[4];
                    qmm_frag::ldmatrix4(a, &p.a[0][h][r][mma4::chunk<mma4::A4>(r, lchunk)]);
                    const uint32_t sa = p.sa[0][h][r0 + g + (t & 1) * 8];
#pragma unroll
                    for (int j = 0; j < NT; ++j) mma4::mma_fp4(sub[i][j], a, b[j].x, b[j].y, sa, sb[j]);
                }
            }
        }
        if ((step & 1) == 1) {
            const int kh = (step_beg + step) >> 1;
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int r0 = m0 + wm * (BM / WM) + i * 16 + g;
                const int r1 = r0 + 8;
                const float sc0 = (r0 < M) ? inv_head[static_cast<size_t>(r0) * n_heads + kh] : 0.0f;
                const float sc1 = (r1 < M) ? inv_head[static_cast<size_t>(r1) * n_heads + kh] : 0.0f;
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    acc[i][j][0] = __fmaf_rn(sub[i][j][0], sc0, acc[i][j][0]);
                    acc[i][j][1] = __fmaf_rn(sub[i][j][1], sc0, acc[i][j][1]);
                    acc[i][j][2] = __fmaf_rn(sub[i][j][2], sc1, acc[i][j][2]);
                    acc[i][j][3] = __fmaf_rn(sub[i][j][3], sc1, acc[i][j][3]);
                }
            }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(empty + s * 8);
        if constexpr (!G::COPY) {
            const int next = step + STAGES - 1;
            if (warp == 0 && next < nsteps) {
                const int ns = next % STAGES;
                if (step >= 1) mbar_wait(empty + ns * 8, ((step - 1) / STAGES) & 1);
                issue(ns, next);
            }
        }
    }
    if (!is_split) {
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int r0 = m0 + wm * (BM / WM) + i * 16 + g;
            const int r1 = r0 + 8;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int nt_idx = G::template frag<BF16>(wn, j);
                const int c = n0 + nt_idx * 8 + t * 2;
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
            const int r0 = m0 + wm * (BM / WM) + i * 16 + g;
            const int r1 = r0 + 8;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int nt_idx = G::template frag<BF16>(wn, j);
                const int c = n0 + nt_idx * 8 + t * 2;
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

}  // namespace tf_mg4
