// KS=2 FSK per-head (128-col) two-term NVFP4 GEMMs for o_proj M<=64 (sm_12xa).
#pragma once

#include "muse_glimmer_w4a4_pers.cuh"

namespace tf_mg4 {

template <int BM_, int BN_, int WM_, int WN_, int STAGES_>
struct HeadKs2Geo {
    static constexpr int BM = BM_, BN = BN_, WM = WM_, WN = WN_, STAGES = STAGES_, KS = 2, PAIR = 2;
    static constexpr int WARPS = WM * WN, THREADS = WARPS * 32;
    static constexpr int MT = BM / WM / 16, NT = BN / WN / 8, NB = BN / 64;
    struct Stage {
        uint4 a[2][2][BM][2];
        uint32_t sa[2][2][BM];
        uint2 b[NB][2][256];
        uint32_t sb[NB][2][64];
    };
    static constexpr int BYTES = sizeof(Stage), BAR = STAGES * BYTES, SMEM = BAR + 2 * STAGES * 8;
};

using H16_64_Ks2 = HeadKs2Geo<16, 64, 1, 4, 4>;
using H64_64_Ks2 = HeadKs2Geo<64, 64, 2, 2, 3>;
static_assert(H16_64_Ks2::SMEM == 27712 && H64_64_Ks2::SMEM == 41520);

// Per-head KS=2 (1 stage = 1 full 128-col head) two-term FSK GEMM for o_proj (M<=64); bit-exact across M.
template <class G, bool B1 = false>
__device__ __forceinline__ void gemm2_head128_ks2_fsk(const uint8_t* __restrict__ codes,
                                                      const uint8_t* __restrict__ xs,
                                                      const float* __restrict__ inv_head,
                                                      const uint32_t* __restrict__ w, const uint8_t* __restrict__ ws,
                                                      float alpha, __nv_bfloat16* __restrict__ out,
                                                      float* __restrict__ partials, int M, int N, int K, int z_col,
                                                      int splits) {
    constexpr int BM = G::BM, BN = G::BN, STAGES = G::STAGES, MT = G::MT, NT = G::NT, NB = G::NB;
    constexpr int WM = G::WM, WN = G::WN, WARPS = G::WARPS, BYTES = G::BYTES;
    using Stage = typename G::Stage;
    const int rows_t = (M + BM - 1) / BM, grp = blockIdx.x / rows_t, m0 = (blockIdx.x % rows_t) * BM;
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
    const int wm = warp / WN, wn = warp % WN, rt = m0 >> 7, rm = m0 & 127;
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
    constexpr int A_PIECES = 8, PIECES = A_PIECES + 2 * NB;
    const uint8_t* src = nullptr;
    uint32_t dst = 0, stride = 0, xfer = 0;
    uint64_t pol = 0;
    if (warp == 0 && lane < PIECES) {
        if (lane < A_PIECES) {
            const bool is_sa = lane >= 4;
            const int idx = is_sa ? lane - 4 : lane, chunk_b = is_sa ? 512 : 4096;
            stride = chunk_b * 4;
            xfer = is_sa ? BM * 4 : BM * 32;
            src = (is_sa ? xs : codes) + static_cast<size_t>(rt) * KG * (chunk_b * 2) +
                  static_cast<size_t>(idx) * chunk_b + static_cast<size_t>(rm) * (is_sa ? 4 : 32);
            dst = (is_sa ? offsetof(Stage, sa) : offsetof(Stage, a)) + idx * xfer;
            pol = tf_common::l2_evict_last_policy();
        } else {
            const int bi = lane - A_PIECES, bt = bi % NB, sc = bi / NB;
            const int tile = min(n0 / 64 + bt, NBt - 1);
            stride = sc ? 512 : 4096;
            xfer = stride;
            src = (sc ? ws : reinterpret_cast<const uint8_t*>(w)) + static_cast<size_t>(tile) * KG * (sc ? 256 : 2048);
            dst = sc ? offsetof(Stage, sb) + bt * 512 : offsetof(Stage, b) + bt * 4096;
            pol = l2_evict_normal();
        }
    }
    auto issue = [&](int s, int hi) {
        const uint32_t bar = full + s * 8;
        if (lane == 0) mbar_expect(bar, BYTES);
        __syncwarp();
        if (lane < PIECES) bulk(base + s * BYTES + dst, src + static_cast<size_t>(h_beg + hi) * stride, xfer, bar, pol);
    };
    if (warp == 0) {
#pragma unroll
        for (int s = 0; s < STAGES - 1; ++s)
            if (s < nheads_run) issue(s, s);
    }
    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    for (int hi = 0; hi < nheads_run; ++hi) {
        const int s = hi % STAGES, kh = h_beg + hi;
        mbar_wait(full + s * 8, (hi / STAGES) & 1);
        const Stage& p = st[s];
        float sub[MT][NT][4];
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NT; ++j) sub[i][j][0] = sub[i][j][1] = sub[i][j][2] = sub[i][j][3] = 0.0f;
        float sc0[MT], sc1[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int gr0 = m0 + wm * (BM / WM) + i * 16 + g, gr1 = gr0 + 8;
            sc0[i] = (gr0 < M) ? inv_head[static_cast<size_t>(gr0) * n_heads + kh] : 0.0f;
            sc1[i] = (gr1 < M) ? inv_head[static_cast<size_t>(gr1) * n_heads + kh] : 0.0f;
        }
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
            for (int i = 0; i < MT; ++i) {
                const int r0 = wm * (BM / WM) + i * 16, r = r0 + lrow;
                const int ch = mma4::chunk<mma4::A4>(r, lchunk), sidx = r0 + g + (t & 1) * 8;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint32_t a[4];
                    qmm_frag::ldmatrix4(a, &p.a[u][h][r][ch]);
                    const uint32_t sa = p.sa[u][h][sidx];
#pragma unroll
                    for (int j = 0; j < NT; ++j) mma4::mma_fp4(sub[i][j], a, b[j].x, b[j].y, sa, sb[j]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                acc[i][j][0] = __fmaf_rn(sub[i][j][0], sc0[i], acc[i][j][0]);
                acc[i][j][1] = __fmaf_rn(sub[i][j][1], sc0[i], acc[i][j][1]);
                acc[i][j][2] = __fmaf_rn(sub[i][j][2], sc1[i], acc[i][j][2]);
                acc[i][j][3] = __fmaf_rn(sub[i][j][3], sc1[i], acc[i][j][3]);
            }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(empty + s * 8);
        const int next = hi + STAGES - 1;
        if (warp == 0 && next < nheads_run) {
            const int ns = next % STAGES;
            if (hi >= 1) mbar_wait(empty + ns * 8, ((hi - 1) / STAGES) & 1);
            issue(ns, next);
        }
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

}  // namespace tf_mg4
