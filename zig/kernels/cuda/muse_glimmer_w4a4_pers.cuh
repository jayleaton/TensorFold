// Persistent 2-CTA cluster-locked KS=2 NVFP4 GEMM kernels for Muse Glimmer 1.5 verify and drafter (sm_12xa).
#pragma once

#include "muse_glimmer_w4a4_g96.cuh"

namespace tf_mg4 {

constexpr int G96_PERS_SMEM = Geo96Swi::SMEM + 16;
constexpr int SWI96_REG_Q_OFF = G96_PERS_SMEM;
constexpr int SWI96_REG_SF_OFF = SWI96_REG_Q_OFF + 96 * 2 * 4 * 8;
constexpr int SWI96_REG_SMEM = SWI96_REG_SF_OFF + 96 * 2 * 4;
constexpr int P1KS2_PERS_RMAX_OFF = Pair1Ks2::SMEM + 16;
constexpr int P1KS2_PERS_SMEM = P1KS2_PERS_RMAX_OFF + Pair1Ks2::BM * 4;
static_assert(G96_PERS_SMEM == 92240 && SWI96_REG_SMEM == 99152 && P1KS2_PERS_SMEM == 92768);
static_assert(SWI96_REG_SMEM <= 101376 && P1KS2_PERS_SMEM <= 101376);

__device__ __forceinline__ void mbar_arrive_peer(uint32_t local_bar, uint32_t peer_rank) {
    uint32_t remote;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(remote) : "r"(local_bar), "r"(peer_rank));
    asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];\n" ::"r"(remote) : "memory");
}

__device__ __forceinline__ void cluster_sync() {
    asm volatile("barrier.cluster.arrive.aligned;\n barrier.cluster.wait.aligned;\n" ::: "memory");
}

// Persistent 2-CTA cluster-locked Geo96Swi TMA producer loop (1-tile peer lockstep, 4-stage pipeline).
template <int OUT>
__device__ __forceinline__ void geo96_pers_producer(const Operands& o, int m0, int rank, int tile_beg, int tile_end,
                                                    uint32_t base, uint32_t full, uint32_t empty, uint32_t peer) {
    using G = Geo96Swi;
    constexpr int BM = G::BM, STAGES = G::STAGES, NB = G::NB, BYTES = G::BYTES;
    using Stage = typename G::Stage;
    const int lane = threadIdx.x & 31, KG = o.K / 64, nsteps = KG / 2, NBt = (o.N + 63) / 64;
    const int max_rt = (o.M - 1) >> 7;
    const int rt0 = min(m0 >> 7, max_rt), rm0 = m0 & 127;
    const int n0_rows = min(BM, 128 - rm0), n1_rows = BM - n0_rows;
    const int rt1 = min((m0 >> 7) + 1, max_rt);
    const int b_off = n1_rows > 0 ? 16 : 8, total_pieces = b_off + 2 * NB;
    const uint8_t* a_src = nullptr;
    uint32_t dst = 0, stride = 0, xfer = 0;
    uint64_t pol = 0;
    int bt = 0, sc = 0;
    if (lane < total_pieces) {
        if (lane < b_off) {
            const bool p1 = lane >= 8;
            const int l = p1 ? lane - 8 : lane;
            const bool is_sa = l >= 4;
            const int idx = is_sa ? l - 4 : l, kk = idx >> 1, h = idx & 1;
            const int row_b = is_sa ? 4 : 32, plane_b = is_sa ? 512 : 4096;
            stride = plane_b * 4;
            xfer = (p1 ? n1_rows : n0_rows) * row_b;
            a_src = (is_sa ? o.xs : o.codes) + static_cast<size_t>(p1 ? rt1 : rt0) * KG * (plane_b * 2) +
                    static_cast<size_t>(kk * 2 + h) * plane_b + (p1 ? 0 : static_cast<size_t>(rm0) * row_b);
            dst = (is_sa ? offsetof(Stage, sa) : offsetof(Stage, a)) + idx * (BM * row_b) +
                  (p1 ? n0_rows * row_b : 0);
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
    const bool second = OUT != BF16 && bt >= NB / 2;
    const uint8_t* b_root = sc ? (second ? o.ws2 : o.ws) : reinterpret_cast<const uint8_t*>(second ? o.w2 : o.w);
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
        const int wtile = min(OUT != BF16 ? tile_id : tile_id * NB + bt, NBt - 1);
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

// Persistent Geo96Swi compute K-loop for one output tile across shared 4-stage TMA ring.
template <int OUT, bool B1>
__device__ __forceinline__ void geo96_pers_kloop(const Geo96Swi::Stage* st, int g_beg, int nsteps, uint32_t full,
                                                 uint32_t empty, float (&acc)[Geo96Swi::MT][Geo96Swi::NT][4]) {
    using G = Geo96Swi;
    constexpr int BM = G::BM, STAGES = G::STAGES, PAIR = G::PAIR, MT = G::MT, NT = G::NT, WM = G::WM, WN = G::WN;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp / WN, wn = warp % WN, lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lchunk = lane >> 4;
#if !TF_QMM_FRAG
    const uint32_t sel = 0x6420u + (t >> 1) * 0x1111u;
    const int sh = 4 * (t & 1);
#endif
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
    for (int step = 0; step < nsteps; ++step) {
        const int gstep = g_beg + step, s = gstep % STAGES;
        mbar_wait(full + s * 8, (gstep / STAGES) & 1);
        const G::Stage& p = st[s];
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
}

// Persistent 2-CTA cluster-locked Geo96Swi SwiGLU + 2-term NVFP4 quant via in-register warp shuffles; bit-exact.
template <bool B1 = false>
__device__ __forceinline__ void gemm2_swiglu_d96_q2_pers(const uint8_t* __restrict__ codes,
                                                         const uint8_t* __restrict__ xs, const float* __restrict__ inv,
                                                         const uint32_t* __restrict__ w, const uint8_t* __restrict__ ws,
                                                         float alpha, const uint32_t* __restrict__ w2,
                                                         const uint8_t* __restrict__ ws2, float alpha2, float g_out,
                                                         uint8_t* __restrict__ codes_out,
                                                         uint8_t* __restrict__ scales_out, int M, int N, int K,
                                                         int n_chunks) {
    using G = Geo96Swi;
    constexpr int BM = G::BM, STAGES = G::STAGES, MT = G::MT, NT = G::NT, WM = G::WM, WN = G::WN;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    G::Stage* st = reinterpret_cast<G::Stage*>(smem_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp / WN, wn = warp % WN, nsteps = K / 128, kg2 = N / 32;
    const int rows_t = (M + BM - 1) / BM, rt_pairs = (rows_t + 1) >> 1;
    const int cl_id = blockIdx.x >> 1, rank = blockIdx.x & 1;
    const int rt = (cl_id % rt_pairs) * 2 + rank, chunk = cl_id / rt_pairs, m0 = rt * BM;
    const int n_tiles = (N + 63) / 64;
    const int tile_beg = (chunk * n_tiles) / n_chunks, tile_end = ((chunk + 1) * n_tiles) / n_chunks;
    const uint32_t base = shared_of(smem_raw), full = base + G::BAR, empty = full + STAGES * 8;
    const uint32_t peer = empty + STAGES * 8;
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(full + s * 8, 1);
            mbar_init(empty + s * 8, G::WARPS);
        }
        mbar_init(peer, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    cluster_sync();
    tf_common::pdl_wait();
    if (warp == G::WARPS) {
        geo96_pers_producer<SWIGLU>(Operands{codes, xs, w, ws, w2, ws2, M, N, K}, m0, rank, tile_beg, tile_end, base,
                                    full, empty, peer);
        return;
    }
    auto* s_q = reinterpret_cast<uint2(*)[2][4]>(smem_raw + SWI96_REG_Q_OFF);
    auto* s_sf = reinterpret_cast<uint8_t(*)[2][4]>(smem_raw + SWI96_REG_SF_OFF);
    for (int tile_id = tile_beg; tile_id < tile_end; ++tile_id) {
        const int tidx = tile_id - tile_beg;
        float acc[MT][NT][4];
        geo96_pers_kloop<SWIGLU, B1>(st, tidx * nsteps, nsteps, full, empty, acc);
        if (tidx > 0) asm volatile("bar.sync 1, 256;\n" ::: "memory");
        const int n0 = tile_id * 64;
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r_loc = wm * (BM / WM) + i * 16 + g + h * 8, row = m0 + r_loc;
                float f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (row < M && n0 + wn * 16 < N) {
                    const float iv = inv ? inv[row] : 1.0f;
#pragma unroll
                    for (int j = 0; j < 2; ++j)
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const float gt = __bfloat162float(__float2bfloat16_rn(acc[i][j][2 * h + e] * alpha * iv));
                            const float u =
                                __bfloat162float(__float2bfloat16_rn(acc[i][j + 2][2 * h + e] * alpha2 * iv));
                            f[2 * j + e] = __bfloat162float(
                                __float2bfloat16_rn(__fmul_rn(__fmul_rn(gt, tf_common::sigmoid_rn(gt)), u)));
                        }
                }
                float amax = max_nan(max_nan(fabsf(f[0]), fabsf(f[1])), max_nan(fabsf(f[2]), fabsf(f[3])));
                amax = max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                const nvfp4q::Scale sc0 = nvfp4q::block_scale(amax, g_out);
                const uint32_t h0 = clear_neg_zero(cvt_e2m1x2(f[0] * sc0.mul, f[1] * sc0.mul));
                const uint32_t h1 = clear_neg_zero(cvt_e2m1x2(f[2] * sc0.mul, f[3] * sc0.mul));
                uint32_t hx = h0 | (__shfl_xor_sync(0xffffffffu, h0, 1) << 8);
                hx |= (__shfl_xor_sync(0xffffffffu, hx, 2) << 16);
                uint32_t hy = h1 | (__shfl_xor_sync(0xffffffffu, h1, 1) << 8);
                hy |= (__shfl_xor_sync(0xffffffffu, hy, 2) << 16);
                const float deq = sc0.mul != 0.0f ? __fdiv_rn(1.0f, sc0.mul) : 0.0f;
                const float2 d0 = cvt_e2m1x2_f32(h0), d1 = cvt_e2m1x2_f32(h1);
                f[0] = __fsub_rn(f[0], __fmul_rn(d0.x, deq));
                f[1] = __fsub_rn(f[1], __fmul_rn(d0.y, deq));
                f[2] = __fsub_rn(f[2], __fmul_rn(d1.x, deq));
                f[3] = __fsub_rn(f[3], __fmul_rn(d1.y, deq));
                float rmax = max_nan(max_nan(fabsf(f[0]), fabsf(f[1])), max_nan(fabsf(f[2]), fabsf(f[3])));
                rmax = max_nan(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
                rmax = max_nan(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
                const nvfp4q::Scale sc1 = nvfp4q::block_scale(rmax, g_out);
                const uint32_t l0 = clear_neg_zero(cvt_e2m1x2(f[0] * sc1.mul, f[1] * sc1.mul));
                const uint32_t l1 = clear_neg_zero(cvt_e2m1x2(f[2] * sc1.mul, f[3] * sc1.mul));
                uint32_t lx = l0 | (__shfl_xor_sync(0xffffffffu, l0, 1) << 8);
                lx |= (__shfl_xor_sync(0xffffffffu, lx, 2) << 16);
                uint32_t ly = l1 | (__shfl_xor_sync(0xffffffffu, l1, 1) << 8);
                ly |= (__shfl_xor_sync(0xffffffffu, ly, 2) << 16);
                if (t == 0) {
                    s_q[r_loc][0][wn] = make_uint2(hx, hy);
                    s_q[r_loc][1][wn] = make_uint2(lx, ly);
                    s_sf[r_loc][0][wn] = static_cast<uint8_t>(sc0.sf8);
                    s_sf[r_loc][1][wn] = static_cast<uint8_t>(sc1.sf8);
                }
            }
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
        const int g2 = tile_id * 2;
        for (int b = tid; b < BM * 4; b += 256) {
            const int r_loc = b >> 2, c = b & 3, row = m0 + r_loc;
            const bool act = row < M && (n0 + c * 16) < N;
            const uint2 hi = act ? s_q[r_loc][0][c] : make_uint2(0, 0);
            const uint2 lo = act ? s_q[r_loc][1][c] : make_uint2(0, 0);
            const uint32_t sf_hi = act ? s_sf[r_loc][0][c] : 0u;
            const uint32_t sf_lo = act ? s_sf[r_loc][1][c] : 0u;
            put_coal(codes_out, scales_out, row, g2, c, kg2, hi, sf_hi, act);
            put_coal(codes_out, scales_out, row, g2 + 1, c, kg2, lo, sf_lo, act);
        }
    }
    tf_common::pdl_launch();
}

// Persistent 2-CTA cluster-locked Geo96Swi two-term BF16 GEMM, optional fused softcap(cap); bit-exact.
template <bool B1 = false, bool SC = false>
__device__ __forceinline__ void gemm2_d96_pers(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                               const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                               const uint8_t* __restrict__ ws, float alpha, float cap,
                                               __nv_bfloat16* __restrict__ out, int M, int N, int K, int n_chunks) {
    using G = Geo96Swi;
    constexpr int BM = G::BM, BN = G::BN, STAGES = G::STAGES, MT = G::MT, NT = G::NT, WM = G::WM, WN = G::WN;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    G::Stage* st = reinterpret_cast<G::Stage*>(smem_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp / WN, wn = warp % WN, nsteps = K / 128;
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
            mbar_init(empty + s * 8, G::WARPS);
        }
        mbar_init(peer, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    cluster_sync();
    tf_common::pdl_wait();
    if (warp == G::WARPS) {
        geo96_pers_producer<BF16>(Operands{codes, xs, w, ws, nullptr, nullptr, M, N, K}, m0, rank, tile_beg, tile_end,
                                  base, full, empty, peer);
        return;
    }
    for (int tile_id = tile_beg; tile_id < tile_end; ++tile_id) {
        float acc[MT][NT][4];
        geo96_pers_kloop<BF16, B1>(st, (tile_id - tile_beg) * nsteps, nsteps, full, empty, acc);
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
                    const int col = n0 + G::template frag<BF16>(wn, j) * 8 + t * 2;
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
    tf_common::pdl_launch();
}

// Persistent Pair1Ks2 drafter SwiGLU + bit-exact per-row abs max via SMEM reduction (optional 2-CTA cluster lock).
template <bool B1 = false, bool CL = false>
__device__ __forceinline__ void gemm_swiglu_p1_ks2_amax_pers(const uint8_t* __restrict__ codes,
                                                             const uint8_t* __restrict__ xs,
                                                             const float* __restrict__ inv,
                                                             const uint32_t* __restrict__ w,
                                                             const uint8_t* __restrict__ ws, float alpha,
                                                             const uint32_t* __restrict__ w2,
                                                             const uint8_t* __restrict__ ws2, float alpha2,
                                                             __nv_bfloat16* __restrict__ out, int M, int N, int K,
                                                             int n_chunks, uint32_t* __restrict__ row_amax) {
    using G = Pair1Ks2;
    constexpr int BM = G::BM, STAGES = G::STAGES, NB = G::NB, BYTES = G::BYTES;
    constexpr int MT = G::MT, NT = G::NT, WM = G::WM, WN = G::WN;
    using Stage = typename G::Stage;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    Stage* st = reinterpret_cast<Stage*>(smem_raw);
    uint32_t* s_rmax = reinterpret_cast<uint32_t*>(smem_raw + P1KS2_PERS_RMAX_OFF);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp / WN, wn = warp % WN, KG = K / 64, nsteps = KG / 2, NBt = (N + 63) / 64;
    const int rows_t = (M + BM - 1) / BM, rt_pairs = (rows_t + 1) >> 1;
    const int cl_id = blockIdx.x >> 1, rank = blockIdx.x & 1;
    const int rt = CL ? (cl_id % rt_pairs) * 2 + rank : blockIdx.x % rows_t;
    const int chunk = CL ? cl_id / rt_pairs : blockIdx.x / rows_t;
    const int m0 = rt * BM;
    const int n_tiles = (N + 63) / 64;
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
    if (tid < BM) s_rmax[tid] = 0u;
    if constexpr (CL)
        cluster_sync();
    else
        __syncthreads();
    tf_common::pdl_wait();

    if (warp == G::WARPS) {
        constexpr int PIECES = 2 + 2 * NB;
        const int rt_a = min(rt, (M - 1) >> 7);
        const uint8_t* a_src = (lane == 0 ? codes : xs) + static_cast<size_t>(rt_a) * KG * (lane == 0 ? 4096 : 512);
        const uint32_t a_dst = lane == 0 ? offsetof(Stage, a) : offsetof(Stage, sa);
        const uint32_t a_stride = lane == 0 ? 8192u : 1024u;
        const int bt = (lane - 2) % NB, sc = (lane - 2) / NB;
        const bool second = bt >= NB / 2;
        const uint32_t b_dst = sc ? offsetof(Stage, sb) + bt * 512 : offsetof(Stage, b) + bt * 4096;
        const uint32_t b_stride = sc ? 512u : 4096u;
        const uint8_t* b_root = sc ? (second ? ws2 : ws) : reinterpret_cast<const uint8_t*>(second ? w2 : w);
        const uint64_t pol = lane < 2 ? tf_common::l2_evict_last_policy() : l2_evict_normal();
        const uint32_t dst = lane < 2 ? a_dst : b_dst;
        const uint32_t stride = lane < 2 ? a_stride : b_stride;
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
            const uint8_t* src = lane < 2 ? a_src : b_src;
            for (int step = 0; step < nsteps; ++step, ++gstep) {
                const int s = gstep % STAGES;
                if (gstep >= STAGES) mbar_wait(empty + s * 8, (gstep / STAGES - 1) & 1);
                const uint32_t bar = full + s * 8;
                if (lane == 0) mbar_expect(bar, BYTES);
                __syncwarp();
                if (lane < PIECES)
                    bulk(base + s * BYTES + dst, src + static_cast<size_t>(step) * stride, stride, bar, pol);
            }
        }
        for (int ds = gstep > STAGES ? gstep - STAGES : 0; ds < gstep; ++ds)
            mbar_wait(full + (ds % STAGES) * 8, (ds / STAGES) & 1);
        return;
    }

#if !TF_QMM_FRAG
    const uint32_t sel = 0x6420u + (t >> 1) * 0x1111u;
    const int sh = 4 * (t & 1);
#endif
    const int lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lchunk = lane >> 4;
    for (int tile_id = tile_beg; tile_id < tile_end; ++tile_id) {
        const int tidx = tile_id - tile_beg;
        float acc[MT][NT][4];
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NT; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
        const int g_beg = tidx * nsteps;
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
                    const int nt = G::template frag<SWIGLU>(wn, j);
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
        const int n0 = tile_id * 64;
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r_loc = wm * (BM / WM) + i * 16 + g + h * 8, row = m0 + r_loc;
                uint32_t rm = 0u;
                if (row < M) {
                    const float iv = inv ? inv[row] : 1.0f;
#pragma unroll
                    for (int j = 0; j < NT / 2; ++j) {
                        const int col = n0 + (G::template frag<SWIGLU>(wn, j) % (NB * 4)) * 8 + t * 2;
                        if (col >= N) continue;
                        float v[2];
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const float gt = __bfloat162float(__float2bfloat16_rn(acc[i][j][2 * h + e] * alpha * iv));
                            const float u =
                                __bfloat162float(__float2bfloat16_rn(acc[i][j + NT / 2][2 * h + e] * alpha2 * iv));
                            v[e] = __fmul_rn(__fmul_rn(gt, tf_common::sigmoid_rn(gt)), u);
                        }
                        const __nv_bfloat162 out2 = __floats2bfloat162_rn(v[0], v[1]);
                        *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(row) * N + col) = out2;
                        const uint32_t raw = *reinterpret_cast<const uint32_t*>(&out2);
                        const uint32_t a0 = raw & 0x7fffu, a1 = (raw >> 16) & 0x7fffu;
                        const uint32_t u2 = a0 > a1 ? a0 : a1;
                        if (u2 > rm) rm = u2;
                    }
                }
                const uint32_t o1 = __shfl_xor_sync(0xffffffffu, rm, 1);
                if (o1 > rm) rm = o1;
                const uint32_t o2 = __shfl_xor_sync(0xffffffffu, rm, 2);
                if (o2 > rm) rm = o2;
                if (t == 0 && rm != 0u) atomicMax(s_rmax + r_loc, rm);
            }
    }
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    if (tid < BM && m0 + tid < M) {
        const uint32_t m = s_rmax[tid];
        const uint32_t out_m = (m > 0x7f80u) ? 0x7fc00000u : (m << 16);
        if (out_m != 0u) atomicMax(row_amax + m0 + tid, out_m);
    }
    tf_common::pdl_launch();
}

}  // namespace tf_mg4
