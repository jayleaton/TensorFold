// Persistent 2-CTA cluster-locked KS=2 NVFP4 GEMM kernels for Muse Glimmer 1.5 verify and drafter (sm_12xa).
#pragma once

#include "muse_glimmer_w4a4_g96.cuh"

namespace tf_mg4 {

constexpr int G96_PERS_SMEM = Geo96Swi::SMEM + 16;
constexpr int SWI96_REG_Q_OFF = G96_PERS_SMEM;
constexpr int SWI96_REG_SF_OFF = SWI96_REG_Q_OFF + 96 * 2 * 4 * 8;
constexpr int SWI96_REG_SMEM = SWI96_REG_SF_OFF + 96 * 2 * 4;
constexpr int SWI96_LUT_OFF = SWI96_REG_SMEM;
constexpr int SWI96_LUT_SMEM = SWI96_LUT_OFF + static_cast<int>(sizeof(E4m3Lut));
static_assert(G96_PERS_SMEM == 92240 && SWI96_REG_SMEM == 99152 && SWI96_LUT_SMEM == 100176 && SWI96_LUT_SMEM <= 101376);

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

// Persistent 2-CTA cluster-locked Geo96Swi SwiGLU + 2-term NVFP4 quant via BF16 SiLU LUT + E4m3Lut; bit-exact.
template <bool B1 = false>
__device__ __forceinline__ void gemm2_swiglu_d96_q2_pers(const uint8_t* __restrict__ codes,
                                                         const uint8_t* __restrict__ xs, const float* __restrict__ inv,
                                                         const uint32_t* __restrict__ w, const uint8_t* __restrict__ ws,
                                                         float alpha, const uint32_t* __restrict__ w2,
                                                         const uint8_t* __restrict__ ws2, float alpha2, float g_out,
                                                         uint8_t* __restrict__ codes_out,
                                                         uint8_t* __restrict__ scales_out, int M, int N, int K,
                                                         int n_chunks, const float* __restrict__ silu_lut) {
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
    E4m3Lut* e4_lut = reinterpret_cast<E4m3Lut*>(smem_raw + SWI96_LUT_OFF);
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(full + s * 8, 1);
            mbar_init(empty + s * 8, G::WARPS);
        }
        mbar_init(peer, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    init_e4m3_lut(e4_lut, g_out, tid);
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
        if (tidx > 0 && nsteps <= STAGES) asm volatile("bar.sync 1, 256;\n" ::: "memory");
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
                            const __nv_bfloat16 bf_gt = __float2bfloat16_rn(acc[i][j][2 * h + e] * alpha * iv);
                            const float u =
                                __bfloat162float(__float2bfloat16_rn(acc[i][j + 2][2 * h + e] * alpha2 * iv));
                            f[2 * j + e] = __bfloat162float(
                                __float2bfloat16_rn(__fmul_rn(__ldg(silu_lut + __bfloat16_as_ushort(bf_gt)), u)));
                        }
                }
                float amax = max_nan(max_nan(fabsf(f[0]), fabsf(f[1])), max_nan(fabsf(f[2]), fabsf(f[3])));
                amax = max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                const uint32_t sf0 =
                    static_cast<uint32_t>(__nv_cvt_float_to_fp8(g_out * (amax * (1.0f / 6.0f)), __NV_SATFINITE, __NV_E4M3));
                const float m0_s = e4_lut->mul[sf0 & 127u], deq = e4_lut->deq[sf0 & 127u];
                const uint32_t h0 = clear_neg_zero(cvt_e2m1x2(f[0] * m0_s, f[1] * m0_s));
                const uint32_t h1 = clear_neg_zero(cvt_e2m1x2(f[2] * m0_s, f[3] * m0_s));
                uint32_t hx = h0 | (__shfl_xor_sync(0xffffffffu, h0, 1) << 8);
                hx |= (__shfl_xor_sync(0xffffffffu, hx, 2) << 16);
                uint32_t hy = h1 | (__shfl_xor_sync(0xffffffffu, h1, 1) << 8);
                hy |= (__shfl_xor_sync(0xffffffffu, hy, 2) << 16);
                const float2 d0 = cvt_e2m1x2_f32(h0), d1 = cvt_e2m1x2_f32(h1);
                f[0] = __fsub_rn(f[0], __fmul_rn(d0.x, deq));
                f[1] = __fsub_rn(f[1], __fmul_rn(d0.y, deq));
                f[2] = __fsub_rn(f[2], __fmul_rn(d1.x, deq));
                f[3] = __fsub_rn(f[3], __fmul_rn(d1.y, deq));
                float rmax = max_nan(max_nan(fabsf(f[0]), fabsf(f[1])), max_nan(fabsf(f[2]), fabsf(f[3])));
                rmax = max_nan(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
                rmax = max_nan(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
                const uint32_t sf1 =
                    static_cast<uint32_t>(__nv_cvt_float_to_fp8(g_out * (rmax * (1.0f / 6.0f)), __NV_SATFINITE, __NV_E4M3));
                const float m1_s = e4_lut->mul[sf1 & 127u];
                const uint32_t l0 = clear_neg_zero(cvt_e2m1x2(f[0] * m1_s, f[1] * m1_s));
                const uint32_t l1 = clear_neg_zero(cvt_e2m1x2(f[2] * m1_s, f[3] * m1_s));
                uint32_t lx = l0 | (__shfl_xor_sync(0xffffffffu, l0, 1) << 8);
                lx |= (__shfl_xor_sync(0xffffffffu, lx, 2) << 16);
                uint32_t ly = l1 | (__shfl_xor_sync(0xffffffffu, l1, 1) << 8);
                ly |= (__shfl_xor_sync(0xffffffffu, ly, 2) << 16);
                if (t == 0) {
                    s_q[r_loc][0][wn] = make_uint2(hx, hy);
                    s_q[r_loc][1][wn] = make_uint2(lx, ly);
                    s_sf[r_loc][0][wn] = static_cast<uint8_t>(sf0);
                    s_sf[r_loc][1][wn] = static_cast<uint8_t>(sf1);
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

using Pair2Ks2Keep = Geo<128, 128, 2, 4, 3, 2, 2, true, true, false>;
constexpr int P2KS2_PERS_SMEM = Pair2Ks2Keep::SMEM + 16;
static_assert(Pair2Ks2Keep::SMEM == 82992 && P2KS2_PERS_SMEM == 83008);

// Persistent 2-CTA cluster-locked Pair2Ks2Keep TMA producer loop (3-stage pipeline, 1-tile peer lockstep).
template <bool CL = true>
__device__ __forceinline__ void p2ks2_pers_producer(const Operands& o, int m0, int rank, int tile_beg, int tile_end,
                                                    uint32_t base, uint32_t full, uint32_t empty, uint32_t peer) {
    using G = Pair2Ks2Keep;
    constexpr int STAGES = G::STAGES, NB = G::NB, BYTES = G::BYTES;
    using Stage = typename G::Stage;
    const int lane = threadIdx.x & 31, KG = o.K / 64, nsteps = KG / 2, NBt = (o.N + 63) / 64;
    const int rt = min(m0 >> 7, (o.M - 1) >> 7);
    constexpr int PIECES = 2 + 2 * NB;
    uint32_t dst = 0, stride = 0, xfer = 0;
    uint64_t pol = 0;
    int bt = 0, sc = 0;
    if (lane < PIECES) {
        if (lane < 2) {
            stride = (lane == 0 ? 4096 : 512) * 4;
            xfer = stride;
            dst = lane == 0 ? offsetof(Stage, a) : offsetof(Stage, sa);
            pol = tf_common::l2_evict_last_policy();
        } else {
            bt = (lane - 2) % NB;
            sc = (lane - 2) / NB;
            stride = sc ? 512 : 4096;
            xfer = stride;
            dst = sc ? offsetof(Stage, sb) + bt * 512 : offsetof(Stage, b) + bt * 4096;
            pol = l2_evict_normal();
        }
    }
    const uint8_t* a_src = (lane == 0 ? o.codes : o.xs) + static_cast<size_t>(rt) * KG * (lane == 0 ? 8192 : 1024);
    const uint8_t* b_root = sc ? o.ws : reinterpret_cast<const uint8_t*>(o.w);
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
        const int wtile = min(tile_id * NB + bt, NBt - 1);
        const uint8_t* src = lane < 2 ? a_src : (b_root + static_cast<size_t>(wtile) * KG * (sc ? 256 : 2048));
        for (int step = 0; step < nsteps; ++step, ++gstep) {
            const int s = gstep % STAGES;
            if (gstep >= STAGES) mbar_wait(empty + s * 8, (gstep / STAGES - 1) & 1);
            const uint32_t bar = full + s * 8;
            if (lane == 0) mbar_expect(bar, BYTES);
            __syncwarp();
            if (lane < PIECES) bulk(base + s * BYTES + dst, src + static_cast<size_t>(step) * stride, xfer, bar, pol);
        }
    }
    for (int ds = gstep > STAGES ? gstep - STAGES : 0; ds < gstep; ++ds)
        mbar_wait(full + (ds % STAGES) * 8, (ds / STAGES) & 1);
}

// Persistent Pair2Ks2Keep compute K-loop for one output tile across shared 3-stage TMA ring.
template <bool B1 = false>
__device__ __forceinline__ void p2ks2_pers_kloop(const Pair2Ks2Keep::Stage* st, int g_beg, int nsteps, uint32_t full,
                                                 uint32_t empty, float (&acc)[Pair2Ks2Keep::MT][Pair2Ks2Keep::NT][4]) {
    using G = Pair2Ks2Keep;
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
                const int nt = G::template frag<BF16>(wn, j);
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
            qmm_frag::ldmatrix4(a[0], &p.a[0][u * 2][r_0][mma4::chunk<mma4::A4>(r_0, lchunk)]);
            sa[0] = p.sa[0][u * 2][r0_0 + g + (t & 1) * 8];
#pragma unroll
            for (int idx = 0; idx < MT * PAIR; ++idx) {
                const int i = idx / PAIR, cur = idx & 1;
                if (idx + 1 < MT * PAIR) {
                    const int ni = (idx + 1) / PAIR, nh = (idx + 1) % PAIR, nxt = cur ^ 1;
                    const int nr0 = wm * (BM / WM) + ni * 16, nr = nr0 + lrow;
                    qmm_frag::ldmatrix4(a[nxt], &p.a[0][u * 2 + nh][nr][mma4::chunk<mma4::A4>(nr, lchunk)]);
                    sa[nxt] = p.sa[0][u * 2 + nh][nr0 + g + (t & 1) * 8];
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

// Persistent 2-CTA cluster-locked Pair2Ks2Keep two-term BF16 GEMM (M=193..256 QKVG); bit-exact.
template <bool B1 = false>
__device__ __forceinline__ void gemm2_ks2_pers_cl(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                                  const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                                  const uint8_t* __restrict__ ws, float alpha,
                                                  __nv_bfloat16* __restrict__ out, int M, int N, int K, int n_chunks) {
    using G = Pair2Ks2Keep;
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
        p2ks2_pers_producer<true>(Operands{codes, xs, w, ws, nullptr, nullptr, M, N, K}, m0, rank, tile_beg, tile_end,
                                  base, full, empty, peer);
        return;
    }
    for (int tile_id = tile_beg; tile_id < tile_end; ++tile_id) {
        float acc[MT][NT][4];
        p2ks2_pers_kloop<B1>(st, (tile_id - tile_beg) * nsteps, nsteps, full, empty, acc);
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
                    *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(row) * N + col) =
                        __floats2bfloat162_rn(acc[i][j][2 * h] * alpha * iv, acc[i][j][2 * h + 1] * alpha * iv);
                }
            }
    }
    tf_common::pdl_launch();
}

}  // namespace tf_mg4
