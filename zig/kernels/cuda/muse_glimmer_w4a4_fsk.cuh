// Batch-invariant Fixed-Zone Split-K (FSK) two-term W4A4 GEMMs and fused softcap+argmax for Muse Glimmer 1.5.
#pragma once

#include "muse_glimmer_w4a4_core.cuh"

namespace tf_mg4 {

// Two-term BF16 mainloop over K-steps [step_beg, step_end); returns false on COPY warp.
template <class G, bool B1 = false>
__device__ __forceinline__ bool mainloop_range(const Operands& o, int m0, int n0, int step_beg, int step_end,
                                               float (&acc)[G::MT][G::NT][4]) {
    const uint8_t* __restrict__ codes = o.codes;
    const uint8_t* __restrict__ xs = o.xs;
    const uint32_t* __restrict__ w = o.w;
    const uint8_t* __restrict__ ws = o.ws;
    const int N = o.N, K = o.K;
    constexpr int BM = G::BM, STAGES = G::STAGES, KS = G::KS, PAIR = G::PAIR;
    constexpr int MT = G::MT, NT = G::NT, NB = G::NB, BYTES = G::BYTES, WM = G::WM, WN = G::WN;
    using Stage = typename G::Stage;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    Stage* st = reinterpret_cast<Stage*>(smem_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp / WN, wn = warp % WN;
    const int KG = K / 64, NBt = (N + 63) / 64, nsteps = step_end - step_beg;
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
    constexpr int A_PIECES = BM == 128 ? 2 : (BM == 256 ? 4 : (BM == 192 ? 6 : 2 * KS * PAIR));
    constexpr int PROD = G::COPY ? G::WARPS : 0, PIECES = A_PIECES + 2 * NB;
    constexpr bool CAN_HALF = (BM == 128 && WM == 2 && G::COPY && KS == 1);
    const bool do_half = CAN_HALF && (m0 + 64 >= o.M);
    const int active_pieces = (CAN_HALF && PAIR == 2 && do_half) ? (PIECES + 2) : PIECES;
    const int expect_bytes = (CAN_HALF && do_half) ? (BYTES - PAIR * 2304) : BYTES;
    const uint8_t* src = nullptr;
    uint32_t dst = 0, stride = 0, xfer = 0;
    uint64_t pol = 0;
    if (warp == PROD && lane < active_pieces) {
        if (lane < A_PIECES) {
            if constexpr (BM == 128) {
                stride = (lane == 0 ? 4096 : 512) * PAIR;
                xfer = (CAN_HALF && do_half) ? (lane == 0 ? 2048 : 256) : (KS * stride);
                src = (lane == 0 ? codes : xs) + static_cast<size_t>(rt) * KG * stride;
                dst = lane == 0 ? offsetof(Stage, a) : offsetof(Stage, sa);
            } else if constexpr (BM == 192) {
                const int tr1 = min(1, (o.M - 1) >> 7);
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
                const bool is_sa = lane >= KS * PAIR;
                const int uh = is_sa ? lane - KS * PAIR : lane, chunk = is_sa ? 512 : 4096;
                stride = chunk * PAIR;
                xfer = is_sa ? BM * 4 : BM * 32;
                src = (is_sa ? xs : codes) + static_cast<size_t>(rt) * KG * stride + static_cast<size_t>(uh) * chunk +
                      static_cast<size_t>(rm) * (is_sa ? 4 : 32);
                dst = (is_sa ? offsetof(Stage, sa) : offsetof(Stage, a)) + uh * xfer;
            }
            pol = tf_common::l2_evict_last_policy();
        } else if (lane < PIECES) {
            const int bt = (lane - A_PIECES) % NB, sc = (lane - A_PIECES) / NB;
            const int tile = min(n0 / 64 + bt, NBt - 1);
            stride = sc ? 256 : 2048;
            xfer = KS * stride;
            src = (sc ? ws : reinterpret_cast<const uint8_t*>(w)) + static_cast<size_t>(tile) * KG * stride;
            dst = sc ? offsetof(Stage, sb) + bt * KS * 256 : offsetof(Stage, b) + bt * KS * 2048;
            const bool asym = CAN_HALF && ((o.M & 127) > 0 && (o.M & 127) <= 64);
            pol = (G::EVICT_B || asym) ? tf_common::l2_evict_first_policy() : l2_evict_normal();
        } else if constexpr (CAN_HALF && PAIR == 2) {
            const bool is_sa = (lane == PIECES + 1);
            stride = is_sa ? 1024 : 8192;
            xfer = is_sa ? 256 : 2048;
            src = (is_sa ? xs : codes) + static_cast<size_t>(rt) * KG * stride + (is_sa ? 512 : 4096);
            dst = (is_sa ? offsetof(Stage, sa) + 512 : offsetof(Stage, a) + 4096);
            pol = tf_common::l2_evict_last_policy();
        }
    }
    auto issue = [&](int s, int step) {
        const uint32_t bar = full + s * 8;
        if (lane == 0) mbar_expect(bar, expect_bytes);
        __syncwarp();
        if (lane < active_pieces)
            bulk(base + s * BYTES + dst, src + static_cast<size_t>(step_beg + step) * KS * stride, xfer, bar, pol);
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
            return false;
        }
    } else if (warp == 0) {
#pragma unroll
        for (int s = 0; s < STAGES - 1; ++s)
            if (s < nsteps) issue(s, s);
    }
    if constexpr (CAN_HALF) {
        if (do_half && wm == 1) {
            for (int step = 0; step < nsteps; ++step) {
                const int s = step % STAGES;
                mbar_wait(full + s * 8, (step / STAGES) & 1);
                __syncwarp();
                if (lane == 0) mbar_arrive(empty + s * 8);
            }
            return true;
        }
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
        for (int u = 0; u < KS; ++u) {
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
            if constexpr (BM == 192) {
                auto load_a = [&](uint32_t (&da)[4], uint32_t& dsa, int i, int h) {
                    const int r_glob = wm * (BM / WM) + i * 16;
                    const bool in_hi = r_glob >= 128;
                    const int r0 = in_hi ? (r_glob - 128) : r_glob, r = r0 + lrow;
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
                    for (int j = 0; j < NT; ++j) mma4::mma_fp4(acc[i][j], a[cur], b[j].x, b[j].y, sa[cur], sb[j]);
                }
            } else if constexpr (G::DB_A) {
                uint32_t a[2][4], sa[2];
                const int r0_0 = wm * (BM / WM), r_0 = r0_0 + lrow;
                qmm_frag::ldmatrix4(a[0], &p.a[0][u * PAIR][r_0][mma4::chunk<mma4::A4>(r_0, lchunk)]);
                sa[0] = p.sa[0][u * PAIR][r0_0 + g + (t & 1) * 8];
#pragma unroll
                for (int idx = 0; idx < MT * PAIR; ++idx) {
                    const int i = idx / PAIR, cur = idx & 1;
                    if (idx + 1 < MT * PAIR) {
                        const int ni = (idx + 1) / PAIR, nh = (idx + 1) % PAIR, nxt = cur ^ 1;
                        const int nr0 = wm * (BM / WM) + ni * 16, nr = nr0 + lrow;
                        qmm_frag::ldmatrix4(a[nxt], &p.a[0][u * PAIR + nh][nr][mma4::chunk<mma4::A4>(nr, lchunk)]);
                        sa[nxt] = p.sa[0][u * PAIR + nh][nr0 + g + (t & 1) * 8];
                    }
#pragma unroll
                    for (int j = 0; j < NT; ++j) mma4::mma_fp4(acc[i][j], a[cur], b[j].x, b[j].y, sa[cur], sb[j]);
                }
            } else {
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    const int r0 = wm * (BM / WM) + i * 16, r = r0 + lrow;
#pragma unroll
                    for (int h = 0; h < PAIR; ++h) {
                        uint32_t a[4];
                        qmm_frag::ldmatrix4(a, &p.a[0][u * PAIR + h][r][mma4::chunk<mma4::A4>(r, lchunk)]);
                        const uint32_t sa = p.sa[0][u * PAIR + h][r0 + g + (t & 1) * 8];
#pragma unroll
                        for (int j = 0; j < NT; ++j) mma4::mma_fp4(acc[i][j], a, b[j].x, b[j].y, sa, sb[j]);
                    }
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
    return true;
}

// Batch-invariant 2-zone Fixed-Zone Split-K: cols [0, z_col) full K -> out; cols [z_col, N) split K -> partials.
template <class G, bool B1 = false>
__device__ __forceinline__ void gemm2_fsk(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                          const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                          const uint8_t* __restrict__ ws, float alpha, __nv_bfloat16* __restrict__ out,
                                          float* __restrict__ partials, int M, int N, int K, int z_col, int splits) {
    constexpr int BM = G::BM, BN = G::BN, WM = G::WM, WN = G::WN, MT = G::MT, NT = G::NT, KS = G::KS;
    const int rows_t = (M + BM - 1) / BM;
    const int grp = blockIdx.x / rows_t;
    const int rt = blockIdx.x % rows_t;
    const int m0 = rt * BM;
    const int c0 = z_col / BN;
    const int c1 = (N - z_col + BN - 1) / BN;
    const int steps = (K / 64) / KS;
    int n0, split_id, step_beg, step_end;
    const bool is_split = grp >= c0;
    if (!is_split) {
        n0 = grp * BN;
        split_id = 0;
        step_beg = 0;
        step_end = steps;
    } else {
        const int u = grp - c0;
        split_id = u / c1;
        n0 = z_col + (u % c1) * BN;
        step_beg = (split_id * steps) / splits;
        step_end = ((split_id + 1) * steps) / splits;
    }
    float acc[MT][NT][4];
    if (!mainloop_range<G, B1>(Operands{codes, xs, w, ws, nullptr, nullptr, M, N, K}, m0, n0, step_beg, step_end, acc))
        return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp / WN, wn = warp % WN;
    if (!is_split) {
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
    } else {
        const int split_w = N - z_col;
        float* dst_base = partials + static_cast<size_t>(split_id) * M * split_w;
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * (BM / WM) + i * 16 + g + h * 8;
                if (row >= M) continue;
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const int col = n0 + G::template frag<BF16>(wn, j) * 8 + t * 2;
                    if (col >= N) continue;
                    *reinterpret_cast<float2*>(dst_base + static_cast<size_t>(row) * split_w + (col - z_col)) =
                        make_float2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
                }
            }
    }
    tf_common::pdl_launch();
}

// Deterministic ascending-split reduction for cols [z_col, N).
__device__ __forceinline__ void fixup_fsk(const float* __restrict__ partials, const float* __restrict__ inv,
                                          float alpha, __nv_bfloat16* __restrict__ out, int M, int N, int z_col,
                                          int splits) {
    tf_common::pdl_wait();
    const int split_w = N - z_col;
    const int pairs_per_row = split_w / 2;
    const int tid = blockIdx.x * 256 + threadIdx.x;
    if (tid < M * pairs_per_row) {
        const int row = tid / pairs_per_row;
        const int local_col = (tid % pairs_per_row) * 2;
        const float iv = inv ? inv[row] : 1.0f;
        const float* base = partials + static_cast<size_t>(row) * split_w + local_col;
        const size_t stride = static_cast<size_t>(M) * split_w;
        float s0 = 0.0f, s1 = 0.0f;
        for (int s = 0; s < splits; ++s) {
            const float2 v = *reinterpret_cast<const float2*>(base + s * stride);
            s0 += v.x;
            s1 += v.y;
        }
        *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(row) * N + z_col + local_col) =
            __floats2bfloat162_rn(s0 * alpha * iv, s1 * alpha * iv);
    }
    tf_common::pdl_launch();
}

// Per-tile softcap+argmax intermediate record (12 bytes).
struct TilePick {
    float val;
    uint32_t id;
    uint32_t mask;
};

__device__ __forceinline__ float bf16_rn(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// Bit-exact match to act_round.cuh tf_act_round::softcap(x, cap, SOFTCAP_ALL) rounded to bf16.
__device__ __forceinline__ float softcap_bf16(float x, float cap) {
    const float t = bf16_rn(__fdiv_rn(x, cap));
    return bf16_rn(__fmul_rn(bf16_rn(tanhf(t)), cap));
}

// Conservative raw threshold below which softcap_bf16(v, cap) < best_sc (finite).
__device__ __forceinline__ float softcap_raw_thresh(float best_sc, float cap) {
    const uint16_t b = __bfloat16_as_ushort(__float2bfloat16_rn(best_sc));
    const uint16_t bp = (b == 0u || b == 0x8000u)
                            ? 0x8001u
                            : ((b & 0x8000u) ? static_cast<uint16_t>(b + 1u) : static_cast<uint16_t>(b - 1u));
    const float lo_sc = __uint_as_float(static_cast<uint32_t>(bp) << 16);
    float th_lo = (lo_sc / cap) - 0.02f;
    if (th_lo <= -0.999f) return -INFINITY;
    if (th_lo > 0.99f) th_lo = 0.99f;
    return cap * atanhf(th_lo) - 0.5f;
}

#if TF_QMM_FRAG
using Pair2Lm = Geo<128, 128, 2, 4, 3, 1, 2, true, true, false>;
#else
using Pair2Lm = Geo<128, 128, 1, 8, 3, 1, 2, true, true, false>;
#endif
static_assert(Pair2Lm::SMEM == Pair2::SMEM && Pair2Lm::THREADS == Pair2::THREADS);

// Shared fused softcap+argmax epilogue for Pair2Lm and Geo96Lm (1-pass register reduce + gated tie-break pass).
template <class G>
__device__ __forceinline__ void argmax_sc_epilogue(const float (&acc)[G::MT][G::NT][4],
                                                   const float* __restrict__ inv, float alpha, float cap,
                                                   TilePick* __restrict__ tp, int M, int N) {
    constexpr int BM = G::BM, BN = G::BN, WM = G::WM, WN = G::WN, MT = G::MT, NT = G::NT;
    static_assert(WN >= 2 && WN <= 8 && (2 * MT * NT) * 256 * 4 + WN * BM * 7 + BM * 12 + 4 <= G::SMEM,
                  "argmax_sc_epilogue fits mainloop SMEM");
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    int tid, bx_ep;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(bx_ep));
    const int rows_t = (M + BM - 1) / BM;
    const int col_t = bx_ep / rows_t;
    const int m0 = (bx_ep % rows_t) * BM;
    const int n0 = col_t * BN;
    const int lane = tid & 31, warp = tid >> 5, wm = warp / WN, wn = warp % WN, g = lane >> 2, t = lane & 3;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    uint32_t* s_raw = reinterpret_cast<uint32_t*>(smem_raw);
    uint32_t* s_id = s_raw + (2 * MT * NT) * 256;
    uint16_t* s_val = reinterpret_cast<uint16_t*>(s_id + WN * BM);
    uint8_t* s_msk = reinterpret_cast<uint8_t*>(s_val + WN * BM);
    float* s_sc = reinterpret_cast<float*>(s_msk + WN * BM);
    float* s_th = s_sc + BM;
    uint32_t* s_tie = reinterpret_cast<uint32_t*>(s_th + BM);
    uint32_t* s_any = s_tie + BM;
    uint8_t* s_need = s_msk + BM;
    if (tid == 0) *s_any = 0u;

#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r_loc = wm * (BM / WM) + i * 16 + g + h * 8;
            const int row = m0 + r_loc;
            float best = -INFINITY;
            uint32_t id = 0xffffffffu, msk = 0u;
            if (row < M) {
                const float sc = alpha * (inv ? inv[row] : 1.0f);
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const __nv_bfloat162 b2 =
                        __floats2bfloat162_rn(acc[i][j][2 * h] * sc, acc[i][j][2 * h + 1] * sc);
                    s_raw[((i * 2 + h) * NT + j) * 256 + tid] = *reinterpret_cast<const uint32_t*>(&b2);
                    const float2 f2 = __bfloat1622float2(b2);
                    const int col = n0 + G::template frag<BF16>(wn, j) * 8 + t * 2;
                    if (col < N) {
                        const float v0 = f2.x;
                        if (isnan(v0)) msk |= 1u;
                        else if (id == 0xffffffffu || v0 > best || (v0 == best && static_cast<uint32_t>(col) < id)) {
                            best = v0;
                            id = static_cast<uint32_t>(col);
                        }
                    }
                    if (col + 1 < N) {
                        const float v1 = f2.y;
                        if (isnan(v1)) msk |= 1u;
                        else if (id == 0xffffffffu || v1 > best ||
                                 (v1 == best && static_cast<uint32_t>(col + 1) < id)) {
                            best = v1;
                            id = static_cast<uint32_t>(col + 1);
                        }
                    }
                }
            }
#pragma unroll
            for (int off = 1; off <= 2; off <<= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best, off);
                const uint32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
                const uint32_t om = __shfl_xor_sync(0xffffffffu, msk, off);
                if (oi != 0xffffffffu && (id == 0xffffffffu || ov > best || (ov == best && oi < id))) {
                    best = ov;
                    id = oi;
                }
                msk |= om;
            }
            if (t == 0) {
                s_val[wn * BM + r_loc] = __bfloat16_as_ushort(__float2bfloat16_rn(best));
                s_id[wn * BM + r_loc] = id;
                s_msk[wn * BM + r_loc] = static_cast<uint8_t>(msk);
            }
        }
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    if (tid < BM) {
        uint32_t need = 0u;
        if (m0 + tid < M) {
            float wv[WN];
            uint32_t wi[WN];
            uint32_t msk = 0u;
#pragma unroll
            for (int w_i = 0; w_i < WN; ++w_i) {
                wv[w_i] = __bfloat162float(__ushort_as_bfloat16(s_val[w_i * BM + tid]));
                wi[w_i] = s_id[w_i * BM + tid];
                msk |= s_msk[w_i * BM + tid];
            }
            float best = wv[0];
            uint32_t id = wi[0];
#pragma unroll
            for (int w_i = 1; w_i < WN; ++w_i) {
                if (wi[w_i] != 0xffffffffu && (id == 0xffffffffu || wv[w_i] > best || (wv[w_i] == best && wi[w_i] < id))) {
                    best = wv[w_i];
                    id = wi[w_i];
                }
            }
            const float bsc = (id != 0xffffffffu) ? softcap_bf16(best, cap) : -INFINITY;
            const float th = (id != 0xffffffffu && isfinite(bsc)) ? softcap_raw_thresh(bsc, cap) : INFINITY;
            if (id != 0xffffffffu && isfinite(bsc)) {
#pragma unroll
                for (int w_i = 0; w_i < WN; ++w_i) {
                    const uint32_t w_col0 = static_cast<uint32_t>(n0 + w_i * (BN / WN));
                    if (wi[w_i] != 0xffffffffu && w_col0 < id && wv[w_i] >= th) need |= (1u << w_i);
                }
            }
            s_sc[tid] = bsc;
            s_th[tid] = th;
            s_tie[tid] = id;
            s_msk[tid] = static_cast<uint8_t>(msk);
            s_need[tid] = static_cast<uint8_t>(need);
        }
        if (__any_sync(0xffffffffu, need != 0u) && lane == 0) atomicOr(s_any, 1u);
    }
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    if (*s_any != 0u) {
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r_loc = wm * (BM / WM) + i * 16 + g + h * 8;
                if (m0 + r_loc >= M || (s_need[r_loc] & (1u << wn)) == 0u) continue;
                const float th = s_th[r_loc];
                const float bsc = s_sc[r_loc];
                uint32_t best_id = s_tie[r_loc];
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const int col = n0 + G::template frag<BF16>(wn, j) * 8 + t * 2;
                    const uint32_t pk = s_raw[((i * 2 + h) * NT + j) * 256 + tid];
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk));
                    if (col < N && static_cast<uint32_t>(col) < best_id) {
                        const float v0 = f2.x;
                        if (!isnan(v0) && v0 >= th && softcap_bf16(v0, cap) == bsc)
                            best_id = static_cast<uint32_t>(col);
                    }
                    if (col + 1 < N && static_cast<uint32_t>(col + 1) < best_id) {
                        const float v1 = f2.y;
                        if (!isnan(v1) && v1 >= th && softcap_bf16(v1, cap) == bsc)
                            best_id = static_cast<uint32_t>(col + 1);
                    }
                }
                if (best_id < s_tie[r_loc]) atomicMin(&s_tie[r_loc], best_id);
            }
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
    }
    if (tid < BM && m0 + tid < M) {
        const int n_tiles = (N + BN - 1) / BN;
        tp[static_cast<size_t>(m0 + tid) * n_tiles + col_t] = {s_sc[tid], s_tie[tid], static_cast<uint32_t>(s_msk[tid])};
    }
    tf_common::pdl_launch();
}

// Fused Pair2Lm GEMM + softcap(cap) + per-tile argmax (1 tanhf/row, 0 spills).
template <bool B1 = false>
__device__ __forceinline__ void gemm2_argmax_sc(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                                const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                                const uint8_t* __restrict__ ws, float alpha, float cap,
                                                TilePick* __restrict__ tp, int M, int N, int K, int group) {
    using G = Pair2Lm;
    (void)group;
    float acc[G::MT][G::NT][4];
    {
        const int rows_t0 = (M + G::BM - 1) / G::BM;
        const int m0_init = (blockIdx.x % rows_t0) * G::BM;
        const int n0_init = (blockIdx.x / rows_t0) * G::BN;
        if (!mainloop_range<G, B1>(Operands{codes, xs, w, ws, nullptr, nullptr, M, N, K}, m0_init, n0_init, 0, K / 64,
                                   acc))
            return;
    }
    argmax_sc_epilogue<G>(acc, inv, alpha, cap, tp, M, N);
}

// Merge per-tile picks [M, n_tiles] into tree_round Pick { token, nonfinite } [M].
__device__ __forceinline__ void argmax_merge(const TilePick* __restrict__ tp, uint32_t* __restrict__ picks,
                                             int n_tiles) {
    tf_common::pdl_wait();
    __shared__ float s_v[256];
    __shared__ uint32_t s_i[256], s_m[256];
    const int row = blockIdx.x, lane = threadIdx.x;
    const TilePick* rp = tp + static_cast<size_t>(row) * n_tiles;
    float best = -INFINITY;
    uint32_t id = 0xffffffffu, msk = 0u;
    for (int t = lane; t < n_tiles; t += 256) {
        const TilePick p = rp[t];
        if (p.id != 0xffffffffu && (id == 0xffffffffu || p.val > best || (p.val == best && p.id < id))) {
            best = p.val;
            id = p.id;
        }
        msk |= p.mask;
    }
    s_v[lane] = best;
    s_i[lane] = id;
    s_m[lane] = msk;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (lane < step) {
            const float ov = s_v[lane + step];
            const uint32_t oi = s_i[lane + step];
            if (oi != 0xffffffffu && (s_i[lane] == 0xffffffffu || ov > s_v[lane] || (ov == s_v[lane] && oi < s_i[lane]))) {
                s_v[lane] = ov;
                s_i[lane] = oi;
            }
            s_m[lane] |= s_m[lane + step];
        }
        __syncthreads();
    }
    if (lane == 0) {
        picks[2 * row] = s_m[0] ? 0xffffffffu : s_i[0];
        picks[2 * row + 1] = s_m[0];
    }
}

}  // namespace tf_mg4
