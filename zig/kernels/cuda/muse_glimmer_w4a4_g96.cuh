// Symmetric BM=96 two-term NVFP4 GEMM tiles (Geo96) for Muse Glimmer 1.5 verify (M in 129..192, 2 blocks/SM).
#pragma once

#include "muse_glimmer_w4a4_fsk.cuh"

namespace tf_mg4 {

template <int NB>
struct StageMem96 {
    uint4 a[2][96][2];
    uint32_t sa[2][96];
    uint2 b[NB][1][256];
    uint32_t sb[NB][1][64];
};

template <int BN_, int WM_, int WN_, int STAGES_, bool DB_A_, bool EVICT_B_>
struct Geo96 {
    static constexpr int BM = 96, BN = BN_, WM = WM_, WN = WN_, STAGES = STAGES_, KS = 1, PAIR = 2;
    static constexpr bool COPY = true, DB_A = DB_A_, EVICT_B = EVICT_B_;
    static constexpr int WARPS = WM * WN, THREADS = (WARPS + 1) * 32;
    static constexpr int MT = BM / WM / 16, NT = BN / WN / 8, NB = BN / 64;
    using Stage = StageMem96<NB>;
    static constexpr int BYTES = sizeof(Stage), BAR = STAGES * BYTES;
    static constexpr int SMEM = BAR + 2 * STAGES * 8;
    template <int OUT>
    __device__ static constexpr int frag(int wn, int j) {
        return OUT != BF16 ? (j < NT / 2 ? wn * (NT / 2) + j : (NB / 2) * 8 + wn * (NT / 2) + j - NT / 2) : wn * NT + j;
    }
    static_assert(BYTES == PAIR * BM * 36 + NB * 2304, "StageMem96 matches bulk transfer bytes");
};

#if TF_QMM_FRAG
using Geo96Swi = Geo96<128, 2, 4, 4, false, false>;
#else
using Geo96Swi = Geo96<128, 1, 8, 4, false, false>;
#endif
using Geo96Lm = Geo96<128, 2, 4, 4, true, true>;
using Head96_64 = Geo96<64, 3, 2, 5, false, false>;
static_assert(Geo96Swi::SMEM == 46144 && Geo96Swi::THREADS == 288);
static_assert(Geo96Lm::SMEM == 46144 && Geo96Lm::THREADS == 288);
static_assert(Head96_64::SMEM == 46160 && Head96_64::THREADS == 224);

// Shared TMA producer for BM=96 spanning 128-row A tiles (4 or 8 A pieces + 2*NB B pieces) over [step_beg, step_end).
template <class G, int OUT>
__device__ __forceinline__ void producer96(const Operands& o, int m0, int n0, int step_beg, int nsteps, uint32_t base,
                                           uint32_t full, uint32_t empty) {
    constexpr int BM = G::BM, STAGES = G::STAGES, NB = G::NB, BYTES = G::BYTES;
    using Stage = typename G::Stage;
    const int lane = threadIdx.x & 31, KG = o.K / 64, NBt = (o.N + 63) / 64;
    const int max_rt = (o.M - 1) >> 7;
    const int rt0 = min(m0 >> 7, max_rt), rm0 = m0 & 127;
    const int n0_rows = min(BM, 128 - rm0), n1_rows = BM - n0_rows;
    const int rt1 = min((m0 >> 7) + 1, max_rt);
    const int b_off = n1_rows > 0 ? 8 : 4, total_pieces = b_off + 2 * NB;
    const uint8_t* src = nullptr;
    uint32_t dst = 0, stride = 0, xfer = 0;
    uint64_t pol = 0;
    if (lane < total_pieces) {
        if (lane < b_off) {
            const bool p1 = lane >= 4;
            const int l = p1 ? lane - 4 : lane;
            const bool is_sa = l >= 2;
            const int h = l & 1, row_b = is_sa ? 4 : 32, plane_b = is_sa ? 512 : 4096;
            stride = plane_b * 2;
            xfer = (p1 ? n1_rows : n0_rows) * row_b;
            src = (is_sa ? o.xs : o.codes) + static_cast<size_t>(p1 ? rt1 : rt0) * KG * stride +
                  static_cast<size_t>(h) * plane_b + (p1 ? 0 : static_cast<size_t>(rm0) * row_b);
            dst = (is_sa ? offsetof(Stage, sa) : offsetof(Stage, a)) + h * (BM * row_b) + (p1 ? n0_rows * row_b : 0);
            pol = tf_common::l2_evict_last_policy();
        } else {
            const int bi = lane - b_off, bt = bi % NB, sc = bi / NB;
            const bool second = OUT != BF16 && bt >= NB / 2;
            const int tile = min(n0 / 64 + (OUT != BF16 ? bt % (NB / 2) : bt), NBt - 1);
            stride = sc ? 256 : 2048;
            xfer = stride;
            src = (sc ? (second ? o.ws2 : o.ws) : reinterpret_cast<const uint8_t*>(second ? o.w2 : o.w)) +
                  static_cast<size_t>(tile) * KG * stride;
            dst = sc ? offsetof(Stage, sb) + bt * 256 : offsetof(Stage, b) + bt * 2048;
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
            bulk(base + s * BYTES + dst, src + static_cast<size_t>(step_beg + step) * stride, xfer, bar, pol);
    }
    for (int step = nsteps > STAGES ? nsteps - STAGES : 0; step < nsteps; ++step)
        mbar_wait(full + (step % STAGES) * 8, (step / STAGES) & 1);
}

// Two-term BM=96 mainloop over K-steps [0, K/64); spans 128-row A tiles via 4 or 8 TMA pieces; false on COPY warp.
template <class G, int OUT, bool B1 = false>
__device__ __forceinline__ bool mainloop96(const Operands& o, int m0, int n0, float (&acc)[G::MT][G::NT][4]) {
    constexpr int BM = G::BM, STAGES = G::STAGES, PAIR = G::PAIR;
    constexpr int MT = G::MT, NT = G::NT, WM = G::WM, WN = G::WN;
    using Stage = typename G::Stage;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    Stage* st = reinterpret_cast<Stage*>(smem_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp / WN, wn = warp % WN, KG = o.K / 64;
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
        producer96<G, OUT>(o, m0, n0, 0, KG, base, full, empty);
        return false;
    }

#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    for (int step = 0; step < KG; ++step) {
        const int s = step % STAGES;
        mbar_wait(full + s * 8, (step / STAGES) & 1);
        const Stage& p = st[s];
        uint2 b[NT];
        uint32_t sb[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int nt = G::template frag<OUT>(wn, j);
#if TF_QMM_FRAG
            b[j] = p.b[nt >> 3][0][(nt & 7) * 32 + g * 4 + t];
#else
            b[j] = B1 ? frag_b1(&p.b[nt >> 3][0][(nt & 7) * 32], g, t)
                      : frag_b2(&p.b[nt >> 3][0][(nt & 7) * 32], g, sel, sh);
#endif
            sb[j] = p.sb[nt >> 3][0][(nt & 7) * 8 + g];
        }
        if constexpr (G::DB_A) {
            uint32_t a[2][4], sa[2];
            const int r0_0 = wm * (BM / WM), r_0 = r0_0 + lrow;
            qmm_frag::ldmatrix4(a[0], &p.a[0][r_0][mma4::chunk<mma4::A4>(r_0, lchunk)]);
            sa[0] = p.sa[0][r0_0 + g + (t & 1) * 8];
#pragma unroll
            for (int idx = 0; idx < MT * PAIR; ++idx) {
                const int i = idx / PAIR, cur = idx & 1;
                if (idx + 1 < MT * PAIR) {
                    const int ni = (idx + 1) / PAIR, nh = (idx + 1) % PAIR, nxt = cur ^ 1;
                    const int nr0 = wm * (BM / WM) + ni * 16, nr = nr0 + lrow;
                    qmm_frag::ldmatrix4(a[nxt], &p.a[nh][nr][mma4::chunk<mma4::A4>(nr, lchunk)]);
                    sa[nxt] = p.sa[nh][nr0 + g + (t & 1) * 8];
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
                    qmm_frag::ldmatrix4(a, &p.a[h][r][mma4::chunk<mma4::A4>(r, lchunk)]);
                    const uint32_t sa = p.sa[h][r0 + g + (t & 1) * 8];
#pragma unroll
                    for (int j = 0; j < NT; ++j) mma4::mma_fp4(acc[i][j], a, b[j].x, b[j].y, sa, sb[j]);
                }
            }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(empty + s * 8);
    }
    return true;
}

// Fused gate|up + SwiGLU + two-term NVFP4 quant on Geo96Swi (BM=96, 2 blocks/SM); bit-exact across M.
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
    if (!mainloop96<G, SWIGLU, B1>(Operands{codes, xs, w, ws, w2, ws2, M, N, K}, m0, n0, acc)) return;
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
    for (int b = threadIdx.x; b < BM * 4; b += C_THR) {
        const int r_loc = b >> 2, q = b & 3;
        const int row = m0 + r_loc, blk = (n0 >> 4) + q;
        if (row < M && blk * 16 < N) {
            const uint4* src = reinterpret_cast<const uint4*>(s_y + r_loc * LD + q * 16);
            float f[16];
            unpack8(src[0], *reinterpret_cast<float(*)[8]>(f));
            unpack8(src[1], *reinterpret_cast<float(*)[8]>(f + 8));
            uint2 hi, lo;
            const uint32_t sf_hi = block4f<true>(f, g_out, hi);
            const uint32_t sf_lo = block4f<false>(f, g_out, lo);
            const int at2 = (blk >> 2) * 8 + (blk & 3);
            put(codes_out, scales_out, row, at2, 2 * N, hi, sf_hi);
            put(codes_out, scales_out, row, at2 + 4, 2 * N, lo, sf_lo);
        }
    }
    tf_common::pdl_launch();
}

// Fused Geo96Lm lm_head + softcap(cap) + per-tile argmax (2 blocks/SM, bit-exact to gemm2_argmax_sc).
template <bool B1 = false>
__device__ __forceinline__ void gemm2_argmax_sc_d96(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                                    const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                                    const uint8_t* __restrict__ ws, float alpha, float cap,
                                                    TilePick* __restrict__ tp, int M, int N, int K, int group) {
    using G = Geo96Lm;
    constexpr int BM = G::BM, BN = G::BN, WM = G::WM, WN = G::WN, MT = G::MT, NT = G::NT;
    (void)group;
    float acc[MT][NT][4];
    {
        const int rows_t0 = (M + BM - 1) / BM;
        const int m0_init = (blockIdx.x % rows_t0) * BM;
        const int n0_init = (blockIdx.x / rows_t0) * BN;
        if (!mainloop96<G, BF16, B1>(Operands{codes, xs, w, ws, nullptr, nullptr, M, N, K}, m0_init, n0_init, acc))
            return;
    }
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
    static_assert((2 * MT * NT) * 256 * 4 + WN * BM * 7 + BM * 12 <= G::SMEM, "argmax_sc_d96 fits SMEM");
    uint32_t* s_raw = reinterpret_cast<uint32_t*>(smem_raw);
    uint32_t* s_id = s_raw + (2 * MT * NT) * 256;
    uint16_t* s_val = reinterpret_cast<uint16_t*>(s_id + WN * BM);
    uint8_t* s_msk = reinterpret_cast<uint8_t*>(s_val + WN * BM);
    float* s_sc = reinterpret_cast<float*>(s_msk + WN * BM);
    float* s_th = s_sc + BM;
    uint32_t* s_tie = reinterpret_cast<uint32_t*>(s_th + BM);

#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = m0 + wm * (BM / WM) + i * 16 + g + h * 8;
            if (row >= M) continue;
            const float sc = alpha * (inv ? inv[row] : 1.0f);
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[i][j][2 * h] * sc, acc[i][j][2 * h + 1] * sc);
                s_raw[((i * 2 + h) * NT + j) * 256 + tid] = *reinterpret_cast<const uint32_t*>(&b2);
            }
        }
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r_loc = wm * (BM / WM) + i * 16 + g + h * 8;
            const int row = m0 + r_loc;
            float best = -INFINITY;
            uint32_t id = 0xffffffffu, msk = 0u;
            if (row < M) {
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const int col = n0 + G::template frag<BF16>(wn, j) * 8 + t * 2;
                    const uint32_t pk = s_raw[((i * 2 + h) * NT + j) * 256 + tid];
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk));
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
    if (tid < BM && m0 + tid < M) {
        float best = __bfloat162float(__ushort_as_bfloat16(s_val[tid]));
        uint32_t id = s_id[tid];
        uint32_t msk = s_msk[tid];
#pragma unroll
        for (int w_i = 1; w_i < WN; ++w_i) {
            const float ov = __bfloat162float(__ushort_as_bfloat16(s_val[w_i * BM + tid]));
            const uint32_t oi = s_id[w_i * BM + tid];
            if (oi != 0xffffffffu && (id == 0xffffffffu || ov > best || (ov == best && oi < id))) {
                best = ov;
                id = oi;
            }
            msk |= s_msk[w_i * BM + tid];
        }
        const float bsc = (id != 0xffffffffu) ? softcap_bf16(best, cap) : -INFINITY;
        s_sc[tid] = bsc;
        s_th[tid] = (id != 0xffffffffu && isfinite(bsc)) ? softcap_raw_thresh(bsc, cap) : INFINITY;
        s_tie[tid] = id;
        s_msk[tid] = static_cast<uint8_t>(msk);
    }
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r_loc = wm * (BM / WM) + i * 16 + g + h * 8;
            const int row = m0 + r_loc;
            if (row >= M) continue;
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
                    if (!isnan(v0) && v0 >= th && softcap_bf16(v0, cap) == bsc) best_id = static_cast<uint32_t>(col);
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
    if (tid < BM && m0 + tid < M) {
        const int n_tiles = (N + BN - 1) / BN;
        tp[static_cast<size_t>(m0 + tid) * n_tiles + col_t] = {s_sc[tid], s_tie[tid], static_cast<uint32_t>(s_msk[tid])};
    }
    tf_common::pdl_launch();
}

// Batch-invariant 2-zone FSK per-head (128-col) two-term NVFP4 GEMM on Head96_64 (2 blocks/SM, 224 threads).
template <bool B1 = false>
__device__ __forceinline__ void gemm2_head128_96_fsk(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                                     const float* __restrict__ inv_head, const uint32_t* __restrict__ w,
                                                     const uint8_t* __restrict__ ws, float alpha,
                                                     __nv_bfloat16* __restrict__ out, float* __restrict__ partials,
                                                     int M, int N, int K, int z_col, int splits) {
    using G = Head96_64;
    constexpr int BM = G::BM, BN = G::BN, STAGES = G::STAGES, PAIR = G::PAIR;
    constexpr int MT = G::MT, NT = G::NT, WM = G::WM, WN = G::WN;
    using Stage = typename G::Stage;
    const int rows_t = (M + BM - 1) / BM;
    const int grp = blockIdx.x / rows_t, rt_blk = blockIdx.x % rows_t, m0 = rt_blk * BM;
    const int KG = K / 64, n_heads = K / 128;
    const int c0 = z_col / BN, c1 = (N - z_col + BN - 1) / BN;
    const bool is_split = grp >= c0;
    int n0, split_id = 0, step_beg = 0, step_end = KG;
    if (!is_split) {
        n0 = grp * BN;
    } else {
        const int u = grp - c0;
        split_id = u / c1;
        n0 = z_col + (u % c1) * BN;
        step_beg = ((n_heads * split_id) / splits) * 2;
        step_end = ((n_heads * (split_id + 1)) / splits) * 2;
    }
    const int nsteps = step_end - step_beg;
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
            mbar_init(empty + s * 8, G::WARPS);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    tf_common::pdl_wait();

    if (warp == G::WARPS) {
        producer96<G, BF16>(Operands{codes, xs, w, ws, nullptr, nullptr, M, N, K}, m0, n0, step_beg, nsteps, base, full,
                            empty);
        return;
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
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int r0 = wm * (BM / WM) + i * 16, r = r0 + lrow;
#pragma unroll
            for (int h = 0; h < PAIR; ++h) {
                uint32_t a[4];
                qmm_frag::ldmatrix4(a, &p.a[h][r][mma4::chunk<mma4::A4>(r, lchunk)]);
                const uint32_t sa = p.sa[h][r0 + g + (t & 1) * 8];
#pragma unroll
                for (int j = 0; j < NT; ++j) mma4::mma_fp4(sub[i][j], a, b[j].x, b[j].y, sa, sb[j]);
            }
        }
        if ((step & 1) == 1) {
            const int kh = (step_beg + step) >> 1;
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int r0 = m0 + wm * (BM / WM) + i * 16 + g, r1 = r0 + 8;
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
    }
    if (!is_split) {
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int r0 = m0 + wm * (BM / WM) + i * 16 + g, r1 = r0 + 8;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int c = n0 + G::template frag<BF16>(wn, j) * 8 + t * 2;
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
                const int c = n0 + G::template frag<BF16>(wn, j) * 8 + t * 2;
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
