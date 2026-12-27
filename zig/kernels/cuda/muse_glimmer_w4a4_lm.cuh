// Persistent KS=2 and 2-CTA cluster-locked target verify lm_head + softcap + argmax kernels (sm_12xa).
#pragma once

#include "muse_glimmer_w4a4_g64.cuh"

namespace tf_mg4 {

template <int BM>
struct alignas(16) ArgmaxPersState {
    uint32_t s_id[4 * BM];
    float c_sc[BM];
    float c_raw[BM];
    uint32_t c_id[BM];
    float s_th[BM];
    uint16_t s_val[4 * BM];
    uint8_t s_msk[4 * BM];
    uint8_t s_need[BM];
    uint8_t c_msk[BM];
    uint32_t s_any;
};

constexpr int LM64_ARGMAX_SMEM = G64_PERS_SMEM + static_cast<int>(sizeof(ArgmaxPersState<64>));
constexpr int LM96_ARGMAX_SMEM = G96_PERS_SMEM + static_cast<int>(sizeof(ArgmaxPersState<96>));
constexpr int LM128_ARGMAX_SMEM = P2KS2_PERS_SMEM + static_cast<int>(sizeof(ArgmaxPersState<128>));
static_assert(LM64_ARGMAX_SMEM == 95216 && LM96_ARGMAX_SMEM == 96672 && LM128_ARGMAX_SMEM == 88912);

template <int BM>
__device__ __forceinline__ void argmax_pers_init(ArgmaxPersState<BM>* st, int tid) {
    if (tid < BM) {
        st->c_sc[tid] = -INFINITY;
        st->c_raw[tid] = -INFINITY;
        st->c_id[tid] = 0xffffffffu;
        st->c_msk[tid] = 0u;
        st->s_need[tid] = 0u;
    }
    if (tid == 0) st->s_any = 0u;
}

// Per-tile softcap+argmax update into persistent chunk state (monotonically increasing tile_id, 0 s_raw SMEM).
template <class G>
__device__ __forceinline__ void argmax_pers_step(const float (&acc)[G::MT][G::NT][4], ArgmaxPersState<G::BM>* st,
                                                 const float* __restrict__ inv, float alpha, float cap, int m0, int n0,
                                                 int M, int N, int tid) {
    constexpr int BM = G::BM, BN = G::BN, WM = G::WM, WN = G::WN, MT = G::MT, NT = G::NT;
    static_assert(WN == 4, "ArgmaxPersState assumes WN == 4");
    const int lane = tid & 31, warp = tid >> 5, wm = warp / WN, wn = warp % WN, g = lane >> 2, t = lane & 3;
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
                st->s_val[wn * BM + r_loc] = __bfloat16_as_ushort(__float2bfloat16_rn(best));
                st->s_id[wn * BM + r_loc] = id;
                st->s_msk[wn * BM + r_loc] = static_cast<uint8_t>(msk);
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
                wv[w_i] = __bfloat162float(__ushort_as_bfloat16(st->s_val[w_i * BM + tid]));
                wi[w_i] = st->s_id[w_i * BM + tid];
                msk |= st->s_msk[w_i * BM + tid];
            }
            st->c_msk[tid] |= static_cast<uint8_t>(msk);
            float best = wv[0];
            uint32_t id = wi[0];
#pragma unroll
            for (int w_i = 1; w_i < WN; ++w_i) {
                if (wi[w_i] != 0xffffffffu &&
                    (id == 0xffffffffu || wv[w_i] > best || (wv[w_i] == best && wi[w_i] < id))) {
                    best = wv[w_i];
                    id = wi[w_i];
                }
            }
            if (id != 0xffffffffu && (st->c_id[tid] == 0xffffffffu || best > st->c_raw[tid])) {
                const float bsc = softcap_bf16(best, cap);
                if (st->c_id[tid] == 0xffffffffu || bsc > st->c_sc[tid]) {
                    st->c_sc[tid] = bsc;
                    st->c_raw[tid] = best;
                    st->c_id[tid] = id;
                    const float th = isfinite(bsc) ? softcap_raw_thresh(bsc, cap) : INFINITY;
                    st->s_th[tid] = th;
                    if (isfinite(bsc)) {
#pragma unroll
                        for (int w_i = 0; w_i < WN; ++w_i) {
                            const uint32_t w_col0 = static_cast<uint32_t>(n0 + w_i * (BN / WN));
                            if (wi[w_i] != 0xffffffffu && w_col0 < id && wv[w_i] >= th) need |= (1u << w_i);
                        }
                    }
                } else if (bsc == st->c_sc[tid]) {
                    st->c_raw[tid] = best;
                }
            }
        }
        st->s_need[tid] = static_cast<uint8_t>(need);
        if (__any_sync(0xffffffffu, need != 0u) && lane == 0) atomicOr(&st->s_any, 1u);
    }
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    const uint32_t any = st->s_any;
    if (any != 0u) {
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r_loc = wm * (BM / WM) + i * 16 + g + h * 8;
                const int row = m0 + r_loc;
                if (row >= M || (st->s_need[r_loc] & (1u << wn)) == 0u) continue;
                const float sc = alpha * (inv ? inv[row] : 1.0f);
                const float th = st->s_th[r_loc];
                const float bsc = st->c_sc[r_loc];
                uint32_t best_id = st->c_id[r_loc];
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const int col = n0 + G::template frag<BF16>(wn, j) * 8 + t * 2;
                    const __nv_bfloat162 b2 =
                        __floats2bfloat162_rn(acc[i][j][2 * h] * sc, acc[i][j][2 * h + 1] * sc);
                    const float2 f2 = __bfloat1622float2(b2);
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
                if (best_id < st->c_id[r_loc]) atomicMin(&st->c_id[r_loc], best_id);
            }
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
        if (tid == 0) st->s_any = 0u;
    }
}

// Persistent Geo64SwiKs2 lm_head + softcap + argmax (CL=false for M<=64, CL=true for M=65..128); bit-exact.
template <bool B1 = false, bool CL = false>
__device__ __forceinline__ void gemm2_argmax_sc_d64(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                                    const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                                    const uint8_t* __restrict__ ws, float alpha, float cap,
                                                    TilePick* __restrict__ tp, int M, int N, int K, int n_chunks) {
    using G = Geo64SwiKs2;
    constexpr int BM = G::BM, BN = G::BN, STAGES = G::STAGES, MT = G::MT, NT = G::NT;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    G::Stage* st_ring = reinterpret_cast<G::Stage*>(smem_raw);
    auto* as = reinterpret_cast<ArgmaxPersState<BM>*>(smem_raw + G64_PERS_SMEM);
    const int tid = threadIdx.x, warp = tid >> 5, nsteps = K / 128;
    const int rows_t = (M + BM - 1) / BM, rt_pairs = (rows_t + 1) >> 1;
    const int cl_id = blockIdx.x >> 1, rank = blockIdx.x & 1;
    const int rt = CL ? (cl_id % rt_pairs) * 2 + rank : blockIdx.x % rows_t;
    const int chunk = CL ? cl_id / rt_pairs : blockIdx.x / rows_t;
    const int m0 = rt * BM, n_tiles = (N + BN - 1) / BN;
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
    argmax_pers_init<BM>(as, tid);
    if constexpr (CL) cluster_sync();
    else __syncthreads();
    tf_common::pdl_wait();
    if (warp == G::WARPS) {
        geo64_pers_producer<BF16, CL>(Operands{codes, xs, w, ws, nullptr, nullptr, M, N, K}, m0, rank, tile_beg,
                                      tile_end, base, full, empty, peer);
        return;
    }
    for (int tile_id = tile_beg; tile_id < tile_end; ++tile_id) {
        float acc[MT][NT][4];
        geo64_pers_kloop<BF16, B1>(st_ring, (tile_id - tile_beg) * nsteps, nsteps, full, empty, acc);
        argmax_pers_step<G>(acc, as, inv, alpha, cap, m0, tile_id * BN, M, N, tid);
    }
    if (tid < BM && m0 + tid < M)
        tp[static_cast<size_t>(m0 + tid) * n_chunks + chunk] = {as->c_sc[tid], as->c_id[tid],
                                                                static_cast<uint32_t>(as->c_msk[tid])};
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    tf_common::pdl_launch();
}

// Persistent 2-CTA cluster-locked Geo96Swi lm_head + softcap + argmax (M=129..192); bit-exact.
template <bool B1 = false>
__device__ __forceinline__ void gemm2_argmax_sc_d96_cl(const uint8_t* __restrict__ codes,
                                                       const uint8_t* __restrict__ xs, const float* __restrict__ inv,
                                                       const uint32_t* __restrict__ w, const uint8_t* __restrict__ ws,
                                                       float alpha, float cap, TilePick* __restrict__ tp, int M, int N,
                                                       int K, int n_chunks) {
    using G = Geo96Swi;
    constexpr int BM = G::BM, BN = G::BN, STAGES = G::STAGES, MT = G::MT, NT = G::NT;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    G::Stage* st_ring = reinterpret_cast<G::Stage*>(smem_raw);
    auto* as = reinterpret_cast<ArgmaxPersState<BM>*>(smem_raw + G96_PERS_SMEM);
    const int tid = threadIdx.x, warp = tid >> 5, nsteps = K / 128;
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
    argmax_pers_init<BM>(as, tid);
    cluster_sync();
    tf_common::pdl_wait();
    if (warp == G::WARPS) {
        geo96_pers_producer<BF16>(Operands{codes, xs, w, ws, nullptr, nullptr, M, N, K}, m0, rank, tile_beg, tile_end,
                                  base, full, empty, peer);
        return;
    }
    for (int tile_id = tile_beg; tile_id < tile_end; ++tile_id) {
        float acc[MT][NT][4];
        geo96_pers_kloop<BF16, B1>(st_ring, (tile_id - tile_beg) * nsteps, nsteps, full, empty, acc);
        argmax_pers_step<G>(acc, as, inv, alpha, cap, m0, tile_id * BN, M, N, tid);
    }
    if (tid < BM && m0 + tid < M)
        tp[static_cast<size_t>(m0 + tid) * n_chunks + chunk] = {as->c_sc[tid], as->c_id[tid],
                                                                static_cast<uint32_t>(as->c_msk[tid])};
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    tf_common::pdl_launch();
}

// Persistent 2-CTA cluster-locked Pair2Ks2Keep lm_head + softcap + argmax (M=193..256); bit-exact.
template <bool B1 = false>
__device__ __forceinline__ void gemm2_argmax_sc_p2_cl(const uint8_t* __restrict__ codes,
                                                      const uint8_t* __restrict__ xs, const float* __restrict__ inv,
                                                      const uint32_t* __restrict__ w, const uint8_t* __restrict__ ws,
                                                      float alpha, float cap, TilePick* __restrict__ tp, int M, int N,
                                                      int K, int n_chunks) {
    using G = Pair2Ks2Keep;
    constexpr int BM = G::BM, BN = G::BN, STAGES = G::STAGES, MT = G::MT, NT = G::NT;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    G::Stage* st_ring = reinterpret_cast<G::Stage*>(smem_raw);
    auto* as = reinterpret_cast<ArgmaxPersState<BM>*>(smem_raw + P2KS2_PERS_SMEM);
    const int tid = threadIdx.x, warp = tid >> 5, nsteps = K / 128;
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
    argmax_pers_init<BM>(as, tid);
    cluster_sync();
    tf_common::pdl_wait();
    if (warp == G::WARPS) {
        p2ks2_pers_producer<true>(Operands{codes, xs, w, ws, nullptr, nullptr, M, N, K}, m0, rank, tile_beg, tile_end,
                                  base, full, empty, peer);
        return;
    }
    for (int tile_id = tile_beg; tile_id < tile_end; ++tile_id) {
        float acc[MT][NT][4];
        p2ks2_pers_kloop<B1>(st_ring, (tile_id - tile_beg) * nsteps, nsteps, full, empty, acc);
        argmax_pers_step<G>(acc, as, inv, alpha, cap, m0, tile_id * BN, M, N, tid);
    }
    if (tid < BM && m0 + tid < M)
        tp[static_cast<size_t>(m0 + tid) * n_chunks + chunk] = {as->c_sc[tid], as->c_id[tid],
                                                                static_cast<uint32_t>(as->c_msk[tid])};
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    tf_common::pdl_launch();
}

}  // namespace tf_mg4
