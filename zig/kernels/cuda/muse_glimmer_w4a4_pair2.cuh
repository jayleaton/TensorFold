// Register-clean Pair2 frag mainloop, serpentine M-band raster, coalesced BF16 epilogue, and fused SwiGLU Q2 epilogue.
#pragma once

#include "muse_glimmer_w4a4_core.cuh"

namespace tf_mg4 {

// Serpentine M-band raster: alternates N sweep direction on odd bands so adjacent bands reuse L2 weights.
template <bool REV = false>
__device__ __forceinline__ int2 tile_of_snake(int b, int M, int N, int BM, int BN, int group) {
    const int rows_t = (M + BM - 1) / BM, cols_t = (N + BN - 1) / BN, band = group * cols_t;
    const int b_eff = REV ? (rows_t * cols_t - 1 - b) : b;
    const int band_id = b_eff / band, first = band_id * group, in_band = b_eff % band;
    const int height = min(group, rows_t - first);
    int col_t = in_band / height;
    if (band_id & 1) col_t = cols_t - 1 - col_t;
    return make_int2((first + in_band % height) * BM, col_t * BN);
}

__device__ __forceinline__ uint32_t lds_u32(uint32_t saddr) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(saddr));
    return v;
}

__device__ __forceinline__ uint2 lds_u32x2(uint32_t saddr) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(saddr));
    return v;
}

__device__ __forceinline__ void lds_m4(uint32_t (&r)[4], uint32_t saddr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(saddr));
}

#if TF_QMM_FRAG
// Register-clean Pair2 frag mainloop: H-outer MMA schedule, inter-stage prefetch, early mbar_arrive, unrolled producer.
template <class G, int OUT, bool REV = false>
__device__ __forceinline__ bool run_pair2_snake(const Operands& o, int group, float (&acc)[G::MT][G::NT][4]) {
    constexpr int BM = G::BM, BN = G::BN, STAGES = G::STAGES, PAIR = G::PAIR;
    constexpr int MT = G::MT, NT = G::NT, NB = G::NB, BYTES = G::BYTES;
    constexpr int TN = OUT == BF16 ? BN : BN / 2;
    static_assert(G::COPY && G::DB_A && BM == 128 && STAGES == 3 && G::KS == 1 && PAIR == 2 && G::WM == 1);
    using Stage = typename G::Stage;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int KG = o.K / 64;
    const uint32_t base = shared_of(smem_raw), full = base + G::BAR;
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(full + s * 8, 1);
            mbar_init(full + STAGES * 8 + s * 8, G::WARPS);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    tf_common::pdl_wait();
    constexpr int PROD = G::WARPS, A_PIECES = 2, PIECES = A_PIECES + 2 * NB;
    if (warp == PROD) {
        const int2 at = tile_of_snake<REV>(blockIdx.x, o.M, o.N, BM, TN, group);
        const int rt = at.x >> 7, n0 = at.y, NBt = (o.N + 63) / 64;
        const uint8_t* src = nullptr;
        uint32_t dst = 0, stride = 0, xfer = 0;
        uint64_t pol = 0;
        if (lane < PIECES) {
            if (lane < A_PIECES) {
                stride = (lane == 0 ? 4096 : 512) * PAIR;
                xfer = stride;
                src = (lane == 0 ? o.codes : o.xs) + static_cast<size_t>(rt) * KG * stride;
                dst = lane == 0 ? offsetof(Stage, a) : offsetof(Stage, sa);
                pol = tf_common::l2_evict_last_policy();
            } else {
                const int bt = (lane - A_PIECES) % NB, sc = (lane - A_PIECES) / NB;
                const bool second = OUT != BF16 && bt >= NB / 2;
                const int tile = min(n0 / 64 + (OUT != BF16 ? bt % (NB / 2) : bt), NBt - 1);
                stride = sc ? 256 : 2048;
                xfer = stride;
                src = (sc ? (second ? o.ws2 : o.ws) : reinterpret_cast<const uint8_t*>(second ? o.w2 : o.w)) +
                      static_cast<size_t>(tile) * KG * stride;
                dst = sc ? offsetof(Stage, sb) + bt * 256 : offsetof(Stage, b) + bt * 2048;
                pol = tf_common::l2_evict_first_policy();
            }
        }
        auto issue = [&](int s, int step, int wait_phase, bool do_wait) __attribute__((always_inline)) {
            if (do_wait) {
                mbar_wait(full + STAGES * 8 + s * 8, wait_phase);
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            }
            const uint32_t bar = full + s * 8;
            if (lane == 0) mbar_expect(bar, BYTES);
            __syncwarp();
            if (lane < PIECES) bulk(base + s * BYTES + dst, src + static_cast<size_t>(step) * stride, xfer, bar, pol);
        };
        const int pre = min(KG, STAGES);
        if (pre > 0) issue(0, 0, 0, false);
        if (pre > 1) issue(1, 1, 0, false);
        if (pre > 2) issue(2, 2, 0, false);
        int step = STAGES, wphase = 0;
        for (; step + 2 < KG; step += 3) {
            issue(0, step, wphase, true);
            issue(1, step + 1, wphase, true);
            issue(2, step + 2, wphase, true);
            wphase ^= 1;
        }
        if (step < KG) issue(0, step, wphase, true);
        if (step + 1 < KG) issue(1, step + 1, wphase, true);
        for (int dr = KG > STAGES ? KG - STAGES : 0; dr < KG; ++dr)
            mbar_wait(full + (dr % STAGES) * 8, (dr / STAGES) & 1);
        return false;
    }
    const int g = lane >> 2, t = lane & 3, wn = warp;
    const int lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lchunk = lane >> 4;
    const uint32_t a_s0 = base + offsetof(Stage, a) +
                          static_cast<uint32_t>((lrow * 2 + mma4::chunk<mma4::A4>(lrow, lchunk)) * 16);
    const uint32_t sa_s0 = base + offsetof(Stage, sa) + static_cast<uint32_t>((g + (t & 1) * 8) * 4);
    const int nt0 = G::template frag<OUT>(wn, 0);
    constexpr uint32_t B_DELTA = (OUT == BF16) ? 256u : 2048u;
    constexpr uint32_t SB_DELTA = (OUT == BF16) ? 32u : 256u;
    const uint32_t b_s0 = base + offsetof(Stage, b) +
                          static_cast<uint32_t>((nt0 >> 3) * 2048 + ((nt0 & 7) * 32 + g * 4 + t) * 8);
    const uint32_t sb_s0 = base + offsetof(Stage, sb) +
                           static_cast<uint32_t>((nt0 >> 3) * 256 + ((nt0 & 7) * 8 + g) * 4);
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
    if (KG == 0) return true;
    mbar_wait(full, 0);
    uint2 b0 = lds_u32x2(b_s0);
    uint2 b1 = lds_u32x2(b_s0 + B_DELTA);
    uint32_t sb0 = lds_u32(sb_s0);
    uint32_t sb1 = lds_u32(sb_s0 + SB_DELTA);
    uint32_t a[2][4], sa[2];
    lds_m4(a[0], a_s0);
    sa[0] = lds_u32(sa_s0);
    auto consume_pipe = [&](int s, int ns, int nphase, bool has_next) __attribute__((always_inline)) {
        const uint32_t soff = static_cast<uint32_t>(s * BYTES);
        const uint32_t nsoff = static_cast<uint32_t>(ns * BYTES);
#pragma unroll
        for (int idx = 0; idx < MT * PAIR - 1; ++idx) {
            const int i = idx & (MT - 1), cur = idx & 1;
            const int ni = (idx + 1) & (MT - 1), nh = (idx + 1) >> 3, nxt = cur ^ 1;
            lds_m4(a[nxt], a_s0 + soff + static_cast<uint32_t>(nh * 4096 + ni * 512));
            sa[nxt] = lds_u32(sa_s0 + soff + static_cast<uint32_t>(nh * 512 + ni * 64));
            mma4::mma_fp4(acc[i][0], a[cur], b0.x, b0.y, sa[cur], sb0);
            mma4::mma_fp4(acc[i][1], a[cur], b1.x, b1.y, sa[cur], sb1);
        }
        if (has_next) {
            mbar_wait(full + ns * 8, nphase);
            lds_m4(a[0], a_s0 + nsoff);
            sa[0] = lds_u32(sa_s0 + nsoff);
        }
        mma4::mma_fp4(acc[MT - 1][0], a[1], b0.x, b0.y, sa[1], sb0);
        __syncwarp();
        if ((threadIdx.x & 31) == 0) mbar_arrive(full + STAGES * 8 + s * 8);
        if (has_next) {
            b0 = lds_u32x2(b_s0 + nsoff);
            sb0 = lds_u32(sb_s0 + nsoff);
        }
        mma4::mma_fp4(acc[MT - 1][1], a[1], b1.x, b1.y, sa[1], sb1);
        if (has_next) {
            b1 = lds_u32x2(b_s0 + nsoff + B_DELTA);
            sb1 = lds_u32(sb_s0 + nsoff + SB_DELTA);
        }
    };
    int rem = KG, phase = 0;
    for (; rem >= 3; rem -= 3) {
        consume_pipe(0, 1, phase, true);
        consume_pipe(1, 2, phase, true);
        consume_pipe(2, 0, phase ^ 1, rem > 3);
        phase ^= 1;
    }
    if (rem == 1) {
        consume_pipe(0, 1, phase, false);
    } else if (rem == 2) {
        consume_pipe(0, 1, phase, true);
        consume_pipe(1, 2, phase, false);
    }
    return true;
}
#endif

// Pair2 BF16/SwiGLU/AMAX wrapper: uses run_pair2_snake + coalesced uint4 BF16 epilogue when TF_QMM_FRAG=1.
template <class G, int OUT, bool B1 = false, bool AMAX = false>
__device__ __forceinline__ void gemm_pair2(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                           const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                           const uint8_t* __restrict__ ws, float alpha,
                                           const uint32_t* __restrict__ w2, const uint8_t* __restrict__ ws2,
                                           float alpha2, __nv_bfloat16* __restrict__ out, int M, int N, int K,
                                           int group, uint32_t* __restrict__ row_amax = nullptr) {
#if TF_QMM_FRAG
    constexpr int BM = G::BM, BN = G::BN, MT = G::MT, NT = G::NT, NB = G::NB;
    constexpr int TN = OUT == SWIGLU ? BN / 2 : BN;
    float acc[MT][NT][4];
    if (!run_pair2_snake<G, OUT>(Operands{codes, xs, w, ws, w2, ws2, M, N, K}, group, acc)) return;
    const int tid = static_cast<int>(fresh_tid());
    const int2 at = tile_of_snake(static_cast<int>(fresh_ctaid()), M, N, BM, TN, group);
    const int m0 = at.x, n0 = at.y;
    const int lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    if constexpr (OUT == BF16 && !AMAX) {
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
        extern __shared__ __align__(128) unsigned char smem_raw[];
        uint32_t (*s_bf16)[68] = reinterpret_cast<uint32_t (*)[68]>(smem_raw);
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r_loc = i * 16 + g + h * 8, row = m0 + r_loc;
                const float iv = (row < M && inv) ? inv[row] : 1.0f;
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const int col2 = (G::template frag<BF16>(warp, j) % (NB * 8)) * 4 + t;
                    uint32_t out2 = 0u;
                    if (row < M) {
                        const __nv_bfloat162 b2 =
                            __floats2bfloat162_rn(acc[i][j][2 * h] * alpha * iv, acc[i][j][2 * h + 1] * alpha * iv);
                        out2 = *reinterpret_cast<const uint32_t*>(&b2);
                    }
                    s_bf16[r_loc][col2] = out2;
                }
            }
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
        const int r_off = tid >> 4, c4 = tid & 15;
        const bool aligned16 = ((N & 7) == 0) && ((reinterpret_cast<uintptr_t>(out) & 15) == 0);
#pragma unroll
        for (int rr = 0; rr < 128; rr += 16) {
            const int r_loc = rr + r_off, row = m0 + r_loc, col = n0 + c4 * 8;
            if (row < M && col < N) {
                if (aligned16 && col + 8 <= N) {
                    *reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * N + col) =
                        *reinterpret_cast<const uint4*>(&s_bf16[r_loc][c4 * 4]);
                } else {
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        if (col + 2 * k < N)
                            *reinterpret_cast<uint32_t*>(out + static_cast<size_t>(row) * N + col + 2 * k) =
                                s_bf16[r_loc][c4 * 4 + k];
                }
            }
        }
        tf_common::pdl_launch();
        return;
    }
    gemm_epilogue<G, OUT, AMAX>(acc, inv, alpha, alpha2, out, M, N, m0, n0, row_amax);
#else
    gemm<G, OUT, B1, AMAX>(codes, xs, inv, w, ws, alpha, w2, ws2, alpha2, out, M, N, K, group, row_amax);
#endif
}

// 16-input block quantization using precomputed 128-entry SMEM LUT for mul and deq (bit-exact to block4f).
template <bool RES>
__device__ __forceinline__ uint32_t block4f_lut(float (&f)[16], float g, uint2& w, const float* __restrict__ s_mul,
                                                const float* __restrict__ s_deq) {
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) amax = max_nan(amax, fabsf(f[j]));
    const __nv_fp8_storage_t sf8_s = __nv_cvt_float_to_fp8(g * (amax * (1.0f / 6.0f)), __NV_SATFINITE, __NV_E4M3);
    const uint32_t sf8 = static_cast<uint32_t>(sf8_s);
    const float mul = s_mul[sf8 & 127u];
    uint32_t c[2] = {0u, 0u};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        c[0] |= cvt_e2m1x2(f[2 * j] * mul, f[2 * j + 1] * mul) << (8 * j);
        c[1] |= cvt_e2m1x2(f[8 + 2 * j] * mul, f[8 + 2 * j + 1] * mul) << (8 * j);
    }
    c[0] = clear_neg_zero(c[0]);
    c[1] = clear_neg_zero(c[1]);
    w = make_uint2(c[0], c[1]);
    if constexpr (RES) {
        const float deq = s_deq[sf8 & 127u];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 d0 = cvt_f32x2_e2m1x2((c[0] >> (8 * j)) & 0xffu);
            const float2 d1 = cvt_f32x2_e2m1x2((c[1] >> (8 * j)) & 0xffu);
            f[2 * j] = __fsub_rn(f[2 * j], __fmul_rn(d0.x, deq));
            f[2 * j + 1] = __fsub_rn(f[2 * j + 1], __fmul_rn(d0.y, deq));
            f[8 + 2 * j] = __fsub_rn(f[8 + 2 * j], __fmul_rn(d1.x, deq));
            f[8 + 2 * j + 1] = __fsub_rn(f[8 + 2 * j + 1], __fmul_rn(d1.y, deq));
        }
    }
    return sf8;
}

// SwiGLU epilogue quantized directly into Pair2 (rt, kg) two-term NVFP4 tiles (hi + lo) under static scale g_out.
template <class G, bool B1 = false>
__device__ __forceinline__ void gemm_pair2_swiglu_q2(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                                     const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                                     const uint8_t* __restrict__ ws, float alpha,
                                                     const uint32_t* __restrict__ w2, const uint8_t* __restrict__ ws2,
                                                     float alpha2, float g_out, uint8_t* __restrict__ codes_out,
                                                     uint8_t* __restrict__ scales_out, int M, int N, int K,
                                                     int group) {
    constexpr int BM = G::BM, BN = G::BN, WM = G::WM, WN = G::WN, MT = G::MT, NT = G::NT, NB = G::NB;
    static_assert(BM == 128 && BN == 128 && WM == 1 && WN == 8 && NT == 2 && NB == 2, "SWIGLU_Q2 targets Pair2");
    constexpr int TN = BN / 2;
    float acc[MT][NT][4];
    int tid, m0, n0;
#if TF_QMM_FRAG
    if (!run_pair2_snake<G, SWIGLU_Q2>(Operands{codes, xs, w, ws, w2, ws2, M, N, K}, group, acc)) return;
    tid = static_cast<int>(fresh_tid());
    const int2 at = tile_of_snake(static_cast<int>(fresh_ctaid()), M, N, BM, TN, group);
    m0 = at.x;
    n0 = at.y;
#else
    tid = threadIdx.x;
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, N, BM, TN, group);
    m0 = at.x;
    n0 = at.y;
    if (!Mainloop<G, SWIGLU_Q2, B1>::run(Operands{codes, xs, w, ws, w2, ws2, M, N, K}, m0, n0, acc)) return;
#endif
    const int lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    extern __shared__ __align__(128) unsigned char smem_raw[];
    uint32_t (*s_bf16)[36] = reinterpret_cast<uint32_t (*)[36]>(smem_raw);
    float* s_mul = reinterpret_cast<float*>(smem_raw + 20480);
    float* s_deq = reinterpret_cast<float*>(smem_raw + 20992);
    if (tid < 128) {
        const float sf =
            __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(tid), __NV_E4M3)));
        const float mul = (sf != 0.0f) ? __fdiv_rn(g_out, sf) : 0.0f;
        s_mul[tid] = mul;
        s_deq[tid] = (mul != 0.0f) ? __fdiv_rn(1.0f, mul) : 0.0f;
    }
    const int col_base = (G::template frag<SWIGLU_Q2>(warp, 0) % (NB * 4)) * 4 + t;
#pragma unroll
    for (int i = 0; i < MT; ++i) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r_loc = i * 16 + g + h * 8;
            const int row = m0 + r_loc;
            uint32_t out2 = 0u;
            if (row < M && n0 + col_base * 2 < N) {
                const float iv = inv ? __ldg(inv + row) : 1.0f;
                float v[2];
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float gt = __bfloat162float(__float2bfloat16_rn(acc[i][0][2 * h + e] * alpha * iv));
                    const float u = __bfloat162float(__float2bfloat16_rn(acc[i][1][2 * h + e] * alpha2 * iv));
                    v[e] = __fmul_rn(__fmul_rn(gt, tf_common::sigmoid_fast(gt)), u);
                }
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(v[0], v[1]);
                out2 = *reinterpret_cast<const uint32_t*>(&b2);
            }
            s_bf16[r_loc][col_base] = out2;
        }
    }
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    const int rt = m0 >> 7, kg = n0 >> 6, kg_total = N >> 6;
    const int rows_t = (M + BM - 1) >> 7;
    const bool use_cs = (rt < rows_t - 4);
    const size_t tile_hi = (static_cast<size_t>(rt) * (2 * kg_total) + 2 * kg) * 128;
    const size_t tile_lo = tile_hi + 128;
#pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        const int b = tid + rep * 256;
        const int r_loc = b >> 2, c = b & 3;
        const int row = m0 + r_loc;
        uint2 q0 = make_uint2(0u, 0u), q1 = make_uint2(0u, 0u);
        uint32_t sf0 = 0u, sf1 = 0u;
        if (row < M) {
            float f[16];
            const uint4* p4 = reinterpret_cast<const uint4*>(&s_bf16[r_loc][c * 8]);
            unpack8(p4[0], *reinterpret_cast<float (*)[8]>(f));
            unpack8(p4[1], *reinterpret_cast<float (*)[8]>(f + 8));
            sf0 = block4f_lut<true>(f, g_out, q0, s_mul, s_deq);
            sf1 = block4f_lut<false>(f, g_out, q1, s_mul, s_deq);
        }
        const size_t base_hi = tile_hi + r_loc;
        const size_t base_lo = tile_lo + r_loc;
        const uint32_t q0px = __shfl_down_sync(0xffffffffu, q0.x, 1);
        const uint32_t q0py = __shfl_down_sync(0xffffffffu, q0.y, 1);
        const uint32_t q1px = __shfl_down_sync(0xffffffffu, q1.x, 1);
        const uint32_t q1py = __shfl_down_sync(0xffffffffu, q1.y, 1);
        const uint32_t sf0_01 = sf0 | (__shfl_down_sync(0xffffffffu, sf0, 1) << 8);
        const uint32_t sf1_01 = sf1 | (__shfl_down_sync(0xffffffffu, sf1, 1) << 8);
        const uint32_t sf0_23 = __shfl_down_sync(0xffffffffu, sf0_01, 2);
        const uint32_t sf1_23 = __shfl_down_sync(0xffffffffu, sf1_01, 2);
        if ((c & 1) == 0) {
            const int ch = mma4::chunk<mma4::A4>(r_loc, c >> 1);
            const uint4 vhi = make_uint4(q0.x, q0.y, q0px, q0py);
            const uint4 vlo = make_uint4(q1.x, q1.y, q1px, q1py);
            const uint32_t shi = sf0_01 | (sf0_23 << 16);
            const uint32_t slo = sf1_01 | (sf1_23 << 16);
            if (use_cs) {
                st_cs_u4(reinterpret_cast<uint4*>(codes_out + base_hi * 32) + ch, vhi);
                st_cs_u4(reinterpret_cast<uint4*>(codes_out + base_lo * 32) + ch, vlo);
                if (c == 0) {
                    st_cs_u32(reinterpret_cast<uint32_t*>(scales_out + base_hi * 4), shi);
                    st_cs_u32(reinterpret_cast<uint32_t*>(scales_out + base_lo * 4), slo);
                }
            } else {
                reinterpret_cast<uint4*>(codes_out + base_hi * 32)[ch] = vhi;
                reinterpret_cast<uint4*>(codes_out + base_lo * 32)[ch] = vlo;
                if (c == 0) {
                    *reinterpret_cast<uint32_t*>(scales_out + base_hi * 4) = shi;
                    *reinterpret_cast<uint32_t*>(scales_out + base_lo * 4) = slo;
                }
            }
        }
    }
    tf_common::pdl_launch();
}

}  // namespace tf_mg4
