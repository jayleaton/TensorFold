// Last-K cooperative inline post-RMS + residual add + pre-RMS + two-term NVFP4 quant fused onto Pair2 GEMM.
#pragma once

#include "muse_glimmer_w4a4_pair2.cuh"

namespace tf_mg4 {

__device__ __forceinline__ uint4 shfl_xor_u4(uint4 v, int mask) {
    return make_uint4(__shfl_xor_sync(0xffffffffu, v.x, mask), __shfl_xor_sync(0xffffffffu, v.y, mask),
                      __shfl_xor_sync(0xffffffffu, v.z, mask), __shfl_xor_sync(0xffffffffu, v.w, mask));
}

__device__ __forceinline__ unsigned int ld_acquire_u32(const unsigned int* p) {
    unsigned int v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_release_u32(unsigned int* p, unsigned int v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}

// 256-thread (warps 0..7) inv_rms matching tf_rms_tail::inv_rms<false> bit-for-bit on a 3-slot reduction ring.
__device__ __forceinline__ float inv_rms_reg(float part, int width, float eps, float* warps, int tid) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) part = __fadd_rn(part, __shfl_xor_sync(0xFFFFFFFFu, part, m));
    if ((tid & 31) == 0) warps[tid >> 5] = part;
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    float s = (tid & 31) < 8 ? warps[tid & 31] : 0.f;
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xFFFFFFFFu, s, m));
    if ((tid & 31) == 0) s = tf_common::rms_scale(s, width, eps);
    return __shfl_sync(0xFFFFFFFFu, s, 0);
}

__device__ __forceinline__ void load8w_ldg(const float* p, float (&w)[8]) {
    const float4 a = __ldg(reinterpret_cast<const float4*>(p));
    const float4 b = __ldg(reinterpret_cast<const float4*>(p + 4));
    w[0] = a.x;
    w[1] = a.y;
    w[2] = a.z;
    w[3] = a.w;
    w[4] = b.x;
    w[5] = b.y;
    w[6] = b.z;
    w[7] = b.w;
}

// Bit-exact tf_mg4_rms_add_rms_quant2 (y == nullptr): reg x + TMA/CS SMEM r, CS stores, dead-o discard.
template <bool USE_TMA>
__device__ __forceinline__ void norm_row_256_reg_pp(__nv_bfloat16* __restrict__ o, const float* __restrict__ wb,
                                                    float eps_b, const __nv_bfloat16* __restrict__ r,
                                                    const float* __restrict__ w, __nv_bfloat16* __restrict__ h,
                                                    int width, float eps, uint8_t* __restrict__ codes,
                                                    uint8_t* __restrict__ scales, float* __restrict__ inv, int row,
                                                    int tid, float* smem_red, uint4* s_rp, bool can_discard,
                                                    uint32_t mbar_cur, int phase_cur, uint32_t s_rp_nxt_addr,
                                                    const __nv_bfloat16* r_nxt, uint32_t mbar_nxt, uint64_t r_pol) {
    constexpr int NT = 256, MOST = 4;
    const int chunks = width >> 3;
    const int nblks = width >> 4;
    const int64_t at = static_cast<int64_t>(row) * width;
    uint4 xp[MOST];
    float part = 0.f;
#pragma unroll
    for (int j = 0; j < MOST; ++j) {
        const int c = tid + j * NT;
        if (c < chunks) {
            xp[j] = ld_cs_u4(reinterpret_cast<const uint4*>(o + at) + c);
            if constexpr (!USE_TMA) {
                s_rp[c] = ld_cs_u4(reinterpret_cast<const uint4*>(r + at) + c);
            }
            float xf[8];
            tf_common::unpack8(xp[j], xf);
#pragma unroll
            for (int i = 0; i < 8; ++i) part = __fmaf_rn(xf[i], xf[i], part);
        }
    }
    const float rb = inv_rms_reg(part, width, eps_b, smem_red, tid);
    if (can_discard && tid < (width >> 6)) tf_common::discard_l2_128(o + at + tid * 64);
    if constexpr (USE_TMA) {
        mbar_wait(mbar_cur, phase_cur);
    }
    part = 0.f;
#pragma unroll
    for (int j = 0; j < MOST; ++j) {
        const int c = tid + j * NT;
        if (c < chunks) {
            float xf[8], bv[8], b[8];
            tf_common::unpack8(xp[j], xf);
            load8w_ldg(wb + 8 * c, bv);
#pragma unroll
            for (int i = 0; i < 8; ++i) b[i] = __fmul_rn(__fmul_rn(xf[i], rb), bv[i]);
            const uint4 bp = tf_common::pack8(b);
            const uint4 rv = s_rp[c];
            uint4 hp;
            const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&bp);
            const __nv_bfloat162* rh = reinterpret_cast<const __nv_bfloat162*>(&rv);
            __nv_bfloat162* hh = reinterpret_cast<__nv_bfloat162*>(&hp);
#pragma unroll
            for (int i = 0; i < 4; ++i) hh[i] = __hadd2(bh[i], rh[i]);
            st_cs_u4(reinterpret_cast<uint4*>(h + at) + c, hp);
            xp[j] = hp;
            tf_common::unpack8(hp, b);
#pragma unroll
            for (int i = 0; i < 8; ++i) part = __fmaf_rn(b[i], b[i], part);
        }
    }
    const float inv_rms = inv_rms_reg(part, width, eps, smem_red + 8, tid);
    if constexpr (USE_TMA) {
        if (r_nxt != nullptr && tid == 0) {
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            mbar_expect(mbar_nxt, width * 2);
            bulk(s_rp_nxt_addr, r_nxt, width * 2, mbar_nxt, r_pol);
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t amax_b2 = 0u;
#pragma unroll
    for (int j = 0; j < MOST; ++j) {
        const int c = tid + j * NT;
        if (c < chunks) {
            float hv[8], wv[8];
            tf_common::unpack8(xp[j], hv);
            load8w_ldg(w + 8 * c, wv);
#pragma unroll
            for (int i = 0; i < 8; ++i) hv[i] = __fmul_rn(__fmul_rn(hv[i], inv_rms), wv[i]);
            const uint4 yp = tf_common::pack8(hv);
            xp[j] = yp;
            const uint32_t a0 = yp.x & 0x7fff7fffu, a1 = yp.y & 0x7fff7fffu;
            const uint32_t a2 = yp.z & 0x7fff7fffu, a3 = yp.w & 0x7fff7fffu;
            uint32_t m01, m23, m03;
            asm("max.NaN.bf16x2 %0, %1, %2;\n" : "=r"(m01) : "r"(a0), "r"(a1));
            asm("max.NaN.bf16x2 %0, %1, %2;\n" : "=r"(m23) : "r"(a2), "r"(a3));
            asm("max.NaN.bf16x2 %0, %1, %2;\n" : "=r"(m03) : "r"(m01), "r"(m23));
            asm("max.NaN.bf16x2 %0, %1, %2;\n" : "=r"(amax_b2) : "r"(amax_b2), "r"(m03));
        }
    }
    const float2 af2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&amax_b2));
    float amax = max_nan(af2.x, af2.y);
#else
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < MOST; ++j) {
        const int c = tid + j * NT;
        if (c < chunks) {
            float hv[8], wv[8];
            tf_common::unpack8(xp[j], hv);
            load8w_ldg(w + 8 * c, wv);
#pragma unroll
            for (int i = 0; i < 8; ++i) hv[i] = __fmul_rn(__fmul_rn(hv[i], inv_rms), wv[i]);
            const uint4 yp = tf_common::pack8(hv);
            xp[j] = yp;
            tf_common::unpack8(yp, hv);
#pragma unroll
            for (int i = 0; i < 8; ++i) amax = max_nan(amax, fabsf(hv[i]));
        }
    }
#endif
#pragma unroll
    for (int o_ = 16; o_; o_ >>= 1) amax = max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, o_));
    if ((tid & 31) == 0) smem_red[16 + (tid >> 5)] = amax;
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    amax = smem_red[16];
#pragma unroll
    for (int k = 1; k < 8; ++k) amax = max_nan(amax, smem_red[16 + k]);
    float g = 0.f;
    if ((tid & 31) == 0) g = 2688.0f / fmaxf(amax, 1e-12f);
    g = __shfl_sync(0xffffffffu, g, 0);
    if (tid == 0) inv[row] = 1.0f / g;
    const int r_loc = row & 127, kg_total = width >> 6;
    const size_t tile_row = static_cast<size_t>(row >> 7) * (2 * kg_total) * 128 + r_loc;
    const int lane_odd = tid & 1;
#pragma unroll 1
    for (int p = 0; p < 2; ++p) {
        const uint4 x_e = (p == 0) ? xp[0] : xp[2];
        const uint4 x_o = (p == 0) ? xp[1] : xp[3];
        const uint4 my_send = lane_odd ? x_e : x_o;
        const uint4 peer = shfl_xor_u4(my_send, 1);
        const uint4 lo8 = lane_odd ? peer : x_e;
        const uint4 hi8 = lane_odd ? x_o : peer;
        const int blk = (tid >> 1) + (2 * p + lane_odd) * 128;
        uint2 q0 = make_uint2(0u, 0u), q1 = make_uint2(0u, 0u);
        uint32_t sf0 = 0u, sf1 = 0u;
        if (blk < nblks) {
            float f[16];
            tf_common::unpack8(lo8, *reinterpret_cast<float (*)[8]>(f));
            tf_common::unpack8(hi8, *reinterpret_cast<float (*)[8]>(f + 8));
            sf0 = tf_mg4::block4f<true>(f, g, q0);
            sf1 = tf_mg4::block4f<false>(f, g, q1);
        }
        const uint32_t q0px = __shfl_down_sync(0xffffffffu, q0.x, 2);
        const uint32_t q0py = __shfl_down_sync(0xffffffffu, q0.y, 2);
        const uint32_t q1px = __shfl_down_sync(0xffffffffu, q1.x, 2);
        const uint32_t q1py = __shfl_down_sync(0xffffffffu, q1.y, 2);
        const uint32_t sf0_01 = sf0 | (__shfl_down_sync(0xffffffffu, sf0, 2) << 8);
        const uint32_t sf1_01 = sf1 | (__shfl_down_sync(0xffffffffu, sf1, 2) << 8);
        const uint32_t sf0_23 = __shfl_down_sync(0xffffffffu, sf0_01, 4);
        const uint32_t sf1_23 = __shfl_down_sync(0xffffffffu, sf1_01, 4);
        if (blk < nblks && (blk & 1) == 0) {
            const int kg = blk >> 2, c = blk & 3;
            const size_t base_hi = tile_row + static_cast<size_t>(2 * kg) * 128;
            const size_t base_lo = base_hi + 128;
            const int ch = mma4::chunk<mma4::A4>(r_loc, c >> 1);
            st_cs_u4(reinterpret_cast<uint4*>(codes + base_hi * 32) + ch, make_uint4(q0.x, q0.y, q0px, q0py));
            st_cs_u4(reinterpret_cast<uint4*>(codes + base_lo * 32) + ch, make_uint4(q1.x, q1.y, q1px, q1py));
            if (c == 0) {
                st_cs_u32(reinterpret_cast<uint32_t*>(scales + base_hi * 4), sf0_01 | (sf0_23 << 16));
                st_cs_u32(reinterpret_cast<uint32_t*>(scales + base_lo * 4), sf1_01 | (sf1_23 << 16));
            }
        }
    }
}

// Pair2 BF16 GEMM (reverse band order so last rows arrive L2-hot and row-tile 0..N leave L2-hot) + Last-K inline norm.
template <class G>
__device__ __forceinline__ void gemm_rms_add_rms_quant2(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs, const float* __restrict__ inv,
    const uint32_t* __restrict__ w, const uint8_t* __restrict__ ws, float alpha, __nv_bfloat16* __restrict__ o, int M,
    int N, int K, int group, const float* __restrict__ wb, float eps_b, const __nv_bfloat16* __restrict__ r,
    const float* __restrict__ w_next, __nv_bfloat16* __restrict__ h, float eps_next, uint8_t* __restrict__ codes_out,
    uint8_t* __restrict__ scales_out, float* __restrict__ inv_out, unsigned int* __restrict__ row_state, int K_early,
    int K_mid, int K_last) {
    constexpr int BM = G::BM, BN = G::BN, MT = G::MT, NT = G::NT, NB = G::NB;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    float acc[MT][NT][4];
    int tid, m0, n0;
#if TF_QMM_FRAG
    if (!run_pair2_snake<G, BF16, true>(Operands{codes, xs, w, ws, nullptr, nullptr, M, N, K}, group, acc)) return;
    tid = static_cast<int>(fresh_tid());
    const int2 at = tile_of_snake<true>(static_cast<int>(fresh_ctaid()), M, N, BM, BN, group);
    m0 = at.x;
    n0 = at.y;
#else
    {
        const int2 at0 = tile_of_snake<true>(blockIdx.x, M, N, BM, BN, group);
        if (!Mainloop<G, BF16, false>::run(Operands{codes, xs, w, ws, nullptr, nullptr, M, N, K}, at0.x, at0.y, acc))
            return;
    }
    tid = static_cast<int>(fresh_tid());
    const int2 at = tile_of_snake<true>(static_cast<int>(fresh_ctaid()), M, N, BM, BN, group);
    m0 = at.x;
    n0 = at.y;
#endif
    const int lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    uint32_t (*s_bf16)[68] = reinterpret_cast<uint32_t (*)[68]>(smem_raw);
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int r_loc = i * 16 + g + hh * 8, row = m0 + r_loc;
            const float iv = (row < M && inv) ? __ldg(inv + row) : 1.0f;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int col2 = (G::template frag<BF16>(warp, j) % (NB * 8)) * 4 + t;
                uint32_t out2 = 0u;
                if (row < M) {
                    const __nv_bfloat162 b2 =
                        __floats2bfloat162_rn(acc[i][j][2 * hh] * alpha * iv, acc[i][j][2 * hh + 1] * alpha * iv);
                    out2 = *reinterpret_cast<const uint32_t*>(&b2);
                }
                s_bf16[r_loc][col2] = out2;
            }
        }
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    const int r_off = tid >> 4, c4 = tid & 15;
    const bool aligned16 = ((N & 7) == 0) && ((reinterpret_cast<uintptr_t>(o) & 15) == 0);
    const uint64_t o_pol = tf_common::l2_evict_last_policy();
#pragma unroll
    for (int rr = 0; rr < 128; rr += 16) {
        const int r_loc = rr + r_off, row = m0 + r_loc, col = n0 + c4 * 8;
        if (row < M && col < N) {
            if (aligned16 && col + 8 <= N) {
                tf_common::st_global_l2(reinterpret_cast<uint4*>(o + static_cast<size_t>(row) * N + col),
                                        *reinterpret_cast<const uint4*>(&s_bf16[r_loc][c4 * 4]), o_pol);
            } else {
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    if (col + 2 * k < N)
                        *reinterpret_cast<uint32_t*>(o + static_cast<size_t>(row) * N + col + 2 * k) =
                            s_bf16[r_loc][c4 * 4 + k];
            }
        }
    }

    const int rt = m0 >> 7;
    const unsigned int need = static_cast<unsigned int>((N + BN - 1) / BN);
    const int k_req = (rt < group) ? K_last : ((rt < 2 * group) ? K_mid : K_early);
    const int K_use = max(1, min(static_cast<int>(need), k_req));
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    int* s_rank = reinterpret_cast<int*>(smem_raw + 64);
    if (tid == 0) {
        unsigned int old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n"
                     : "=r"(old)
                     : "l"(row_state + rt)
                     : "memory");
        const unsigned int seq = old + 1u;
        const int rank = static_cast<int>(seq) - static_cast<int>(need - static_cast<unsigned int>(K_use)) - 1;
        if (rank >= 0) {
            if (K_use > 1) {
                while (ld_acquire_u32(row_state + rt) < need) {
                    __nanosleep(32);
                }
                unsigned int seen;
                asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n"
                             : "=r"(seen)
                             : "l"(row_state + 256 + rt)
                             : "memory");
                if (seen + 1u == static_cast<unsigned int>(K_use)) {
                    st_release_u32(row_state + rt, 0u);
                    st_release_u32(row_state + 256 + rt, 0u);
                }
            } else {
                st_release_u32(row_state + rt, 0u);
            }
        }
        s_rank[0] = rank;
    }
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    const int rank = s_rank[0];
    if (rank >= 0) {
        float* smem_red = reinterpret_cast<float*>(smem_raw + 128);
        uint4* s_rp0 = reinterpret_cast<uint4*>(smem_raw + 256);
        uint4* s_rp1 = reinterpret_cast<uint4*>(smem_raw + 256 + 16384);
        const int row_end = min(m0 + 128, M);
        const int per = (128 + K_use - 1) / K_use;
        const int r0 = m0 + rank * per;
        const int r1 = min(r0 + per, row_end);
        const bool can_discard = ((reinterpret_cast<uintptr_t>(o) & 127) == 0) && ((N & 63) == 0);
        const bool tma_ok = ((reinterpret_cast<uintptr_t>(r) & 15) == 0) && ((N & 7) == 0) && (N <= 8192);
        if (tma_ok && r0 < r1) {
            const uint32_t base = shared_of(smem_raw);
            const uint32_t mbar0 = base + 80;
            const uint32_t mbar1 = base + 88;
            const uint32_t a0 = base + 256;
            const uint32_t a1 = base + 256 + 16384;
            const uint64_t r_pol = tf_common::l2_evict_first_policy();
            if (tid == 0) {
                mbar_init(mbar0, 1);
                mbar_init(mbar1, 1);
                asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
                mbar_expect(mbar0, N * 2);
                bulk(a0, r + static_cast<int64_t>(r0) * N, N * 2, mbar0, r_pol);
            }
            asm volatile("bar.sync 1, 256;\n" ::: "memory");
            int buf = 0, p0 = 0, p1 = 0;
#pragma unroll 1
            for (int row = r0; row < r1; ++row) {
                const int nxt = buf ^ 1;
                const __nv_bfloat16* r_nxt = (row + 1 < r1) ? (r + static_cast<int64_t>(row + 1) * N) : nullptr;
                norm_row_256_reg_pp<true>(o, wb, eps_b, r, w_next, h, N, eps_next, codes_out, scales_out, inv_out, row,
                                          tid, smem_red, buf ? s_rp1 : s_rp0, can_discard, buf ? mbar1 : mbar0,
                                          buf ? p1 : p0, nxt ? a1 : a0, r_nxt, nxt ? mbar1 : mbar0, r_pol);
                if (buf) p1 ^= 1;
                else p0 ^= 1;
                buf = nxt;
            }
        } else {
#pragma unroll 1
            for (int row = r0; row < r1; ++row) {
                norm_row_256_reg_pp<false>(o, wb, eps_b, r, w_next, h, N, eps_next, codes_out, scales_out, inv_out, row,
                                           tid, smem_red, s_rp0, can_discard, 0, 0, 0, nullptr, 0, 0);
            }
        }
    }
    tf_common::pdl_launch();
}

}  // namespace tf_mg4
