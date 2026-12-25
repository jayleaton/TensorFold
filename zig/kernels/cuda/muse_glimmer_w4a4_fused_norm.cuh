// Last-K cooperative inline post-RMS + residual add + pre-RMS + two-term NVFP4 quant fused onto Pair2 GEMM.
#pragma once

#include "muse_glimmer_w4a4_pair2.cuh"

namespace tf_mg4 {

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
}

__device__ __forceinline__ void st_cs_u4(uint4* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ unsigned int ld_acquire_u32(const unsigned int* p) {
    unsigned int v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_release_u32(unsigned int* p, unsigned int v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}

// 256-thread (warps 0..7) inv_rms matching tf_rms_tail::inv_rms<false> bit-for-bit using bar.sync 1, 256.
__device__ __forceinline__ float inv_rms_nt256(float part, int width, float eps, float* warps, int tid) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) part = __fadd_rn(part, __shfl_xor_sync(0xFFFFFFFFu, part, m));
    if ((tid & 31) == 0) warps[tid >> 5] = part;
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    float s = (tid & 31) < 8 ? warps[tid & 31] : 0.f;
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xFFFFFFFFu, s, m));
    s = __shfl_sync(0xFFFFFFFFu, s, 0);
    const float r = tf_common::rms_scale(s, width, eps);
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    return r;
}

// Bit-exact tf_mg4_rms_add_rms_quant2 (y == nullptr) for one row using Pair2's dynamic SMEM as register-free staging.
__device__ __forceinline__ void norm_row_256_smem(const __nv_bfloat16* __restrict__ o, const float* __restrict__ wb,
                                                  float eps_b, const __nv_bfloat16* __restrict__ r,
                                                  const float* __restrict__ w, __nv_bfloat16* __restrict__ h,
                                                  int width, float eps, uint8_t* __restrict__ codes,
                                                  uint8_t* __restrict__ scales, float* __restrict__ inv, int row,
                                                  int tid, float* smem_red, uint4* s_buf, uint4* s_rp) {
    constexpr int NT = 256, MOST = 4;
    const int chunks = width / 8;
    const int64_t at = static_cast<int64_t>(row) * width;
    float part = 0.f;
#pragma unroll
    for (int j = 0; j < MOST; ++j) {
        const int c = tid + j * NT;
        if (c < chunks) {
            const uint4 x4 = ld_cs_u4(reinterpret_cast<const uint4*>(o + at) + c);
            const uint4 r4 = ld_cs_u4(reinterpret_cast<const uint4*>(r + at) + c);
            s_buf[c] = x4;
            s_rp[c] = r4;
            float xf[8];
            tf_common::unpack8(x4, xf);
#pragma unroll
            for (int i = 0; i < 8; ++i) part = __fmaf_rn(xf[i], xf[i], part);
        }
    }
    const float rb = inv_rms_nt256(part, width, eps_b, smem_red, tid);
    part = 0.f;
#pragma unroll
    for (int j = 0; j < MOST; ++j) {
        const int c = tid + j * NT;
        if (c < chunks) {
            float xf[8], bv[8], b[8], rv[8];
            tf_common::unpack8(s_buf[c], xf);
            load8w(wb + 8 * c, bv);
#pragma unroll
            for (int i = 0; i < 8; ++i) b[i] = __fmul_rn(__fmul_rn(xf[i], rb), bv[i]);
            const uint4 xp = tf_common::pack8(b);
            tf_common::unpack8(xp, b);
            tf_common::unpack8(s_rp[c], rv);
#pragma unroll
            for (int i = 0; i < 8; ++i) b[i] = __fadd_rn(b[i], rv[i]);
            const uint4 hp = tf_common::pack8(b);
            st_cs_u4(reinterpret_cast<uint4*>(h + at) + c, hp);
            s_buf[c] = hp;
            tf_common::unpack8(hp, b);
#pragma unroll
            for (int i = 0; i < 8; ++i) part = __fmaf_rn(b[i], b[i], part);
        }
    }
    const float inv_rms = inv_rms_nt256(part, width, eps, smem_red, tid);
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < MOST; ++j) {
        const int c = tid + j * NT;
        if (c < chunks) {
            float hv[8], wv[8];
            tf_common::unpack8(s_buf[c], hv);
            load8w(w + 8 * c, wv);
#pragma unroll
            for (int i = 0; i < 8; ++i) hv[i] = __fmul_rn(__fmul_rn(hv[i], inv_rms), wv[i]);
            const uint4 yp = tf_common::pack8(hv);
            s_buf[c] = yp;
            tf_common::unpack8(yp, hv);
#pragma unroll
            for (int i = 0; i < 8; ++i) amax = max_nan(amax, fabsf(hv[i]));
        }
    }
#pragma unroll
    for (int o_ = 16; o_; o_ >>= 1) amax = max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, o_));
    if ((tid & 31) == 0) smem_red[tid >> 5] = amax;
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    amax = smem_red[0];
#pragma unroll
    for (int k = 1; k < 8; ++k) amax = max_nan(amax, smem_red[k]);
    const float g = 2688.0f / fmaxf(amax, 1e-12f);
    if (tid == 0) inv[row] = 1.0f / g;
#pragma unroll
    for (int j = 0; j < MOST; ++j) {
        const int c = tid + j * NT;
        if (c < chunks && (c & 1) == 0) {
            float f[16];
            tf_common::unpack8(s_buf[c], f);
            tf_common::unpack8(s_buf[c + 1], f + 8);
            const int blk = c / 2, at2 = (blk >> 2) * 8 + (blk & 3);
            uint2 q;
            uint32_t sf = tf_mg4::block4f<true>(f, g, q);
            tf_mg4::put(codes, scales, row, at2, 2 * width, q, sf);
            sf = tf_mg4::block4f<false>(f, g, q);
            tf_mg4::put(codes, scales, row, at2 + 4, 2 * width, q, sf);
        }
    }
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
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
            const float iv = (row < M && inv) ? inv[row] : 1.0f;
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
#pragma unroll
    for (int rr = 0; rr < 128; rr += 16) {
        const int r_loc = rr + r_off, row = m0 + r_loc, col = n0 + c4 * 8;
        if (row < M && col < N) {
            if (aligned16 && col + 8 <= N) {
                *reinterpret_cast<uint4*>(o + static_cast<size_t>(row) * N + col) =
                    *reinterpret_cast<const uint4*>(&s_bf16[r_loc][c4 * 4]);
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
                             : "l"(row_state + 128 + rt)
                             : "memory");
                if (seen + 1u == static_cast<unsigned int>(K_use)) {
                    st_release_u32(row_state + rt, 0u);
                    st_release_u32(row_state + 128 + rt, 0u);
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
        float* smem_red = reinterpret_cast<float*>(smem_raw);
        uint4* s_buf = reinterpret_cast<uint4*>(smem_raw + 128);
        uint4* s_rp = reinterpret_cast<uint4*>(smem_raw + 128 + 1024 * 16);
        const int row_end = min(m0 + 128, M);
        const int per = (128 + K_use - 1) / K_use;
        const int r0 = m0 + rank * per;
        const int r1 = min(r0 + per, row_end);
#pragma unroll 1
        for (int row = r0; row < r1; ++row) {
            norm_row_256_smem(o, wb, eps_b, r, w_next, h, N, eps_next, codes_out, scales_out, inv_out, row, tid,
                              smem_red, s_buf, s_rp);
        }
    }
    tf_common::pdl_launch();
}

}  // namespace tf_mg4
