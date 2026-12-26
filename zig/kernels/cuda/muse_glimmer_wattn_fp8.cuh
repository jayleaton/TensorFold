// 3-CTA/SM FP8 E4M3 WHT-128 sliding-window prefill GQA kernels for muse_glimmer_kv8.cu (sm_89+).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#include "muse_glimmer_kv8_fp8.cuh"

namespace tf_mg_kv8 {

constexpr int WATTN_BK = 64;
constexpr int WATTN_ROWS = 16;
constexpr int WATTN_HEADS = 4;
constexpr int WATTN_THREADS = 128;
constexpr int WATTN_TILE_U4 = 512;  // 64 keys * 128 bytes / 16 B
constexpr int WATTN_SMEM_KV = 4 * WATTN_TILE_U4 * 16;  // 32,768 bytes (K0, V0, K1, V1)
constexpr int WATTN_SMEM = WATTN_SMEM_KV + 32;  // 32,800 bytes (+ 2 TMA mbarriers -> 3 blocks/SM)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890

#if __CUDA_ARCH__ >= 900
__device__ __forceinline__ void wattn_mbar_init(uint32_t bar, int cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void wattn_mbar_expect(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void wattn_mbar_wait(uint32_t bar, int phase) {
    asm volatile(
        "{ .reg .pred p; L_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra L_%=; }\n" ::"r"(bar),
        "r"(phase)
        : "memory");
}
__device__ __forceinline__ void wattn_tma_16k(uint32_t dst, const void* src, uint32_t bar) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], 16384, [%2];\n" ::"r"(dst), "l"(src),
        "r"(bar)
        : "memory");
}
__device__ __forceinline__ uint32_t wattn_done_add(uint32_t smem_addr) {
    uint32_t old;
    asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], 1;\n" : "=r"(old) : "r"(smem_addr) : "memory");
    return old;
}
#endif

template <bool M>
struct WattnMask {
    static constexpr bool value = M;
};

__device__ __forceinline__ void wattn_bfly(float& a, float& b) {
    const float u = a, v = b;
    a = __fadd_rn(u, v);
    b = __fsub_rn(u, v);
}

// Orthonormal 128-point Sylvester WHT across 4 lanes (lane qd holds dims 16*c + 4*qd + 0..3).
__device__ __forceinline__ void wht128_quad(float (&x)[8][4], int qd) {
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        wattn_bfly(x[c][0], x[c][1]);
        wattn_bfly(x[c][2], x[c][3]);
        wattn_bfly(x[c][0], x[c][2]);
        wattn_bfly(x[c][1], x[c][3]);
    }
#pragma unroll
    for (int mask = 1; mask <= 2; mask <<= 1) {
        const bool hi = (qd & mask) != 0;
#pragma unroll
        for (int c = 0; c < 8; ++c)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float peer = __shfl_xor_sync(0xffffffffu, x[c][e], mask);
                x[c][e] = hi ? __fsub_rn(peer, x[c][e]) : __fadd_rn(x[c][e], peer);
            }
    }
#pragma unroll
    for (int stride = 1; stride < 8; stride <<= 1) {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if ((c & stride) == 0) {
#pragma unroll
                for (int e = 0; e < 4; ++e) wattn_bfly(x[c][e], x[c + stride][e]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < 8; ++c)
#pragma unroll
        for (int e = 0; e < 4; ++e) x[c][e] = __fmul_rn(x[c][e], WHT_SCALE);
}

// Pack [pre-swizzled K (8 KiB) | pre-regrouped VT (8 KiB)] per (tile, hk) and trailing uint64_t V-NaN masks.
__device__ __forceinline__ void
prep_wattn_kv_fp8_body(const __nv_bfloat16* __restrict__ kr, const __nv_bfloat16* __restrict__ vr,
                       uint8_t* __restrict__ kv_buf, int k0, int k_min, int k_end, int n_tiles, int HK_, int ring) {
    __shared__ uint4 vs[WATTN_TILE_U4];
    __shared__ uint64_t warp_nan[4];
    const int tile = blockIdx.x, hk = blockIdx.y;
    const int tid = threadIdx.x, hw = tid >> 5, lane = tid & 31, mt = lane >> 3;
    const int block_idx = tile * HK_ + hk;
    uint8_t* kc_tile = kv_buf + static_cast<int64_t>(block_idx) * (2 * WATTN_BK * D);
    uint32_t* kc_u32 = reinterpret_cast<uint32_t*>(kc_tile);
    uint4* vt_tile = reinterpret_cast<uint4*>(kc_tile + WATTN_BK * D);
    uint64_t* vnan_out = reinterpret_cast<uint64_t*>(kv_buf + static_cast<int64_t>(n_tiles * HK_) * (2 * WATTN_BK * D));
    uint32_t* vs_u32 = reinterpret_cast<uint32_t*>(vs);
    uint64_t my_nan = 0ull;

#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int r_loc = hw * 16 + i;
        const int pos = k0 + tile * WATTN_BK + r_loc;
        const int sw_col = (lane >> 2) ^ (r_loc & 7);
        const int vs_idx = (r_loc * 8 + sw_col) * 4 + (lane & 3);
        if (pos < k_min || pos >= k_end) {
            kc_u32[vs_idx] = 0u;
            vs_u32[vs_idx] = 0u;
            continue;
        }
        const int r = ring > 0 ? (pos % ring) : pos;
        const int64_t src_off = (static_cast<int64_t>(r) * HK_ + hk) * D + 4 * lane;
        const uint2 kw = *reinterpret_cast<const uint2*>(kr + src_off);
        float kf[4] = {lo16(kw.x), hi16(kw.x), lo16(kw.y), hi16(kw.y)};
        wht128_warp4(kf, lane);
        kc_u32[vs_idx] = pack_e4m3_4_nan_safe(kf[0], kf[1], kf[2], kf[3]);

        const uint2 vw = *reinterpret_cast<const uint2*>(vr + src_off);
        float vf[4] = {lo16(vw.x), hi16(vw.x), lo16(vw.y), hi16(vw.y)};
        const bool bad = !(isfinite(vf[0]) && isfinite(vf[1]) && isfinite(vf[2]) && isfinite(vf[3]));
        if (__any_sync(0xffffffffu, bad)) {
            my_nan |= (1ull << r_loc);
            vs_u32[vs_idx] = 0u;
        } else {
            wht128_warp4(vf, lane);
            vs_u32[vs_idx] = pack_e4m3_4_nan_safe(vf[0], vf[1], vf[2], vf[3]);
        }
    }
    if (lane == 0) warp_nan[hw] = my_nan;
    __syncthreads();
    if (tid == 0) vnan_out[block_idx] = warp_nan[0] | warp_nan[1] | warp_nan[2] | warp_nan[3];

    const uint32_t vs_base = fp8_smem_u32(vs);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int f = hw * 4 + i, c = f >> 1, j = f & 1;
        uint32_t b[4];
        fp8_ldmatrix4t_u32(b, vs_base + static_cast<uint32_t>(fp8_sw64(8 * (4 * j + mt) + (lane & 7), c)) * 16u);
        vt_tile[f * 32 + lane] = make_uint4(prmt(b[0], b[1], 0x6420u), prmt(b[2], b[3], 0x6420u),
                                            prmt(b[0], b[1], 0x7531u), prmt(b[2], b[3], 0x7531u));
    }
}

// 3-CTA/SM sliding-window FP8 E4M3 GQA attention with TMA (sm_90+) or cp.async (sm_89) double-buffered KV.
template <bool GATE, bool Q2 = false, bool Q_FP8 = false>
__device__ __forceinline__ void
wattn_rows_fp8_wht(const void* __restrict__ q, const uint8_t* __restrict__ kv_buf, __nv_bfloat16* __restrict__ out,
                   int p0, int W_, int H_, int HK_, int G_, float scale, int win, int k0_base, int n_tiles,
                   const __nv_bfloat16* __restrict__ gate = nullptr, int gate_ld = 0,
                   uint8_t* __restrict__ codes_out = nullptr, uint8_t* __restrict__ scales_out = nullptr,
                   float g_out = 0.0f) {
    using namespace tf_prefill_attention;
    if (W_ <= 0) return;
    extern __shared__ uint4 smem[];
    const uint32_t sbase = fp8_smem_u32(smem);
    const int tid = threadIdx.x, hw = tid >> 5, lane = tid & 31, g = lane >> 2, qd = lane & 3, mt = lane >> 3;
    const int groups = G_ / WATTN_HEADS, bid = blockIdx.x + gridDim.x * blockIdx.y;
    const int hy = bid % gridDim.y, rt = bid / gridDim.y;
    const int hk = hy / groups, head = hk * G_ + (hy % groups) * WATTN_HEADS + hw;
    const int row0 = (gridDim.x - 1 - rt) * WATTN_ROWS, last = min(row0 + WATTN_ROWS, W_) - 1;
    const int t0 = win > 0 ? max(p0 + row0 - win + 1, 0) / WATTN_BK : 0;
    const int tend = (p0 + last) / WATTN_BK + 1, ntiles = tend - t0;
    const int r0 = row0 + g;
    const int t_base = t0 - (k0_base / WATTN_BK);

#if __CUDA_ARCH__ >= 900
    const uint32_t bar0 = sbase + static_cast<uint32_t>(WATTN_SMEM_KV);
    const uint32_t done0 = bar0 + 16u;
    if (tid == 0) {
        const uint32_t tile_stride = static_cast<uint32_t>(HK_) * (2u * WATTN_BK * D);
        const uint8_t* kb0 = kv_buf + static_cast<size_t>(t_base * HK_ + hk) * (2u * WATTN_BK * D);
        wattn_mbar_init(bar0, 1);
        wattn_mbar_init(bar0 + 8u, 1);
        uint32_t* s_done = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(smem) + WATTN_SMEM_KV + 16);
        s_done[0] = 0u;
        s_done[1] = 0u;
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        wattn_mbar_expect(bar0, 16384u);
        wattn_tma_16k(sbase, kb0, bar0);
        if (ntiles > 1) {
            wattn_mbar_expect(bar0 + 8u, 16384u);
            wattn_tma_16k(sbase + 16384u, kb0 + tile_stride, bar0 + 8u);
        }
    }
    if constexpr (Q_FP8) __syncthreads();
#else
    const uint32_t tile_stride = static_cast<uint32_t>(HK_) * (2u * WATTN_BK * D);
    const uint8_t* kv_base = kv_buf + static_cast<size_t>(t_base * HK_ + hk) * (2u * WATTN_BK * D);
    auto copy_kv = [&](int slot, int ti) {
        const uint32_t kd = sbase + static_cast<uint32_t>((2 * slot) * WATTN_TILE_U4 * 16 + tid * 16);
        const uint32_t vd = sbase + static_cast<uint32_t>((2 * slot + 1) * WATTN_TILE_U4 * 16 + tid * 16);
        const uint8_t* base = kv_base + static_cast<size_t>(ti) * tile_stride;
        const uint8_t* ks = base + tid * 16;
        const uint8_t* vs = base + WATTN_BK * D + tid * 16;
#pragma unroll
        for (int j = 0; j < 4; ++j) fp8_cp16_u32(kd + static_cast<uint32_t>(j * 128 * 16), ks + j * 128 * 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) fp8_cp16_u32(vd + static_cast<uint32_t>(j * 128 * 16), vs + j * 128 * 16);
        commit();
    };
    copy_kv(0, 0);
    if (ntiles > 1) copy_kv(1, 1);
#endif

    uint32_t qa[4][4];
    {
        const int rows2[2] = {min(r0, W_ - 1), min(r0 + 8, W_ - 1)};
        if constexpr (Q_FP8) {
            const uint8_t* qb = reinterpret_cast<const uint8_t*>(q) + static_cast<int64_t>(head) * D + 4 * qd;
            const int64_t ld = static_cast<int64_t>(H_) * D;
#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const uint8_t* qr = qb + rows2[ri] * ld;
#pragma unroll
                for (int c = 0; c < 8; ++c)
                    qa[c >> 1][2 * (c & 1) + ri] = *reinterpret_cast<const uint32_t*>(qr + 16 * c);
            }
        } else {
            const char* qb =
                reinterpret_cast<const char*>(reinterpret_cast<const __nv_bfloat16*>(q) + static_cast<int64_t>(head) * D + 4 * qd);
            const int64_t ld = static_cast<int64_t>(H_) * D * 2;
#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                float x[8][4];
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const uint2 w = *reinterpret_cast<const uint2*>(qb + rows2[ri] * ld + 32 * c);
                    x[c][0] = lo16(w.x);
                    x[c][1] = hi16(w.x);
                    x[c][2] = lo16(w.y);
                    x[c][3] = hi16(w.y);
                }
                wht128_quad(x, qd);
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    qa[c >> 1][2 * (c & 1) + ri] = pack_e4m3_4_nan_safe(x[c][0], x[c][1], x[c][2], x[c][3]);
                }
            }
#if __CUDA_ARCH__ >= 900
            __syncthreads();
#endif
        }
    }

    float o[8][2][4];
#pragma unroll
    for (int i = 0; i < 64; ++i) o[i / 8][(i / 4) % 2][i % 4] = 0.0f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;
    const float sq = __fmul_rn(scale, LOG2E);
    constexpr float LOG2_PS = 8.0f;
    const uint32_t k_off_base = static_cast<uint32_t>(8 * (mt >> 1) + (lane & 7)) * 128u;
    const uint32_t k_row_sw = static_cast<uint32_t>((8 * (mt >> 1) + (lane & 7)) & 7);
    const int hi_lo = win > 0 ? p0 + last - win + 1 : 0;
    const int wlo = min(tend, max(t0, hi_lo > 0 ? (hi_lo + WATTN_BK - 1) / WATTN_BK : 0));
    const int whi = max(wlo, min(tend, (p0 + row0 + 1) / WATTN_BK));

    auto do_tile = [&](int t, auto mask_tag) __attribute__((always_inline)) {
        constexpr bool MASKED = decltype(mask_tag)::value;
        const int ti = t - t0, slot = ti & 1;
#if __CUDA_ARCH__ >= 900
        wattn_mbar_wait(bar0 + static_cast<uint32_t>(slot * 8), (ti >> 1) & 1);
#else
        if (ti + 1 < ntiles)
            cp_wait<1>();
        else
            cp_wait<0>();
        __syncthreads();
#endif
        const uint32_t ks_u32 = sbase + static_cast<uint32_t>((2 * slot) * WATTN_TILE_U4 * 16);
        float sf[8][4];
        float tm0 = -INFINITY, tm1 = -INFINITY, tm0b = -INFINITY, tm1b = -INFINITY;
        const int kb = t * WATTN_BK + 2 * qd;
        const int pos0 = p0 + r0, pos1 = pos0 + 8;
        const int lo0 = win > 0 ? pos0 - win + 1 : 0, lo1 = win > 0 ? pos1 - win + 1 : 0;
        uint32_t b_cur[4];
        fp8_ldmatrix4_u32(b_cur, ks_u32 + k_off_base + static_cast<uint32_t>((mt & 1) ^ k_row_sw) * 16u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t col_off = static_cast<uint32_t>((2 * k + (mt & 1)) ^ k_row_sw) * 16u;
            const uint32_t ncol_off = static_cast<uint32_t>((2 * (k + 1) + (mt & 1)) ^ k_row_sw) * 16u;
#pragma unroll
            for (int n = 0; n < 8; n += 2) {
                uint32_t b_nxt[4];
                if (n + 2 < 8)
                    fp8_ldmatrix4_u32(b_nxt, ks_u32 + k_off_base + static_cast<uint32_t>((n + 2) * 1024) + col_off);
                else if (k + 1 < 4)
                    fp8_ldmatrix4_u32(b_nxt, ks_u32 + k_off_base + ncol_off);
                if (k == 0) {
                    mma_e4m3_0(sf[n], qa[0], b_cur[0], b_cur[1]);
                    mma_e4m3_0(sf[n + 1], qa[0], b_cur[2], b_cur[3]);
                } else {
                    mma_e4m3(sf[n], qa[k], b_cur[0], b_cur[1]);
                    if (k == 3 && n >= 2) {
                        const int pn = n - 2;
                        if constexpr (MASKED) {
                            const int c0 = kb + 8 * pn, c1 = c0 + 8;
                            if (c0 < lo0 || c0 > pos0) sf[pn][0] = -INFINITY;
                            if (c0 + 1 < lo0 || c0 + 1 > pos0) sf[pn][1] = -INFINITY;
                            if (c0 < lo1 || c0 > pos1) sf[pn][2] = -INFINITY;
                            if (c0 + 1 < lo1 || c0 + 1 > pos1) sf[pn][3] = -INFINITY;
                            if (c1 < lo0 || c1 > pos0) sf[pn + 1][0] = -INFINITY;
                            if (c1 + 1 < lo0 || c1 + 1 > pos0) sf[pn + 1][1] = -INFINITY;
                            if (c1 < lo1 || c1 > pos1) sf[pn + 1][2] = -INFINITY;
                            if (c1 + 1 < lo1 || c1 + 1 > pos1) sf[pn + 1][3] = -INFINITY;
                        }
                        tm0 = fmaxf(tm0, fmaxf(sf[pn][0], sf[pn][1]));
                        tm0b = fmaxf(tm0b, fmaxf(sf[pn + 1][0], sf[pn + 1][1]));
                        tm1 = fmaxf(tm1, fmaxf(sf[pn][2], sf[pn][3]));
                        tm1b = fmaxf(tm1b, fmaxf(sf[pn + 1][2], sf[pn + 1][3]));
                    }
                    mma_e4m3(sf[n + 1], qa[k], b_cur[2], b_cur[3]);
                }
                if (n + 2 < 8 || k + 1 < 4) {
                    b_cur[0] = b_nxt[0];
                    b_cur[1] = b_nxt[1];
                    b_cur[2] = b_nxt[2];
                    b_cur[3] = b_nxt[3];
                }
            }
        }
        if constexpr (MASKED) {
            const int c0 = kb + 8 * 6, c1 = c0 + 8;
            if (c0 < lo0 || c0 > pos0) sf[6][0] = -INFINITY;
            if (c0 + 1 < lo0 || c0 + 1 > pos0) sf[6][1] = -INFINITY;
            if (c0 < lo1 || c0 > pos1) sf[6][2] = -INFINITY;
            if (c0 + 1 < lo1 || c0 + 1 > pos1) sf[6][3] = -INFINITY;
            if (c1 < lo0 || c1 > pos0) sf[7][0] = -INFINITY;
            if (c1 + 1 < lo0 || c1 + 1 > pos0) sf[7][1] = -INFINITY;
            if (c1 < lo1 || c1 > pos1) sf[7][2] = -INFINITY;
            if (c1 + 1 < lo1 || c1 + 1 > pos1) sf[7][3] = -INFINITY;
        }
        tm0 = fmaxf(fmaxf(tm0, tm0b), fmaxf(fmaxf(sf[6][0], sf[6][1]), fmaxf(sf[7][0], sf[7][1])));
        tm1 = fmaxf(fmaxf(tm1, tm1b), fmaxf(fmaxf(sf[6][2], sf[6][3]), fmaxf(sf[7][2], sf[7][3])));
        const float x0 = fmaxf(__fmul_rn(quad_fmax(tm0), sq), -1e30f);
        const float x1 = fmaxf(__fmul_rn(quad_fmax(tm1), sq), -1e30f);
        const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
        const float a0 = ex2(__fsub_rn(m0, n0)), a1 = ex2(__fsub_rn(m1, n1));
        const float c0 = __fsub_rn(LOG2_PS, n0), c1 = __fsub_rn(LOG2_PS, n1);
        m0 = n0;
        m1 = n1;
        float p0s = 0.0f, p1s = 0.0f;
        uint32_t pa[2][4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int nA = 2 * h, nB = nA + 1;
            const float a00 = ex2(__fmaf_rn(sf[nA][0], sq, c0));
            const float a01 = ex2(__fmaf_rn(sf[nA][1], sq, c0));
            const float a10 = ex2(__fmaf_rn(sf[nA][2], sq, c1));
            const float a11 = ex2(__fmaf_rn(sf[nA][3], sq, c1));
            const float b00 = ex2(__fmaf_rn(sf[nB][0], sq, c0));
            const float b01 = ex2(__fmaf_rn(sf[nB][1], sq, c0));
            const float b10 = ex2(__fmaf_rn(sf[nB][2], sq, c1));
            const float b11 = ex2(__fmaf_rn(sf[nB][3], sq, c1));
            p0s = __fadd_rn(p0s, __fadd_rn(__fadd_rn(a00, a01), __fadd_rn(b00, b01)));
            p1s = __fadd_rn(p1s, __fadd_rn(__fadd_rn(a10, a11), __fadd_rn(b10, b11)));
            pa[0][2 * h] = pack_e4m3_4(a00, a01, b00, b01);
            pa[0][2 * h + 1] = pack_e4m3_4(a10, a11, b10, b11);
        }
        const uint4* vts = smem + (2 * slot + 1) * WATTN_TILE_U4 + lane;
        uint4 vb_cur = vts[0];
        if (__any_sync(0xffffffffu, a0 != 1.0f || a1 != 1.0f)) {
#pragma unroll
            for (int i = 0; i < 64; ++i)
                o[i / 8][(i / 4) % 2][i % 4] = __fmul_rn(o[i / 8][(i / 4) % 2][i % 4], (i & 3) < 2 ? a0 : a1);
        }
        float e1[4][4];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint4 vb_nxt = (c + 1 < 8) ? vts[(2 * (c + 1)) * 32] : vts[32];
            mma_e4m3(o[c][0], pa[0], vb_cur.x, vb_cur.y);
            const int idx = c >> 1;
            if ((c & 1) == 0) {
                e1[idx][0] = ex2(__fmaf_rn(sf[4 + idx][0], sq, c0));
                e1[idx][1] = ex2(__fmaf_rn(sf[4 + idx][1], sq, c0));
            } else {
                e1[idx][2] = ex2(__fmaf_rn(sf[4 + idx][2], sq, c1));
                e1[idx][3] = ex2(__fmaf_rn(sf[4 + idx][3], sq, c1));
            }
            mma_e4m3(o[c][1], pa[0], vb_cur.z, vb_cur.w);
            vb_cur = vb_nxt;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int nA = 2 * h, nB = nA + 1;
            p0s = __fadd_rn(p0s, __fadd_rn(__fadd_rn(e1[nA][0], e1[nA][1]), __fadd_rn(e1[nB][0], e1[nB][1])));
            p1s = __fadd_rn(p1s, __fadd_rn(__fadd_rn(e1[nA][2], e1[nA][3]), __fadd_rn(e1[nB][2], e1[nB][3])));
            pa[1][2 * h] = pack_e4m3_4(e1[nA][0], e1[nA][1], e1[nB][0], e1[nB][1]);
            pa[1][2 * h + 1] = pack_e4m3_4(e1[nA][2], e1[nA][3], e1[nB][2], e1[nB][3]);
        }
        l0 = __fmaf_rn(l0, a0, quad_sum(p0s));
        l1 = __fmaf_rn(l1, a1, quad_sum(p1s));
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            uint4 vb_nxt;
            if (c + 1 < 8) vb_nxt = vts[(2 * (c + 1) + 1) * 32];
            mma_e4m3(o[c][0], pa[1], vb_cur.x, vb_cur.y);
            mma_e4m3(o[c][1], pa[1], vb_cur.z, vb_cur.w);
            if (c + 1 < 8) vb_cur = vb_nxt;
        }
        if (ti + 2 < ntiles) {
#if __CUDA_ARCH__ >= 900
            __syncwarp();
            if (lane == 0) {
                const uint32_t old = wattn_done_add(done0 + static_cast<uint32_t>(slot * 4));
                if ((old & 3u) == 3u) {
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                    const uint32_t bar = bar0 + static_cast<uint32_t>(slot * 8);
                    const uint8_t* src = kv_buf + static_cast<size_t>((t_base + ti + 2) * HK_ + hk) * (2u * WATTN_BK * D);
                    wattn_mbar_expect(bar, 16384u);
                    wattn_tma_16k(sbase + static_cast<uint32_t>(slot * 16384), src, bar);
                }
            }
#else
            __syncthreads();
            copy_kv(slot, ti + 2);
#endif
        }
    };
#pragma unroll 1
    for (int t = t0; t < wlo; ++t) do_tile(t, WattnMask<true>{});
#pragma unroll 1
    for (int t = wlo; t < whi; ++t) do_tile(t, WattnMask<false>{});
#pragma unroll 1
    for (int t = whi; t < tend; ++t) do_tile(t, WattnMask<true>{});

    {
        const uint64_t* vnan_hk =
            reinterpret_cast<const uint64_t*>(kv_buf + static_cast<size_t>(n_tiles * HK_) * (2u * WATTN_BK * D)) +
            t_base * HK_ + hk;
        bool any_vnan = false;
#pragma unroll 1
        for (int off = lane; off < ntiles; off += 32) any_vnan |= (vnan_hk[off * HK_] != 0ull);
        if (__builtin_expect(__any_sync(0xffffffffu, any_vnan), 0)) {
            const int pos0 = p0 + r0, pos1 = pos0 + 8;
            const int lo0 = win > 0 ? pos0 - win + 1 : 0, lo1 = win > 0 ? pos1 - win + 1 : 0;
#pragma unroll 1
            for (int off = 0; off < ntiles; ++off) {
                const uint64_t nm = vnan_hk[off * HK_];
                if (nm != 0ull) {
                    const int tb = (t0 + off) * WATTN_BK;
                    const float qnan = __int_as_float(0x7fc00000);
                    auto hit = [&](int lo, int hi) {
                        const int a = max(0, lo - tb), b = min(WATTN_BK - 1, hi - tb);
                        if (a > b) return false;
                        const uint64_t hi_mask = (b == 63) ? ~0ull : ((1ull << (b + 1)) - 1ull);
                        return (nm & (hi_mask & (~0ull << a))) != 0ull;
                    };
                    if (hit(lo0, pos0)) o[0][0][0] = qnan;
                    if (hit(lo1, pos1)) o[0][0][2] = qnan;
                }
            }
        }
    }

    const int rows2[2] = {r0, r0 + 8};
    if constexpr (GATE && !Q2) {
        asm volatile("" : "+l"(gate), "+l"(out));
    }
    uint2 gv[8][2];
    if constexpr (GATE && Q2) {
#pragma unroll
        for (int c = 0; c < 8; ++c)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int row_o = rows2[r], d = head * D + 16 * c + 4 * qd;
                if (row_o < W_) gv[c][r] = *reinterpret_cast<const uint2*>(gate + static_cast<int64_t>(row_o) * gate_ld + d);
            }
    }
    wht128_out(o, qd);
    const float d0 = __fmul_rn(tdiv(1.0f, l0), WHT_SCALE);
    const float d1 = __fmul_rn(tdiv(1.0f, l1), WHT_SCALE);
    if constexpr (Q2) __syncthreads();
    uint2* smem_y = reinterpret_cast<uint2*>(smem);
#pragma unroll
    for (int c = 0; c < 8; ++c)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row_o = rows2[r], d = head * D + 16 * c + 4 * qd;
            if (row_o >= W_) continue;
            const float f = r ? d1 : d0;
            const float y0 = __fmul_rn(o[c][0][2 * r], f), y1 = __fmul_rn(o[c][1][2 * r], f);
            const float y2 = __fmul_rn(o[c][0][2 * r + 1], f), y3 = __fmul_rn(o[c][1][2 * r + 1], f);
            uint2 v;
            if constexpr (GATE) {
                const uint2 gr =
                    Q2 ? gv[c][r] : *reinterpret_cast<const uint2*>(gate + static_cast<int64_t>(row_o) * gate_ld + d);
                auto gate2 = [](float a, float b, uint32_t raw_g) {
                    const float2 of = __bfloat1622float2(__floats2bfloat162_rn(a, b));
                    const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_g));
                    return pack(__fmul_rn(of.x, tf_common::sigmoid_fast(gf.x)),
                                __fmul_rn(of.y, tf_common::sigmoid_fast(gf.y)));
                };
                v = make_uint2(gate2(y0, y1, gr.x), gate2(y2, y3, gr.y));
            } else {
                v = make_uint2(pack(y0, y1), pack(y2, y3));
            }
            if constexpr (Q2) {
                const int r_loc = 8 * r + g;
                smem_y[r_loc * Q2_SMEM_STRIDE_U2 + hw * 32 + 4 * c + qd] = v;
            } else {
                *reinterpret_cast<uint2*>(out + static_cast<int64_t>(row_o) * H_ * D + d) = v;
            }
        }
    if constexpr (Q2) {
        __syncthreads();
        store_q2_smem<16, true>(smem_y, row0, head - hw, W_, H_, g_out, codes_out, scales_out);
    }
}

#endif  // __CUDA_ARCH__ >= 890

}  // namespace tf_mg_kv8
