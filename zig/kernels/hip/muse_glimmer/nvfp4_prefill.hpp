#pragma once

// Muse Glimmer prompt products on ModelOpt NVFP4 weights, gfx12 WMMA: y = x . W^T * weight_scale_2 for 512-8192 rows.
// Exact arm: each code becomes the exact BF16 of e2m1 * e4m3 (at most 6 significant bits) once a block, in fragment-order
// LDS (32 KiB BF16 / 16 KiB FP8, zero bank conflicts); BF16 activations; v_wmma_f32_16x16x16_bf16 sums every output's K
// in order into one fp32 accumulator; the global scale last.
// FP8 arm (opt-in, lossy, needs the KL gate): e2m1 * e4m3 / c rounded to e4m3 with c a column's power of two, per-row
// e4m3 activations, v_wmma_f32_16x16x16_fp8_fp8; the row and column scales last.
// Weights are read in place, in the checkpoint's layout or in the decode lane's 2304-byte records (Args::rec).

#include <hip/hip_runtime.h>

#include <cstdint>

#include "common/arch.hpp"

namespace mg_pre {

typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef float f32x2 __attribute__((ext_vector_type(2)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned u32x2 __attribute__((ext_vector_type(2)));
typedef int i32x2 __attribute__((ext_vector_type(2)));
typedef int i32x8 __attribute__((ext_vector_type(8)));

// One projection of a launch: its columns are [n0, n0 + n) of the launch's.
struct Seg {
    const uint8_t* w;  // checkpoint: (n, k/2) e2m1 codes, low nibble the even k; records: the decode lane's records
    const uint8_t* s;  // checkpoint: (n, k/16) e4m3 group scales; records: unused (the records hold them)
    const float* c;    // FP8 arm: (n) the column's power-of-two fold; exact arm: unused
    void* y;           // (m, ldy) bf16, or fp32 when Args::y_f32
    float s2;          // weight_scale_2
    int ldy, n0, n;
};

// Up to 4 projections over the same rows (q|k|v|gate), or gate and up (the SwiGLU launch, out into seg[0].y).
struct Args {
    const uint8_t* x;  // (m, ldx) bf16; FP8 arm: (m, k) e4m3 from tf_mg_pre_quant_rows
    const float* xsc;  // FP8 arm: (m) row scales; exact arm: unused
    Seg seg[4];
    int ldx, m, n, k, nseg, y_f32, rec, pad;
};
static_assert(sizeof(Seg) == 48 && sizeof(Args) == 240, "launches/mg_prefill.zig mirrors this ABI");

// 256 x 128 outputs a block of 8 waves, <=192 VGPRs and <=32 KiB LDS so 2 blocks fit per gfx12 CU (16 waves/CU).
// Weights: K steps of 64; each thread reads 16 code bytes (u32x4) + 2 scale bytes (u16) and dequantises 4 words into
// conflict-free fragment-order LDS ws[2][4][8][32] (BF16: 32 KiB, FP8: 16 KiB), interleaved with WMMA compute.
// The exact arm's tall blocks take 512 rows on 16 waves: twice the products a weight unpacked, 2 words a thread.
constexpr int BN = 128, NW = 8, THREADS = 32 * NW, TALL = 16;
constexpr int KS = 64, NK = 4;

__device__ __forceinline__ float e4m3f(uint32_t b) { return __builtin_amdgcn_cvt_f32_fp8(b, 0); }

// 8 codes of a word (k order) times s: e = k 0,2,4,6 and o = k 1,3,5,7, all exact in fp32.
__device__ __forceinline__ void codes8(unsigned v, float s, float* e, float* o) {
    constexpr unsigned L0 = 0x3C383000u, L1 = 0x4C484440u;  // e2m1 magnitudes 0..7 as e4m3 bytes
    const unsigned eb = __builtin_amdgcn_perm(L1, L0, v & 0x07070707u) | ((v << 4) & 0x80808080u);
    const unsigned ob = __builtin_amdgcn_perm(L1, L0, (v >> 4) & 0x07070707u) | (v & 0x80808080u);
    const f32x2 e0 = __builtin_amdgcn_cvt_pk_f32_fp8(eb, false), e1 = __builtin_amdgcn_cvt_pk_f32_fp8(eb, true);
    const f32x2 o0 = __builtin_amdgcn_cvt_pk_f32_fp8(ob, false), o1 = __builtin_amdgcn_cvt_pk_f32_fp8(ob, true);
    e[0] = e0[0] * s, e[1] = e0[1] * s, e[2] = e1[0] * s, e[3] = e1[1] * s;
    o[0] = o0[0] * s, o[1] = o0[1] * s, o[2] = o1[0] * s, o[3] = o1[1] * s;
}

// The exact arm's 8 BF16: each product's low half is zero, so the BF16 is the fp32's high half.
template <bool REC>
__device__ __forceinline__ u32x4 dq8_bf16(unsigned v, float s) {
    float e[4], o[4];
    codes8(v, s, e, o);
    u32x4 r;
    if constexpr (REC) {
        r[0] = __builtin_amdgcn_perm(__float_as_uint(e[1]), __float_as_uint(e[0]), 0x07060302u);
        r[1] = __builtin_amdgcn_perm(__float_as_uint(e[3]), __float_as_uint(e[2]), 0x07060302u);
        r[2] = __builtin_amdgcn_perm(__float_as_uint(o[1]), __float_as_uint(o[0]), 0x07060302u);
        r[3] = __builtin_amdgcn_perm(__float_as_uint(o[3]), __float_as_uint(o[2]), 0x07060302u);
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) r[i] = __builtin_amdgcn_perm(__float_as_uint(o[i]), __float_as_uint(e[i]), 0x07060302u);
    }
    return r;
}

// The FP8 arm's 8 e4m3, rounded to nearest even.
__device__ __forceinline__ u32x2 dq8_fp8(unsigned v, float s) {
    float e[4], o[4];
    codes8(v, s, e, o);
    unsigned lo = __builtin_amdgcn_cvt_pk_fp8_f32(e[0], o[0], 0, false);
    lo = __builtin_amdgcn_cvt_pk_fp8_f32(e[1], o[1], lo, true);
    unsigned hi = __builtin_amdgcn_cvt_pk_fp8_f32(e[2], o[2], 0, false);
    hi = __builtin_amdgcn_cvt_pk_fp8_f32(e[3], o[3], hi, true);
    return u32x2{lo, hi};
}

// Re-interleaves a decode-record word [k4:k0, k5:k1, k6:k2, k7:k3] back to checkpoint order [k1:k0..k7:k6].
__device__ __forceinline__ unsigned rec_reinterleave(unsigned w) {
    const unsigned t2 = ((w >> 4) ^ w) & 0x00f000f0u;
    w ^= t2 | (t2 << 4);
    const unsigned t1 = ((w >> 8) ^ w) & 0x0000ff00u;
    return w ^ t1 ^ (t1 << 8);
}

// Exact dq8_fp8 with zero dead v_mov_b16 instructions via inline v_cvt_pk_fp8_f32 pair (gfx12).
template <bool REC>
__device__ __forceinline__ u32x2 dq8_fp8_asm(unsigned v, float s) {
    constexpr unsigned L0 = 0x3C383000u, L1 = 0x4C484440u;
    const unsigned eb = __builtin_amdgcn_perm(L1, L0, v & 0x07070707u) | ((v << 4) & 0x80808080u);
    const unsigned ob = __builtin_amdgcn_perm(L1, L0, (v >> 4) & 0x07070707u) | (v & 0x80808080u);
    unsigned lo, hi;
    if constexpr (REC) {
        const f32x2 e0 = __builtin_amdgcn_cvt_pk_f32_fp8(eb, false);
        const f32x2 e1 = __builtin_amdgcn_cvt_pk_f32_fp8(eb, true);
        const float a0 = e0[0] * s, b0 = e0[1] * s, a1 = e1[0] * s, b1 = e1[1] * s;
        asm("v_cvt_pk_fp8_f32 %0.l, %1, %2\n\t"
            "v_cvt_pk_fp8_f32 %0.h, %3, %4"
            : "=&v"(lo)
            : "v"(a0), "v"(b0), "v"(a1), "v"(b1));
        const f32x2 o0 = __builtin_amdgcn_cvt_pk_f32_fp8(ob, false);
        const f32x2 o1 = __builtin_amdgcn_cvt_pk_f32_fp8(ob, true);
        const float a2 = o0[0] * s, b2 = o0[1] * s, a3 = o1[0] * s, b3 = o1[1] * s;
        asm("v_cvt_pk_fp8_f32 %0.l, %1, %2\n\t"
            "v_cvt_pk_fp8_f32 %0.h, %3, %4"
            : "=&v"(hi)
            : "v"(a2), "v"(b2), "v"(a3), "v"(b3));
    } else {
        const f32x2 e0 = __builtin_amdgcn_cvt_pk_f32_fp8(eb, false);
        const f32x2 o0 = __builtin_amdgcn_cvt_pk_f32_fp8(ob, false);
        const float a0 = e0[0] * s, b0 = o0[0] * s, a1 = e0[1] * s, b1 = o0[1] * s;
        asm("v_cvt_pk_fp8_f32 %0.l, %1, %2\n\t"
            "v_cvt_pk_fp8_f32 %0.h, %3, %4"
            : "=&v"(lo)
            : "v"(a0), "v"(b0), "v"(a1), "v"(b1));
        const f32x2 e1 = __builtin_amdgcn_cvt_pk_f32_fp8(eb, true);
        const f32x2 o1 = __builtin_amdgcn_cvt_pk_f32_fp8(ob, true);
        const float a2 = e1[0] * s, b2 = o1[0] * s, a3 = e1[1] * s, b3 = o1[1] * s;
        asm("v_cvt_pk_fp8_f32 %0.l, %1, %2\n\t"
            "v_cvt_pk_fp8_f32 %0.h, %3, %4"
            : "=&v"(hi)
            : "v"(a2), "v"(b2), "v"(a3), "v"(b3));
    }
    return u32x2{lo, hi};
}

// c10::BFloat16's round to nearest even, NaN to 0x7fc0 (ops/common.hpp's float_to_bf16).
__device__ __forceinline__ uint16_t f2bf(float f) {
    if (f != f) return 0x7fc0;
    const uint32_t u = __float_as_uint(f);
    return static_cast<uint16_t>((u + (((u >> 16) & 1u) + 0x7fffu)) >> 16);
}
__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float(static_cast<uint32_t>(h) << 16); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
// Fast hardware rcp(1+1ulp + exp2(-x*log2(e))) SiLU for lossy FP8/INT8 SwiGLU arms (0/65536 BF16 diffs for finite BF16 >= -85).
__device__ __forceinline__ float silu_fast(float x) {
    return x * __builtin_amdgcn_rcpf(1.0000001192092896f + __builtin_amdgcn_exp2f(-x * 1.4426950408889634f));
}

// The served tile; a planted control flips one of these (contract: each must go red).
struct Exact {
    static constexpr bool ordered = true;    // the K loop's barriers order LDS
    static constexpr bool full_tail = true;  // the last K step is summed
    static constexpr bool fp32_sums = true;  // the accumulators stay fp32 between K steps
    static constexpr bool keep_nan = true;   // a NaN product is stored as NaN
    static constexpr bool round_gu = true;   // SwiGLU's gate and up products are rounded to bf16 first
};

template <class Fault>
__device__ __forceinline__ void lds_sync() {
    if constexpr (Fault::ordered) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
    } else if (threadIdx.x & 128) {
        __builtin_amdgcn_s_sleep(127);  // half the waves stage late, so the control is red on every run
    }
}

// Block (x, y) in launch order takes tile (bx, by): bands of BAND row blocks share each column block's weights.
template <int BAND>
__device__ __forceinline__ void band(int& bx, int& by) {
    if constexpr (BAND == 1) {
        bx = blockIdx.x;
        by = blockIdx.y;
        return;
    }
    const int cols = gridDim.x, rows = gridDim.y;
    const int b = blockIdx.y * cols + blockIdx.x;
    const int first = b / (BAND * cols) * BAND;
    const int in_band = b % (BAND * cols);
    const int height = min(BAND, rows - first);
    by = first + in_band % height;
    bx = in_band / height;
}

template <bool F8>
struct Operand {
    using x_t = u32x4;
    using b_t = bf16x8;
    using s_t = u32x4;
};
template <>
struct Operand<true> {
    using x_t = i32x2;
    using b_t = i32x2;
    using s_t = u32x2;
};

// The code words a thread reads a step: both scale groups of its 32 K, or one (tall blocks).
template <bool WHOLE>
struct Codes {
    using type = u32x4;
};
template <>
struct Codes<false> {
    using type = u32x2;
};

// 512 x 128 exact BF16 tall GEMM (records layout): 16x1 waves (TM=2, TN=8), 32-bit offsets, adaptive band swizzle,
// b01/b23 double-buffered LDS reads, and explicit WMMA/LDS scheduling; <=192 VGPRs, 32 KiB LDS, 0 spills, 2 WG/CU.
template <class Fault>
__device__ __forceinline__ void gemm_bf16_tall_rec_body(const Args& a, u32x4 (*ws)[NK * 8 * 32]) {
    constexpr int BM = 512, TM = 2, TN = 8, RB = 128, KK = 32;

    int bx, by;
    if ((a.ldx & 2047) == 0 || a.k > 8192) band<1>(bx, by);
    else if (a.k <= 4096) band<4>(bx, by);
    else band<2>(bx, by);
    const int m0 = by * BM, n0 = bx * BN;
    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave;
    const int K = a.k;

    int si = 0;
#pragma unroll
    for (int q = 1; q < 4; ++q)
        if (q < a.nseg && n0 >= a.seg[q].n0) si = q;
    si = __builtin_amdgcn_readfirstlane(si);
    const Seg sg = (si == 0) ? a.seg[0] : (si == 1) ? a.seg[1] : (si == 2) ? a.seg[2] : a.seg[3];

    const int c = tid & 127;
    const int hk = (tid >> 7) & 1;
    const int part = tid >> 8;
    const int wcol = n0 - sg.n0 + c;
    const uint8_t* const wbase = sg.w;
    const uint32_t woff = static_cast<uint32_t>(
        static_cast<long long>(wcol >> 4) * (K / 256) * 2304 + (wcol & 15) * 16 + hk * 512);
    uint32_t woff_w = woff + static_cast<uint32_t>(8 * part);
    uint32_t woff_s = woff + static_cast<uint32_t>(2048 - (wcol & 15) * 8 - hk * 510);
    const int w_lds0 = (2 * hk + part) * 256 + ((c >> 4) * 32) + (c & 15);

    const uint8_t* const xbase = a.x;
    uint32_t xoff[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = min(m0 + wm * 32 + 16 * i + (lane & 15), a.m - 1);
        xoff[i] = static_cast<uint32_t>(static_cast<long long>(r) * a.ldx * 2 + (KK / 2) * (lane >> 4));
    }

    u32x2 rw;
    uint32_t rs;
    auto wfetch_rel = [&](int rel) {
        const uint32_t rb = static_cast<uint32_t>(rel >> 2) * 2304u;
        const int sub = rel & 3;
        const uint32_t wo = (sub == 0) ? 0u : (sub == 1) ? 1024u : (sub == 2) ? 256u : 1280u;
        const uint32_t so = (sub == 0) ? 0u : (sub == 1) ? 4u : (sub == 2) ? 128u : 132u;
        rw = *reinterpret_cast<const u32x2*>((wbase + (rb + wo)) + woff_w);
        rs = *reinterpret_cast<const uint16_t*>((wbase + (rb + so)) + woff_s);
    };
    auto scale0 = [&]() { return e4m3f((rs >> (8 * part)) & 0xffu); };

    f32x8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f32x8{};

    const int steps = Fault::full_tail ? K / KS : K / KS - 1;
    if (steps > 0) {
        wfetch_rel(0);
        {
            const float s0 = scale0();
            ws[0][w_lds0] = dq8_bf16<true>(rw[0], s0);
            ws[0][w_lds0 + 16] = dq8_bf16<true>(rw[1], s0);
        }
        lds_sync<Fault>();
        if (1 < steps) wfetch_rel(1);

        u32x4 rx[2][TM];
        auto xload_rel = [&](int slot, uint32_t byte_off) {
#pragma unroll
            for (int i = 0; i < TM; ++i) rx[slot][i] = *reinterpret_cast<const u32x4*>((xbase + byte_off) + xoff[i]);
        };
        xload_rel(0, 0);
        xload_rel(1, KK);

        auto round_acc = [&]() {
            if constexpr (!Fault::fp32_sums) {
#pragma unroll
                for (int i = 0; i < TM; ++i)
#pragma unroll
                    for (int j = 0; j < TN; ++j)
#pragma unroll
                        for (int e = 0; e < 8; ++e) acc[i][j][e] = bf2f(f2bf(acc[i][j][e]));
            }
        };

        auto run_step = [&](int rel, int buf, bool has_next, bool has_w2) {
            float s0 = 0.f;
            bf16x8 b01[2], b23[2];
            b01[0] = __builtin_bit_cast(bf16x8, ws[buf][lane]);
            b01[1] = __builtin_bit_cast(bf16x8, ws[buf][32 + lane]);
#pragma unroll
            for (int kk = 0; kk < NK; ++kk) {
                const int cur = kk & 1;
                if (kk == 0 && has_next) s0 = scale0();
#pragma unroll
                for (int jb = 0; jb < TN; jb += 2) {
                    const bool use01 = ((jb >> 1) & 1) == 0;
                    bf16x8* cur_b = use01 ? b01 : b23;
                    bf16x8* nxt_b = use01 ? b23 : b01;
                    if (jb == 0 && has_next && kk == 0) {
                        ws[buf ^ 1][w_lds0] = dq8_bf16<true>(rw[0], s0);
                        __builtin_amdgcn_sched_barrier(0);
                    } else if (jb == 0 && has_next && kk == 1) {
                        ws[buf ^ 1][w_lds0 + 16] = dq8_bf16<true>(rw[1], s0);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    if (jb + 2 < TN) {
                        nxt_b[0] = __builtin_bit_cast(bf16x8, ws[buf][kk * 256 + (jb + 2) * 32 + lane]);
                        nxt_b[1] = __builtin_bit_cast(bf16x8, ws[buf][kk * 256 + (jb + 3) * 32 + lane]);
                    } else if (kk + 1 < NK) {
                        nxt_b[0] = __builtin_bit_cast(bf16x8, ws[buf][(kk + 1) * 256 + lane]);
                        nxt_b[1] = __builtin_bit_cast(bf16x8, ws[buf][(kk + 1) * 256 + 32 + lane]);
                    }
#pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        const bf16x8 av = __builtin_bit_cast(bf16x8, rx[cur][i]);
                        acc[i][jb] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(cur_b[0], av, acc[i][jb]);
                        acc[i][jb + 1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(cur_b[1], av, acc[i][jb + 1]);
                    }
                    __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
                    __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
                }
                __builtin_amdgcn_sched_barrier(0);
                if (kk + 2 < NK) xload_rel(cur, static_cast<uint32_t>(rel * RB + (kk + 2) * KK));
                else if (has_next) xload_rel(cur, static_cast<uint32_t>((rel + 1) * RB + (kk - 2) * KK));
                if (kk == 1 && has_w2) wfetch_rel(rel + 2);
            }
            round_acc();
            if (has_next) lds_sync<Fault>();
        };

        int s = 0;
#pragma nounroll
        for (; s + 4 <= steps - 2; s += 4) {
            run_step(0, 0, true, true);
            run_step(1, 1, true, true);
            run_step(2, 0, true, true);
            run_step(3, 1, true, true);
            xoff[0] += 4 * RB;
            xoff[1] += 4 * RB;
            woff_w += 2304u;
            woff_s += 2304u;
        }
#pragma nounroll
        for (int t = 0; s + t < steps; ++t) {
            const int st = s + t;
            run_step(t, st & 1, st + 1 < steps, st + 2 < steps);
        }
    }

    int ep_lane = static_cast<int>(__builtin_amdgcn_mbcnt_lo(-1u, 0u));
    asm("" : "+v"(ep_lane));
    const int col_base = n0 - sg.n0 + 8 * (ep_lane >> 4);
    const float s2 = sg.s2;
    if (a.y_f32) {
        float* const y = static_cast<float*>(sg.y) + col_base;
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int row = m0 + wm * 32 + 16 * i + (ep_lane & 15);
            if (row >= a.m) continue;
            float* yr = y + static_cast<long long>(row) * sg.ldy;
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                f32x4 lo, hi;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    float v0 = acc[i][j][e] * s2;
                    float v1 = acc[i][j][4 + e] * s2;
                    if constexpr (!Fault::keep_nan) {
                        v0 = v0 == v0 ? v0 : 0.0f;
                        v1 = v1 == v1 ? v1 : 0.0f;
                    }
                    lo[e] = v0;
                    hi[e] = v1;
                }
                *reinterpret_cast<f32x4*>(yr + 16 * j) = lo;
                *reinterpret_cast<f32x4*>(yr + 16 * j + 4) = hi;
            }
        }
    } else {
        uint16_t* const y = static_cast<uint16_t*>(sg.y) + col_base;
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int row = m0 + wm * 32 + 16 * i + (ep_lane & 15);
            if (row >= a.m) continue;
            uint16_t* yr = y + static_cast<long long>(row) * sg.ldy;
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                u32x4 pack;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    float v0 = acc[i][j][2 * e] * s2;
                    float v1 = acc[i][j][2 * e + 1] * s2;
                    if constexpr (!Fault::keep_nan) {
                        v0 = v0 == v0 ? v0 : 0.0f;
                        v1 = v1 == v1 ? v1 : 0.0f;
                    }
                    pack[e] = static_cast<uint32_t>(f2bf(v0)) | (static_cast<uint32_t>(f2bf(v1)) << 16);
                }
                *reinterpret_cast<u32x4*>(yr + 16 * j) = pack;
            }
        }
    }
}

// 8x1 waves (TM=2, TN=8): BF16 double-buffers X, FP8 single-buffers X; all 4 GEMMs <=192 VGPRs, 0 spills, 2 WG/CU.
// PAIR: seg[0] gate and seg[1] up of BN / 2 features a block, out = bf16(bf16(silu(g)) * u) with g and u the bf16
// products (ops/elementwise.hpp's tf_silu_mul on bf16 operands). F8: the FP8 arm.
template <bool PAIR, bool F8, bool REC, class Fault, int NW>
__device__ __forceinline__ void gemm_body(const Args& a, typename Operand<F8>::s_t (*ws)[NK * 8 * 32]) {
    static_assert(NW == 8 || (NW == TALL && !F8));
    if constexpr (!PAIR && !F8 && REC && NW == TALL) {
        gemm_bf16_tall_rec_body<Fault>(a, ws);
        return;
    }
    constexpr bool WHOLE = NW == 8;  // a thread unpacks both scale groups of its 32 K, or one of them
    constexpr int WN = 1;
    constexpr int BM = 32 * NW, BAND = (WHOLE || PAIR) ? 4 : 1;
    constexpr bool DBLX = !F8;
    constexpr int WM = NW / WN;
    constexpr int TM = BM / WM / 16;
    constexpr int TN = BN / WN / 16;
    constexpr int E = F8 ? 1 : 2;
    constexpr int RB = F8 ? 64 : 128;
    constexpr int KK = 16 * E;
    using XV = typename Operand<F8>::x_t;
    using BV = typename Operand<F8>::b_t;

    int bx, by;
    band<BAND>(bx, by);
    const int m0 = by * BM, n0 = bx * BN;
    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = (WN == 1) ? wave : (wave >> 1);
    const int wn = (WN == 1) ? 0 : (wave & 1);
    const int K = a.k;

    // constant-index selection keeps the descriptors out of scratch
    int si = 0;
    if constexpr (!PAIR) {
#pragma unroll
        for (int q = 1; q < 4; ++q)
            if (q < a.nseg && n0 >= a.seg[q].n0) si = q;
        si = __builtin_amdgcn_readfirstlane(si);
    }
    const Seg sg = (si == 0) ? a.seg[0] : (si == 1) ? a.seg[1] : (si == 2) ? a.seg[2] : a.seg[3];

    // BU = 1: thread tid reads 16 code bytes (32 nibbles = 4 words) + 2 scale bytes for column c = tid & 127,
    // half_k = tid >> 7 (0: k 0..31, 1: k 32..63). In REC mode sptr = wptr + sdelta avoids a second 64-bit pointer.
    const int c = tid & 127;
    const int hk = WHOLE ? tid >> 7 : (tid >> 7) & 1;
    const int part = WHOLE ? 0 : tid >> 8;  // tall blocks: which 16 of the 32 K, a scale byte each
    const Seg* wp = &sg;
    int wcol = n0 - sg.n0 + c;
    if constexpr (PAIR) {
        wp = c < 64 ? &a.seg[0] : &a.seg[1];
        wcol = n0 / 2 + (c & 63);
    }
    const uint8_t* wptr;
    const uint8_t* sptr = nullptr;
    const int sdelta = 2048 - (wcol & 15) * 8 - hk * 510;
    if constexpr (REC) {
        const long long rec = static_cast<long long>(wcol >> 4) * (K / 256) * 2304;
        wptr = wp->w + rec + (wcol & 15) * 16 + hk * 512;
    } else {
        wptr = wp->w + static_cast<long long>(wcol) * (K / 2) + hk * 16;
        sptr = wp->s + static_cast<long long>(wcol) * (K / 16) + hk * 2;
    }
    const float cfold = F8 ? (1.0f / wp->c[wcol]) : 1.0f;
    // Fragment-order LDS index of word 0: (kk=2*hk+part)*256 + (nb=c>>4)*32 + (cn=c&15); no bank conflicts either way.
    const int w_lds0 = (2 * hk + part) * 256 + ((c >> 4) * 32) + (c & 15);
    auto nb_of = [&](int j) -> int {
        if constexpr (PAIR && WN == 2) return (j & 1) + wn * 2 + (j >= 2 ? 4 : 0);
        else return wn * TN + j;
    };

    const uint8_t* xrow[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = m0 + wm * (TM * 16) + 16 * i + (lane & 15);
        xrow[i] = a.x + static_cast<long long>(r < a.m ? r : a.m - 1) * a.ldx * E + (KK / 2) * (lane >> 4);
    }
    const bool any_live = (m0 + wm * (TM * 16)) < a.m;

    using RW = typename Codes<WHOLE>::type;
    RW rw;
    uint32_t rs;
    auto wfetch_rel = [&](int rel) {
        if constexpr (REC) {
            const long long rb = static_cast<long long>(rel >> 2) * 2304;
            const int sub = rel & 3;
            const int wo = (sub == 0) ? 0 : (sub == 1) ? 1024 : (sub == 2) ? 256 : 1280;
            const int so = (sub == 0) ? 0 : (sub == 1) ? 4 : (sub == 2) ? 128 : 132;
            rw = *reinterpret_cast<const RW*>(wptr + rb + wo + 8 * part);
            rs = *reinterpret_cast<const uint16_t*>(wptr + rb + sdelta + so);
        } else {
            rw = *reinterpret_cast<const RW*>(wptr + static_cast<long long>(rel) * 32 + 8 * part);
            rs = *reinterpret_cast<const uint16_t*>(sptr + static_cast<long long>(rel) * 4);
        }
    };
    auto stash_w = [&](int buf, int idx, unsigned word, float sc) {
        if constexpr (F8) {
            if constexpr (REC) word = rec_reinterleave(word);
            ws[buf][idx] = dq8_fp8(word, sc);
        } else {
            ws[buf][idx] = dq8_bf16<REC>(word, sc);
        }
    };
    auto scale0 = [&]() { return e4m3f((WHOLE ? rs : rs >> (8 * part)) & 0xffu) * cfold; };
    auto scale1 = [&]() { return WHOLE ? e4m3f(rs >> 8) * cfold : 0.f; };
    // word h of the thread's second scale group; tall blocks leave it to the other 256 threads
    auto stash_hi = [&](int buf, int h, float sc) {
        if constexpr (WHOLE) stash_w(buf, w_lds0 + 256 + 16 * h, rw[2 + h], sc);
    };

    f32x8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f32x8{};

    const int steps = Fault::full_tail ? K / KS : K / KS - 1;
    if (steps > 0) {
        wfetch_rel(0);
        {
            const float s0 = scale0();
            const float s1 = scale1();
            stash_w(0, w_lds0, rw[0], s0);
            stash_w(0, w_lds0 + 16, rw[1], s0);
            stash_hi(0, 0, s1);
            stash_hi(0, 1, s1);
        }
        lds_sync<Fault>();
        if (1 < steps) wfetch_rel(1);

        if (any_live) {
            XV rx[DBLX ? 2 : 1][TM];
            auto xload_rel = [&](int slot, int byte_off) {
#pragma unroll
                for (int i = 0; i < TM; ++i) rx[slot][i] = *reinterpret_cast<const XV*>(xrow[i] + byte_off);
            };
            xload_rel(0, 0);
            if constexpr (DBLX) xload_rel(1, KK);

            auto round_acc = [&]() {
                if constexpr (!Fault::fp32_sums) {
#pragma unroll
                    for (int i = 0; i < TM; ++i)
#pragma unroll
                        for (int j = 0; j < TN; ++j)
#pragma unroll
                            for (int e = 0; e < 8; ++e) acc[i][j][e] = bf2f(f2bf(acc[i][j][e]));
                }
            };

            auto run_step = [&](int rel, int buf, bool has_next, bool has_w2) {
                float s0 = 0.f, s1 = 0.f;
                if constexpr (!F8 && !WHOLE && REC) {
                    BV b01[2], b23[2];
                    b01[0] = __builtin_bit_cast(BV, ws[buf][nb_of(0) * 32 + lane]);
                    b01[1] = __builtin_bit_cast(BV, ws[buf][nb_of(1) * 32 + lane]);
#pragma unroll
                    for (int kk = 0; kk < NK; ++kk) {
                        const int cur = kk & 1;
                        if (kk == 0 && has_next) s0 = scale0();
#pragma unroll
                        for (int jb = 0; jb < TN; jb += 2) {
                            const bool use01 = ((jb >> 1) & 1) == 0;
                            BV* cur_b = use01 ? b01 : b23;
                            BV* nxt_b = use01 ? b23 : b01;
                            if (jb == 0 && has_next && kk == 0) {
                                stash_w(buf ^ 1, w_lds0, rw[0], s0);
                                __builtin_amdgcn_sched_barrier(0);
                            } else if (jb == 0 && has_next && kk == 1) {
                                stash_w(buf ^ 1, w_lds0 + 16, rw[1], s0);
                                __builtin_amdgcn_sched_barrier(0);
                            }
                            if (jb + 2 < TN) {
                                nxt_b[0] = __builtin_bit_cast(BV, ws[buf][kk * 256 + nb_of(jb + 2) * 32 + lane]);
                                nxt_b[1] = __builtin_bit_cast(BV, ws[buf][kk * 256 + nb_of(jb + 3) * 32 + lane]);
                            } else if (kk + 1 < NK) {
                                nxt_b[0] = __builtin_bit_cast(BV, ws[buf][(kk + 1) * 256 + nb_of(0) * 32 + lane]);
                                nxt_b[1] = __builtin_bit_cast(BV, ws[buf][(kk + 1) * 256 + nb_of(1) * 32 + lane]);
                            }
#pragma unroll
                            for (int i = 0; i < TM; ++i) {
                                const bf16x8 av = __builtin_bit_cast(bf16x8, rx[cur][i]);
                                acc[i][jb] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, cur_b[0], acc[i][jb]);
                                acc[i][jb + 1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, cur_b[1], acc[i][jb + 1]);
                            }
                            __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
                            __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                        if (kk + 2 < NK) xload_rel(cur, rel * RB + (kk + 2) * KK);
                        else if (has_next) xload_rel(cur, (rel + 1) * RB + (kk - 2) * KK);
                        if (kk == 1 && has_w2) wfetch_rel(rel + 2);
                    }
                } else {
#pragma unroll
                    for (int kk = 0; kk < NK; ++kk) {
                        const int cur = DBLX ? (kk & 1) : 0;
                        if (kk == 1 && has_next) {
                            s0 = scale0();
                            s1 = scale1();
                        }
                        BV bv[2];
#pragma unroll
                        for (int jb = 0; jb < TN; jb += 2) {
                            bv[0] = __builtin_bit_cast(BV, ws[buf][kk * 256 + nb_of(jb) * 32 + lane]);
                            bv[1] = __builtin_bit_cast(BV, ws[buf][kk * 256 + nb_of(jb + 1) * 32 + lane]);
                            if (jb == 0 && has_next) {
                                if (kk == 1) stash_w(buf ^ 1, w_lds0, rw[0], s0);
                                else if (kk == 2) stash_hi(buf ^ 1, 0, s1);
                            } else if (jb == 2 && has_next) {
                                if (kk == 1) stash_w(buf ^ 1, w_lds0 + 16, rw[1], s0);
                                else if (kk == 2) stash_hi(buf ^ 1, 1, s1);
                            }
#pragma unroll
                            for (int i = 0; i < TM; ++i) {
                                if constexpr (F8) {
                                    acc[i][jb] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[cur][i], bv[0], acc[i][jb]);
                                    acc[i][jb + 1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[cur][i], bv[1], acc[i][jb + 1]);
                                } else {
                                    const bf16x8 av = __builtin_bit_cast(bf16x8, rx[cur][i]);
                                    acc[i][jb] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv[0], acc[i][jb]);
                                    acc[i][jb + 1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv[1], acc[i][jb + 1]);
                                }
                            }
                        }
                        if constexpr (DBLX) {
                            if (kk + 2 < NK) xload_rel(cur, rel * RB + (kk + 2) * KK);
                            else if (has_next) xload_rel(cur, (rel + 1) * RB + (kk - 2) * KK);
                        } else {
                            if (kk + 1 < NK) xload_rel(0, rel * RB + (kk + 1) * KK);
                            else if (has_next) xload_rel(0, (rel + 1) * RB);
                        }
                        if (kk == 2 && has_w2) wfetch_rel(rel + 2);
                    }
                }
                round_acc();
                if (has_next) lds_sync<Fault>();
            };

            int s = 0;
            for (; s + 4 <= steps - 2; s += 4) {
                run_step(0, 0, true, true);
                run_step(1, 1, true, true);
                run_step(2, 0, true, true);
                run_step(3, 1, true, true);
#pragma unroll
                for (int i = 0; i < TM; ++i) xrow[i] += 4 * RB;
                if constexpr (REC) {
                    wptr += 2304;
                } else {
                    wptr += 128;
                    sptr += 16;
                }
            }
#pragma nounroll
            for (int t = 0; s + t < steps; ++t) {
                const int buf = (s + t) & 1;
                const bool hn = (s + t + 1 < steps);
                const bool hw2 = (s + t + 2 < steps);
                float s0 = 0.f, s1 = 0.f;
                if (hn) {
                    s0 = scale0();
                    s1 = scale1();
                }
                for (int kk = 0; kk < NK; ++kk) {
                    const int cur = DBLX ? (kk & 1) : 0;
                    for (int jb = 0; jb < TN; jb += 2) {
                        const BV b0 = __builtin_bit_cast(BV, ws[buf][kk * 256 + nb_of(jb) * 32 + lane]);
                        const BV b1 = __builtin_bit_cast(BV, ws[buf][kk * 256 + nb_of(jb + 1) * 32 + lane]);
#pragma unroll
                        for (int i = 0; i < TM; ++i) {
                            if constexpr (F8) {
                                acc[i][jb] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[cur][i], b0, acc[i][jb]);
                                acc[i][jb + 1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[cur][i], b1, acc[i][jb + 1]);
                            } else {
                                const bf16x8 av = __builtin_bit_cast(bf16x8, rx[cur][i]);
                                acc[i][jb] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, b0, acc[i][jb]);
                                acc[i][jb + 1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, b1, acc[i][jb + 1]);
                            }
                        }
                    }
                    if constexpr (DBLX) {
                        if (kk + 2 < NK) xload_rel(cur, t * RB + (kk + 2) * KK);
                        else if (hn) xload_rel(cur, (t + 1) * RB + (kk - 2) * KK);
                    } else {
                        if (kk + 1 < NK) xload_rel(0, t * RB + (kk + 1) * KK);
                        else if (hn) xload_rel(0, (t + 1) * RB);
                    }
                }
                round_acc();
                if (hn) {
                    stash_w(buf ^ 1, w_lds0, rw[0], s0);
                    stash_w(buf ^ 1, w_lds0 + 16, rw[1], s0);
                    stash_hi(buf ^ 1, 0, s1);
                    stash_hi(buf ^ 1, 1, s1);
                    if (hw2) wfetch_rel(t + 2);
                    lds_sync<Fault>();
                }
            }
        } else {
            int s = 0;
            for (; s + 4 <= steps - 2; s += 4) {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float s0 = scale0();
                    const float s1 = scale1();
                    stash_w((u & 1) ^ 1, w_lds0, rw[0], s0);
                    stash_w((u & 1) ^ 1, w_lds0 + 16, rw[1], s0);
                    stash_hi((u & 1) ^ 1, 0, s1);
                    stash_hi((u & 1) ^ 1, 1, s1);
                    wfetch_rel(u + 2);
                    lds_sync<Fault>();
                }
                if constexpr (REC) {
                    wptr += 2304;
                } else {
                    wptr += 128;
                    sptr += 16;
                }
            }
#pragma nounroll
            for (int t = 0; s + t < steps; ++t) {
                const int buf = (s + t) & 1;
                const bool hn = (s + t + 1 < steps);
                const bool hw2 = (s + t + 2 < steps);
                if (hn) {
                    const float s0 = scale0();
                    const float s1 = scale1();
                    stash_w(buf ^ 1, w_lds0, rw[0], s0);
                    stash_w(buf ^ 1, w_lds0 + 16, rw[1], s0);
                    stash_hi(buf ^ 1, 0, s1);
                    stash_hi(buf ^ 1, 1, s1);
                    if (hw2) wfetch_rel(t + 2);
                    lds_sync<Fault>();
                }
            }
            return;
        }
    }

    if (!any_live) return;

    const int rbase = m0 + wm * (TM * 16) + 8 * (lane >> 4);
    if constexpr (PAIR) {
        uint16_t* y = static_cast<uint16_t*>(a.seg[0].y);
        constexpr int HTN = TN / 2;
        float fg[HTN], fu[HTN];
#pragma unroll
        for (int j = 0; j < HTN; ++j) {
            const int f = n0 / 2 + wn * (HTN * 16) + 16 * j + (lane & 15);
            fg[j] = a.seg[0].s2 * (F8 ? a.seg[0].c[f] : 1.0f);
            fu[j] = a.seg[1].s2 * (F8 ? a.seg[1].c[f] : 1.0f);
        }
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = rbase + 16 * i + e;
                if (row >= a.m) continue;
                const float xr = F8 ? a.xsc[row] : 1.0f;
#pragma unroll
                for (int j = 0; j < HTN; ++j) {
                    const int f = n0 / 2 + wn * (HTN * 16) + 16 * j + (lane & 15);
                    float g = acc[i][j][e] * fg[j] * xr, u = acc[i][j + HTN][e] * fu[j] * xr;
                    if constexpr (Fault::round_gu) g = bf2f(f2bf(g)), u = bf2f(f2bf(u));
                    const float sg = F8 ? silu_fast(g) : silu(g);
                    y[static_cast<long long>(row) * a.seg[0].ldy + f] = f2bf(bf2f(f2bf(sg)) * u);
                }
            }
    } else if constexpr (!F8) {
        const float s2 = sg.s2;
        const int col_base = n0 - sg.n0 + wn * (TN * 16) + (lane & 15);
        if (a.y_f32) {
            float* y = static_cast<float*>(sg.y) + col_base;
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = rbase + 16 * i + e;
                    if (row >= a.m) continue;
                    float* yr = y + static_cast<long long>(row) * sg.ldy;
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        float v = acc[i][j][e] * s2;
                        if constexpr (!Fault::keep_nan) v = v == v ? v : 0.0f;
                        yr[16 * j] = v;
                    }
                }
        } else {
            uint16_t* y = static_cast<uint16_t*>(sg.y) + col_base;
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = rbase + 16 * i + e;
                    if (row >= a.m) continue;
                    uint16_t* yr = y + static_cast<long long>(row) * sg.ldy;
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        float v = acc[i][j][e] * s2;
                        if constexpr (!Fault::keep_nan) v = v == v ? v : 0.0f;
                        yr[16 * j] = f2bf(v);
                    }
                }
        }
    } else {
        float fc[TN];
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int col = n0 - sg.n0 + wn * (TN * 16) + 16 * j + (lane & 15);
            fc[j] = sg.s2 * sg.c[col];
        }
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = rbase + 16 * i + e;
                if (row >= a.m) continue;
                const float xr = a.xsc[row];
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const int col = n0 - sg.n0 + wn * (TN * 16) + 16 * j + (lane & 15);
                    float v = acc[i][j][e] * fc[j] * xr;
                    if constexpr (!Fault::keep_nan) v = v == v ? v : 0.0f;
                    const long long at = static_cast<long long>(row) * sg.ldy + col;
                    if (a.y_f32) static_cast<float*>(sg.y)[at] = v;
                    else static_cast<uint16_t*>(sg.y)[at] = f2bf(v);
                }
            }
    }
}

// FP8 tall SwiGLU: 512 x 128 outputs (64 features) on 16 waves (16x1, TM=2, TN=8), 16 KiB LDS, <=192 VGPRs, 0 spills.
// Halves X global loads per WG vs 8x2, with 32-bit offsets, b01/b23 double-buffered LDS reads, and WMMA/LDS scheduling.
// Bit-exact with tf_mg_pre_swiglu_fp8 on every shape.
template <bool REC, class Fault>
__device__ __forceinline__ void swiglu_fp8_tall_body(const Args& a, u32x2 (*ws)[NK * 8 * 32]) {
    constexpr int TM_ = 2, TN_ = 8, BM = 512, RB = 64, KK = 16, BAND_ = 2;

    int bx, by;
    band<BAND_>(bx, by);
    const int m0 = by * BM, n0 = bx * BN;
    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave;
    const int K = a.k;

    const int c = (wave & 3) * 32 + lane;
    const int hk = (wave >> 2) & 1;
    const int part = wave >> 3;
    const int pseg = (wave >> 1) & 1;
    const Seg* wp = pseg == 0 ? &a.seg[0] : &a.seg[1];
    const int wcol = n0 / 2 + ((wave & 1) * 32 + lane);
    const int sdelta = 2048 - (lane & 15) * 8 - hk * 510;
    const uint8_t* const wbase = wp->w;
    uint32_t woff_w = 0, woff_s = 0;
    if constexpr (REC) {
        const uint32_t woff = static_cast<uint32_t>(
            static_cast<long long>(wcol >> 4) * (K / 256) * 2304 + (lane & 15) * 16 + hk * 512);
        woff_w = woff + static_cast<uint32_t>(8 * part);
        woff_s = woff + static_cast<uint32_t>(sdelta);
    }
    const float cfold = 1.0f / wp->c[wcol];
    const int w_lds0 = (2 * hk + part) * 256 + ((c >> 4) * 32) + (lane & 15);

    const int r_base = m0 + wm * 32;
    const uint8_t* const xbase = a.x;
    uint32_t xoff[TM_];
#pragma unroll
    for (int i = 0; i < TM_; ++i) {
        const int r = min(r_base + 16 * i + (lane & 15), a.m - 1);
        xoff[i] = static_cast<uint32_t>(static_cast<long long>(r) * a.ldx + (KK / 2) * (lane >> 4));
    }

    f32x8 acc[TM_][TN_];
#pragma unroll
    for (int i = 0; i < TM_; ++i)
#pragma unroll
        for (int j = 0; j < TN_; ++j) acc[i][j] = f32x8{};

    auto round_acc = [&]() {
        if constexpr (!Fault::fp32_sums) {
#pragma unroll
            for (int i = 0; i < TM_; ++i)
#pragma unroll
                for (int j = 0; j < TN_; ++j)
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[i][j][e] = bf2f(f2bf(acc[i][j][e]));
        }
    };

    const int steps = Fault::full_tail ? K / KS : K / KS - 1;
    if (steps > 0) {
        if constexpr (!REC) {
            const uint8_t* wb = wp->w + static_cast<long long>(wcol) * (K / 2) + hk * 16 + 8 * part;
            const uint8_t* sb = wp->s + static_cast<long long>(wcol) * (K / 16) + hk * 2;
#pragma nounroll
            for (int step = 0; step < steps; ++step) {
                const u32x2 t = *reinterpret_cast<const u32x2*>(wb + static_cast<long long>(step) * 32);
                const uint32_t rs = *reinterpret_cast<const uint16_t*>(sb + static_cast<long long>(step) * 4);
                const float s0 = e4m3f((rs >> (8 * part)) & 0xffu) * cfold;
                ws[0][w_lds0] = dq8_fp8_asm<false>(t[0], s0);
                ws[0][w_lds0 + 16] = dq8_fp8_asm<false>(t[1], s0);
                lds_sync<Fault>();
                for (int kk = 0; kk < NK; ++kk) {
                    const i32x2 rx0 = *reinterpret_cast<const i32x2*>(xbase + xoff[0] + static_cast<uint32_t>(step * RB + kk * KK));
                    const i32x2 rx1 = *reinterpret_cast<const i32x2*>(xbase + xoff[1] + static_cast<uint32_t>(step * RB + kk * KK));
#pragma unroll
                    for (int j = 0; j < TN_; ++j) {
                        const i32x2 bv = __builtin_bit_cast(i32x2, ws[0][kk * 256 + j * 32 + lane]);
                        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(bv, rx0, acc[0][j]);
                        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(bv, rx1, acc[1][j]);
                    }
                }
                round_acc();
                lds_sync<Fault>();
            }
        } else {
            uint32_t rw0 = 0, rw1 = 0, rs_lo = 0;
            auto wfetch_w = [&](int rel) {
                const uint32_t rb = static_cast<uint32_t>(rel >> 2) * 2304u;
                const int sub = rel & 3;
                const uint32_t wo = (sub == 0) ? 0u : (sub == 1) ? 1024u : (sub == 2) ? 256u : 1280u;
                const uint32_t so = (sub == 0) ? 0u : (sub == 1) ? 4u : (sub == 2) ? 128u : 132u;
                const u32x2 t = *reinterpret_cast<const u32x2*>(wbase + (woff_w + rb + wo));
                rw0 = t[0];
                rw1 = t[1];
                rs_lo = *reinterpret_cast<const uint16_t*>(wbase + (woff_s + rb + so));
            };
            auto prep_scale = [&]() -> float { return e4m3f((rs_lo >> (8 * part)) & 0xffu) * cfold; };

            wfetch_w(0);
            {
                const float s0 = prep_scale();
                ws[0][w_lds0] = dq8_fp8_asm<true>(rw0, s0);
                ws[0][w_lds0 + 16] = dq8_fp8_asm<true>(rw1, s0);
            }
            lds_sync<Fault>();
            if (1 < steps) wfetch_w(1);

            i32x2 rx[2][TM_];
            auto xload_rel = [&](int slot, uint32_t byte_off) {
#pragma unroll
                for (int i = 0; i < TM_; ++i)
                    rx[slot][i] = *reinterpret_cast<const i32x2*>(xbase + (xoff[i] + byte_off));
            };
            xload_rel(0, 0);
            xload_rel(1, KK);

            auto run_step = [&](int rel, int buf, bool has_next, bool has_w2, int ln) {
                float s0 = 0.f;
                i32x2 b01[2], b23[2];
                b01[0] = __builtin_bit_cast(i32x2, ws[buf][ln]);
                b01[1] = __builtin_bit_cast(i32x2, ws[buf][32 + ln]);
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    const int cur = kk & 1;
                    if (kk == 0 && has_next) s0 = prep_scale();
#pragma unroll
                    for (int jb = 0; jb < TN_; jb += 2) {
                        const bool use01 = ((jb >> 1) & 1) == 0;
                        i32x2* cur_b = use01 ? b01 : b23;
                        i32x2* nxt_b = use01 ? b23 : b01;
                        if (jb == 0 && has_next && kk == 0) ws[buf ^ 1][w_lds0] = dq8_fp8_asm<true>(rw0, s0);
                        else if (jb == 0 && has_next && kk == 1) ws[buf ^ 1][w_lds0 + 16] = dq8_fp8_asm<true>(rw1, s0);
                        if (jb + 2 < TN_) {
                            nxt_b[0] = __builtin_bit_cast(i32x2, ws[buf][kk * 256 + (jb + 2) * 32 + ln]);
                            nxt_b[1] = __builtin_bit_cast(i32x2, ws[buf][kk * 256 + (jb + 3) * 32 + ln]);
                        } else if (kk + 1 < NK) {
                            nxt_b[0] = __builtin_bit_cast(i32x2, ws[buf][(kk + 1) * 256 + ln]);
                            nxt_b[1] = __builtin_bit_cast(i32x2, ws[buf][(kk + 1) * 256 + 32 + ln]);
                        }
#pragma unroll
                        for (int i = 0; i < TM_; ++i) {
                            acc[i][jb] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(cur_b[0], rx[cur][i], acc[i][jb]);
                            acc[i][jb + 1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(cur_b[1], rx[cur][i], acc[i][jb + 1]);
                        }
                        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
                        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    if (kk + 2 < NK) xload_rel(cur, static_cast<uint32_t>(rel * RB + (kk + 2) * KK));
                    else if (has_next) xload_rel(cur, static_cast<uint32_t>((rel + 1) * RB + (kk - 2) * KK));
                    if (kk == 1 && has_w2) wfetch_w(rel + 2);
                }
                round_acc();
                if (has_next) lds_sync<Fault>();
            };

            int s = 0;
#pragma nounroll
            for (; s + 4 <= steps - 2; s += 4) {
                run_step(0, 0, true, true, lane);
                run_step(1, 1, true, true, lane);
                run_step(2, 0, true, true, lane);
                run_step(3, 1, true, true, lane);
                xoff[0] += 4 * RB;
                xoff[1] += 4 * RB;
                woff_w += 2304u;
                woff_s += 2304u;
            }
            int t_lane = static_cast<int>(__builtin_amdgcn_mbcnt_lo(-1u, 0u));
            asm("" : "+v"(t_lane));
#pragma nounroll
            for (int t = 0; s + t < steps; ++t) {
                const int st = s + t;
                run_step(t, st & 1, st + 1 < steps, st + 2 < steps, t_lane);
            }
        }
    }

    int ep_lane = static_cast<int>(__builtin_amdgcn_mbcnt_lo(-1u, 0u));
    asm("" : "+v"(ep_lane));
    const int col_hi8 = 8 * (ep_lane >> 4);
    uint16_t* y = static_cast<uint16_t*>(a.seg[0].y);
#pragma unroll
    for (int i = 0; i < TM_; ++i) {
        const int row = r_base + 16 * i + (ep_lane & 15);
        if (row >= a.m) continue;
        const float xr = a.xsc[row];
        uint16_t* yr = y + static_cast<long long>(row) * a.seg[0].ldy;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int f0 = n0 / 2 + 16 * j + col_hi8;
            u32x4 pack;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float g0 = (acc[i][j][2 * e] * (a.seg[0].s2 * a.seg[0].c[f0 + 2 * e])) * xr;
                float u0 = (acc[i][j + 4][2 * e] * (a.seg[1].s2 * a.seg[1].c[f0 + 2 * e])) * xr;
                float g1 = (acc[i][j][2 * e + 1] * (a.seg[0].s2 * a.seg[0].c[f0 + 2 * e + 1])) * xr;
                float u1 = (acc[i][j + 4][2 * e + 1] * (a.seg[1].s2 * a.seg[1].c[f0 + 2 * e + 1])) * xr;
                if constexpr (Fault::round_gu) {
                    g0 = bf2f(f2bf(g0)), u0 = bf2f(f2bf(u0));
                    g1 = bf2f(f2bf(g1)), u1 = bf2f(f2bf(u1));
                }
                pack[e] = static_cast<uint32_t>(f2bf(bf2f(f2bf(silu_fast(g0))) * u0)) |
                          (static_cast<uint32_t>(f2bf(bf2f(f2bf(silu_fast(g1))) * u1)) << 16);
            }
            *reinterpret_cast<u32x4*>(yr + f0) = pack;
        }
    }
}

template <class Fault = Exact>
__device__ __forceinline__ void swiglu_fp8_tall(const Args& a) {
    __shared__ __attribute__((aligned(16))) u32x2 ws[2][NK * 8 * 32];
    if (a.rec) swiglu_fp8_tall_body<true, Fault>(a, ws);
    else swiglu_fp8_tall_body<false, Fault>(a, ws);
}

// The layout is a launch argument; each layout gets its own loop, both on the same LDS.
template <bool PAIR, bool F8, class Fault = Exact, int NW = mg_pre::NW>
__device__ __forceinline__ void gemm(const Args& a) {
    __shared__ __attribute__((aligned(16))) typename Operand<F8>::s_t ws[2][NK * 8 * 32];
    if (a.rec) gemm_body<PAIR, F8, true, Fault, NW>(a, ws);
    else gemm_body<PAIR, F8, false, Fault, NW>(a, ws);
}

// The FP8 arm's activations: row r's e4m3 codes q = rne(x / sc[r]) with sc[r] = amax / 448 (1 for a zero row).
// One 256-thread block a row; k even.
__device__ __forceinline__ void quant_rows(const uint16_t* x, int ldx, int k, uint8_t* q, float* sc) {
    const int r = blockIdx.x;
    const uint16_t* xr = x + static_cast<long long>(r) * ldx;
    float m = 0.f;
    for (int i = threadIdx.x; i < k; i += blockDim.x) m = fmaxf(m, fabsf(bf2f(xr[i])));
    __shared__ float red[8];
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor(m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    m = 0.f;
    for (int i = 0; i < static_cast<int>(blockDim.x >> 5); ++i) m = fmaxf(m, red[i]);
    const float s = m > 0.f ? m / 448.f : 1.f, inv = 1.f / s;
    if (threadIdx.x == 0) sc[r] = s;
    for (int i = 2 * threadIdx.x; i < k; i += 2 * blockDim.x) {
        const unsigned p = __builtin_amdgcn_cvt_pk_fp8_f32(bf2f(xr[i]) * inv, bf2f(xr[i + 1]) * inv, 0, false);
        *reinterpret_cast<uint16_t*>(q + static_cast<long long>(r) * k + i) = static_cast<uint16_t>(p);
    }
}

__device__ __forceinline__ i32x8 make_rnd_i32x8() {
    constexpr int k = 0x4B400000;
    return i32x8{k, k, k, k, k, k, k, k};
}

typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));

// 8 NVFP4 codes scaled by s_mul = e4m3_scale / col_scale, rounded to signed int8 via packed FP16 1536.0 magic add.
template <bool REC>
__device__ __forceinline__ u32x2 dq8_i8_fast(unsigned v, float s_mul) {
    constexpr unsigned H0 = 0x3E3C3800u, H1 = 0x46444240u;
    const f16x2 kRnd16 = __builtin_bit_cast(f16x2, 0x66006600u);
    const _Float16 sh = static_cast<_Float16>(s_mul);
    const f16x2 s_f16{sh, sh};
    const unsigned eb = __builtin_amdgcn_perm(H1, H0, v & 0x07070707u) | ((v << 4) & 0x80808080u);
    const unsigned ob = __builtin_amdgcn_perm(H1, H0, (v >> 4) & 0x07070707u) | (v & 0x80808080u);
    const f16x2 f01 = __builtin_bit_cast(f16x2, REC ? __builtin_amdgcn_perm(eb, eb, 0x010c000cu)
                                                    : __builtin_amdgcn_perm(ob, eb, 0x040c000cu));
    const f16x2 f23 = __builtin_bit_cast(f16x2, REC ? __builtin_amdgcn_perm(eb, eb, 0x030c020cu)
                                                    : __builtin_amdgcn_perm(ob, eb, 0x050c010cu));
    const f16x2 f45 = __builtin_bit_cast(f16x2, REC ? __builtin_amdgcn_perm(ob, ob, 0x010c000cu)
                                                    : __builtin_amdgcn_perm(ob, eb, 0x060c020cu));
    const f16x2 f67 = __builtin_bit_cast(f16x2, REC ? __builtin_amdgcn_perm(ob, ob, 0x030c020cu)
                                                    : __builtin_amdgcn_perm(ob, eb, 0x070c030cu));
    const unsigned r01 = __builtin_bit_cast(unsigned, __builtin_elementwise_fma(f01, s_f16, kRnd16));
    const unsigned r23 = __builtin_bit_cast(unsigned, __builtin_elementwise_fma(f23, s_f16, kRnd16));
    const unsigned r45 = __builtin_bit_cast(unsigned, __builtin_elementwise_fma(f45, s_f16, kRnd16));
    const unsigned r67 = __builtin_bit_cast(unsigned, __builtin_elementwise_fma(f67, s_f16, kRnd16));
    const unsigned lo = __builtin_amdgcn_perm(r23, r01, 0x06040200u);
    const unsigned hi = __builtin_amdgcn_perm(r67, r45, 0x06040200u);
    return u32x2{lo, hi};
}

// W4A8 INT8 arm: G=128 per-group int8 activations (x, xsc_t[k/128, m]) x int8 weights (per-col [n] when !W128,
// or per-G128 [k/128, n] when W128). A/B-swapped v_wmma_i32_16x16x16_iu8 on 16 waves (8x2, BM=256, BN=128, TM=2, TN=4),
// 0 spills, 16 KiB LDS (!W128) or 20 KiB LDS (W128, with branchless cs_f[2][512]).
template <bool PAIR, bool REC, bool W128, class Fault>
__device__ __forceinline__ void gemm_i8_body(const Args& a, u32x2 (*ws)[NK * 8 * 32], float (*cs_f)[512]) {
    constexpr int WN_ = 2, WM = 8, TM_ = 2, TN_ = 4;
    constexpr int BM = WM * TM_ * 16;
    constexpr int RB = 64, KK = 16;
    constexpr float kRnd = 12582912.f;

    int bx, by;
    if constexpr (PAIR) {
        band<16>(bx, by);
    } else {
        if (a.k <= 8192) band<8>(bx, by);
        else band<1>(bx, by);
    }
    const int m0 = by * BM, n0 = bx * BN;
    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int K = a.k;

    int si = 0;
    if constexpr (!PAIR) {
#pragma unroll
        for (int q = 1; q < 4; ++q)
            if (q < a.nseg && n0 >= a.seg[q].n0) si = q;
        si = __builtin_amdgcn_readfirstlane(si);
    }
    const Seg sg = (si == 0) ? a.seg[0] : (si == 1) ? a.seg[1] : (si == 2) ? a.seg[2] : a.seg[3];

    const int c = (wave & 3) * 32 + lane;
    const int hk = (wave >> 2) & 1;
    const int part = wave >> 3;

    const int pseg = PAIR ? ((wave >> 1) & 1) : 0;
    const Seg* wp = PAIR ? (pseg == 0 ? &a.seg[0] : &a.seg[1]) : &sg;
    const int wcol = PAIR ? (n0 / 2 + ((wave & 1) * 32 + lane)) : (n0 - sg.n0 + c);
    const uint8_t* wptr = nullptr;
    const int sdelta = REC ? (2048 - (lane & 15) * 8 - hk * 510) : 0;
    if constexpr (REC) {
        const long long rec = static_cast<long long>(wcol >> 4) * (K / 256) * 2304;
        wptr = wp->w + rec + (lane & 15) * 16 + hk * 512;
    }
    const float cfold = (REC && !W128) ? (1.0f / wp->c[wcol]) : 0.f;
    const int c_stride = W128 ? wp->n : 0;
    const float* cptr_f = (REC && W128) ? (wp->c + wcol) : nullptr;
    const int w_lds0 = (2 * hk + part) * 256 + ((c >> 4) * 32) + (lane & 15);

    auto nb_of = [&](int j) -> int {
        if constexpr (PAIR) return (j & 1) + wn * 2 + (j >= 2 ? 4 : 0);
        else return wn * TN_ + j;
    };

    const int r_base = m0 + wm * (TM_ * 16);
    const uint8_t* xrow[TM_];
#pragma unroll
    for (int i = 0; i < TM_; ++i) {
        const int r = r_base + 16 * i + (lane & 15);
        xrow[i] = a.x + static_cast<long long>(r < a.m ? r : a.m - 1) * a.ldx + (KK / 2) * (lane >> 4);
    }

    uint32_t rw0 = 0, rw1 = 0, rs_lo = 0;
    float w_inv = cfold;
    float cf_pending = 0.f;

    auto wfetch_w = [&](int rel) {
        const long long rb = static_cast<long long>(rel >> 2) * 2304;
        const int sub = rel & 3;
        const int wo = (sub == 0) ? 0 : (sub == 1) ? 1024 : (sub == 2) ? 256 : 1280;
        const int so = (sub == 0) ? 0 : (sub == 1) ? 4 : (sub == 2) ? 128 : 132;
        const u32x2 t = *reinterpret_cast<const u32x2*>(wptr + rb + wo + 8 * part);
        rw0 = t[0];
        rw1 = t[1];
        rs_lo = *reinterpret_cast<const uint16_t*>(wptr + rb + sdelta + so);
    };
    auto wfetch_c_load = [&](int rel_g) {
        if constexpr (REC && W128) cf_pending = cptr_f[static_cast<long long>(rel_g) * c_stride];
    };
    auto wfetch_c_commit = [&](int cs_buf, int wr_tid) {
        if constexpr (REC && W128) {
            cs_f[cs_buf][wr_tid] = cf_pending;
            w_inv = __builtin_amdgcn_rcpf(cf_pending);
        }
    };
    auto wfetch_sub = [&](int rel, int abs_step, bool fetch_c, int rel_g, int cs_buf, int wr_tid) {
        if constexpr (REC) {
            wfetch_w(rel);
            if constexpr (W128) {
                if (fetch_c) {
                    const float cf = cptr_f[static_cast<long long>(rel_g) * c_stride];
                    cs_f[cs_buf][wr_tid] = cf;
                    w_inv = __builtin_amdgcn_rcpf(cf);
                }
            }
        } else {
            const int col = PAIR ? (n0 / 2 + (tid & 63)) : (n0 - sg.n0 + (tid & 127));
            const int h = (tid >> 7) & 1;
            const int p = tid >> 8;
            const uint8_t* wb = wp->w + static_cast<long long>(col) * (K / 2) + h * 16;
            const uint8_t* sb = wp->s + static_cast<long long>(col) * (K / 16) + h * 2;
            const u32x2 t = *reinterpret_cast<const u32x2*>(wb + static_cast<long long>(abs_step) * 32 + 8 * p);
            rw0 = t[0];
            rw1 = t[1];
            rs_lo = *reinterpret_cast<const uint16_t*>(sb + static_cast<long long>(abs_step) * 4);
            if constexpr (W128) {
                if (fetch_c) {
                    const float cf = wp->c[static_cast<long long>(abs_step >> 1) * wp->n + col];
                    cs_f[0][tid] = cf;
                    w_inv = __builtin_amdgcn_rcpf(cf);
                }
            }
        }
    };
    auto prep_scale = [&]() -> float {
        if constexpr (REC) {
            return e4m3f((rs_lo >> (8 * part)) & 0xffu) * w_inv;
        } else if constexpr (W128) {
            return e4m3f((rs_lo >> (8 * (tid >> 8))) & 0xffu) * w_inv;
        } else {
            const int col = PAIR ? (n0 / 2 + (tid & 63)) : (n0 - sg.n0 + (tid & 127));
            return e4m3f((rs_lo >> (8 * (tid >> 8))) & 0xffu) * (1.0f / wp->c[col]);
        }
    };

    f32x8 acc[TM_][TN_];
    i32x8 cur_acc[TM_][TN_];
#pragma unroll
    for (int i = 0; i < TM_; ++i)
#pragma unroll
        for (int j = 0; j < TN_; ++j) {
            acc[i][j] = f32x8{};
            cur_acc[i][j] = make_rnd_i32x8();
        }

    const int steps = Fault::full_tail ? K / KS : K / KS - 2;
    if (steps > 0) {
        auto cs_col_of = [&](int j, int ln) -> int {
            const int col_hi = 8 * (ln >> 4);
            if constexpr (PAIR) {
                constexpr int HTN = TN_ / 2;
                const int jj = (j < HTN) ? j : (j - HTN);
                return (j < HTN ? 0 : 64) + wn * (HTN * 16) + 16 * jj + col_hi;
            } else {
                return wn * (TN_ * 16) + 16 * j + col_hi;
            }
        };

        auto fold_4x2 = [&](int j, int off, float xp0, float xp1, float w0, float w1, float w2, float w3) {
            const float c00 = __int_as_float(cur_acc[0][j][off + 0]) - kRnd;
            const float c01 = __int_as_float(cur_acc[0][j][off + 1]) - kRnd;
            const float c02 = __int_as_float(cur_acc[0][j][off + 2]) - kRnd;
            const float c03 = __int_as_float(cur_acc[0][j][off + 3]) - kRnd;
            const float c10 = __int_as_float(cur_acc[1][j][off + 0]) - kRnd;
            const float c11 = __int_as_float(cur_acc[1][j][off + 1]) - kRnd;
            const float c12 = __int_as_float(cur_acc[1][j][off + 2]) - kRnd;
            const float c13 = __int_as_float(cur_acc[1][j][off + 3]) - kRnd;
            const float m00 = xp0 * w0, m01 = xp0 * w1, m02 = xp0 * w2, m03 = xp0 * w3;
            const float m10 = xp1 * w0, m11 = xp1 * w1, m12 = xp1 * w2, m13 = xp1 * w3;
            acc[0][j][off + 0] = fmaf(c00, m00, acc[0][j][off + 0]);
            acc[0][j][off + 1] = fmaf(c01, m01, acc[0][j][off + 1]);
            acc[0][j][off + 2] = fmaf(c02, m02, acc[0][j][off + 2]);
            acc[0][j][off + 3] = fmaf(c03, m03, acc[0][j][off + 3]);
            acc[1][j][off + 0] = fmaf(c10, m10, acc[1][j][off + 0]);
            acc[1][j][off + 1] = fmaf(c11, m11, acc[1][j][off + 1]);
            acc[1][j][off + 2] = fmaf(c12, m12, acc[1][j][off + 2]);
            acc[1][j][off + 3] = fmaf(c13, m13, acc[1][j][off + 3]);
            if constexpr (!Fault::fp32_sums) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    acc[0][j][off + e] = bf2f(f2bf(acc[0][j][off + e]));
                    acc[1][j][off + e] = bf2f(f2bf(acc[1][j][off + e]));
                }
            }
        };

        auto fold_one = [&](int j, int gidx, float xp0, float xp1, int ln) {
            if constexpr (!W128) {
                const float xps[2] = {xp0, xp1};
#pragma unroll
                for (int i = 0; i < TM_; ++i) {
                    const f32x8 cf = __builtin_bit_cast(f32x8, cur_acc[i][j]) - kRnd;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        acc[i][j][e] = fmaf(cf[e], xps[i], acc[i][j][e]);
                        if constexpr (!Fault::fp32_sums) acc[i][j][e] = bf2f(f2bf(acc[i][j][e]));
                    }
                    cur_acc[i][j] = make_rnd_i32x8();
                }
            } else {
                const float* sp = &cs_f[REC ? (gidx & 1) : 0][cs_col_of(j, ln)];
                const u32x2 sa0 = *reinterpret_cast<const u32x2*>(sp + 0);
                const u32x2 sb0 = *reinterpret_cast<const u32x2*>(sp + 2);
                const u32x2 sa1 = *reinterpret_cast<const u32x2*>(sp + 4);
                const u32x2 sb1 = *reinterpret_cast<const u32x2*>(sp + 6);
                fold_4x2(j, 0, xp0, xp1, __uint_as_float(sa0[0]), __uint_as_float(sa0[1]),
                         __uint_as_float(sb0[0]), __uint_as_float(sb0[1]));
                fold_4x2(j, 4, xp0, xp1, __uint_as_float(sa1[0]), __uint_as_float(sa1[1]),
                         __uint_as_float(sb1[0]), __uint_as_float(sb1[1]));
                cur_acc[0][j] = make_rnd_i32x8();
                cur_acc[1][j] = make_rnd_i32x8();
            }
        };

        auto fold_group = [&](int gidx) {
            __builtin_amdgcn_sched_barrier(0);
            const float* gp = a.xsc + static_cast<long long>(gidx) * a.m;
            const float xp0 = gp[min(r_base + (lane & 15), a.m - 1)];
            const float xp1 = gp[min(r_base + 16 + (lane & 15), a.m - 1)];
#pragma unroll
            for (int j = 0; j < TN_; ++j) {
                fold_one(j, gidx, xp0, xp1, lane);
                __builtin_amdgcn_sched_barrier(0);
            }
        };

        if constexpr (!REC) {
#pragma nounroll
            for (int step = 0; step < steps; ++step) {
                wfetch_sub(step, step, (step & 1) == 0, 0, 0, tid);
                const float s0 = prep_scale();
                ws[0][w_lds0] = dq8_i8_fast<false>(rw0, s0);
                ws[0][w_lds0 + 16] = dq8_i8_fast<false>(rw1, s0);
                lds_sync<Fault>();
                for (int kk = 0; kk < NK; ++kk) {
#pragma unroll
                    for (int j = 0; j < TN_; ++j) {
                        const i32x2 bv0 = __builtin_bit_cast(i32x2, ws[0][kk * 256 + nb_of(j) * 32 + lane]);
#pragma unroll
                        for (int i = 0; i < TM_; ++i) {
                            const i32x2 rx0 = *reinterpret_cast<const i32x2*>(xrow[i] + step * RB + kk * KK);
                            cur_acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, bv0, true, rx0, cur_acc[i][j], false);
                        }
                    }
                }
                if ((step & 1) != 0) fold_group(step >> 1);
                lds_sync<Fault>();
            }
        } else {
            wfetch_sub(0, 0, true, 0, 0, tid);
            {
                const float s0 = prep_scale();
                ws[0][w_lds0] = dq8_i8_fast<true>(rw0, s0);
                ws[0][w_lds0 + 16] = dq8_i8_fast<true>(rw1, s0);
            }
            lds_sync<Fault>();
            if (1 < steps) wfetch_sub(1, 1, false, 0, 0, tid);

            i32x2 rx[2][TM_];
            auto xload_rel = [&](int slot, int byte_off) {
#pragma unroll
                for (int i = 0; i < TM_; ++i) rx[slot][i] = *reinterpret_cast<const i32x2*>(xrow[i] + byte_off);
            };
            xload_rel(0, 0);
            xload_rel(1, KK);

            auto run_step = [&](int rel, int abs_step, int buf, int g_abs, int rel_g_next, bool do_fold, bool has_next, bool has_w2, int ln, int wr_tid) {
                (void)abs_step;
                float s0 = 0.f;
                float xp0 = 0.f, xp1 = 0.f;
                i32x2 b01[2], b23[2];
                b01[0] = __builtin_bit_cast(i32x2, ws[buf][nb_of(0) * 32 + ln]);
                b01[1] = __builtin_bit_cast(i32x2, ws[buf][nb_of(1) * 32 + ln]);
                if constexpr (W128) {
                    if (!do_fold && has_w2) wfetch_c_load(rel_g_next);
                }
                constexpr int DQ1_KK = W128 ? 2 : 1;
                constexpr int WF_KK = W128 ? 2 : 1;
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    const int cur = kk & 1;
                    if (kk == 0 && has_next) s0 = prep_scale();
                    if (kk == 0 && do_fold) {
                        const float* gp = a.xsc + static_cast<long long>(g_abs) * a.m;
                        xp0 = gp[min(r_base + (ln & 15), a.m - 1)];
                        xp1 = gp[min(r_base + 16 + (ln & 15), a.m - 1)];
                    }
                    b23[0] = __builtin_bit_cast(i32x2, ws[buf][kk * 256 + nb_of(2) * 32 + ln]);
                    b23[1] = __builtin_bit_cast(i32x2, ws[buf][kk * 256 + nb_of(3) * 32 + ln]);
                    if (kk == 0 && has_next) ws[buf ^ 1][w_lds0] = dq8_i8_fast<true>(rw0, s0);
                    if (kk == DQ1_KK && has_next) ws[buf ^ 1][w_lds0 + 16] = dq8_i8_fast<true>(rw1, s0);
#pragma unroll
                    for (int i = 0; i < TM_; ++i)
                        cur_acc[i][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, b01[0], true, rx[cur][i], cur_acc[i][0], false);
#pragma unroll
                    for (int i = 0; i < TM_; ++i)
                        cur_acc[i][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, b01[1], true, rx[cur][i], cur_acc[i][1], false);
                    if (kk + 1 < NK) {
                        b01[0] = __builtin_bit_cast(i32x2, ws[buf][(kk + 1) * 256 + nb_of(0) * 32 + ln]);
                        b01[1] = __builtin_bit_cast(i32x2, ws[buf][(kk + 1) * 256 + nb_of(1) * 32 + ln]);
                    }
                    if constexpr (!W128) {
                        if (kk == 3 && do_fold) {
                            fold_one(0, g_abs, xp0, xp1, ln);
                            fold_one(1, g_abs, xp0, xp1, ln);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < TM_; ++i)
                        cur_acc[i][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, b23[0], true, rx[cur][i], cur_acc[i][2], false);
#pragma unroll
                    for (int i = 0; i < TM_; ++i)
                        cur_acc[i][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, b23[1], true, rx[cur][i], cur_acc[i][3], false);
                    if constexpr (W128) __builtin_amdgcn_sched_barrier(0);
                    else if (!(kk == 3 && do_fold)) __builtin_amdgcn_sched_barrier(0);
                    if (kk + 2 < NK) xload_rel(cur, rel * RB + (kk + 2) * KK);
                    else if (has_next) xload_rel(cur, (rel + 1) * RB + (kk - 2) * KK);
                    if (kk == WF_KK && has_w2) wfetch_w(rel + 2);
                    if constexpr (W128) {
                        if (kk == 3 && !do_fold && has_w2) wfetch_c_commit((g_abs + 1) & 1, wr_tid);
                    }
                    if (kk == 3 && do_fold) {
                        if constexpr (!W128) {
                            fold_one(2, g_abs, xp0, xp1, ln);
                            fold_one(3, g_abs, xp0, xp1, ln);
                        } else {
#pragma unroll
                            for (int jf = 0; jf < TN_; ++jf) {
                                __builtin_amdgcn_sched_barrier(0);
                                fold_one(jf, g_abs, xp0, xp1, ln);
                            }
                        }
                    }
                }
                if (has_next) lds_sync<Fault>();
            };

            int s = 0;
#pragma nounroll
            for (; s + 4 <= steps - 2; s += 4) {
                run_step(0, s + 0, 0, (s >> 1) + 0, 1, false, true, true, lane, tid);
                run_step(1, s + 1, 1, (s >> 1) + 0, 1, true, true, true, lane, tid);
                run_step(2, s + 2, 0, (s >> 1) + 1, 2, false, true, true, lane, tid);
                run_step(3, s + 3, 1, (s >> 1) + 1, 2, true, true, true, lane, tid);
                xrow[0] += 4 * RB;
                xrow[1] += 4 * RB;
                wptr += 2304;
                if constexpr (W128) cptr_f += 2LL * c_stride;
            }
            // Re-materialize lane/tid from hardware mbcnt + SGPR wave so zero prologue tid/lane VGPRs cross the main loop.
            int t_lane = static_cast<int>(__builtin_amdgcn_mbcnt_lo(-1u, 0u));
            asm("" : "+v"(t_lane));
            const int t_tid = wave * 32 + t_lane;
#pragma nounroll
            for (int t = 0; s + t < steps; ++t) {
                const int st = s + t;
                const int rg_next = W128 ? ((t + 2) >> 1) : 0;
                run_step(t, st, st & 1, st >> 1, rg_next, (st & 1) != 0, st + 1 < steps, st + 2 < steps, t_lane, t_tid);
            }
        }
    }

    int ep_lane = static_cast<int>(__builtin_amdgcn_mbcnt_lo(-1u, 0u));
    asm("" : "+v"(ep_lane));
    const int col_hi8 = 8 * (ep_lane >> 4);
    if constexpr (PAIR) {
        uint16_t* y = static_cast<uint16_t*>(a.seg[0].y);
        constexpr int HTN = TN_ / 2;
#pragma unroll
        for (int i = 0; i < TM_; ++i) {
            const int row = r_base + 16 * i + (ep_lane & 15);
            if (row >= a.m) continue;
            uint16_t* yr = y + static_cast<long long>(row) * a.seg[0].ldy;
#pragma unroll
            for (int j = 0; j < HTN; ++j) {
                const int f0 = n0 / 2 + wn * (HTN * 16) + 16 * j + col_hi8;
                u32x4 pack;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float fg0 = W128 ? a.seg[0].s2 : (a.seg[0].s2 * a.seg[0].c[f0 + 2 * e]);
                    const float fu0 = W128 ? a.seg[1].s2 : (a.seg[1].s2 * a.seg[1].c[f0 + 2 * e]);
                    const float fg1 = W128 ? a.seg[0].s2 : (a.seg[0].s2 * a.seg[0].c[f0 + 2 * e + 1]);
                    const float fu1 = W128 ? a.seg[1].s2 : (a.seg[1].s2 * a.seg[1].c[f0 + 2 * e + 1]);
                    float g0 = acc[i][j][2 * e] * fg0, u0 = acc[i][j + HTN][2 * e] * fu0;
                    float g1 = acc[i][j][2 * e + 1] * fg1, u1 = acc[i][j + HTN][2 * e + 1] * fu1;
                    if constexpr (Fault::round_gu) {
                        g0 = bf2f(f2bf(g0)), u0 = bf2f(f2bf(u0));
                        g1 = bf2f(f2bf(g1)), u1 = bf2f(f2bf(u1));
                    }
                    const uint16_t b0 = f2bf(bf2f(f2bf(silu_fast(g0))) * u0);
                    const uint16_t b1 = f2bf(bf2f(f2bf(silu_fast(g1))) * u1);
                    pack[e] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
                }
                *reinterpret_cast<u32x4*>(yr + f0) = pack;
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < TM_; ++i) {
            const int row = r_base + 16 * i + (ep_lane & 15);
            if (row >= a.m) continue;
            if (a.y_f32) {
                float* yr = static_cast<float*>(sg.y) + static_cast<long long>(row) * sg.ldy;
#pragma unroll
                for (int j = 0; j < TN_; ++j) {
                    const int col0 = n0 - sg.n0 + wn * (TN_ * 16) + 16 * j + col_hi8;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        float v = acc[i][j][e] * (W128 ? sg.s2 : (sg.s2 * sg.c[col0 + e]));
                        if constexpr (!Fault::keep_nan) v = v == v ? v : 0.0f;
                        yr[col0 + e] = v;
                    }
                }
            } else {
                uint16_t* yr = static_cast<uint16_t*>(sg.y) + static_cast<long long>(row) * sg.ldy;
#pragma unroll
                for (int j = 0; j < TN_; ++j) {
                    const int col0 = n0 - sg.n0 + wn * (TN_ * 16) + 16 * j + col_hi8;
                    u32x4 pack;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        float v0 = acc[i][j][2 * e] * (W128 ? sg.s2 : (sg.s2 * sg.c[col0 + 2 * e]));
                        float v1 = acc[i][j][2 * e + 1] * (W128 ? sg.s2 : (sg.s2 * sg.c[col0 + 2 * e + 1]));
                        if constexpr (!Fault::keep_nan) {
                            v0 = v0 == v0 ? v0 : 0.0f;
                            v1 = v1 == v1 ? v1 : 0.0f;
                        }
                        const uint16_t b0 = f2bf(v0);
                        const uint16_t b1 = f2bf(v1);
                        pack[e] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
                    }
                    *reinterpret_cast<u32x4*>(yr + col0) = pack;
                }
            }
        }
    }
}

// W4A8 INT8 per-column arm (!W128): 512 x 128 on 32 waves (16x2, 1024 threads, BM=512, BN=128, TM=2, TN=4),
// 16 KiB LDS, <=192 VGPRs, 0 spills. Each thread loads one uint32_t (8 NVFP4 nibbles) and one scale byte, halving
// weight-fetch, dequant VALU, and LDS-store work per wave while preserving exact W4A8 INT8 arithmetic.
template <bool PAIR, bool REC, class Fault>
__device__ __forceinline__ void gemm_i8_m512_body(const Args& a, u32x2 (*ws)[NK * 8 * 32]) {
    constexpr int TM_ = 2, TN_ = 4, BM = 512, RB = 64, KK = 16;
    constexpr float kRnd = 12582912.f;

    int bx, by;
    if constexpr (PAIR) {
        band<4>(bx, by);
    } else {
        band<1>(bx, by);
    }
    const int m0 = by * BM, n0 = bx * BN;
    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave >> 1, wn = wave & 1;
    const int K = a.k;

    int si = 0;
    if constexpr (!PAIR) {
#pragma unroll
        for (int q = 1; q < 4; ++q)
            if (q < a.nseg && n0 >= a.seg[q].n0) si = q;
        si = __builtin_amdgcn_readfirstlane(si);
    }
    const Seg sg = (si == 0) ? a.seg[0] : (si == 1) ? a.seg[1] : (si == 2) ? a.seg[2] : a.seg[3];

    const int c = (wave & 3) * 32 + lane;
    const int hk = (wave >> 2) & 1;
    const int part = (wave >> 3) & 1;
    const int hi_k = wave >> 4;
    const int pseg = PAIR ? ((wave >> 1) & 1) : 0;
    const Seg* wp = PAIR ? (pseg == 0 ? &a.seg[0] : &a.seg[1]) : &sg;
    const int wcol = PAIR ? (n0 / 2 + ((wave & 1) * 32 + lane)) : (n0 - sg.n0 + c);
    const float cfold = 1.0f / wp->c[wcol];
    const int w_lds = (2 * hk + part) * 256 + ((c >> 4) * 32) + (lane & 15) + 16 * hi_k;

    auto nb_of = [&](int j) -> int {
        if constexpr (PAIR) return (j & 1) + wn * 2 + (j >= 2 ? 4 : 0);
        else return wn * TN_ + j;
    };

    const int r_base = m0 + wm * (TM_ * 16);
    const uint8_t* xrow[TM_];
#pragma unroll
    for (int i = 0; i < TM_; ++i) {
        const int r = r_base + 16 * i + (lane & 15);
        xrow[i] = a.x + static_cast<long long>(r < a.m ? r : a.m - 1) * a.ldx + (KK / 2) * (lane >> 4);
    }

    f32x8 acc[TM_][TN_];
    i32x8 cur_acc[TM_][TN_];
#pragma unroll
    for (int i = 0; i < TM_; ++i)
#pragma unroll
        for (int j = 0; j < TN_; ++j) {
            acc[i][j] = f32x8{};
            cur_acc[i][j] = make_rnd_i32x8();
        }

    const int steps = Fault::full_tail ? K / KS : K / KS - 2;
    if (steps > 0) {
        auto fold_one = [&](int j, float xp0, float xp1) {
            const float xps[2] = {xp0, xp1};
#pragma unroll
            for (int i = 0; i < TM_; ++i) {
                const f32x8 cf = __builtin_bit_cast(f32x8, cur_acc[i][j]) - kRnd;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    acc[i][j][e] = fmaf(cf[e], xps[i], acc[i][j][e]);
                    if constexpr (!Fault::fp32_sums) acc[i][j][e] = bf2f(f2bf(acc[i][j][e]));
                }
                cur_acc[i][j] = make_rnd_i32x8();
            }
        };

        if constexpr (!REC) {
            const uint8_t* wb = wp->w + static_cast<long long>(wcol) * (K / 2) + hk * 16 + 8 * part + 4 * hi_k;
            const uint8_t* sb = wp->s + static_cast<long long>(wcol) * (K / 16) + hk * 2 + part;
#pragma nounroll
            for (int step = 0; step < steps; ++step) {
                const uint32_t rw = *reinterpret_cast<const uint32_t*>(wb + static_cast<long long>(step) * 32);
                const uint32_t rs_b = *(sb + static_cast<long long>(step) * 4);
                ws[0][w_lds] = dq8_i8_fast<false>(rw, e4m3f(rs_b) * cfold);
                lds_sync<Fault>();
                for (int kk = 0; kk < NK; ++kk) {
#pragma unroll
                    for (int j = 0; j < TN_; ++j) {
                        const i32x2 bv0 = __builtin_bit_cast(i32x2, ws[0][kk * 256 + nb_of(j) * 32 + lane]);
#pragma unroll
                        for (int i = 0; i < TM_; ++i) {
                            const i32x2 rx0 = *reinterpret_cast<const i32x2*>(xrow[i] + step * RB + kk * KK);
                            cur_acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, bv0, true, rx0, cur_acc[i][j], false);
                        }
                    }
                }
                if ((step & 1) != 0) {
                    __builtin_amdgcn_sched_barrier(0);
                    const float* gp = a.xsc + static_cast<long long>(step >> 1) * a.m;
                    const float xp0 = gp[min(r_base + (lane & 15), a.m - 1)];
                    const float xp1 = gp[min(r_base + 16 + (lane & 15), a.m - 1)];
#pragma unroll
                    for (int j = 0; j < TN_; ++j) {
                        fold_one(j, xp0, xp1);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
                lds_sync<Fault>();
            }
        } else {
            const int sdelta = 2048 - (lane & 15) * 8 - hk * 510;
            const uint8_t* const wbase = wp->w;
            const uint32_t woff = static_cast<uint32_t>(
                static_cast<long long>(wcol >> 4) * (K / 256) * 2304 + (lane & 15) * 16 + hk * 512);
            uint32_t woff_w = woff + static_cast<uint32_t>(8 * part + 4 * hi_k);
            uint32_t woff_s = woff + static_cast<uint32_t>(sdelta + part);
            const uint8_t* const xbase = a.x;
            uint32_t xoff[TM_];
#pragma unroll
            for (int i = 0; i < TM_; ++i) {
                const int r = r_base + 16 * i + (lane & 15);
                xoff[i] = static_cast<uint32_t>(static_cast<long long>(r < a.m ? r : a.m - 1) * a.ldx + (KK / 2) * (lane >> 4));
            }
            uint32_t rw = 0, rs_b = 0;
            auto wfetch_w = [&](int rel) {
                const uint32_t rb = static_cast<uint32_t>(rel >> 2) * 2304u;
                const int sub = rel & 3;
                const uint32_t wo = (sub == 0) ? 0u : (sub == 1) ? 1024u : (sub == 2) ? 256u : 1280u;
                const uint32_t so = (sub == 0) ? 0u : (sub == 1) ? 4u : (sub == 2) ? 128u : 132u;
                rw = *reinterpret_cast<const uint32_t*>((wbase + (rb + wo)) + woff_w);
                rs_b = *((wbase + (rb + so)) + woff_s);
            };
            auto prep_scale = [&]() -> float { return e4m3f(rs_b) * cfold; };

            wfetch_w(0);
            ws[0][w_lds] = dq8_i8_fast<true>(rw, prep_scale());
            lds_sync<Fault>();
            if (1 < steps) wfetch_w(1);

            i32x2 rx[2][TM_];
            auto xload_rel = [&](int slot, uint32_t byte_off) {
#pragma unroll
                for (int i = 0; i < TM_; ++i) rx[slot][i] = *reinterpret_cast<const i32x2*>((xbase + byte_off) + xoff[i]);
            };
            xload_rel(0, 0);
            xload_rel(1, KK);

            auto run_step = [&](int rel, int buf, int g_abs, bool do_fold, bool has_next, bool has_w2, int ln) {
                float xp0 = 0.f, xp1 = 0.f;
                i32x2 b01[2], b23[2];
                b01[0] = __builtin_bit_cast(i32x2, ws[buf][nb_of(0) * 32 + ln]);
                b01[1] = __builtin_bit_cast(i32x2, ws[buf][nb_of(1) * 32 + ln]);
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    const int cur = kk & 1;
                    if (kk == 0 && do_fold) {
                        const float* gp = a.xsc + static_cast<long long>(g_abs) * a.m;
                        xp0 = gp[min(r_base + (ln & 15), a.m - 1)];
                        xp1 = gp[min(r_base + 16 + (ln & 15), a.m - 1)];
                    }
                    b23[0] = __builtin_bit_cast(i32x2, ws[buf][kk * 256 + nb_of(2) * 32 + ln]);
                    b23[1] = __builtin_bit_cast(i32x2, ws[buf][kk * 256 + nb_of(3) * 32 + ln]);
                    if (kk == 0 && has_next) ws[buf ^ 1][w_lds] = dq8_i8_fast<true>(rw, prep_scale());
#pragma unroll
                    for (int i = 0; i < TM_; ++i)
                        cur_acc[i][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, b01[0], true, rx[cur][i], cur_acc[i][0], false);
#pragma unroll
                    for (int i = 0; i < TM_; ++i)
                        cur_acc[i][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, b01[1], true, rx[cur][i], cur_acc[i][1], false);
                    if (kk + 1 < NK) {
                        b01[0] = __builtin_bit_cast(i32x2, ws[buf][(kk + 1) * 256 + nb_of(0) * 32 + ln]);
                        b01[1] = __builtin_bit_cast(i32x2, ws[buf][(kk + 1) * 256 + nb_of(1) * 32 + ln]);
                    }
                    if (kk == 3 && do_fold) {
                        fold_one(0, xp0, xp1);
                        fold_one(1, xp0, xp1);
                    }
#pragma unroll
                    for (int i = 0; i < TM_; ++i)
                        cur_acc[i][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, b23[0], true, rx[cur][i], cur_acc[i][2], false);
#pragma unroll
                    for (int i = 0; i < TM_; ++i)
                        cur_acc[i][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, b23[1], true, rx[cur][i], cur_acc[i][3], false);
                    if (!(kk == 3 && do_fold)) __builtin_amdgcn_sched_barrier(0);
                    if (kk + 2 < NK) xload_rel(cur, static_cast<uint32_t>(rel * RB + (kk + 2) * KK));
                    else if (has_next) xload_rel(cur, static_cast<uint32_t>((rel + 1) * RB + (kk - 2) * KK));
                    if (kk == 0 && has_w2) wfetch_w(rel + 2);
                    if (kk == 3 && do_fold) {
                        fold_one(2, xp0, xp1);
                        fold_one(3, xp0, xp1);
                    }
                }
                if (has_next) lds_sync<Fault>();
            };

            int s = 0;
#pragma nounroll
            for (; s + 4 <= steps - 2; s += 4) {
                run_step(0, 0, (s >> 1) + 0, false, true, true, lane);
                run_step(1, 1, (s >> 1) + 0, true, true, true, lane);
                run_step(2, 0, (s >> 1) + 1, false, true, true, lane);
                run_step(3, 1, (s >> 1) + 1, true, true, true, lane);
                xoff[0] += 4 * RB;
                xoff[1] += 4 * RB;
                woff_w += 2304u;
                woff_s += 2304u;
            }
            int t_lane = static_cast<int>(__builtin_amdgcn_mbcnt_lo(-1u, 0u));
            asm("" : "+v"(t_lane));
#pragma nounroll
            for (int t = 0; s + t < steps; ++t) {
                const int st = s + t;
                run_step(t, st & 1, st >> 1, (st & 1) != 0, st + 1 < steps, st + 2 < steps, t_lane);
            }
        }
    }

    int ep_lane = static_cast<int>(__builtin_amdgcn_mbcnt_lo(-1u, 0u));
    asm("" : "+v"(ep_lane));
    const int col_hi8 = 8 * (ep_lane >> 4);
    if constexpr (PAIR) {
        uint16_t* y = static_cast<uint16_t*>(a.seg[0].y);
        constexpr int HTN = TN_ / 2;
#pragma unroll
        for (int i = 0; i < TM_; ++i) {
            const int row = r_base + 16 * i + (ep_lane & 15);
            if (row >= a.m) continue;
            uint16_t* yr = y + static_cast<long long>(row) * a.seg[0].ldy;
#pragma unroll
            for (int j = 0; j < HTN; ++j) {
                const int f0 = n0 / 2 + wn * (HTN * 16) + 16 * j + col_hi8;
                u32x4 pack;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float fg0 = a.seg[0].s2 * a.seg[0].c[f0 + 2 * e];
                    const float fu0 = a.seg[1].s2 * a.seg[1].c[f0 + 2 * e];
                    const float fg1 = a.seg[0].s2 * a.seg[0].c[f0 + 2 * e + 1];
                    const float fu1 = a.seg[1].s2 * a.seg[1].c[f0 + 2 * e + 1];
                    float g0 = acc[i][j][2 * e] * fg0, u0 = acc[i][j + HTN][2 * e] * fu0;
                    float g1 = acc[i][j][2 * e + 1] * fg1, u1 = acc[i][j + HTN][2 * e + 1] * fu1;
                    if constexpr (Fault::round_gu) {
                        g0 = bf2f(f2bf(g0)), u0 = bf2f(f2bf(u0));
                        g1 = bf2f(f2bf(g1)), u1 = bf2f(f2bf(u1));
                    }
                    const uint16_t b0 = f2bf(bf2f(f2bf(silu_fast(g0))) * u0);
                    const uint16_t b1 = f2bf(bf2f(f2bf(silu_fast(g1))) * u1);
                    pack[e] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
                }
                *reinterpret_cast<u32x4*>(yr + f0) = pack;
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < TM_; ++i) {
            const int row = r_base + 16 * i + (ep_lane & 15);
            if (row >= a.m) continue;
            if (a.y_f32) {
                float* yr = static_cast<float*>(sg.y) + static_cast<long long>(row) * sg.ldy;
#pragma unroll
                for (int j = 0; j < TN_; ++j) {
                    const int col0 = n0 - sg.n0 + wn * (TN_ * 16) + 16 * j + col_hi8;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        float v = acc[i][j][e] * (sg.s2 * sg.c[col0 + e]);
                        if constexpr (!Fault::keep_nan) v = v == v ? v : 0.0f;
                        yr[col0 + e] = v;
                    }
                }
            } else {
                uint16_t* yr = static_cast<uint16_t*>(sg.y) + static_cast<long long>(row) * sg.ldy;
#pragma unroll
                for (int j = 0; j < TN_; ++j) {
                    const int col0 = n0 - sg.n0 + wn * (TN_ * 16) + 16 * j + col_hi8;
                    u32x4 pack;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        float v0 = acc[i][j][2 * e] * (sg.s2 * sg.c[col0 + 2 * e]);
                        float v1 = acc[i][j][2 * e + 1] * (sg.s2 * sg.c[col0 + 2 * e + 1]);
                        if constexpr (!Fault::keep_nan) {
                            v0 = v0 == v0 ? v0 : 0.0f;
                            v1 = v1 == v1 ? v1 : 0.0f;
                        }
                        const uint16_t b0 = f2bf(v0);
                        const uint16_t b1 = f2bf(v1);
                        pack[e] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
                    }
                    *reinterpret_cast<u32x4*>(yr + col0) = pack;
                }
            }
        }
    }
}

template <bool PAIR, bool W128 = false, class Fault = Exact>
__device__ __forceinline__ void gemm_i8(const Args& a) {
    __shared__ __attribute__((aligned(16))) u32x2 ws[2][NK * 8 * 32];
    if constexpr (W128) {
        __shared__ __attribute__((aligned(16))) float cs_f[2][512];
        if (a.rec) gemm_i8_body<PAIR, true, true, Fault>(a, ws, cs_f);
        else gemm_i8_body<PAIR, false, true, Fault>(a, ws, cs_f);
    } else {
        if (a.rec) gemm_i8_m512_body<PAIR, true, Fault>(a, ws);
        else gemm_i8_m512_body<PAIR, false, Fault>(a, ws);
    }
}

__device__ __forceinline__ uint32_t pack_i8_4(float f0, float f1, float f2, float f3, float inv) {
    constexpr float kRnd = 12582912.f;
    const float c0 = fminf(127.f, fmaxf(-127.f, f0 * inv));
    const float c1 = fminf(127.f, fmaxf(-127.f, f1 * inv));
    const float c2 = fminf(127.f, fmaxf(-127.f, f2 * inv));
    const float c3 = fminf(127.f, fmaxf(-127.f, f3 * inv));
    const uint32_t q0 = __float_as_uint(c0 + kRnd);
    const uint32_t q1 = __float_as_uint(c1 + kRnd);
    const uint32_t q2 = __float_as_uint(c2 + kRnd);
    const uint32_t q3 = __float_as_uint(c3 + kRnd);
    const uint32_t lo = __builtin_amdgcn_perm(q1, q0, 0x00000400u);
    const uint32_t hi = __builtin_amdgcn_perm(q3, q2, 0x00000400u);
    return __builtin_amdgcn_perm(hi, lo, 0x05040100u);
}

// Per-group (G=128) symmetric int8 activation quantization: q (m, k) int8, xsc_t (k/128, m) fp32 scales.
// One 512-thread block a row; k a multiple of 128, ldx a multiple of 8. Non-finite inputs propagate through xsc_t.
__device__ __forceinline__ void quant_i8_128(const uint16_t* __restrict__ x, int ldx, int m, int k,
                                             uint8_t* __restrict__ q, float* __restrict__ xsc_t) {
    constexpr int TPG = 16;  // 128 / 8 elements per thread
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const u32x4* xv = reinterpret_cast<const u32x4*>(x + static_cast<long long>(r) * ldx);
    uint2* qv = reinterpret_cast<uint2*>(q + static_cast<long long>(r) * k);
    const int k8 = k >> 3;
    for (int i = tid; i < k8; i += 512) {
        const u32x4 w = xv[i];
        float f[8];
        float am = 0.f;
        uint32_t bad = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a0 = bf2f(w[j] & 0xffffu);
            const float a1 = bf2f(w[j] >> 16);
            f[2 * j] = a0;
            f[2 * j + 1] = a1;
            bad |= static_cast<uint32_t>(a0 != a0) | static_cast<uint32_t>(a1 != a1);
            am = fmaxf(am, fmaxf(fabsf(a0), fabsf(a1)));
        }
#pragma unroll
        for (int o = TPG / 2; o > 0; o >>= 1) {
            am = fmaxf(am, __shfl_xor(am, o, TPG));
            bad |= __shfl_xor(bad, o, TPG);
        }
        const int gidx = i >> 4;
        const bool fin = (bad == 0) && isfinite(am);
        const float sc = bad ? __uint_as_float(0x7fc00000u) : (am > 0.f ? am * (1.f / 127.f) : 1.f);
        const float inv = (fin && am > 0.f) ? (127.f / am) : 0.f;
        if ((lane & (TPG - 1)) == 0) xsc_t[static_cast<long long>(gidx) * m + r] = sc;
        uint32_t b0 = 0, b1 = 0;
        if (fin && am > 0.f) {
            b0 = pack_i8_4(f[0], f[1], f[2], f[3], inv);
            b1 = pack_i8_4(f[4], f[5], f[6], f[7], inv);
        }
        qv[i] = uint2{b0, b1};
    }
}

// Fused FP8 SwiGLU + G=128 symmetric INT8 quantization: 512 rows x 128 features (256 weight columns = 1 G=128 group)
// on 32 waves (16x2, 1024 threads, TM=2, TN=8), band<8>, 32 KiB LDS, <=192 VGPRs, 0 spills, single shared epilogue.
// Each thread loads u32x2 (1 scale group), matching 8 waves/SIMD occupancy across a full WGP while halving weight traffic.
// Bit-exact with tf_mg_pre_swiglu_fp8_tall followed by tf_mg_pre_quant_i8_128: seg[0].y = q_out (m, half) int8,
// seg[1].y = xsc_t (half/128, m) fp32.
template <class Fault = Exact>
__device__ __forceinline__ void swiglu_fp8_q128(const Args& a) {
    __shared__ __attribute__((aligned(16))) u32x2 ws[2][NK * 16 * 32];
    constexpr int TM_ = 2, TN_ = 8, BM = 512, RB = 64, KK = 16;

    int bx, by;
    band<8>(bx, by);
    const int m0 = by * BM, f_blk = bx * 128;
    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave >> 1, wn = wave & 1;
    const int K = a.k;

    const int part = wave >> 4;
    const int hk = (wave >> 3) & 1;
    const int w_in = wave & 7;
    const int c = w_in * 32 + lane;
    const int pseg = (w_in >> 1) & 1, half128 = w_in >> 2;
    const Seg* wp = (pseg == 0) ? &a.seg[0] : &a.seg[1];
    const int wcol = f_blk + half128 * 64 + (w_in & 1) * 32 + lane;
    const float cfold = 1.0f / wp->c[wcol];
    const int w_lds0 = (2 * hk + part) * 512 + ((c >> 4) * 32) + (lane & 15);

    const int r_base = m0 + wm * 32;
    const uint8_t* const xbase = a.x;
    uint32_t xoff[TM_];
#pragma unroll
    for (int i = 0; i < TM_; ++i) {
        const int r = min(r_base + 16 * i + (lane & 15), a.m - 1);
        xoff[i] = static_cast<uint32_t>(static_cast<long long>(r) * a.ldx + (KK / 2) * (lane >> 4));
    }

    f32x8 acc[TM_][TN_];
#pragma unroll
    for (int i = 0; i < TM_; ++i)
#pragma unroll
        for (int j = 0; j < TN_; ++j) acc[i][j] = f32x8{};

    auto round_acc = [&]() {
        if constexpr (!Fault::fp32_sums) {
#pragma unroll
            for (int i = 0; i < TM_; ++i)
#pragma unroll
                for (int j = 0; j < TN_; ++j)
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[i][j][e] = bf2f(f2bf(acc[i][j][e]));
        }
    };

    const int wn_off = wn * 8;
    const int steps = Fault::full_tail ? K / KS : K / KS - 1;
    if (steps > 0) {
        if (!a.rec) {
            const uint8_t* wb = wp->w + static_cast<long long>(wcol) * (K / 2) + hk * 16 + 8 * part;
            const uint8_t* sb = wp->s + static_cast<long long>(wcol) * (K / 16) + hk * 2;
#pragma nounroll
            for (int step = 0; step < steps; ++step) {
                const u32x2 t = *reinterpret_cast<const u32x2*>(wb + static_cast<long long>(step) * 32);
                const uint32_t rs = *reinterpret_cast<const uint16_t*>(sb + static_cast<long long>(step) * 4);
                const float s0 = e4m3f((rs >> (8 * part)) & 0xffu) * cfold;
                ws[0][w_lds0] = dq8_fp8_asm<false>(t[0], s0);
                ws[0][w_lds0 + 16] = dq8_fp8_asm<false>(t[1], s0);
                lds_sync<Fault>();
#pragma nounroll
                for (int kk = 0; kk < NK; ++kk) {
                    const i32x2 rx0 = *reinterpret_cast<const i32x2*>(xbase + xoff[0] + static_cast<uint32_t>(step * RB + kk * KK));
                    const i32x2 rx1 = *reinterpret_cast<const i32x2*>(xbase + xoff[1] + static_cast<uint32_t>(step * RB + kk * KK));
#pragma unroll
                    for (int j = 0; j < TN_; ++j) {
                        const i32x2 bv = __builtin_bit_cast(i32x2, ws[0][kk * 512 + (wn_off + j) * 32 + lane]);
                        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(bv, rx0, acc[0][j]);
                        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(bv, rx1, acc[1][j]);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
                round_acc();
                lds_sync<Fault>();
            }
        } else {
            const int sdelta = 2048 - (lane & 15) * 8 - hk * 510;
            const uint8_t* const wbase = wp->w;
            const uint32_t woff = static_cast<uint32_t>(
                static_cast<long long>(wcol >> 4) * (K / 256) * 2304 + (lane & 15) * 16 + hk * 512);
            uint32_t woff_w = woff + static_cast<uint32_t>(8 * part);
            uint32_t woff_s = woff + static_cast<uint32_t>(sdelta);
            uint32_t rw0 = 0, rw1 = 0, rs_lo = 0;
            auto wfetch_w = [&](int rel) {
                const uint32_t rb = static_cast<uint32_t>(rel >> 2) * 2304u;
                const int sub = rel & 3;
                const uint32_t wo = (sub == 0) ? 0u : (sub == 1) ? 1024u : (sub == 2) ? 256u : 1280u;
                const uint32_t so = (sub == 0) ? 0u : (sub == 1) ? 4u : (sub == 2) ? 128u : 132u;
                const u32x2 t = *reinterpret_cast<const u32x2*>((wbase + (rb + wo)) + woff_w);
                rw0 = t[0];
                rw1 = t[1];
                rs_lo = *reinterpret_cast<const uint16_t*>((wbase + (rb + so)) + woff_s);
            };
            auto prep_scale = [&]() -> float { return e4m3f((rs_lo >> (8 * part)) & 0xffu) * cfold; };

            wfetch_w(0);
            {
                const float s0 = prep_scale();
                ws[0][w_lds0] = dq8_fp8_asm<true>(rw0, s0);
                ws[0][w_lds0 + 16] = dq8_fp8_asm<true>(rw1, s0);
            }
            lds_sync<Fault>();
            if (1 < steps) wfetch_w(1);

            i32x2 rx[2][TM_];
            auto xload_rel = [&](int slot, uint32_t byte_off) {
#pragma unroll
                for (int i = 0; i < TM_; ++i)
                    rx[slot][i] = *reinterpret_cast<const i32x2*>((xbase + byte_off) + xoff[i]);
            };
            xload_rel(0, 0);
            xload_rel(1, KK);

            auto run_step = [&](int rel, int buf, bool has_next, bool has_w2, int ln) {
                float s0 = 0.f;
                i32x2 b01[2], b23[2];
                b01[0] = __builtin_bit_cast(i32x2, ws[buf][(wn_off + 0) * 32 + ln]);
                b01[1] = __builtin_bit_cast(i32x2, ws[buf][(wn_off + 1) * 32 + ln]);
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    const int cur = kk & 1;
                    if (kk == 0 && has_next) s0 = prep_scale();
#pragma unroll
                    for (int jb = 0; jb < TN_; jb += 2) {
                        const bool use01 = ((jb >> 1) & 1) == 0;
                        i32x2* cur_b = use01 ? b01 : b23;
                        i32x2* nxt_b = use01 ? b23 : b01;
                        if (has_next) {
                            if (kk == 0 && jb == 0) {
                                ws[buf ^ 1][w_lds0] = dq8_fp8_asm<true>(rw0, s0);
                                __builtin_amdgcn_sched_barrier(0);
                            } else if (kk == 1 && jb == 0) {
                                ws[buf ^ 1][w_lds0 + 16] = dq8_fp8_asm<true>(rw1, s0);
                                __builtin_amdgcn_sched_barrier(0);
                            }
                        }
                        if (jb + 2 < TN_) {
                            nxt_b[0] = __builtin_bit_cast(i32x2, ws[buf][kk * 512 + (wn_off + jb + 2) * 32 + ln]);
                            nxt_b[1] = __builtin_bit_cast(i32x2, ws[buf][kk * 512 + (wn_off + jb + 3) * 32 + ln]);
                        } else if (kk + 1 < NK) {
                            nxt_b[0] = __builtin_bit_cast(i32x2, ws[buf][(kk + 1) * 512 + wn_off * 32 + ln]);
                            nxt_b[1] = __builtin_bit_cast(i32x2, ws[buf][(kk + 1) * 512 + (wn_off + 1) * 32 + ln]);
                        }
#pragma unroll
                        for (int i = 0; i < TM_; ++i) {
                            acc[i][jb] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(cur_b[0], rx[cur][i], acc[i][jb]);
                            acc[i][jb + 1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(cur_b[1], rx[cur][i], acc[i][jb + 1]);
                        }
                        __builtin_amdgcn_sched_group_barrier(0x100, 1, 0);
                        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    if (kk + 2 < NK) xload_rel(cur, static_cast<uint32_t>(rel * RB + (kk + 2) * KK));
                    else if (has_next) xload_rel(cur, static_cast<uint32_t>((rel + 1) * RB + (kk - 2) * KK));
                    if (kk == 1 && has_w2) wfetch_w(rel + 2);
                }
                round_acc();
                if (has_next) lds_sync<Fault>();
            };

            int s = 0;
#pragma nounroll
            for (; s + 4 <= steps - 2; s += 4) {
                run_step(0, 0, true, true, lane);
                run_step(1, 1, true, true, lane);
                run_step(2, 0, true, true, lane);
                run_step(3, 1, true, true, lane);
                xoff[0] += 4 * RB;
                xoff[1] += 4 * RB;
                woff_w += 2304u;
                woff_s += 2304u;
            }
            int t_lane = static_cast<int>(__builtin_amdgcn_mbcnt_lo(-1u, 0u));
            asm("" : "+v"(t_lane));
#pragma nounroll
            for (int t = 0; s + t < steps; ++t) {
                const int st = s + t;
                run_step(t, st & 1, st + 1 < steps, st + 2 < steps, t_lane);
            }
        }
    }

    lds_sync<Fault>();
    float* smax = reinterpret_cast<float*>(ws);
    uint32_t* sbad = reinterpret_cast<uint32_t*>(smax + 1024);
    int ep_lane = static_cast<int>(__builtin_amdgcn_mbcnt_lo(-1u, 0u));
    asm("" : "+v"(ep_lane));
    const int r16 = ep_lane & 15, hi = ep_lane >> 4, col_hi8 = 8 * hi, f_wn = f_blk + wn * 64;
#pragma unroll
    for (int i = 0; i < TM_; ++i) {
        const int row = r_base + 16 * i + r16;
        const float xr = (row < a.m) ? a.xsc[row] : 0.f;
        float am = 0.f;
        uint32_t bad = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int f0 = f_wn + 16 * j + col_hi8;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float g = (acc[i][j][e] * (a.seg[0].s2 * a.seg[0].c[f0 + e])) * xr;
                float u = (acc[i][j + 4][e] * (a.seg[1].s2 * a.seg[1].c[f0 + e])) * xr;
                if constexpr (Fault::round_gu) {
                    g = bf2f(f2bf(g));
                    u = bf2f(f2bf(u));
                }
                const float v = bf2f(f2bf(bf2f(f2bf(silu_fast(g))) * u));
                acc[i][j][e] = v;
                bad |= static_cast<uint32_t>(v != v);
                am = fmaxf(am, fabsf(v));
            }
        }
        am = fmaxf(am, __shfl_xor(am, 16, 32));
        bad |= __shfl_xor(bad, 16, 32);
        if (hi == 0) {
            const int rl = wm * 32 + 16 * i + r16;
            smax[rl * 2 + wn] = am;
            sbad[rl * 2 + wn] = bad;
        }
    }
    lds_sync<Fault>();
    uint8_t* q_out = static_cast<uint8_t*>(a.seg[0].y);
    float* xsc_t = static_cast<float*>(a.seg[1].y);
#pragma unroll
    for (int i = 0; i < TM_; ++i) {
        const int row = r_base + 16 * i + r16;
        if (row >= a.m) continue;
        const int rl = wm * 32 + 16 * i + r16;
        const float am = fmaxf(smax[rl * 2 + 0], smax[rl * 2 + 1]);
        const uint32_t bad = sbad[rl * 2 + 0] | sbad[rl * 2 + 1];
        const bool fin = (bad == 0) && isfinite(am);
        const float sc = bad ? __uint_as_float(0x7fc00000u) : (am > 0.f ? am * (1.f / 127.f) : 1.f);
        const float qinv = (fin && am > 0.f) ? (127.f / am) : 0.f;
        if (wn == 0 && hi == 0) xsc_t[static_cast<long long>(bx) * a.m + row] = sc;
        uint8_t* qr = q_out + static_cast<long long>(row) * a.seg[0].ldy;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int f0 = f_wn + 16 * j + col_hi8;
            uint32_t b0 = 0, b1 = 0;
            if (fin && am > 0.f) {
                b0 = pack_i8_4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3], qinv);
                b1 = pack_i8_4(acc[i][j][4], acc[i][j][5], acc[i][j][6], acc[i][j][7], qinv);
            }
            *reinterpret_cast<uint2*>(qr + f0) = uint2{b0, b1};
        }
    }
}

}  // namespace mg_pre
