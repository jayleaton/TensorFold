#pragma once

// Streaming ONE_LOAD M<=64 DTVB kernels for gfx12 NVFP4 W4A8 with decoupled X/weight loads:
//   - nv4_fp8_pair_ol64<4, 4, 4>: BM=64, BN=128 (4g+4u), 16 waves (512 thr), 32 KiB LDS (mlp_gu M<=24).
//   - nv4_fp8_ol64<8, 4, 4, 2, true>: BM=64, BN=128, 16 waves (512 thr), 32 KiB LDS, BLK256 (mlp_down M=17..32).
//   - nv4_fp8_ol64<8, 4, 4, 2, false>: BM=64, BN=128, 16 waves (512 thr), 32 KiB LDS (shortlist M=17..48).
//   - nv4_fp8_ol64<9, 2, 9, 1, false>: BM=32, BN=144 (61 CTAs), 18 waves (576 thr), 36 KiB LDS (qkvg M=17..32).
// Accumulation order and epilogue math are bit-for-bit identical to nv4_fp8_dtvb.

namespace tf {
namespace rocm {

#if TF_DEVICE_WMMA_GFX12

template <int HALF_TILES, int WM, int WN, int BAND = 4, bool NT = false>
__device__ __forceinline__ void nv4_fp8_pair_ol64(const Nv4Fp8Args& a) {
    constexpr int BN_TILES = HALF_TILES * 2;
    constexpr int BN = BN_TILES * 16;
    constexpr int NK = 8;
    constexpr int SLICE = BN_TILES * 32;
    constexpr int BM = WM * 16;
    static_assert(HALF_TILES == WN && WM * WN * 32 == BN * 4, "exact ONE_LOAD geometry required");

    __shared__ __attribute__((aligned(16))) nv4f_u32x2 ws[2][NK * SLICE];

    int bx, by;
    nv4f_band<BAND>(bx, by);
    const int m0 = __builtin_amdgcn_readfirstlane(by * BM);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave / WN;
    const int wn = wave % WN;
    const int K = a.k;
    const int blocks = K / kNv4Fp8Block;

    const int pc = tid >= (BN * 2) ? 1 : 0;
    const int rem_p = pc ? (tid - BN * 2) : tid;
    const int hk = rem_p >= BN ? 1 : 0;
    const int c = hk ? (rem_p - BN) : rem_p;
    const int half_cols = HALF_TILES * 16;
    const int is_up = c >= half_cols ? 1 : 0;
    const int ch = is_up ? (c - half_cols) : c;
    const int t_load = bx * HALF_TILES + (ch >> 4);
    const bool live_w = t_load < a.tiles;
    const int c_in = ch & 15;
    const long long tile_bytes = static_cast<long long>(blocks) * kNv4Fp8Record;
    const uint8_t* rec = (is_up ? a.mem[1].pack : a.mem[0].pack)
        + static_cast<long long>(live_w ? t_load : 0) * tile_bytes;
    const uint8_t* wptr = rec + c_in * 16 + hk * 256 + pc * 512;
    const int sdelta = 2048 - c_in * 8 - hk * 128 - pc * 512 + pc * 2;
    const float cfold = live_w ? (1.0f / (is_up ? a.mem[1].cfold : a.mem[0].cfold)[t_load * 16 + c_in]) : 0.0f;
    const int w_lds0 = (pc * 4 + 2 * hk) * SLICE + ((c >> 4) * 32) + c_in;

    const int wrow0 = m0 + wm * 16;
    const bool any_live = wrow0 < a.m;

    nv4f_u32x4 rw;
    uint32_t rs = 0;
    auto wfetch_rel = [&](int rel) {
        const int q_base = rel * 2;
        const long long rb = static_cast<long long>(q_base >> 2) * kNv4Fp8Record;
        const int sub = q_base & 3;
        rw = nv4f_wload<NT>(wptr + rb + sub * 512);
        rs = *reinterpret_cast<const uint16_t*>(wptr + rb + sdelta + sub * 2);
    };
    auto stash_pair = [&](int buf, int idx0, int idx1, unsigned w0, unsigned w1, float sc) {
        const Nv4Lut lut = nv4f_make_lut(sc);
        ws[buf][idx0] = nv4f_dq8_lut(w0, lut);
        ws[buf][idx1] = nv4f_dq8_lut(w1, lut);
    };
    auto xoff = [](int rel, int kk) {
        const int q_abs = rel * 2 + (kk >> 2);
        const int k4 = kk & 3;
        return (q_abs >> 2) * 256 + (q_abs & 3) * 32 + (k4 >> 1) * 128 + (k4 & 1) * 16;
    };

    nv4f_f32x8 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    nv4f_f32x8 acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
    const int steps = K / 128;
    if (steps > 0) {
        wfetch_rel(0);
        stash_pair(0, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
        stash_pair(0, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
        nv4f_lds_sync();
        if (1 < steps) wfetch_rel(1);

        if (any_live) {
            const int r = wrow0 + (lane & 15);
            const uint8_t* xrow = a.x + static_cast<long long>(r < a.m ? r : a.m - 1) * K + 8 * (lane >> 4);
            auto run_step = [&](int rel, int buf) {
                nv4f_i32x2 rx[NK];
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    rx[kk] = *reinterpret_cast<const nv4f_i32x2*>(xrow + xoff(rel, kk));
                }
                stash_pair(buf ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
                stash_pair(buf ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
                wfetch_rel(rel + 2);
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    const nv4f_i32x2 b0 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + wn * 32 + lane]);
                    const nv4f_i32x2 b1 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + (HALF_TILES + wn) * 32 + lane]);
                    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[kk], b0, acc0);
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[kk], b1, acc1);
                }
                nv4f_lds_sync();
            };

            int s = 0;
            for (; s + 2 <= steps - 2; s += 2) {
                run_step(0, 0);
                run_step(1, 1);
                xrow += 256;
                wptr += kNv4Fp8Record;
            }
#pragma nounroll
            for (int t = 0; s + t < steps; ++t) {
                const int buf = (s + t) & 1;
                const bool hn = (s + t + 1 < steps);
                const bool hw2 = (s + t + 2 < steps);
                for (int kk = 0; kk < NK; ++kk) {
                    const nv4f_i32x2 rx = *reinterpret_cast<const nv4f_i32x2*>(xrow + xoff(t, kk));
                    const nv4f_i32x2 b0 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + wn * 32 + lane]);
                    const nv4f_i32x2 b1 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + (HALF_TILES + wn) * 32 + lane]);
                    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx, b0, acc0);
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx, b1, acc1);
                }
                if (hn) {
                    stash_pair(buf ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
                    stash_pair(buf ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
                    if (hw2) wfetch_rel(t + 2);
                    nv4f_lds_sync();
                }
            }
        } else {
            int s = 0;
            for (; s + 2 <= steps - 2; s += 2) {
                for (int u = 0; u < 2; ++u) {
                    stash_pair((u & 1) ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
                    stash_pair((u & 1) ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
                    wfetch_rel(u + 2);
                    nv4f_lds_sync();
                }
                wptr += kNv4Fp8Record;
            }
            for (int t = 0; s + t < steps; ++t) {
                if (s + t + 1 < steps) {
                    const int buf = (s + t) & 1;
                    stash_pair(buf ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
                    stash_pair(buf ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
                    if (s + t + 2 < steps) wfetch_rel(t + 2);
                    nv4f_lds_sync();
                }
            }
            return;
        }
    }

    if (!any_live) return;
    const int t_out = bx * HALF_TILES + wn;
    if (t_out >= a.tiles) return;
    const int c16 = lane & 15;
    const int f = t_out * 16 + c16;
    const float fg = a.mem[0].cfold[f] * a.mem[0].global;
    const float fu = a.mem[1].cfold[f] * a.mem[1].global;
    uint16_t* out = static_cast<uint16_t*>(a.mem[0].out);
    const int ldo = a.mem[0].ldo;
    const int rbase = wrow0 + 8 * (lane >> 4);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int row = rbase + e;
        if (row >= a.m) continue;
        const float xr = a.xsc[row];
        const float gt = acc0[e] * xr * fg;
        const float up = acc1[e] * xr * fu;
        out[static_cast<long long>(row) * ldo + f] = nv4f_bf16_bits(gt / (1.0f + __expf(-gt)) * up);
    }
}

template <int BN_TILES, int WM, int WN, int TN, bool BLK256, int BAND = 4, bool NT = false>
__device__ __forceinline__ void nv4_fp8_ol64(const Nv4Fp8Args& a) {
    constexpr int BN = BN_TILES * 16;
    constexpr int NK = 8;
    constexpr int SLICE = BN_TILES * 32;
    constexpr int BM = WM * 16;
    static_assert(WN * TN == BN_TILES && WM * WN * 32 == BN * 4, "exact ONE_LOAD geometry required");

    __shared__ __attribute__((aligned(16))) nv4f_u32x2 ws[2][NK * SLICE];

    int bx, by;
    nv4f_band<BAND>(bx, by);
    const int m0 = __builtin_amdgcn_readfirstlane(by * BM);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave / WN;
    const int wn = wave % WN;
    const int K = a.k;

    const int pc = tid >= (BN * 2) ? 1 : 0;
    const int rem_p = pc ? (tid - BN * 2) : tid;
    const int hk = rem_p >= BN ? 1 : 0;
    const int c = hk ? (rem_p - BN) : rem_p;
    const int t_load = bx * BN_TILES + (c >> 4);
    const bool live_w = t_load < a.tiles;
    const Nv4Fp8Tile wt = nv4f_tile(a, live_w ? t_load : 0);
    const int c_in = c & 15;
    const uint8_t* wptr = wt.rec + c_in * 16 + hk * 256 + pc * 512;
    const int sdelta = 2048 - c_in * 8 - hk * 128 - pc * 512 + pc * 2;
    const float cfold = live_w ? (1.0f / wt.cfold[c_in]) : 0.0f;
    const int w_lds0 = (pc * 4 + 2 * hk) * SLICE + ((c >> 4) * 32) + c_in;
    const int wrow0 = m0 + wm * 16;
    const bool any_live = wrow0 < a.m;
    const int rem = a.m - 1 - wrow0;

    nv4f_u32x4 rw;
    uint32_t rs = 0;
    auto wfetch_rel = [&](int rel) {
        const int q_base = rel * 2;
        const long long rb = static_cast<long long>(q_base >> 2) * kNv4Fp8Record;
        const int sub = q_base & 3;
        rw = nv4f_wload<NT>(wptr + rb + sub * 512);
        rs = *reinterpret_cast<const uint16_t*>(wptr + rb + sdelta + sub * 2);
    };
    auto stash_pair = [&](int buf, int idx0, int idx1, unsigned w0, unsigned w1, float sc) {
        const Nv4Lut lut = nv4f_make_lut(sc);
        ws[buf][idx0] = nv4f_dq8_lut(w0, lut);
        ws[buf][idx1] = nv4f_dq8_lut(w1, lut);
    };
    auto xoff = [](int rel, int kk) {
        const int q_abs = rel * 2 + (kk >> 2);
        const int k4 = kk & 3;
        return (q_abs >> 2) * 256 + (q_abs & 3) * 32 + (k4 >> 1) * 128 + (k4 & 1) * 16;
    };

    nv4f_f32x8 acc[TN];
    nv4f_f32x8 tot[BLK256 ? TN : 1];
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[j] = nv4f_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    if constexpr (BLK256) {
#pragma unroll
        for (int j = 0; j < TN; ++j) tot[j] = nv4f_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    float sc_lo[BLK256 ? 8 : 1];
    float sc_hi[BLK256 ? 8 : 1];
    const float* sc_ptr = a.xsc + wrow0;
    auto prefetch_sc = [&](int blk) {
        if constexpr (BLK256) {
            const float* p = sc_ptr + static_cast<long long>(blk) * a.m;
            if (rem >= 15) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    sc_lo[e] = p[e];
                    sc_hi[e] = p[8 + e];
                }
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    sc_lo[e] = p[e < rem ? e : rem];
                    sc_hi[e] = p[(8 + e) < rem ? (8 + e) : rem];
                }
            }
        }
    };
    auto apply_sc = [&]() {
        if constexpr (BLK256) {
            const bool hi = (lane >= 16);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float s = hi ? sc_hi[e] : sc_lo[e];
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    tot[j][e] = fmaf(acc[j][e], s, tot[j][e]);
                    acc[j][e] = 0.0f;
                }
            }
        }
    };

    const int steps = K / 128;
    if (steps > 0) {
        wfetch_rel(0);
        stash_pair(0, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
        stash_pair(0, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
        nv4f_lds_sync();
        if (1 < steps) wfetch_rel(1);

        if (any_live) {
            const int r = wrow0 + (lane & 15);
            const uint8_t* xrow = a.x + static_cast<long long>(r < a.m ? r : a.m - 1) * K + 8 * (lane >> 4);
            auto run_step = [&](int rel, int buf) {
                nv4f_i32x2 rx[NK];
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    rx[kk] = *reinterpret_cast<const nv4f_i32x2*>(xrow + xoff(rel, kk));
                }
                stash_pair(buf ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
                stash_pair(buf ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
                wfetch_rel(rel + 2);
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + (wn * TN + j) * 32 + lane]);
                        acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[kk], b, acc[j]);
                    }
                }
                nv4f_lds_sync();
            };

            int s = 0;
            for (; s + 2 <= steps - 2; s += 2) {
                prefetch_sc(s >> 1);
                run_step(0, 0);
                run_step(1, 1);
                apply_sc();
                xrow += 256;
                wptr += kNv4Fp8Record;
            }
#pragma nounroll
            for (int t = 0; s + t < steps; ++t) {
                const int buf = (s + t) & 1;
                const bool hn = (s + t + 1 < steps);
                const bool hw2 = (s + t + 2 < steps);
                if (((s + t) & 1) == 0) prefetch_sc((s + t) >> 1);
                for (int kk = 0; kk < NK; ++kk) {
                    const nv4f_i32x2 rx = *reinterpret_cast<const nv4f_i32x2*>(xrow + xoff(t, kk));
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + (wn * TN + j) * 32 + lane]);
                        acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx, b, acc[j]);
                    }
                }
                if (((s + t) & 1) == 1) apply_sc();
                if (hn) {
                    stash_pair(buf ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
                    stash_pair(buf ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
                    if (hw2) wfetch_rel(t + 2);
                    nv4f_lds_sync();
                }
            }
        } else {
            int s = 0;
            for (; s + 2 <= steps - 2; s += 2) {
                for (int u = 0; u < 2; ++u) {
                    stash_pair((u & 1) ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
                    stash_pair((u & 1) ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
                    wfetch_rel(u + 2);
                    nv4f_lds_sync();
                }
                wptr += kNv4Fp8Record;
            }
            for (int t = 0; s + t < steps; ++t) {
                if (s + t + 1 < steps) {
                    const int buf = (s + t) & 1;
                    stash_pair(buf ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
                    stash_pair(buf ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
                    if (s + t + 2 < steps) wfetch_rel(t + 2);
                    nv4f_lds_sync();
                }
            }
            return;
        }
    }

    if (!any_live) return;
    if constexpr (BLK256) nv4f_store_row<TN, true>(a, tot, bx * BN_TILES + wn * TN, TN, wrow0 + 8 * (lane >> 4), lane & 15);
    else nv4f_store_row<TN, false>(a, acc, bx * BN_TILES + wn * TN, TN, wrow0 + 8 * (lane >> 4), lane & 15);
}

// Decoupled 8-wave (4x2) 64x64 paired (gate/up SwiGLU) tile: burst-loads X[0..7] before stash+wfetch to overlap
// weight DRAM fetch with all 8 K-slice WMMAs without X-load serialization.
template <int BAND = 4>
__device__ __forceinline__ void nv4_fp8_f64_pair_dec(const Nv4Fp8Args& a) {
    constexpr int BN_TILES = 8, NK = 8, SLICE = BN_TILES * 32, TN = 4;
    __shared__ __attribute__((aligned(16))) nv4f_u32x2 ws[2][NK * SLICE];
    int bx, by;
    nv4f_band<BAND>(bx, by);
    const int m0 = __builtin_amdgcn_readfirstlane(by * 64);
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave >> 1, wn = wave & 1;
    const int K = a.k, blocks = K / kNv4Fp8Block;
    const int c = tid & 127, hk = tid >> 7;
    const int is_up = c >= 64 ? 1 : 0, ch = c & 63;
    const int t_load = bx * 4 + (ch >> 4);
    const bool live_w = t_load < a.tiles;
    const int c_in = ch & 15;
    const long long tile_bytes = static_cast<long long>(blocks) * kNv4Fp8Record;
    const uint8_t* rec =
        (is_up ? a.mem[1].pack : a.mem[0].pack) + static_cast<long long>(live_w ? t_load : 0) * tile_bytes;
    const uint8_t* wptr = rec + c_in * 16 + hk * 256;
    const int sdelta = 2048 - c_in * 8 - hk * 128;
    const float cfold = live_w ? (1.0f / (is_up ? a.mem[1].cfold : a.mem[0].cfold)[t_load * 16 + c_in]) : 0.0f;
    const int w_lds0 = (2 * hk) * SLICE + ((c >> 4) * 32) + c_in;
    const int w_lds1 = (4 + 2 * hk) * SLICE + ((c >> 4) * 32) + c_in;
    const int r_x = m0 + wm * 16 + (lane & 15);
    const uint8_t* xrow = a.x + static_cast<long long>(r_x < a.m ? r_x : a.m - 1) * K + 8 * (lane >> 4);
    const int wrow0 = m0 + wm * 16;
    const bool any_live = wrow0 < a.m;
    const int rbase = wrow0 + 8 * (lane >> 4);

    nv4f_u32x4 rw0, rw1;
    uint32_t rs = 0;
    auto wfetch_rel = [&](int rel) {
        if (live_w) {
            const int q_base = rel * 2;
            const long long rb = static_cast<long long>(q_base >> 2) * kNv4Fp8Record;
            const int sub = q_base & 3;
            rw0 = nv4f_wload<false>(wptr + rb + sub * 512);
            rw1 = nv4f_wload<false>(wptr + rb + (sub + 1) * 512);
            rs = *reinterpret_cast<const uint32_t*>(wptr + rb + sdelta + sub * 2);
        } else {
            rw0 = nv4f_u32x4{0, 0, 0, 0};
            rw1 = nv4f_u32x4{0, 0, 0, 0};
            rs = 0;
        }
    };
    auto stash_pair = [&](int buf, int idx0, int idx1, unsigned w0, unsigned w1, float sc) {
        const Nv4Lut lut = nv4f_make_lut(sc);
        ws[buf][idx0] = nv4f_dq8_lut(w0, lut);
        ws[buf][idx1] = nv4f_dq8_lut(w1, lut);
    };
    auto stash_all = [&](int buf) {
        stash_pair(buf, w_lds0, w_lds0 + 16, rw0[0], rw0[1], nv4f_e4m3f(rs & 0xffu) * cfold);
        stash_pair(buf, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw0[2], rw0[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
        stash_pair(buf, w_lds1, w_lds1 + 16, rw1[0], rw1[1], nv4f_e4m3f((rs >> 16) & 0xffu) * cfold);
        stash_pair(buf, w_lds1 + SLICE, w_lds1 + SLICE + 16, rw1[2], rw1[3], nv4f_e4m3f(rs >> 24) * cfold);
    };
    auto xoff = [](int rel, int kk) {
        const int q_abs = rel * 2 + (kk >> 2), k4 = kk & 3;
        return (q_abs >> 2) * 256 + (q_abs & 3) * 32 + (k4 >> 1) * 128 + (k4 & 1) * 16;
    };
    auto b_tile = [&](int j) -> int { return (j < 2) ? (wn * 2 + j) : (4 + wn * 2 + (j - 2)); };

    nv4f_f32x8 acc[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[j] = nv4f_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    const int steps = K / 128;
    if (steps > 0) {
        wfetch_rel(0);
        stash_all(0);
        nv4f_lds_sync();
        if (1 < steps) wfetch_rel(1);
        if (any_live) {
            auto run_step = [&](int rel, int buf) {
                nv4f_i32x2 rx[NK];
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) rx[kk] = *reinterpret_cast<const nv4f_i32x2*>(xrow + xoff(rel, kk));
                stash_all(buf ^ 1);
                wfetch_rel(rel + 2);
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + b_tile(j) * 32 + lane]);
                        acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[kk], b, acc[j]);
                    }
                }
                nv4f_lds_sync();
            };
            int s = 0;
            for (; s + 2 <= steps - 2; s += 2) {
                run_step(0, 0);
                run_step(1, 1);
                xrow += 256;
                wptr += kNv4Fp8Record;
            }
#pragma nounroll
            for (int t = 0; s + t < steps; ++t) {
                const int buf = (s + t) & 1;
                const bool hn = (s + t + 1 < steps), hw2 = (s + t + 2 < steps);
                for (int kk = 0; kk < NK; ++kk) {
                    const nv4f_i32x2 rx = *reinterpret_cast<const nv4f_i32x2*>(xrow + xoff(t, kk));
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + b_tile(j) * 32 + lane]);
                        acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx, b, acc[j]);
                    }
                }
                if (hn) {
                    stash_all(buf ^ 1);
                    if (hw2) wfetch_rel(t + 2);
                    nv4f_lds_sync();
                }
            }
        } else {
            for (int s = 0; s < steps; ++s) {
                if (s + 1 < steps) {
                    stash_all((s & 1) ^ 1);
                    if (s + 2 < steps) wfetch_rel(s + 2);
                    nv4f_lds_sync();
                }
            }
            return;
        }
    }
    if (!any_live) return;
    const int c16 = lane & 15;
    uint16_t* out = static_cast<uint16_t*>(a.mem[0].out);
    const int ldo = a.mem[0].ldo;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int t_out = bx * 4 + wn * 2 + j;
        if (t_out >= a.tiles) break;
        const int f = t_out * 16 + c16;
        const float fg = a.mem[0].cfold[f] * a.mem[0].global;
        const float fu = a.mem[1].cfold[f] * a.mem[1].global;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int row = rbase + e;
            if (row >= a.m) continue;
            const float xr = a.xsc[row];
            const float gt = acc[j][e] * xr * fg;
            const float up = acc[j + 2][e] * xr * fu;
            out[static_cast<long long>(row) * ldo + f] = nv4f_bf16_bits(gt / (1.0f + __expf(-gt)) * up);
        }
    }
}

#endif

}  // namespace rocm
}  // namespace tf
