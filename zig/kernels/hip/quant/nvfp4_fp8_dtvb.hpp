#pragma once

// 128/256-K-per-sync FP8 DTVB (16 KiB LDS, 0 spills) over 2304-byte records, bit-exact with nv4_fp8_lds128.
// Included from quant/nvfp4_fp8.hpp after its shared helpers and ABI structs.

namespace tf {
namespace rocm {

#if TF_DEVICE_WMMA_GFX12
template <int BAND>
__device__ __forceinline__ void nv4f_band(int& bx, int& by) {
    const int cols = static_cast<int>(gridDim.x);
    const int rows = static_cast<int>(gridDim.y);
    const int b = static_cast<int>(blockIdx.y) * cols + static_cast<int>(blockIdx.x);
    const int first = b / (BAND * cols) * BAND;
    const int in_band = b % (BAND * cols);
    const int height = min(BAND, rows - first);
    by = first + in_band % height;
    bx = in_band / height;
}

// Cold out-of-line bf16 logit softcap: avoids HBM read-modify-write and keeps caller epilogue small (0 extra VGPRs).
__device__ __attribute__((noinline)) uint16_t nv4f_softcap_bf16(uint16_t b, float sc) {
    return nv4f_bf16_bits(sc * tanhf(nv4f_bf2f(b) / sc));
}

// Stores N_MAX (or runtime tn <= N_MAX) 16-col tiles for one 8-row wave half; applies softcap in registers before store.
template <int N_MAX, bool BLK256 = false>
__device__ __forceinline__ void nv4f_store_row(const Nv4Fp8Args& a, const nv4f_f32x8 (&acc)[N_MAX],
                                               int t0, int tn, int rbase, int c16) {
    if (rbase >= a.m) return;
    if (__builtin_expect(a.epi != 0, 1)) {
        if (!BLK256 && __builtin_expect(a.softcap > 0.0f, 0)) {
#pragma unroll
            for (int j = 0; j < N_MAX; ++j) {
                if (j >= tn) break;
                const int t_out = t0 + j;
                if (t_out >= a.tiles) break;
                const Nv4Fp8Tile ot = nv4f_tile(a, t_out);
                const int col = ot.col + c16;
                const float fc = ot.cfold[c16] * ot.global;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = rbase + e;
                    if (row >= a.m) continue;
                    const float v = acc[j][e] * a.xsc[row] * fc;
                    static_cast<uint16_t*>(ot.out)[static_cast<long long>(row) * ot.ldo + col] =
                        nv4f_softcap_bf16(nv4f_bf16_bits(v), a.softcap);
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < N_MAX; ++j) {
                if (j >= tn) break;
                const int t_out = t0 + j;
                if (t_out >= a.tiles) break;
                const Nv4Fp8Tile ot = nv4f_tile(a, t_out);
                const int col = ot.col + c16;
                const float fc = ot.cfold[c16] * ot.global;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = rbase + e;
                    if (row >= a.m) continue;
                    const float v = BLK256 ? (acc[j][e] * fc) : (acc[j][e] * a.xsc[row] * fc);
                    static_cast<uint16_t*>(ot.out)[static_cast<long long>(row) * ot.ldo + col] = nv4f_bf16_bits(v);
                }
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < N_MAX; ++j) {
            if (j >= tn) break;
            const int t_out = t0 + j;
            if (t_out >= a.tiles) break;
            const Nv4Fp8Tile ot = nv4f_tile(a, t_out);
            const int col = ot.col + c16;
            const float fc = ot.cfold[c16] * ot.global;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = rbase + e;
                if (row >= a.m) continue;
                const float v = BLK256 ? (acc[j][e] * fc) : (acc[j][e] * a.xsc[row] * fc);
                static_cast<float*>(ot.out)[static_cast<long long>(row) * ot.ldo + col] = v;
            }
        }
    }
}

// Parameterized B-in-LDS DTVB supporting any N % 32 == 0 and any 1..4 grouped members or fused SwiGLU (PAIR=true):
//   f64_w32:      <2, 4, 1, 1, 2, false, B256> -> BM=64,  BN=32, 128-K/sync, 128 threads, 8 KiB LDS
//   f64:          <4, 4, 2, 1, 2, PAIR, B256>  -> BM=64,  BN=64, 128-K/sync, 256 threads, 16 KiB LDS
//   f128:         <4, 8, 1, 1, 4, PAIR, B256>  -> BM=128, BN=64, 128-K/sync, 256 threads, 16 KiB LDS
//   f128_w32:     <2, 8, 1, 1, 2, false, B256> -> BM=128, BN=32, 256-K/sync, 256 threads, 16 KiB LDS
//   f256:         <4, 8, 1, 2, 4, PAIR>        -> BM=256, BN=64, 128-K/sync, 256 threads, 16 KiB LDS
template <int BN_TILES, int WM, int WN, int TM, int TN, bool PAIR, bool BLK256 = false, bool NT = false>
__device__ __forceinline__ void nv4_fp8_dtvb(const Nv4Fp8Args& a) {
    constexpr int W = WM * WN;
    static_assert(WN * TN == BN_TILES);
    static_assert(!PAIR || (TN % 2 == 0));
    constexpr int BM = WM * TM * 16;
    constexpr int BN = BN_TILES * 16;
    constexpr int PIECES = (W * 32) / (BN * 2);
    static_assert(PIECES == 1 || PIECES == 2 || PIECES == 4);
    static_assert(!BLK256 || (PIECES >= 2 && !PAIR));
    static_assert(PIECES != 4 || (TN == 1 || TN == 2));
    constexpr int NK = 4 * PIECES;
    constexpr int KS = 64 * PIECES;
    constexpr int SLICE = BN_TILES * 32;

    __shared__ __attribute__((aligned(16))) nv4f_u32x2 ws[2][NK * SLICE];

    int bx, by;
    nv4f_band<4>(bx, by);
    const int m0 = __builtin_amdgcn_readfirstlane(by * BM);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave / WN;
    const int wn = wave % WN;
    const int K = a.k;
    const int blocks = K / kNv4Fp8Block;

    const int c = tid & (BN - 1);
    const int hk = (tid / BN) & 1;
    const int pc = (PIECES > 1) ? (tid / (BN * 2)) : 0;
    const uint8_t* wptr = nullptr;
    int sdelta = 0;
    float cfold = 0.0f;
    bool live_w = false;
    if constexpr (PAIR) {
        constexpr int HALF_BN = BN / 2;
        constexpr int HALF_T = BN_TILES / 2;
        const int is_up = c >= HALF_BN ? 1 : 0;
        const int ch = c & (HALF_BN - 1);
        const int t_load = bx * HALF_T + (ch >> 4);
        live_w = t_load < a.tiles;
        const int c_in = ch & 15;
        const long long tile_bytes = static_cast<long long>(blocks) * kNv4Fp8Record;
        const uint8_t* rec = (is_up ? a.mem[1].pack : a.mem[0].pack) + static_cast<long long>(live_w ? t_load : 0) * tile_bytes;
        wptr = rec + c_in * 16 + hk * 256 + pc * 512;
        sdelta = 2048 - c_in * 8 - hk * 128 - pc * 512 + pc * 2;
        cfold = live_w ? (1.0f / (is_up ? a.mem[1].cfold : a.mem[0].cfold)[t_load * 16 + c_in]) : 0.0f;
    } else {
        const int t_load = bx * BN_TILES + (c >> 4);
        live_w = t_load < a.tiles;
        const Nv4Fp8Tile wt = nv4f_tile(a, live_w ? t_load : 0);
        const int c_in = c & 15;
        wptr = wt.rec + c_in * 16 + hk * 256 + pc * 512;
        sdelta = 2048 - c_in * 8 - hk * 128 - pc * 512 + pc * 2;
        cfold = live_w ? (1.0f / wt.cfold[c_in]) : 0.0f;
    }
    const int w_lds0 = (pc * 4 + 2 * hk) * SLICE + ((c >> 4) * 32) + (c & 15);

    const uint8_t* xrow[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = m0 + (wm * TM + i) * 16 + (lane & 15);
        xrow[i] = a.x + static_cast<long long>(r < a.m ? r : a.m - 1) * K + 8 * (lane >> 4);
    }
    const int wrow0 = m0 + wm * TM * 16;
    const bool any_live = wrow0 < a.m;
    const int rem = a.m - 1 - wrow0;
    const int rbase = wrow0 + 8 * (lane >> 4);

    nv4f_u32x4 rw;
    uint32_t rs;
    auto wfetch_rel = [&](int rel) {
        if (!live_w) {
            rw = nv4f_u32x4{0, 0, 0, 0};
            rs = 0;
            return;
        }
        if constexpr (PIECES == 4) {
            const long long rb = static_cast<long long>(rel) * kNv4Fp8Record;
            rw = nv4f_wload<NT>(wptr + rb);
            rs = *reinterpret_cast<const uint16_t*>(wptr + rb + sdelta);
        } else {
            const int q_base = rel * PIECES;
            const long long rb = static_cast<long long>(q_base >> 2) * kNv4Fp8Record;
            const int sub = q_base & 3;
            rw = nv4f_wload<NT>(wptr + rb + sub * 512);
            rs = *reinterpret_cast<const uint16_t*>(wptr + rb + sdelta + sub * 2);
        }
    };
    auto stash_pair = [&](int buf, int idx0, int idx1, unsigned w0, unsigned w1, float sc) {
        const Nv4Lut lut = nv4f_make_lut(sc);
        ws[buf][idx0] = nv4f_dq8_lut(w0, lut);
        ws[buf][idx1] = nv4f_dq8_lut(w1, lut);
    };
    auto xoff = [](int rel, int kk) {
        const int q_abs = rel * PIECES + (kk >> 2);
        const int k4 = kk & 3;
        return (q_abs >> 2) * 256 + (q_abs & 3) * 32 + (k4 >> 1) * 128 + (k4 & 1) * 16;
    };
    auto b_tile = [&](int j) -> int {
        if constexpr (PAIR && WN > 1) {
            constexpr int HT = TN / 2;
            constexpr int HALF_BT = BN_TILES / 2;
            return (j < HT) ? (wn * HT + j) : (HALF_BT + wn * HT + (j - HT));
        } else {
            return wn * TN + j;
        }
    };

    nv4f_f32x8 acc[TM][TN];
    nv4f_f32x8 tot[BLK256 ? TM : 1][BLK256 ? TN : 1];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = nv4f_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    if constexpr (BLK256) {
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j) tot[i][j] = nv4f_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    // Wave-uniform scalar prefetch of xsc into SGPRs (s_load -> kmcnt, decoupled from weight loadcnt pipeline).
    float sc_lo[BLK256 ? TM : 1][BLK256 ? 8 : 1];
    float sc_hi[BLK256 ? TM : 1][BLK256 ? 8 : 1];
    const float* sc_ptr = a.xsc + wrow0;
    auto prefetch_sc = [&](int blk) {
        if constexpr (BLK256) {
            const float* p = sc_ptr + static_cast<long long>(blk) * a.m;
            if (rem >= TM * 16 - 1) {
#pragma unroll
                for (int i = 0; i < TM; ++i) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        sc_lo[i][e] = p[16 * i + e];
                        sc_hi[i][e] = p[16 * i + 8 + e];
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < TM; ++i) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int o0 = 16 * i + e, o1 = o0 + 8;
                        sc_lo[i][e] = p[o0 < rem ? o0 : rem];
                        sc_hi[i][e] = p[o1 < rem ? o1 : rem];
                    }
                }
            }
        }
    };
    auto apply_sc = [&]() {
        if constexpr (BLK256) {
            const bool hi = (lane >= 16);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float s = hi ? sc_hi[i][e] : sc_lo[i][e];
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        tot[i][j][e] = fmaf(acc[i][j][e], s, tot[i][j][e]);
                        acc[i][j][e] = 0.0f;
                    }
                }
            }
        }
    };

    const int steps = K / KS;
    if (steps > 0) {
        wfetch_rel(0);
        stash_pair(0, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
        stash_pair(0, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f(rs >> 8) * cfold);
        nv4f_lds_sync();
        if (1 < steps) wfetch_rel(1);

        if constexpr (PIECES == 4) {
            if (any_live) {
                nv4f_i32x2 rx[TM];
                auto xload_rel = [&](int byte_off) {
#pragma unroll
                    for (int i = 0; i < TM; ++i) rx[i] = *reinterpret_cast<const nv4f_i32x2*>(xrow[i] + byte_off);
                };
                xload_rel(0);

                int s = 0;
#pragma nounroll
                for (; s < steps - 2; ++s) {
                    const int buf = s & 1;
                    prefetch_sc(s);
                    Nv4Lut lut{};
#pragma unroll
                    for (int kk = 0; kk < NK; ++kk) {
                        if (kk == 2) {
                            lut = nv4f_make_lut(nv4f_e4m3f(rs & 0xffu) * cfold);
                            ws[buf ^ 1][w_lds0] = nv4f_dq8_lut(rw[0], lut);
                        } else if (kk == 4) {
                            ws[buf ^ 1][w_lds0 + 16] = nv4f_dq8_lut(rw[1], lut);
                        } else if (kk == 6) {
                            lut = nv4f_make_lut(nv4f_e4m3f(rs >> 8) * cfold);
                            ws[buf ^ 1][w_lds0 + SLICE] = nv4f_dq8_lut(rw[2], lut);
                        } else if (kk == 8) {
                            ws[buf ^ 1][w_lds0 + SLICE + 16] = nv4f_dq8_lut(rw[3], lut);
                        }
                        const nv4f_i32x2 b0 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + b_tile(0) * 32 + lane]);
                        nv4f_i32x2 b1{};
                        if constexpr (TN > 1) b1 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + b_tile(1) * 32 + lane]);
#pragma unroll
                        for (int i = 0; i < TM; ++i) {
                            acc[i][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[i], b0, acc[i][0]);
                            if constexpr (TN > 1) {
                                acc[i][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[i], b1, acc[i][1]);
                            }
                        }
                        if (kk + 1 < NK) xload_rel(xoff(0, kk + 1));
                        else xload_rel(xoff(1, 0));
                        if (kk == 10) wfetch_rel(2);
                    }
                    apply_sc();
                    nv4f_lds_sync();
#pragma unroll
                    for (int i = 0; i < TM; ++i) xrow[i] += 256;
                    wptr += kNv4Fp8Record;
                }
#pragma nounroll
                for (int t = 0; s + t < steps; ++t) {
                    const int buf = (s + t) & 1;
                    const bool hn = (s + t + 1 < steps);
                    const bool hw2 = (s + t + 2 < steps);
                    prefetch_sc(s + t);
                    float s0 = 0.f, s1 = 0.f;
                    if (hn) {
                        s0 = nv4f_e4m3f(rs & 0xffu) * cfold;
                        s1 = nv4f_e4m3f(rs >> 8) * cfold;
                    }
                    for (int kk = 0; kk < NK; ++kk) {
                        const nv4f_i32x2 b0 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + b_tile(0) * 32 + lane]);
                        nv4f_i32x2 b1{};
                        if constexpr (TN > 1) b1 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + b_tile(1) * 32 + lane]);
#pragma unroll
                        for (int i = 0; i < TM; ++i) {
                            acc[i][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[i], b0, acc[i][0]);
                            if constexpr (TN > 1) {
                                acc[i][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[i], b1, acc[i][1]);
                            }
                        }
                        if (kk + 1 < NK) xload_rel(xoff(t, kk + 1));
                        else if (hn) xload_rel(xoff(t + 1, 0));
                    }
                    apply_sc();
                    if (hn) {
                        stash_pair(buf ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], s0);
                        stash_pair(buf ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], s1);
                        if (hw2) wfetch_rel(t + 2);
                        nv4f_lds_sync();
                    }
                }
            } else {
                int s = 0;
#pragma nounroll
                for (; s < steps - 2; ++s) {
                    const int buf = s & 1;
                    stash_pair(buf ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
                    stash_pair(buf ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f(rs >> 8) * cfold);
                    wfetch_rel(2);
                    nv4f_lds_sync();
                    wptr += kNv4Fp8Record;
                }
#pragma nounroll
                for (int t = 0; s + t < steps; ++t) {
                    if (s + t + 1 < steps) {
                        const int buf = (s + t) & 1;
                        stash_pair(buf ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
                        stash_pair(buf ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f(rs >> 8) * cfold);
                        if (s + t + 2 < steps) wfetch_rel(t + 2);
                        nv4f_lds_sync();
                    }
                }
                return;
            }
        } else {
            constexpr int U = 4 / PIECES;
            if (any_live) {
                nv4f_i32x2 rx[TM];
                auto xload_rel = [&](int byte_off) {
#pragma unroll
                    for (int i = 0; i < TM; ++i) rx[i] = *reinterpret_cast<const nv4f_i32x2*>(xrow[i] + byte_off);
                };
                xload_rel(0);

                auto run_step = [&](int rel, int buf, bool has_next, bool has_w2) {
                    Nv4Lut lut{};
#pragma unroll
                    for (int kk = 0; kk < NK; ++kk) {
                        if constexpr (TN >= 4) {
                            if (kk == 1 && has_next) lut = nv4f_make_lut(nv4f_e4m3f(rs & 0xffu) * cfold);
                            else if (kk == 2 && has_next) lut = nv4f_make_lut(nv4f_e4m3f(rs >> 8) * cfold);
                        } else {
                            if (kk == 1 && has_next) lut = nv4f_make_lut(nv4f_e4m3f(rs & 0xffu) * cfold);
                            else if (kk == 3 && has_next) lut = nv4f_make_lut(nv4f_e4m3f(rs >> 8) * cfold);
                        }
#pragma unroll
                        for (int jb = 0; jb < TN; jb += 2) {
                            if constexpr (TN >= 4) {
                                if (jb == 0 && has_next) {
                                    if (kk == 1) ws[buf ^ 1][w_lds0] = nv4f_dq8_lut(rw[0], lut);
                                    else if (kk == 2) ws[buf ^ 1][w_lds0 + SLICE] = nv4f_dq8_lut(rw[2], lut);
                                } else if (jb == 2 && has_next) {
                                    if (kk == 1) ws[buf ^ 1][w_lds0 + 16] = nv4f_dq8_lut(rw[1], lut);
                                    else if (kk == 2) ws[buf ^ 1][w_lds0 + SLICE + 16] = nv4f_dq8_lut(rw[3], lut);
                                }
                            } else if (has_next) {
                                if (kk == 1) ws[buf ^ 1][w_lds0] = nv4f_dq8_lut(rw[0], lut);
                                else if (kk == 2) ws[buf ^ 1][w_lds0 + 16] = nv4f_dq8_lut(rw[1], lut);
                                else if (kk == 3) ws[buf ^ 1][w_lds0 + SLICE] = nv4f_dq8_lut(rw[2], lut);
                                else if (kk == 4) ws[buf ^ 1][w_lds0 + SLICE + 16] = nv4f_dq8_lut(rw[3], lut);
                            }
                            const nv4f_i32x2 b0 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + b_tile(jb) * 32 + lane]);
                            const nv4f_i32x2 b1 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + b_tile(jb + 1) * 32 + lane]);
#pragma unroll
                            for (int i = 0; i < TM; ++i) {
                                acc[i][jb] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[i], b0, acc[i][jb]);
                                acc[i][jb + 1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[i], b1, acc[i][jb + 1]);
                            }
                        }
                        if (kk + 1 < NK) xload_rel(xoff(rel, kk + 1));
                        else if (has_next) xload_rel(xoff(rel + 1, 0));
                        if (kk == (TN >= 4 ? 2 : 4) && has_w2) wfetch_rel(rel + 2);
                    }
                    if (has_next) nv4f_lds_sync();
                };

                int s = 0;
                for (; s + U <= steps - 2; s += U) {
#pragma unroll
                    for (int u = 0; u < U; ++u) {
                        if (u == U - 1) prefetch_sc(s >> 1);
                        run_step(u, u & 1, true, true);
                    }
                    apply_sc();
#pragma unroll
                    for (int i = 0; i < TM; ++i) xrow[i] += 256;
                    wptr += kNv4Fp8Record;
                }
                prefetch_sc(blocks - 1);
#pragma nounroll
                for (int t = 0; s + t < steps; ++t) {
                    const int buf = (s + t) & 1;
                    const bool hn = (s + t + 1 < steps);
                    const bool hw2 = (s + t + 2 < steps);
                    float s0 = 0.f, s1 = 0.f;
                    if (hn) {
                        s0 = nv4f_e4m3f(rs & 0xffu) * cfold;
                        s1 = nv4f_e4m3f(rs >> 8) * cfold;
                    }
                    for (int kk = 0; kk < NK; ++kk) {
                        for (int jb = 0; jb < TN; jb += 2) {
                            const nv4f_i32x2 b0 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + b_tile(jb) * 32 + lane]);
                            const nv4f_i32x2 b1 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + b_tile(jb + 1) * 32 + lane]);
#pragma unroll
                            for (int i = 0; i < TM; ++i) {
                                acc[i][jb] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[i], b0, acc[i][jb]);
                                acc[i][jb + 1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[i], b1, acc[i][jb + 1]);
                            }
                        }
                        if (kk + 1 < NK) xload_rel(xoff(t, kk + 1));
                        else if (hn) xload_rel(xoff(t + 1, 0));
                    }
                    if (hn) {
                        stash_pair(buf ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], s0);
                        stash_pair(buf ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], s1);
                        if (hw2) wfetch_rel(t + 2);
                        nv4f_lds_sync();
                    }
                }
                apply_sc();
            } else {
                int s = 0;
                for (; s + U <= steps - 2; s += U) {
#pragma unroll
                    for (int u = 0; u < U; ++u) {
                        stash_pair((u & 1) ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
                        stash_pair((u & 1) ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f(rs >> 8) * cfold);
                        wfetch_rel(u + 2);
                        nv4f_lds_sync();
                    }
                    wptr += kNv4Fp8Record;
                }
#pragma nounroll
                for (int t = 0; s + t < steps; ++t) {
                    if (s + t + 1 < steps) {
                        const int buf = (s + t) & 1;
                        stash_pair(buf ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
                        stash_pair(buf ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f(rs >> 8) * cfold);
                        if (s + t + 2 < steps) wfetch_rel(t + 2);
                        nv4f_lds_sync();
                    }
                }
                return;
            }
        }
    }

    if (!any_live) return;
    const int c16 = lane & 15;
    if constexpr (PAIR) {
        constexpr int HT = TN / 2;
        constexpr int HALF_BT = BN_TILES / 2;
        uint16_t* out = static_cast<uint16_t*>(a.mem[0].out);
        const int ldo = a.mem[0].ldo;
#pragma unroll
        for (int j = 0; j < HT; ++j) {
            const int t_out = bx * HALF_BT + wn * HT + j;
            if (t_out >= a.tiles) break;
            const int f = t_out * 16 + c16;
            const float fg = a.mem[0].cfold[f] * a.mem[0].global;
            const float fu = a.mem[1].cfold[f] * a.mem[1].global;
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = rbase + 16 * i + e;
                    if (row >= a.m) continue;
                    const float xr = a.xsc[row];
                    const float gt = acc[i][j][e] * xr * fg;
                    const float up = acc[i][j + HT][e] * xr * fu;
                    out[static_cast<long long>(row) * ldo + f] = nv4f_bf16_bits(gt / (1.0f + __expf(-gt)) * up);
                }
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            if constexpr (BLK256) nv4f_store_row<TN, true>(a, tot[i], bx * BN_TILES + wn * TN, TN, rbase + 16 * i, c16);
            else nv4f_store_row<TN, false>(a, acc[i], bx * BN_TILES + wn * TN, TN, rbase + 16 * i, c16);
        }
    }
}
#endif

}  // namespace rocm
}  // namespace tf
