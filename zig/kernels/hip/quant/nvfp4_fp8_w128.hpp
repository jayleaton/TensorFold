#pragma once

// 128-K-per-sync BN=128 double-buffered B-in-LDS LUT DTVB for wide gfx12 NVFP4 W4A8 projections
// (mlp_gu SwiGLU and lm_head). Each of 256 threads fetches two 128-bit weight chunks (64 FP4
// weights) and one 32-bit packed 4-byte E4M3 scale word per sync into 32 KiB double-buffered LDS
// (2 CTAs/CU). Accumulation order and epilogue math are bit-for-bit identical to nv4_fp8_dtvb.

namespace tf {
namespace rocm {

#if TF_DEVICE_WMMA_GFX12
template <int WM, int WN, int TM, int TN, bool PAIR, int SCHED = 0, int BAND = 4>
__device__ __forceinline__ void nv4_fp8_dtvb_w128(const Nv4Fp8Args& a) {
    constexpr int BN_TILES = 8;
    constexpr int NK = 8;
    constexpr int SLICE = BN_TILES * 32;
    static_assert(WM * WN == 8 && WN * TN == 8, "nv4_fp8_dtvb_w128 requires 8 waves and BN=128");
    static_assert(!PAIR || (TN % 2 == 0), "PAIR requires even TN");

    __shared__ __attribute__((aligned(16))) nv4f_u32x2 ws[2][NK * SLICE];

    int bx, by;
    nv4f_band<BAND>(bx, by);
    constexpr int BM = WM * TM * 16;
    const int m0 = __builtin_amdgcn_readfirstlane(by * BM);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave / WN;
    const int wn = wave % WN;
    const int K = a.k;
    const int blocks = K / kNv4Fp8Block;

    const int c = tid & 127;
    const int hk = tid >> 7;
    const uint8_t* wptr = nullptr;
    int sdelta = 0;
    float cfold = 0.0f;
    bool live_w = false;
    if constexpr (PAIR) {
        const int is_up = c >= 64 ? 1 : 0;
        const int ch = c & 63;
        const int t_load = bx * 4 + (ch >> 4);
        live_w = t_load < a.tiles;
        const int c_in = ch & 15;
        const long long tile_bytes = static_cast<long long>(blocks) * kNv4Fp8Record;
        const uint8_t* rec = (is_up ? a.mem[1].pack : a.mem[0].pack)
            + static_cast<long long>(live_w ? t_load : 0) * tile_bytes;
        wptr = rec + c_in * 16 + hk * 256;
        sdelta = 2048 - c_in * 8 - hk * 128;
        cfold = live_w ? (1.0f / (is_up ? a.mem[1].cfold : a.mem[0].cfold)[t_load * 16 + c_in]) : 0.0f;
    } else {
        const int t_load = bx * 8 + (c >> 4);
        live_w = t_load < a.tiles;
        const Nv4Fp8Tile wt = nv4f_tile(a, live_w ? t_load : 0);
        const int c_in = c & 15;
        wptr = wt.rec + c_in * 16 + hk * 256;
        sdelta = 2048 - c_in * 8 - hk * 128;
        cfold = live_w ? (1.0f / wt.cfold[c_in]) : 0.0f;
    }
    const int w_lds0 = (2 * hk) * SLICE + ((c >> 4) * 32) + (c & 15);
    const int w_lds1 = (4 + 2 * hk) * SLICE + ((c >> 4) * 32) + (c & 15);

    const uint8_t* xrow[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = m0 + (wm * TM + i) * 16 + (lane & 15);
        xrow[i] = a.x + static_cast<long long>(r < a.m ? r : a.m - 1) * K + 8 * (lane >> 4);
    }
    const int wrow0 = m0 + wm * TM * 16;
    const bool any_live = wrow0 < a.m;
    const int rbase = wrow0 + 8 * (lane >> 4);

    nv4f_u32x4 rw0, rw1;
    uint32_t rs = 0;
    auto wfetch_rel = [&](int rel) {
        if (live_w) {
            const int q_base = rel * 2;
            const long long rb = static_cast<long long>(q_base >> 2) * kNv4Fp8Record;
            const int sub = q_base & 3;
            rw0 = *reinterpret_cast<const nv4f_u32x4*>(wptr + rb + sub * 512);
            rw1 = *reinterpret_cast<const nv4f_u32x4*>(wptr + rb + (sub + 1) * 512);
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
        const int q_abs = rel * 2 + (kk >> 2);
        const int k4 = kk & 3;
        return (q_abs >> 2) * 256 + (q_abs & 3) * 32 + (k4 >> 1) * 128 + (k4 & 1) * 16;
    };
    auto b_tile = [&](int j) -> int {
        if constexpr (PAIR && WN > 1) {
            constexpr int HT = TN / 2;
            return (j < HT) ? (wn * HT + j) : (4 + wn * HT + (j - HT));
        } else {
            return wn * TN + j;
        }
    };

    nv4f_f32x8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = nv4f_f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    const int steps = K / 128;
    if (steps > 0) {
        wfetch_rel(0);
        stash_all(0);
        nv4f_lds_sync();
        if (1 < steps) wfetch_rel(1);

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
                    if (has_next) {
                        if (kk == 1) lut = nv4f_make_lut(nv4f_e4m3f(rs & 0xffu) * cfold);
                        else if (kk == 2) lut = nv4f_make_lut(nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
                        else if (kk == 3) lut = nv4f_make_lut(nv4f_e4m3f((rs >> 16) & 0xffu) * cfold);
                        else if (kk == 4) lut = nv4f_make_lut(nv4f_e4m3f(rs >> 24) * cfold);
                    }
#pragma unroll
                    for (int jb = 0; jb < TN; jb += 2) {
                        if (has_next) {
                            if (jb == 0) {
                                if (kk == 1) ws[buf ^ 1][w_lds0] = nv4f_dq8_lut(rw0[0], lut);
                                else if (kk == 2) ws[buf ^ 1][w_lds0 + SLICE] = nv4f_dq8_lut(rw0[2], lut);
                                else if (kk == 3) ws[buf ^ 1][w_lds1] = nv4f_dq8_lut(rw1[0], lut);
                                else if (kk == 4) ws[buf ^ 1][w_lds1 + SLICE] = nv4f_dq8_lut(rw1[2], lut);
                            } else if (jb == 2) {
                                if (kk == 1) ws[buf ^ 1][w_lds0 + 16] = nv4f_dq8_lut(rw0[1], lut);
                                else if (kk == 2) ws[buf ^ 1][w_lds0 + SLICE + 16] = nv4f_dq8_lut(rw0[3], lut);
                                else if (kk == 3) ws[buf ^ 1][w_lds1 + 16] = nv4f_dq8_lut(rw1[1], lut);
                                else if (kk == 4) ws[buf ^ 1][w_lds1 + SLICE + 16] = nv4f_dq8_lut(rw1[3], lut);
                            }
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
                    if (kk == 4 && has_w2) wfetch_rel(rel + 2);
                    if constexpr (SCHED == 1) __builtin_amdgcn_sched_barrier(0);
                    else if constexpr (SCHED == 2) {
                        if (kk == 3) __builtin_amdgcn_sched_barrier(0);
                    }
                }
                if (has_next) nv4f_lds_sync();
            };

            int s = 0;
            for (; s + 2 <= steps - 2; s += 2) {
                run_step(0, 0, true, true);
                run_step(1, 1, true, true);
#pragma unroll
                for (int i = 0; i < TM; ++i) xrow[i] += 256;
                wptr += kNv4Fp8Record;
            }
#pragma nounroll
            for (int t = 0; s + t < steps; ++t) {
                const int buf = (s + t) & 1;
                const bool hn = (s + t + 1 < steps);
                const bool hw2 = (s + t + 2 < steps);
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
                    stash_all(buf ^ 1);
                    if (hw2) wfetch_rel(t + 2);
                    nv4f_lds_sync();
                }
            }
        } else {
            int s = 0;
            for (; s + 2 <= steps - 2; s += 2) {
                for (int u = 0; u < 2; ++u) {
                    stash_all((u & 1) ^ 1);
                    wfetch_rel(u + 2);
                    nv4f_lds_sync();
                }
                wptr += kNv4Fp8Record;
            }
            for (int t = 0; s + t < steps; ++t) {
                if (s + t + 1 < steps) {
                    stash_all(((s + t) & 1) ^ 1);
                    if (s + t + 2 < steps) wfetch_rel(t + 2);
                    nv4f_lds_sync();
                }
            }
            return;
        }
    }

    if (!any_live) return;
    const int c16 = lane & 15;
    if constexpr (PAIR) {
        constexpr int HT = TN / 2;
        uint16_t* out = static_cast<uint16_t*>(a.mem[0].out);
        const int ldo = a.mem[0].ldo;
#pragma unroll
        for (int j = 0; j < HT; ++j) {
            const int t_out = bx * 4 + wn * HT + j;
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
        for (int j = 0; j < TN; ++j) {
            const int t_out = bx * 8 + wn * TN + j;
            if (t_out >= a.tiles) break;
            const Nv4Fp8Tile ot = nv4f_tile(a, t_out);
            const int col = ot.col + c16;
            const float fc = ot.cfold[c16] * ot.global;
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = rbase + 16 * i + e;
                    if (row >= a.m) continue;
                    const float v = acc[i][j][e] * a.xsc[row] * fc;
                    const long long at = static_cast<long long>(row) * ot.ldo + col;
                    if (a.epi == 0) {
                        static_cast<float*>(ot.out)[at] = v;
                    } else {
                        uint16_t b = nv4f_bf16_bits(v);
                        if (a.softcap > 0.0f) b = nv4f_bf16_bits(a.softcap * tanhf(nv4f_bf2f(b) / a.softcap));
                        static_cast<uint16_t*>(ot.out)[at] = b;
                    }
                }
            }
        }
    }
}

// BM=64, BN=128, 128-K/sync, 256 threads (WM=4, WN=2, TM=1, TN=4), 32 KiB LDS, BLK256=true.
template <int SCHED = 0, int BAND = 4>
__device__ __forceinline__ void nv4_fp8_w64x128_b256(const Nv4Fp8Args& a) {
    constexpr int BN_TILES = 8;
    constexpr int NK = 8;
    constexpr int SLICE = BN_TILES * 32;
    constexpr int TN = 4;

    __shared__ __attribute__((aligned(16))) nv4f_u32x2 ws[2][NK * SLICE];

    int bx, by;
    nv4f_band<BAND>(bx, by);
    const int m0 = __builtin_amdgcn_readfirstlane(by * 64);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int K = a.k;

    const int c = tid & 127;
    const int hk = tid >> 7;
    const int t_load = bx * 8 + (c >> 4);
    const bool live_w = t_load < a.tiles;
    const Nv4Fp8Tile wt = nv4f_tile(a, live_w ? t_load : 0);
    const int c_in = c & 15;
    const uint8_t* wptr = wt.rec + c_in * 16 + hk * 256;
    const int sdelta = 2048 - c_in * 8 - hk * 128;
    const float cfold = live_w ? (1.0f / wt.cfold[c_in]) : 0.0f;
    const int w_lds0 = (2 * hk) * SLICE + ((c >> 4) * 32) + c_in;
    const int w_lds1 = (4 + 2 * hk) * SLICE + ((c >> 4) * 32) + c_in;

    const int r_x = m0 + wm * 16 + (lane & 15);
    const uint8_t* xrow = a.x + static_cast<long long>(r_x < a.m ? r_x : a.m - 1) * K + 8 * (lane >> 4);
    const int wrow0 = m0 + wm * 16;
    const bool any_live = wrow0 < a.m;
    const int rem = a.m - 1 - wrow0;
    const int rbase = wrow0 + 8 * (lane >> 4);

    nv4f_u32x4 rw0, rw1;
    uint32_t rs = 0;
    auto wfetch_rel = [&](int rel) {
        if (live_w) {
            const int q_base = rel * 2;
            const long long rb = static_cast<long long>(q_base >> 2) * kNv4Fp8Record;
            const int sub = q_base & 3;
            rw0 = *reinterpret_cast<const nv4f_u32x4*>(wptr + rb + sub * 512);
            rw1 = *reinterpret_cast<const nv4f_u32x4*>(wptr + rb + (sub + 1) * 512);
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
        const int q_abs = rel * 2 + (kk >> 2);
        const int k4 = kk & 3;
        return (q_abs >> 2) * 256 + (q_abs & 3) * 32 + (k4 >> 1) * 128 + (k4 & 1) * 16;
    };

    nv4f_f32x8 acc[TN], tot[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        acc[j] = nv4f_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
        tot[j] = nv4f_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    float sc_lo[8], sc_hi[8];
    const float* sc_ptr = a.xsc + wrow0;
    auto prefetch_sc = [&](int blk) {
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
    };
    auto apply_sc = [&]() {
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
    };

    const int steps = K / 128;
    if (steps > 0) {
        wfetch_rel(0);
        stash_all(0);
        nv4f_lds_sync();
        if (1 < steps) wfetch_rel(1);

        if (any_live) {
            nv4f_i32x2 rx = *reinterpret_cast<const nv4f_i32x2*>(xrow);
            auto run_step = [&](int rel, int buf, bool has_next, bool has_w2) {
                Nv4Lut lut{};
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    if (has_next) {
                        if (kk == 1) lut = nv4f_make_lut(nv4f_e4m3f(rs & 0xffu) * cfold);
                        else if (kk == 2) lut = nv4f_make_lut(nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
                        else if (kk == 3) lut = nv4f_make_lut(nv4f_e4m3f((rs >> 16) & 0xffu) * cfold);
                        else if (kk == 4) lut = nv4f_make_lut(nv4f_e4m3f(rs >> 24) * cfold);
                    }
#pragma unroll
                    for (int jb = 0; jb < TN; jb += 2) {
                        if (has_next) {
                            if (jb == 0) {
                                if (kk == 1) ws[buf ^ 1][w_lds0] = nv4f_dq8_lut(rw0[0], lut);
                                else if (kk == 2) ws[buf ^ 1][w_lds0 + SLICE] = nv4f_dq8_lut(rw0[2], lut);
                                else if (kk == 3) ws[buf ^ 1][w_lds1] = nv4f_dq8_lut(rw1[0], lut);
                                else if (kk == 4) ws[buf ^ 1][w_lds1 + SLICE] = nv4f_dq8_lut(rw1[2], lut);
                            } else {
                                if (kk == 1) ws[buf ^ 1][w_lds0 + 16] = nv4f_dq8_lut(rw0[1], lut);
                                else if (kk == 2) ws[buf ^ 1][w_lds0 + SLICE + 16] = nv4f_dq8_lut(rw0[3], lut);
                                else if (kk == 3) ws[buf ^ 1][w_lds1 + 16] = nv4f_dq8_lut(rw1[1], lut);
                                else if (kk == 4) ws[buf ^ 1][w_lds1 + SLICE + 16] = nv4f_dq8_lut(rw1[3], lut);
                            }
                        }
                        const nv4f_i32x2 b0 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + (wn * 4 + jb) * 32 + lane]);
                        const nv4f_i32x2 b1 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + (wn * 4 + jb + 1) * 32 + lane]);
                        acc[jb] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx, b0, acc[jb]);
                        acc[jb + 1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx, b1, acc[jb + 1]);
                    }
                    if (kk + 1 < NK) rx = *reinterpret_cast<const nv4f_i32x2*>(xrow + xoff(rel, kk + 1));
                    else if (has_next) rx = *reinterpret_cast<const nv4f_i32x2*>(xrow + xoff(rel + 1, 0));
                    if (kk == 4 && has_w2) wfetch_rel(rel + 2);
                    if constexpr (SCHED == 2) {
                        if (kk == 3) __builtin_amdgcn_sched_barrier(0);
                    }
                }
                if (has_next) nv4f_lds_sync();
            };

            int s = 0;
#pragma nounroll
            for (; s + 2 <= steps - 2; s += 2) {
                prefetch_sc(s >> 1);
                run_step(0, 0, true, true);
                run_step(1, 1, true, true);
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
#pragma unroll
                    for (int jb = 0; jb < TN; jb += 2) {
                        const nv4f_i32x2 b0 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + (wn * 4 + jb) * 32 + lane]);
                        const nv4f_i32x2 b1 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + (wn * 4 + jb + 1) * 32 + lane]);
                        acc[jb] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx, b0, acc[jb]);
                        acc[jb + 1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx, b1, acc[jb + 1]);
                    }
                    if (kk + 1 < NK) rx = *reinterpret_cast<const nv4f_i32x2*>(xrow + xoff(t, kk + 1));
                    else if (hn) rx = *reinterpret_cast<const nv4f_i32x2*>(xrow + xoff(t + 1, 0));
                }
                if (((s + t) & 1) == 1) apply_sc();
                if (hn) {
                    stash_all(buf ^ 1);
                    if (hw2) wfetch_rel(t + 2);
                    nv4f_lds_sync();
                }
            }
        } else {
            int s = 0;
            for (; s + 2 <= steps - 2; s += 2) {
                for (int u = 0; u < 2; ++u) {
                    stash_all((u & 1) ^ 1);
                    wfetch_rel(u + 2);
                    nv4f_lds_sync();
                }
                wptr += kNv4Fp8Record;
            }
            for (int t = 0; s + t < steps; ++t) {
                if (s + t + 1 < steps) {
                    stash_all(((s + t) & 1) ^ 1);
                    if (s + t + 2 < steps) wfetch_rel(t + 2);
                    nv4f_lds_sync();
                }
            }
            return;
        }
    }

    if (!any_live) return;
    const int c16 = lane & 15;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int t_out = bx * 8 + wn * 4 + j;
        if (t_out >= a.tiles) break;
        const Nv4Fp8Tile ot = nv4f_tile(a, t_out);
        const int col = ot.col + c16;
        const float fc = ot.cfold[c16] * ot.global;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int row = rbase + e;
            if (row >= a.m) continue;
            const float v = tot[j][e] * fc;
            const long long at = static_cast<long long>(row) * ot.ldo + col;
            if (a.epi == 0) {
                static_cast<float*>(ot.out)[at] = v;
            } else {
                uint16_t b = nv4f_bf16_bits(v);
                if (a.softcap > 0.0f) b = nv4f_bf16_bits(a.softcap * tanhf(nv4f_bf2f(b) / a.softcap));
                static_cast<uint16_t*>(ot.out)[at] = b;
            }
        }
    }
}
#endif

}  // namespace rocm
}  // namespace tf
