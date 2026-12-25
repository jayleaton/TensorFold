#pragma once

// 256-K-per-sync BN=64 double-buffered B-in-LDS LUT DTVB (32 KiB LDS, 0 spills, 0 scratch) and
// 4-wave 128-K-per-sync 64x64 DTVB (16 KiB LDS) for narrow projections (qkvg, mlp_down).
// Accumulation order and epilogue math are bit-for-bit identical to nv4_fp8_dtvb.

namespace tf {
namespace rocm {

#if TF_DEVICE_WMMA_GFX12
template <int WM, int WN, int TM, int TN, bool BLK256, int SCHED = 0, int BAND = 4>
__device__ __forceinline__ void nv4_fp8_dtvb_k256(const Nv4Fp8Args& a) {
    constexpr int BN_TILES = 4;
    constexpr int NK = 16;
    constexpr int SLICE = BN_TILES * 32;
    static_assert(WM * WN == 8 && WN * TN == 4, "nv4_fp8_dtvb_k256 requires 8 waves and BN=64");
    static_assert(TN % 2 == 0, "nv4_fp8_dtvb_k256 requires even TN");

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

    const int c = tid & 63;
    const int hk = (tid >> 6) & 1;
    const int pc = tid >> 7;
    const int t_load = bx * BN_TILES + (c >> 4);
    const bool live_w = t_load < a.tiles;
    const Nv4Fp8Tile wt = nv4f_tile(a, live_w ? t_load : 0);
    const int c_in = c & 15;
    const uint8_t* wptr = wt.rec + c_in * 16 + hk * 256 + pc * 1024;
    const int sdelta = 2048 - c_in * 8 - hk * 128 - pc * 1024 + pc * 4;
    const float cfold = live_w ? (1.0f / wt.cfold[c_in]) : 0.0f;
    const int w_lds0 = (pc * 8 + 2 * hk) * SLICE + ((c >> 4) * 32) + (c & 15);
    const int w_lds1 = (pc * 8 + 4 + 2 * hk) * SLICE + ((c >> 4) * 32) + (c & 15);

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

    nv4f_u32x4 rw0, rw1;
    uint32_t rs = 0;
    auto wfetch_rel = [&](int rel) {
        if (live_w) {
            const long long rb = static_cast<long long>(rel) * kNv4Fp8Record;
            rw0 = *reinterpret_cast<const nv4f_u32x4*>(wptr + rb);
            rw1 = *reinterpret_cast<const nv4f_u32x4*>(wptr + rb + 512);
            rs = *reinterpret_cast<const uint32_t*>(wptr + rb + sdelta);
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
        return rel * 256 + (kk >> 2) * 32 + ((kk & 3) >> 1) * 128 + (kk & 1) * 16;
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

    float sc_lo[BLK256 ? TM : 1][BLK256 ? 8 : 1];
    float sc_hi[BLK256 ? TM : 1][BLK256 ? 8 : 1];
    const float* sc_ptr = a.xsc + wrow0;
    auto prefetch_sc = [&](int blk) {
        if constexpr (BLK256) {
            const float* p = sc_ptr + static_cast<long long>(blk) * a.m;
            if (rem >= TM * 16 - 1) {
#pragma unroll
                for (int i = 0; i < TM; ++i)
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        sc_lo[i][e] = p[16 * i + e];
                        sc_hi[i][e] = p[16 * i + 8 + e];
                    }
            } else {
#pragma unroll
                for (int i = 0; i < TM; ++i)
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int o0 = 16 * i + e, o1 = o0 + 8;
                        sc_lo[i][e] = p[o0 < rem ? o0 : rem];
                        sc_hi[i][e] = p[o1 < rem ? o1 : rem];
                    }
            }
        }
    };
    auto apply_sc = [&]() {
        if constexpr (BLK256) {
            const bool hi = (lane >= 16);
#pragma unroll
            for (int i = 0; i < TM; ++i)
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
    };

    if (blocks > 0) {
        wfetch_rel(0);
        stash_all(0);
        nv4f_lds_sync();
        if (1 < blocks) wfetch_rel(1);

        if (any_live) {
            nv4f_i32x2 rx[TM];
            auto xload_rel = [&](int byte_off) {
#pragma unroll
                for (int i = 0; i < TM; ++i) rx[i] = *reinterpret_cast<const nv4f_i32x2*>(xrow[i] + byte_off);
            };
            xload_rel(0);

            int s = 0;
#pragma nounroll
            for (; s < blocks - 2; ++s) {
                const int buf = s & 1;
                prefetch_sc(s);
                Nv4Lut lut{};
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    if (kk == 2) {
                        lut = nv4f_make_lut(nv4f_e4m3f(rs & 0xffu) * cfold);
                        ws[buf ^ 1][w_lds0] = nv4f_dq8_lut(rw0[0], lut);
                    } else if (kk == 3) {
                        ws[buf ^ 1][w_lds0 + 16] = nv4f_dq8_lut(rw0[1], lut);
                    } else if (kk == 5) {
                        lut = nv4f_make_lut(nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
                        ws[buf ^ 1][w_lds0 + SLICE] = nv4f_dq8_lut(rw0[2], lut);
                    } else if (kk == 6) {
                        ws[buf ^ 1][w_lds0 + SLICE + 16] = nv4f_dq8_lut(rw0[3], lut);
                    } else if (kk == 8) {
                        lut = nv4f_make_lut(nv4f_e4m3f((rs >> 16) & 0xffu) * cfold);
                        ws[buf ^ 1][w_lds1] = nv4f_dq8_lut(rw1[0], lut);
                    } else if (kk == 9) {
                        ws[buf ^ 1][w_lds1 + 16] = nv4f_dq8_lut(rw1[1], lut);
                    } else if (kk == 11) {
                        lut = nv4f_make_lut(nv4f_e4m3f(rs >> 24) * cfold);
                        ws[buf ^ 1][w_lds1 + SLICE] = nv4f_dq8_lut(rw1[2], lut);
                    } else if (kk == 12) {
                        ws[buf ^ 1][w_lds1 + SLICE + 16] = nv4f_dq8_lut(rw1[3], lut);
                    }
#pragma unroll
                    for (int jb = 0; jb < TN; jb += 2) {
                        const nv4f_i32x2 b0 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + (wn * TN + jb) * 32 + lane]);
                        const nv4f_i32x2 b1 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + (wn * TN + jb + 1) * 32 + lane]);
#pragma unroll
                        for (int i = 0; i < TM; ++i) {
                            acc[i][jb] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[i], b0, acc[i][jb]);
                            acc[i][jb + 1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[i], b1, acc[i][jb + 1]);
                        }
                    }
                    if (kk + 1 < NK) xload_rel(xoff(0, kk + 1));
                    else xload_rel(xoff(1, 0));
                    if (kk == 12) wfetch_rel(2);
                    if constexpr (SCHED == 1) {
                        if (kk == 7) __builtin_amdgcn_sched_barrier(0);
                    } else if constexpr (SCHED == 2) {
                        if ((kk & 3) == 3) __builtin_amdgcn_sched_barrier(0);
                    }
                }
                apply_sc();
                nv4f_lds_sync();
#pragma unroll
                for (int i = 0; i < TM; ++i) xrow[i] += 256;
                wptr += kNv4Fp8Record;
            }
#pragma nounroll
            for (int t = 0; s + t < blocks; ++t) {
                const int buf = (s + t) & 1;
                const bool hn = (s + t + 1 < blocks);
                const bool hw2 = (s + t + 2 < blocks);
                prefetch_sc(s + t);
#pragma nounroll
                for (int kk = 0; kk < NK; ++kk) {
#pragma unroll
                    for (int jb = 0; jb < TN; jb += 2) {
                        const nv4f_i32x2 b0 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + (wn * TN + jb) * 32 + lane]);
                        const nv4f_i32x2 b1 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + (wn * TN + jb + 1) * 32 + lane]);
#pragma unroll
                        for (int i = 0; i < TM; ++i) {
                            acc[i][jb] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[i], b0, acc[i][jb]);
                            acc[i][jb + 1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[i], b1, acc[i][jb + 1]);
                        }
                    }
                    if (kk + 1 < NK) xload_rel(xoff(t, kk + 1));
                    else if (hn) xload_rel(xoff(t + 1, 0));
                }
                apply_sc();
                if (hn) {
                    stash_all(buf ^ 1);
                    if (hw2) wfetch_rel(t + 2);
                    nv4f_lds_sync();
                }
            }
        } else {
            int s = 0;
#pragma nounroll
            for (; s < blocks - 2; ++s) {
                stash_all((s & 1) ^ 1);
                wfetch_rel(2);
                nv4f_lds_sync();
                wptr += kNv4Fp8Record;
            }
#pragma nounroll
            for (int t = 0; s + t < blocks; ++t) {
                if (s + t + 1 < blocks) {
                    stash_all(((s + t) & 1) ^ 1);
                    if (s + t + 2 < blocks) wfetch_rel(t + 2);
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
        const int t_out = bx * BN_TILES + wn * TN + j;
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
                const float v = BLK256 ? (tot[i][j][e] * fc) : (acc[i][j][e] * a.xsc[row] * fc);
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

// 4-wave (128-thread) 128-K-per-sync BM=64 BN=64 DTVB (16 KiB LDS, 0 spills, 0 scratch).
template <int BAND = 4>
__device__ __forceinline__ void nv4_fp8_dtvb_4w64(const Nv4Fp8Args& a) {
    constexpr int BN_TILES = 4;
    constexpr int NK = 8;
    constexpr int SLICE = BN_TILES * 32;

    __shared__ __attribute__((aligned(16))) nv4f_u32x2 ws[2][NK * SLICE];

    int bx, by;
    nv4f_band<BAND>(bx, by);
    const int m0 = __builtin_amdgcn_readfirstlane(by * 64);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wm = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int K = a.k;

    const int c = tid & 63;
    const int hk = tid >> 6;
    const int t_load = bx * BN_TILES + (c >> 4);
    const bool live_w = t_load < a.tiles;
    const Nv4Fp8Tile wt = nv4f_tile(a, live_w ? t_load : 0);
    const int c_in = c & 15;
    const uint8_t* wptr = wt.rec + c_in * 16 + hk * 256;
    const int sdelta = 2048 - c_in * 8 - hk * 128;
    const float cfold = live_w ? (1.0f / wt.cfold[c_in]) : 0.0f;
    const int w_lds0 = (2 * hk) * SLICE + ((c >> 4) * 32) + (c & 15);
    const int w_lds1 = (4 + 2 * hk) * SLICE + ((c >> 4) * 32) + (c & 15);

    const int r = m0 + wm * 16 + (lane & 15);
    const uint8_t* xrow = a.x + static_cast<long long>(r < a.m ? r : a.m - 1) * K + 8 * (lane >> 4);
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

    nv4f_f32x8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = nv4f_f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    const int steps = K / 128;
    if (steps > 0) {
        wfetch_rel(0);
        stash_all(0);
        nv4f_lds_sync();
        if (1 < steps) wfetch_rel(1);

        if (any_live) {
            nv4f_i32x2 rx = *reinterpret_cast<const nv4f_i32x2*>(xrow);
            auto run_step = [&](int rel, int buf) {
                Nv4Lut lut{};
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    if (kk == 1) lut = nv4f_make_lut(nv4f_e4m3f(rs & 0xffu) * cfold);
                    else if (kk == 2) lut = nv4f_make_lut(nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
                    else if (kk == 3) lut = nv4f_make_lut(nv4f_e4m3f((rs >> 16) & 0xffu) * cfold);
                    else if (kk == 4) lut = nv4f_make_lut(nv4f_e4m3f(rs >> 24) * cfold);
#pragma unroll
                    for (int jb = 0; jb < 4; jb += 2) {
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
                        const nv4f_i32x2 b0 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + jb * 32 + lane]);
                        const nv4f_i32x2 b1 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + (jb + 1) * 32 + lane]);
                        acc[jb] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx, b0, acc[jb]);
                        acc[jb + 1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx, b1, acc[jb + 1]);
                    }
                    if (kk + 1 < NK) rx = *reinterpret_cast<const nv4f_i32x2*>(xrow + xoff(rel, kk + 1));
                    else rx = *reinterpret_cast<const nv4f_i32x2*>(xrow + xoff(rel + 1, 0));
                    if (kk == 4) wfetch_rel(rel + 2);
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
#pragma nounroll
                for (int kk = 0; kk < NK; ++kk) {
#pragma unroll
                    for (int jb = 0; jb < 4; jb += 2) {
                        const nv4f_i32x2 b0 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + jb * 32 + lane]);
                        const nv4f_i32x2 b1 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + (jb + 1) * 32 + lane]);
                        acc[jb] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx, b0, acc[jb]);
                        acc[jb + 1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx, b1, acc[jb + 1]);
                    }
                    if (kk + 1 < NK) rx = *reinterpret_cast<const nv4f_i32x2*>(xrow + xoff(t, kk + 1));
                    else if (hn) rx = *reinterpret_cast<const nv4f_i32x2*>(xrow + xoff(t + 1, 0));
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
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int t_out = bx * BN_TILES + j;
        if (t_out >= a.tiles) break;
        const Nv4Fp8Tile ot = nv4f_tile(a, t_out);
        const int col = ot.col + c16;
        const float fc = ot.cfold[c16] * ot.global;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int row = rbase + e;
            if (row >= a.m) continue;
            const float v = acc[j][e] * a.xsc[row] * fc;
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
