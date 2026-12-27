#pragma once

// Exact-CU-fill non-pow2 BN DTVB kernels for gfx12 NVFP4 W4A8:
//   - nv4_fp8_wn1<BN_TILES, W, BLK256>: WN=1, TM=1, TN=BN_TILES (BN=112 -> 60 CTAs on N=6656;
//     BN=144 -> 61 CTAs on N=8704), inline BLK256 xsc load (0 live scale VGPRs across K-loop),
//     exact 16-row granularity per wave, 0 spills, 0 scratch.
//   - nv4_fp8_b144_18w: BM=96, BN=144, 18 waves (WM=6, WN=3, TM=1, TN=3), exact 1-load/thread,
//     36 KiB LDS, 61 CTAs on qkvg (M=33..96).
// Accumulation order and epilogue math are bit-for-bit identical to nv4_fp8_dtvb.

namespace tf {
namespace rocm {

#if TF_DEVICE_WMMA_GFX12

template <int BN_TILES, int W, bool BLK256, int BAND = 4, bool NT = false, bool RX2 = true, bool LUT_LDS = false>
__device__ __forceinline__ void nv4_fp8_wn1(const Nv4Fp8Args& a) {
    constexpr int BN = BN_TILES * 16;
    constexpr int BM = W * 16;
    constexpr int NK = 8;
    constexpr int SLICE = BN_TILES * 32;
    constexpr int LOAD_T = BN * 4;
    constexpr int THR = W * 32;
    constexpr bool ONE_LOAD = (THR >= LOAD_T);
    constexpr bool TWO_LOAD = (!ONE_LOAD && THR >= BN * 2);
    static_assert(ONE_LOAD || TWO_LOAD, "W*32 must be >= BN*2");
    static_assert(!LUT_LDS || THR >= 162, "LUT_LDS requires at least 162 threads");

    __shared__ __attribute__((aligned(16))) nv4f_u32x2 ws[2][NK * SLICE];
    __shared__ __attribute__((aligned(16))) nv4f_u32x2 lut_s[LUT_LDS ? 162 : 1];

    int bx, by;
    nv4f_band<BAND>(bx, by);
    const int m0 = __builtin_amdgcn_readfirstlane(by * BM);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int K = a.k;

    const Nv4Fp8Tile wt0 = nv4f_tile(a, 0);
    const uint8_t* wptr = wt0.rec;
    int sdelta = 2048;
    float cfold = 0.0f;
    int w_lds0 = 0;
    int w_lds1 = 0;
    if constexpr (ONE_LOAD) {
        if (tid < LOAD_T) {
            const int pc = tid >= (BN * 2) ? 1 : 0;
            const int rem_p = pc ? (tid - BN * 2) : tid;
            const int hk = rem_p >= BN ? 1 : 0;
            const int c = hk ? (rem_p - BN) : rem_p;
            const int t_load = bx * BN_TILES + (c >> 4);
            const bool live_w = t_load < a.tiles;
            const Nv4Fp8Tile wt = nv4f_tile(a, live_w ? t_load : 0);
            const int c_in = c & 15;
            wptr = wt.rec + c_in * 16 + hk * 256 + pc * 512;
            sdelta = 2048 - c_in * 8 - hk * 128 - pc * 512 + pc * 2;
            cfold = live_w ? (1.0f / wt.cfold[c_in]) : 0.0f;
            w_lds0 = (pc * 4 + 2 * hk) * SLICE + ((c >> 4) * 32) + c_in;
        }
    } else {
        if (tid < BN * 2) {
            const int hk = tid >= BN ? 1 : 0;
            const int c = hk ? (tid - BN) : tid;
            const int t_load = bx * BN_TILES + (c >> 4);
            const bool live_w = t_load < a.tiles;
            const Nv4Fp8Tile wt = nv4f_tile(a, live_w ? t_load : 0);
            const int c_in = c & 15;
            wptr = wt.rec + c_in * 16 + hk * 256;
            sdelta = 2048 - c_in * 8 - hk * 128;
            cfold = live_w ? (1.0f / wt.cfold[c_in]) : 0.0f;
            w_lds0 = (2 * hk) * SLICE + ((c >> 4) * 32) + c_in;
            w_lds1 = (4 + 2 * hk) * SLICE + ((c >> 4) * 32) + c_in;
        }
    }

    const int wrow0 = m0 + wave * 16;
    const bool any_live = wrow0 < a.m;
    const int rem = a.m - 1 - wrow0;
    const int r = wrow0 + (lane & 15);
    const uint8_t* xrow = a.x + static_cast<long long>(r < a.m ? r : a.m - 1) * K + 8 * (lane >> 4);
    const int rbase = wrow0 + 8 * (lane >> 4);

    nv4f_u32x4 rw0, rw1;
    uint32_t rs = 0;
    auto wfetch_rel = [&](int rel) {
        const int q_base = rel * 2;
        const long long rb = static_cast<long long>(q_base >> 2) * kNv4Fp8Record;
        const int sub = q_base & 3;
        if constexpr (ONE_LOAD) {
            if (tid < LOAD_T) {
                rw0 = nv4f_wload<NT>(wptr + rb + sub * 512);
                rs = *reinterpret_cast<const uint16_t*>(wptr + rb + sdelta + sub * 2);
            }
        } else {
            if (tid < BN * 2) {
                rw0 = nv4f_wload<NT>(wptr + rb + sub * 512);
                rw1 = nv4f_wload<NT>(wptr + rb + (sub + 1) * 512);
                rs = *reinterpret_cast<const uint32_t*>(wptr + rb + sdelta + sub * 2);
            }
        }
    };
    auto stash_pair = [&](int buf, int idx0, int idx1, unsigned w0, unsigned w1, float sc) {
        const Nv4Lut lut = LUT_LDS ? nv4f_make_lut_lds(sc, lut_s) : nv4f_make_lut(sc);
        ws[buf][idx0] = nv4f_dq8_lut(w0, lut);
        ws[buf][idx1] = nv4f_dq8_lut(w1, lut);
    };
    auto stash_all = [&](int buf) {
        if constexpr (ONE_LOAD) {
            if (tid < LOAD_T) {
                stash_pair(buf, w_lds0, w_lds0 + 16, rw0[0], rw0[1], nv4f_e4m3b<0>(rs) * cfold);
                stash_pair(buf, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw0[2], rw0[3], nv4f_e4m3b<1>(rs) * cfold);
            }
        } else {
            if (tid < BN * 2) {
                stash_pair(buf, w_lds0, w_lds0 + 16, rw0[0], rw0[1], nv4f_e4m3b<0>(rs) * cfold);
                stash_pair(buf, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw0[2], rw0[3], nv4f_e4m3b<1>(rs) * cfold);
                stash_pair(buf, w_lds1, w_lds1 + 16, rw1[0], rw1[1], nv4f_e4m3b<2>(rs) * cfold);
                stash_pair(buf, w_lds1 + SLICE, w_lds1 + SLICE + 16, rw1[2], rw1[3], nv4f_e4m3b<3>(rs) * cfold);
            }
        }
    };
    auto xoff = [](int rel, int kk) {
        const int q_abs = rel * 2 + (kk >> 2);
        const int k4 = kk & 3;
        return (q_abs >> 2) * 256 + (q_abs & 3) * 32 + (k4 >> 1) * 128 + (k4 & 1) * 16;
    };

    nv4f_f32x8 acc[BN_TILES];
    nv4f_f32x8 tot[BLK256 ? BN_TILES : 1];
#pragma unroll
    for (int j = 0; j < BN_TILES; ++j) acc[j] = nv4f_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    if constexpr (BLK256) {
#pragma unroll
        for (int j = 0; j < BN_TILES; ++j) tot[j] = nv4f_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    // Wave-uniform scalar prefetch of xsc for ONE_LOAD BLK256 (s_load -> kmcnt, 0 spills); inline for TWO_LOAD.
    constexpr bool SC_PREFETCH = BLK256 && ONE_LOAD;
    float sc_lo[SC_PREFETCH ? 8 : 1];
    float sc_hi[SC_PREFETCH ? 8 : 1];
    const float* sc_ptr = a.xsc + wrow0;
    auto prefetch_sc = [&](int blk) {
        if constexpr (SC_PREFETCH) {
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
    auto apply_sc = [&](int blk) {
        if constexpr (SC_PREFETCH) {
            const bool hi = (lane >= 16);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float s = hi ? sc_hi[e] : sc_lo[e];
#pragma unroll
                for (int j = 0; j < BN_TILES; ++j) {
                    tot[j][e] = fmaf(acc[j][e], s, tot[j][e]);
                    acc[j][e] = 0.0f;
                }
            }
        } else if constexpr (BLK256) {
            const float* p = a.xsc + static_cast<long long>(blk) * a.m;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int re = rbase + e;
                const float s = p[re < a.m ? re : a.m - 1];
#pragma unroll
                for (int j = 0; j < BN_TILES; ++j) {
                    tot[j][e] = fmaf(acc[j][e], s, tot[j][e]);
                    acc[j][e] = 0.0f;
                }
            }
        }
    };

    const int steps = K / 128;
    if (steps > 0) {
        if constexpr (LUT_LDS) nv4f_load_lut_lds(tid, lut_s);
        wfetch_rel(0);
        if constexpr (LUT_LDS) nv4f_lds_sync();
        stash_all(0);
        nv4f_lds_sync();
        if (1 < steps) wfetch_rel(1);

        if (any_live) {
            if constexpr (!BLK256) {
                // Stage B[0..BN_TILES-1] per K-slice with sched_barrier(0) to curb VGPR pressure and unroll 2-step tail.
                auto run_step = [&](int rel, int buf, bool do_stash, bool do_fetch) {
                    nv4f_i32x2 rx[NK];
#pragma unroll
                    for (int kk = 0; kk < NK; ++kk) {
                        rx[kk] = *reinterpret_cast<const nv4f_i32x2*>(xrow + xoff(rel, kk));
                    }
                    if (do_stash) stash_all(buf ^ 1);
                    if (do_fetch) wfetch_rel(rel + 2);
#pragma unroll
                    for (int kk = 0; kk < NK; ++kk) {
                        nv4f_i32x2 b[BN_TILES];
#pragma unroll
                        for (int j = 0; j < BN_TILES; ++j) {
                            b[j] = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + j * 32 + lane]);
                        }
                        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                        for (int j = 0; j < BN_TILES; ++j) {
                            acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[kk], b[j], acc[j]);
                        }
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    if (do_stash) nv4f_lds_sync();
                };

                int s = 0;
                for (; s + 2 <= steps - 2; s += 2) {
                    run_step(0, 0, true, true);
                    run_step(1, 1, true, true);
                    xrow += 256;
                    wptr += kNv4Fp8Record;
                }
                if (s + 2 == steps) {
                    run_step(0, 0, true, false);
                    run_step(1, 1, false, false);
                }
            } else {
                // Decouple L1-hot X loads from DRAM wfetch and double-buffer B reads for BLK256 BN>=112.
                auto run_step = [&](int rel, int buf) {
                    nv4f_i32x2 rx[NK];
#pragma unroll
                    for (int kk = 0; kk < NK; ++kk) {
                        rx[kk] = *reinterpret_cast<const nv4f_i32x2*>(xrow + xoff(rel, kk));
                    }
                    stash_all(buf ^ 1);
                    wfetch_rel(rel + 2);
                    if constexpr (BN_TILES >= 7) {
#pragma unroll
                        for (int kk = 0; kk < NK; ++kk) {
                            nv4f_i32x2 b0 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + 0 * 32 + lane]);
                            nv4f_i32x2 b1 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + 1 * 32 + lane]);
#pragma unroll
                            for (int j = 0; j < BN_TILES; ++j) {
                                nv4f_i32x2 bn{};
                                if (j + 2 < BN_TILES) {
                                    bn = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + (j + 2) * 32 + lane]);
                                }
                                acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[kk], b0, acc[j]);
                                b0 = b1;
                                b1 = bn;
                            }
                        }
                    } else {
#pragma unroll
                        for (int kk = 0; kk < NK; ++kk) {
#pragma unroll
                            for (int j = 0; j < BN_TILES; ++j) {
                                const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + j * 32 + lane]);
                                acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[kk], b, acc[j]);
                            }
                        }
                    }
                    nv4f_lds_sync();
                };

                int s = 0;
                for (; s + 2 <= steps - 2; s += 2) {
                    if constexpr (SC_PREFETCH) prefetch_sc(s >> 1);
                    run_step(0, 0);
                    run_step(1, 1);
                    apply_sc(s >> 1);
                    xrow += 256;
                    wptr += kNv4Fp8Record;
                }
#pragma nounroll
                for (int t = 0; s + t < steps; ++t) {
                    const int buf = (s + t) & 1;
                    const bool hn = (s + t + 1 < steps);
                    const bool hw2 = (s + t + 2 < steps);
                    if constexpr (SC_PREFETCH) {
                        if (((s + t) & 1) == 0) prefetch_sc((s + t) >> 1);
                    }
                    for (int kk = 0; kk < NK; ++kk) {
                        const nv4f_i32x2 rx = *reinterpret_cast<const nv4f_i32x2*>(xrow + xoff(t, kk));
#pragma unroll
                        for (int j = 0; j < BN_TILES; ++j) {
                            const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + j * 32 + lane]);
                            acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx, b, acc[j]);
                        }
                    }
                    if (((s + t) & 1) == 1) apply_sc((s + t) >> 1);
                    if (hn) {
                        stash_all(buf ^ 1);
                        if (hw2) wfetch_rel(t + 2);
                        nv4f_lds_sync();
                    }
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
    const auto& out_acc = [&]() -> const nv4f_f32x8 (&)[BN_TILES] {
        if constexpr (BLK256) return tot;
        else return acc;
    }();
    nv4f_store_row<BN_TILES, BLK256>(a, out_acc, bx * BN_TILES, BN_TILES, rbase, lane & 15);
}

// BM=96, BN=144, 128-K/sync, 576 threads (WM=6, WN=3, TM=1, TN=3), exact 1-load/thread, 36-38 KiB LDS.
template <int BAND = 4, bool NT = false, bool RX2 = true, bool LUT_LDS = false>
__device__ __forceinline__ void nv4_fp8_b144_18w(const Nv4Fp8Args& a) {
    constexpr int BN_TILES = 9;
    constexpr int WN = 3;
    constexpr int TN = 3;
    constexpr int NK = 8;
    constexpr int SLICE = BN_TILES * 32;

    __shared__ __attribute__((aligned(16))) nv4f_u32x2 ws[2][NK * SLICE];
    __shared__ __attribute__((aligned(16))) nv4f_u32x2 lut_s[LUT_LDS ? 162 : 1];

    int bx, by;
    nv4f_band<BAND>(bx, by);
    const int m0 = __builtin_amdgcn_readfirstlane(by * 96);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave / WN;
    const int wn = wave % WN;
    const int K = a.k;

    const int pc = tid >= 288 ? 1 : 0;
    const int rem_p = pc ? (tid - 288) : tid;
    const int hk = rem_p >= 144 ? 1 : 0;
    const int c = hk ? (rem_p - 144) : rem_p;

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
    const int r = wrow0 + (lane & 15);
    const uint8_t* xrow = a.x + static_cast<long long>(r < a.m ? r : a.m - 1) * K + 8 * (lane >> 4);
    const int rbase = wrow0 + 8 * (lane >> 4);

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
        const Nv4Lut lut = LUT_LDS ? nv4f_make_lut_lds(sc, lut_s) : nv4f_make_lut(sc);
        ws[buf][idx0] = nv4f_dq8_lut(w0, lut);
        ws[buf][idx1] = nv4f_dq8_lut(w1, lut);
    };
    auto xoff = [](int rel, int kk) {
        const int q_abs = rel * 2 + (kk >> 2);
        const int k4 = kk & 3;
        return (q_abs >> 2) * 256 + (q_abs & 3) * 32 + (k4 >> 1) * 128 + (k4 & 1) * 16;
    };

    nv4f_f32x8 acc[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[j] = nv4f_f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    const int steps = K / 128;
    if (steps > 0) {
        if constexpr (LUT_LDS) nv4f_load_lut_lds(tid, lut_s);
        wfetch_rel(0);
        if constexpr (LUT_LDS) nv4f_lds_sync();
        stash_pair(0, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3b<0>(rs) * cfold);
        stash_pair(0, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3b<1>(rs) * cfold);
        nv4f_lds_sync();
        if (1 < steps) wfetch_rel(1);

        if (any_live) {
            auto run_step = [&](int rel, int buf, bool do_stash, bool do_fetch) {
                nv4f_i32x2 rx[NK];
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    rx[kk] = *reinterpret_cast<const nv4f_i32x2*>(xrow + xoff(rel, kk));
                }
                if (do_stash) {
                    stash_pair(buf ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3b<0>(rs) * cfold);
                    stash_pair(buf ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3b<1>(rs) * cfold);
                }
                if (do_fetch) wfetch_rel(rel + 2);
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + (wn * TN + j) * 32 + lane]);
                        acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx[kk], b, acc[j]);
                    }
                }
                if (do_stash) nv4f_lds_sync();
            };

            int s = 0;
            for (; s + 2 <= steps - 2; s += 2) {
                run_step(0, 0, true, true);
                run_step(1, 1, true, true);
                xrow += 256;
                wptr += kNv4Fp8Record;
            }
            if (s + 2 == steps) {
                run_step(0, 0, true, false);
                run_step(1, 1, false, false);
            }
        } else {
            for (int s = 0; s < steps; ++s) {
                if (s + 1 < steps) {
                    const int buf = s & 1;
                    stash_pair(buf ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3b<0>(rs) * cfold);
                    stash_pair(buf ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3b<1>(rs) * cfold);
                    if (s + 2 < steps) wfetch_rel(s + 2);
                    nv4f_lds_sync();
                }
            }
            return;
        }
    }

    if (!any_live) return;
    nv4f_store_row<TN, false>(a, acc, bx * BN_TILES + wn * TN, TN, rbase, lane & 15);
}

#endif

}  // namespace rocm
}  // namespace tf
