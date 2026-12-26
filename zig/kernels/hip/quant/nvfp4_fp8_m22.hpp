#pragma once

// High-occupancy ONE_LOAD exact-CU-fill DTVB kernels for gfx12 NVFP4 W4A8:
//   - nv4_fp8_b144_wn3<WM>: BM=WM*16, BN=144 (9 tiles -> 61 CTAs on N=8704), WN=3, TN=3, ONE_LOAD.
//   - nv4_fp8_w128_tm1<WM, PAIR>: BM=WM*16, BN=128, WN=2, TM=1, TN=4, ONE_LOAD (mlp_gu M=49..96).
// Accumulation order and epilogue math are bit-for-bit identical to nv4_fp8_dtvb.

namespace tf {
namespace rocm {

#if TF_DEVICE_WMMA_GFX12

template <int WM, int BAND = 4, bool NT = false, bool RX2 = true>
__device__ __forceinline__ void nv4_fp8_b144_wn3(const Nv4Fp8Args& a) {
    static_assert(WM >= 6, "WM*3*32 must cover 576 ONE_LOAD threads");
    constexpr int BN_TILES = 9;
    constexpr int WN = 3;
    constexpr int TN = 3;
    constexpr int NK = 8;
    constexpr int SLICE = BN_TILES * 32;
    constexpr int BM = WM * 16;
    constexpr int LOAD_T = 576;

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

    const Nv4Fp8Tile wt0 = nv4f_tile(a, 0);
    const uint8_t* wptr = wt0.rec;
    int sdelta = 2048;
    float cfold = 0.0f;
    int w_lds0 = 0;
    if (tid < LOAD_T) {
        const int pc = tid >= 288 ? 1 : 0;
        const int rem_p = pc ? (tid - 288) : tid;
        const int hk = rem_p >= 144 ? 1 : 0;
        const int c = hk ? (rem_p - 144) : rem_p;
        const int t_load = bx * BN_TILES + (c >> 4);
        const bool live_w = t_load < a.tiles;
        const Nv4Fp8Tile wt = nv4f_tile(a, live_w ? t_load : 0);
        const int c_in = c & 15;
        wptr = wt.rec + c_in * 16 + hk * 256 + pc * 512;
        sdelta = 2048 - c_in * 8 - hk * 128 - pc * 512 + pc * 2;
        cfold = live_w ? (1.0f / wt.cfold[c_in]) : 0.0f;
        w_lds0 = (pc * 4 + 2 * hk) * SLICE + ((c >> 4) * 32) + c_in;
    }

    const int wrow0 = m0 + wm * 16;
    const bool any_live = wrow0 < a.m;
    const int r = wrow0 + (lane & 15);
    const uint8_t* xrow = a.x + static_cast<long long>(r < a.m ? r : a.m - 1) * K + 8 * (lane >> 4);
    const int rbase = wrow0 + 8 * (lane >> 4);

    nv4f_u32x4 rw;
    uint32_t rs = 0;
    auto wfetch_rel = [&](int rel) {
        if (tid < LOAD_T) {
            const int q_base = rel * 2;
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
    auto stash_all = [&](int buf) {
        if (tid < LOAD_T) {
            stash_pair(buf, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3b<0>(rs) * cfold);
            stash_pair(buf, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3b<1>(rs) * cfold);
        }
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
        wfetch_rel(0);
        stash_all(0);
        nv4f_lds_sync();
        if (1 < steps) wfetch_rel(1);

        if (any_live) {
            auto run_step = [&](int rel, int buf) {
                nv4f_i32x2 rx[NK];
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    rx[kk] = *reinterpret_cast<const nv4f_i32x2*>(xrow + xoff(rel, kk));
                }
                stash_all(buf ^ 1);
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
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + (wn * TN + j) * 32 + lane]);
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
    nv4f_store_row<TN, false>(a, acc, bx * BN_TILES + wn * TN, TN, rbase, lane & 15);
}

template <int WM, bool PAIR, int BAND = 4, bool NT = false, bool RX2 = true, bool FUSE_Q256 = false,
          bool LUT_LDS = false>
__device__ __forceinline__ void nv4_fp8_w128_tm1(const Nv4Fp8Args& a, const Nv4Fp8PairQ256* q256 = nullptr) {
    static_assert(WM >= 8, "WM*2*32 must cover 512 ONE_LOAD threads");
    constexpr int BN_TILES = 8;
    constexpr int TN = 4;
    constexpr int NK = 8;
    constexpr int SLICE = BN_TILES * 32;
    constexpr int BM = WM * 16;

    __shared__ __attribute__((aligned(16))) nv4f_u32x2 ws[2][NK * SLICE];
    __shared__ __attribute__((aligned(16))) nv4f_u32x2 lut_s[LUT_LDS ? 162 : 1];

    int bx, by;
    nv4f_band<BAND>(bx, by);
    const int m0 = __builtin_amdgcn_readfirstlane(by * BM);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int K = a.k;
    const int blocks = K / kNv4Fp8Block;

    const uint8_t* wptr = a.mem[0].pack;
    int sdelta = 2048;
    float cfold = 0.0f;
    int w_lds0 = 0;
    if (tid < 512) {
        const int c = tid & 127;
        const int hk = (tid >> 7) & 1;
        const int pc = tid >> 8;
        if constexpr (PAIR) {
            const int is_up = c >= 64 ? 1 : 0;
            const int ch = c & 63;
            const int t_load = bx * 4 + (ch >> 4);
            const bool live_w = t_load < a.tiles;
            const int c_in = ch & 15;
            const long long tile_bytes = static_cast<long long>(blocks) * kNv4Fp8Record;
            const uint8_t* rec = (is_up ? a.mem[1].pack : a.mem[0].pack)
                + static_cast<long long>(live_w ? t_load : 0) * tile_bytes;
            wptr = rec + c_in * 16 + hk * 256 + pc * 512;
            sdelta = 2048 - c_in * 8 - hk * 128 - pc * 512 + pc * 2;
            cfold = live_w ? (1.0f / (is_up ? a.mem[1].cfold : a.mem[0].cfold)[t_load * 16 + c_in]) : 0.0f;
        } else {
            const int t_load = bx * 8 + (c >> 4);
            const bool live_w = t_load < a.tiles;
            const Nv4Fp8Tile wt = nv4f_tile(a, live_w ? t_load : 0);
            const int c_in = c & 15;
            wptr = wt.rec + c_in * 16 + hk * 256 + pc * 512;
            sdelta = 2048 - c_in * 8 - hk * 128 - pc * 512 + pc * 2;
            cfold = live_w ? (1.0f / wt.cfold[c_in]) : 0.0f;
        }
        w_lds0 = (pc * 4 + 2 * hk) * SLICE + ((c >> 4) * 32) + (c & 15);
    }

    const int wrow0 = m0 + wm * 16;
    const bool any_live = wrow0 < a.m;
    const int r = wrow0 + (lane & 15);
    const uint8_t* xrow = a.x + static_cast<long long>(r < a.m ? r : a.m - 1) * K + 8 * (lane >> 4);
    const int rbase = wrow0 + 8 * (lane >> 4);

    nv4f_u32x4 rw;
    uint32_t rs = 0;
    auto wfetch_rel = [&](int rel) {
        if (tid < 512) {
            const int q_base = rel * 2;
            const long long rb = static_cast<long long>(q_base >> 2) * kNv4Fp8Record;
            const int sub = q_base & 3;
            rw = nv4f_wload<NT>(wptr + rb + sub * 512);
            rs = *reinterpret_cast<const uint16_t*>(wptr + rb + sdelta + sub * 2);
        }
    };
    auto stash_pair = [&](int buf, int idx0, int idx1, unsigned w0, unsigned w1, float sc) {
        const Nv4Lut lut = LUT_LDS ? nv4f_make_lut_lds(sc, lut_s) : nv4f_make_lut(sc);
        ws[buf][idx0] = nv4f_dq8_lut(w0, lut);
        ws[buf][idx1] = nv4f_dq8_lut(w1, lut);
    };
    auto stash_all = [&](int buf) {
        if (tid < 512) {
            stash_pair(buf, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3b<0>(rs) * cfold);
            stash_pair(buf, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3b<1>(rs) * cfold);
        }
    };
    auto xoff = [](int rel, int kk) {
        const int q_abs = rel * 2 + (kk >> 2);
        const int k4 = kk & 3;
        return (q_abs >> 2) * 256 + (q_abs & 3) * 32 + (k4 >> 1) * 128 + (k4 & 1) * 16;
    };
    auto b_tile = [&](int j) -> int {
        if constexpr (PAIR) return (j < 2) ? (wn * 2 + j) : (4 + wn * 2 + (j - 2));
        else return wn * 4 + j;
    };

    nv4f_f32x8 acc[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[j] = nv4f_f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    const int steps = K / 128;
    if (steps > 0) {
        if constexpr (LUT_LDS) nv4f_load_lut_lds(tid, lut_s);
        wfetch_rel(0);
        if constexpr (LUT_LDS) nv4f_lds_sync();
        stash_all(0);
        nv4f_lds_sync();
        if (1 < steps) wfetch_rel(1);

        if (any_live) {
            if constexpr (PAIR) {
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
                        nv4f_i32x2 b[TN];
#pragma unroll
                        for (int j = 0; j < TN; ++j) {
                            b[j] = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + b_tile(j) * 32 + lane]);
                        }
                        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                        for (int j = 0; j < TN; ++j) {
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
                auto run_step = [&](int rel, int buf) {
                    nv4f_i32x2 rx[NK];
#pragma unroll
                    for (int kk = 0; kk < NK; ++kk) {
                        rx[kk] = *reinterpret_cast<const nv4f_i32x2*>(xrow + xoff(rel, kk));
                    }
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
                    const bool hn = (s + t + 1 < steps);
                    const bool hw2 = (s + t + 2 < steps);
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
            }
        } else {
            for (int s = 0; s < steps; ++s) {
                if (s + 1 < steps) {
                    stash_all((s & 1) ^ 1);
                    if (s + 2 < steps) wfetch_rel(s + 2);
                    nv4f_lds_sync();
                }
            }
            if constexpr (!FUSE_Q256) return;
        }
    }

    if constexpr (FUSE_Q256 && PAIR) {
        if (any_live) {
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
        nv4f_pair_q256_tail<BM, WM * 2 * 32>(a, q256, bx, by, &ws[0][0]);
        return;
    }

    if (!any_live) return;
    const int c16 = lane & 15;
    if constexpr (PAIR) {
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
    } else {
        nv4f_store_row<TN, false>(a, acc, bx * 8 + wn * 4, TN, rbase, c16);
    }
}


#endif

}  // namespace rocm
}  // namespace tf
