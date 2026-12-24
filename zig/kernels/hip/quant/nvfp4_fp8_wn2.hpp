#pragma once

// WN=2 ONE_LOAD exact-CU-fill DTVB kernels for gfx12 NVFP4 W4A8 (DFlash-2 qkv/o):
//   - nv4_fp8_b112_wn2<W>: BM=(W/2)*16, BN=112 (7 tiles -> 60 CTAs on N=6656), WN=2, TM=1, ONE_LOAD.
//   - nv4_fp8_wn2_16w_rr<BN_TILES>: BM=256, BN=BN_TILES*16 (96/112), WM=8, WN=2, TM=2 RR, ONE_LOAD.
// Accumulation order and epilogue math are bit-for-bit identical to nv4_fp8_dtvb.

namespace tf {
namespace rocm {

#if TF_DEVICE_WMMA_GFX12

template <int W, int BAND = 4, bool NT = false, bool RX2 = true>
__device__ __forceinline__ void nv4_fp8_b112_wn2(const Nv4Fp8Args& a) {
    static_assert(W >= 14 && (W % 2 == 0), "W*32 must cover 448 ONE_LOAD threads with WN=2");
    constexpr int BN_TILES = 7;
    constexpr int BN = BN_TILES * 16;
    constexpr int WM = W / 2;
    constexpr int BM = WM * 16;
    constexpr int NK = 8;
    constexpr int SLICE = BN_TILES * 32;
    constexpr int LOAD_T = BN * 4;

    __shared__ __attribute__((aligned(16))) nv4f_u32x2 ws[2][NK * SLICE];

    int bx, by;
    nv4f_band<BAND>(bx, by);
    const int m0 = __builtin_amdgcn_readfirstlane(by * BM);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int K = a.k;

    const uint8_t* wptr = nullptr;
    int sdelta = 0;
    float cfold = 0.0f;
    bool live_w = false;
    int w_lds0 = 0;
    if (tid < LOAD_T) {
        const int pc = tid >= (BN * 2) ? 1 : 0;
        const int rem_p = pc ? (tid - BN * 2) : tid;
        const int hk = rem_p >= BN ? 1 : 0;
        const int c = hk ? (rem_p - BN) : rem_p;
        const int t_load = bx * BN_TILES + (c >> 4);
        live_w = t_load < a.tiles;
        if (live_w) {
            const Nv4Fp8Tile wt = nv4f_tile(a, t_load);
            const int c_in = c & 15;
            wptr = wt.rec + c_in * 16 + hk * 256 + pc * 512;
            sdelta = 2048 - c_in * 8 - hk * 128 - pc * 512 + pc * 2;
            cfold = 1.0f / wt.cfold[c_in];
        }
        w_lds0 = (pc * 4 + 2 * hk) * SLICE + ((c >> 4) * 32) + (c & 15);
    }

    const int wrow0 = m0 + wm * 16;
    const bool any_live = wrow0 < a.m;
    const int r = wrow0 + (lane & 15);
    const uint8_t* xrow = a.x + static_cast<long long>(r < a.m ? r : a.m - 1) * K + 8 * (lane >> 4);
    const int rbase = wrow0 + 8 * (lane >> 4);
    const int n_base = wn ? 4 : 0;
    const int tn = wn ? 3 : 4;

    nv4f_u32x4 rw;
    uint32_t rs = 0;
    auto wfetch_rel = [&](int rel) {
        if (!live_w) {
            rw = nv4f_u32x4{0, 0, 0, 0};
            rs = 0;
            return;
        }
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
    auto stash_all = [&](int buf) {
        if (tid < LOAD_T) {
            stash_pair(buf, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
            stash_pair(buf, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
        }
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
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    nv4f_i32x2 rx_nxt{};
                    if constexpr (RX2) {
                        rx_nxt = *reinterpret_cast<const nv4f_i32x2*>(xrow + ((kk + 1 < NK) ? xoff(rel, kk + 1) : xoff(rel + 1, 0)));
                    }
                    if (tid < LOAD_T) {
                        if (kk == 2) stash_pair(buf ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
                        else if (kk == 4) stash_pair(buf ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (j < tn) {
                            const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + (n_base + j) * 32 + lane]);
                            acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx, b, acc[j]);
                        }
                    }
                    if constexpr (RX2) {
                        rx = rx_nxt;
                    } else {
                        rx = *reinterpret_cast<const nv4f_i32x2*>(xrow + ((kk + 1 < NK) ? xoff(rel, kk + 1) : xoff(rel + 1, 0)));
                    }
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
                for (int kk = 0; kk < NK; ++kk) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (j < tn) {
                            const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + (n_base + j) * 32 + lane]);
                            acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx, b, acc[j]);
                        }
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
    nv4f_store_row<4, false>(a, acc, bx * BN_TILES + n_base, tn, rbase, lane & 15);
}

template <int BN_TILES, int BAND = 4, bool NT = false, bool RX2 = true>
__device__ __forceinline__ void nv4_fp8_wn2_16w_rr(const Nv4Fp8Args& a) {
    static_assert(BN_TILES == 6 || BN_TILES == 7, "BN=96 or BN=112 with 512 ONE_LOAD threads");
    constexpr int BN = BN_TILES * 16;
    constexpr int WM = 8;
    constexpr int BM = 256;
    constexpr int NK = 8;
    constexpr int SLICE = BN_TILES * 32;
    constexpr int LOAD_T = BN * 4;
    constexpr int TN_MAX = (BN_TILES + 1) / 2;

    __shared__ __attribute__((aligned(16))) nv4f_u32x2 ws[2][NK * SLICE];

    int bx, by;
    nv4f_band<BAND>(bx, by);
    const int m0 = __builtin_amdgcn_readfirstlane(by * BM);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int K = a.k;

    const uint8_t* wptr = nullptr;
    int sdelta = 0;
    float cfold = 0.0f;
    bool live_w = false;
    int w_lds0 = 0;
    if (tid < LOAD_T) {
        const int pc = tid >= (BN * 2) ? 1 : 0;
        const int rem_p = pc ? (tid - BN * 2) : tid;
        const int hk = rem_p >= BN ? 1 : 0;
        const int c = hk ? (rem_p - BN) : rem_p;
        const int t_load = bx * BN_TILES + (c >> 4);
        live_w = t_load < a.tiles;
        if (live_w) {
            const Nv4Fp8Tile wt = nv4f_tile(a, t_load);
            const int c_in = c & 15;
            wptr = wt.rec + c_in * 16 + hk * 256 + pc * 512;
            sdelta = 2048 - c_in * 8 - hk * 128 - pc * 512 + pc * 2;
            cfold = 1.0f / wt.cfold[c_in];
        }
        w_lds0 = (pc * 4 + 2 * hk) * SLICE + ((c >> 4) * 32) + (c & 15);
    }

    const int r0_base = m0 + wm * 16;
    const int r1_base = m0 + (WM + wm) * 16;
    const bool live0 = r0_base < a.m;
    const bool live1 = r1_base < a.m;
    const int r0 = r0_base + (lane & 15);
    const int r1 = r1_base + (lane & 15);
    const uint8_t* xrow0 = a.x + static_cast<long long>(r0 < a.m ? r0 : a.m - 1) * K + 8 * (lane >> 4);
    const uint8_t* xrow1 = a.x + static_cast<long long>(r1 < a.m ? r1 : a.m - 1) * K + 8 * (lane >> 4);
    const int n_base = wn ? TN_MAX : 0;
    const int tn = wn ? (BN_TILES - TN_MAX) : TN_MAX;

    nv4f_u32x4 rw;
    uint32_t rs = 0;
    auto wfetch_rel = [&](int rel) {
        if (!live_w) {
            rw = nv4f_u32x4{0, 0, 0, 0};
            rs = 0;
            return;
        }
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
    auto stash_all = [&](int buf) {
        if (tid < LOAD_T) {
            stash_pair(buf, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
            stash_pair(buf, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
        }
    };
    auto xoff = [](int rel, int kk) {
        const int q_abs = rel * 2 + (kk >> 2);
        const int k4 = kk & 3;
        return (q_abs >> 2) * 256 + (q_abs & 3) * 32 + (k4 >> 1) * 128 + (k4 & 1) * 16;
    };

    nv4f_f32x8 acc[2][TN_MAX];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < TN_MAX; ++j) acc[i][j] = nv4f_f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    const int steps = K / 128;
    if (steps > 0) {
        wfetch_rel(0);
        stash_all(0);
        nv4f_lds_sync();
        if (1 < steps) wfetch_rel(1);

        if (live1) {
            nv4f_i32x2 rx0 = *reinterpret_cast<const nv4f_i32x2*>(xrow0);
            nv4f_i32x2 rx1 = *reinterpret_cast<const nv4f_i32x2*>(xrow1);
            auto run_step = [&](int rel, int buf) {
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    nv4f_i32x2 rx0_nxt{}, rx1_nxt{};
                    if constexpr (RX2) {
                        const int off = (kk + 1 < NK) ? xoff(rel, kk + 1) : xoff(rel + 1, 0);
                        rx0_nxt = *reinterpret_cast<const nv4f_i32x2*>(xrow0 + off);
                        rx1_nxt = *reinterpret_cast<const nv4f_i32x2*>(xrow1 + off);
                    }
                    if (tid < LOAD_T) {
                        if (kk == 2) stash_pair(buf ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
                        else if (kk == 4) stash_pair(buf ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
                    }
#pragma unroll
                    for (int j = 0; j < TN_MAX; ++j) {
                        if (j < tn) {
                            const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + (n_base + j) * 32 + lane]);
                            acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx0, b, acc[0][j]);
                            acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx1, b, acc[1][j]);
                        }
                    }
                    if constexpr (RX2) {
                        rx0 = rx0_nxt;
                        rx1 = rx1_nxt;
                    } else {
                        const int off = (kk + 1 < NK) ? xoff(rel, kk + 1) : xoff(rel + 1, 0);
                        rx0 = *reinterpret_cast<const nv4f_i32x2*>(xrow0 + off);
                        rx1 = *reinterpret_cast<const nv4f_i32x2*>(xrow1 + off);
                    }
                    if (kk == 4) wfetch_rel(rel + 2);
                }
                nv4f_lds_sync();
            };

            int s = 0;
            for (; s + 2 <= steps - 2; s += 2) {
                run_step(0, 0);
                run_step(1, 1);
                xrow0 += 256;
                xrow1 += 256;
                wptr += kNv4Fp8Record;
            }
#pragma nounroll
            for (int t = 0; s + t < steps; ++t) {
                const int buf = (s + t) & 1;
                const bool hn = (s + t + 1 < steps);
                const bool hw2 = (s + t + 2 < steps);
                for (int kk = 0; kk < NK; ++kk) {
#pragma unroll
                    for (int j = 0; j < TN_MAX; ++j) {
                        if (j < tn) {
                            const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + (n_base + j) * 32 + lane]);
                            acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx0, b, acc[0][j]);
                            acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx1, b, acc[1][j]);
                        }
                    }
                    if (kk + 1 < NK) {
                        const int off = xoff(t, kk + 1);
                        rx0 = *reinterpret_cast<const nv4f_i32x2*>(xrow0 + off);
                        rx1 = *reinterpret_cast<const nv4f_i32x2*>(xrow1 + off);
                    } else if (hn) {
                        const int off = xoff(t + 1, 0);
                        rx0 = *reinterpret_cast<const nv4f_i32x2*>(xrow0 + off);
                        rx1 = *reinterpret_cast<const nv4f_i32x2*>(xrow1 + off);
                    }
                }
                if (hn) {
                    stash_all(buf ^ 1);
                    if (hw2) wfetch_rel(t + 2);
                    nv4f_lds_sync();
                }
            }
        } else if (live0) {
            nv4f_i32x2 rx0 = *reinterpret_cast<const nv4f_i32x2*>(xrow0);
            auto run_step = [&](int rel, int buf) {
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    nv4f_i32x2 rx0_nxt{};
                    if constexpr (RX2) {
                        rx0_nxt = *reinterpret_cast<const nv4f_i32x2*>(xrow0 + ((kk + 1 < NK) ? xoff(rel, kk + 1) : xoff(rel + 1, 0)));
                    }
                    if (tid < LOAD_T) {
                        if (kk == 2) stash_pair(buf ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
                        else if (kk == 4) stash_pair(buf ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
                    }
#pragma unroll
                    for (int j = 0; j < TN_MAX; ++j) {
                        if (j < tn) {
                            const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + (n_base + j) * 32 + lane]);
                            acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx0, b, acc[0][j]);
                        }
                    }
                    if constexpr (RX2) {
                        rx0 = rx0_nxt;
                    } else {
                        rx0 = *reinterpret_cast<const nv4f_i32x2*>(xrow0 + ((kk + 1 < NK) ? xoff(rel, kk + 1) : xoff(rel + 1, 0)));
                    }
                    if (kk == 4) wfetch_rel(rel + 2);
                }
                nv4f_lds_sync();
            };

            int s = 0;
            for (; s + 2 <= steps - 2; s += 2) {
                run_step(0, 0);
                run_step(1, 1);
                xrow0 += 256;
                wptr += kNv4Fp8Record;
            }
#pragma nounroll
            for (int t = 0; s + t < steps; ++t) {
                const int buf = (s + t) & 1;
                const bool hn = (s + t + 1 < steps);
                const bool hw2 = (s + t + 2 < steps);
                for (int kk = 0; kk < NK; ++kk) {
#pragma unroll
                    for (int j = 0; j < TN_MAX; ++j) {
                        if (j < tn) {
                            const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + (n_base + j) * 32 + lane]);
                            acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx0, b, acc[0][j]);
                        }
                    }
                    if (kk + 1 < NK) rx0 = *reinterpret_cast<const nv4f_i32x2*>(xrow0 + xoff(t, kk + 1));
                    else if (hn) rx0 = *reinterpret_cast<const nv4f_i32x2*>(xrow0 + xoff(t + 1, 0));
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

    if (!live0) return;
    const int c16 = lane & 15;
    const int hi8 = 8 * (lane >> 4);
    nv4f_store_row<TN_MAX, false>(a, acc[0], bx * BN_TILES + n_base, tn, r0_base + hi8, c16);
    if (live1) nv4f_store_row<TN_MAX, false>(a, acc[1], bx * BN_TILES + n_base, tn, r1_base + hi8, c16);
}

#endif

}  // namespace rocm
}  // namespace tf
