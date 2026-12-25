#pragma once

// 16-wave (512-thread) BM=256 BN=128 (WM=8, WN=2, TM=2, TN=4) 128-K-per-sync B-in-LDS LUT DTVB
// with exact 1-load/thread PIECES=2 and wave-uniform round-robin TM specialization:
//   i=0 covers rows m0 + wm*16, i=1 covers rows m0 + (8 + wm)*16.
// Eliminates M=129 and M=193 cliffs with 1x weight reads across M=129..256 (32 KiB LDS, 0 spills).
// Accumulation order and epilogue math are bit-for-bit identical to nv4_fp8_dtvb.

namespace tf {
namespace rocm {

#if TF_DEVICE_WMMA_GFX12

template <bool PAIR, int BAND = 4, bool NT = false, bool RX2 = true, bool FUSE_Q256 = false>
__device__ __forceinline__ void nv4_fp8_w256x128_16w_rr(const Nv4Fp8Args& a, const Nv4Fp8PairQ256* q256 = nullptr) {
    constexpr int BN_TILES = 8;
    constexpr int WM = 8;
    constexpr int WN = 2;
    constexpr int TN = 4;
    constexpr int NK = 8;
    constexpr int SLICE = BN_TILES * 32;
    constexpr int BM = 256;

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
    const int blocks = K / kNv4Fp8Block;

    const int c = tid & 127;
    const int hk = (tid >> 7) & 1;
    const int pc = tid >> 8;
    const uint8_t* wptr = nullptr;
    int sdelta = 0;
    float cfold = 0.0f;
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
    const int w_lds0 = (pc * 4 + 2 * hk) * SLICE + ((c >> 4) * 32) + (c & 15);

    const int r0_base = m0 + wm * 16;
    const int r1_base = m0 + (WM + wm) * 16;
    const bool live0 = r0_base < a.m;
    const bool live1 = r1_base < a.m;
    const int r0 = r0_base + (lane & 15);
    const int r1 = r1_base + (lane & 15);
    const uint8_t* xrow0 = a.x + static_cast<long long>(r0 < a.m ? r0 : a.m - 1) * K + 8 * (lane >> 4);
    const uint8_t* xrow1 = a.x + static_cast<long long>(r1 < a.m ? r1 : a.m - 1) * K + 8 * (lane >> 4);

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
    auto b_tile = [&](int j) -> int {
        if constexpr (PAIR) {
            return (j < 2) ? (wn * 2 + j) : (4 + wn * 2 + (j - 2));
        } else {
            return wn * 4 + j;
        }
    };

    nv4f_f32x8 acc[2][TN];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = nv4f_f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    const int steps = K / 128;
    if (steps > 0) {
        wfetch_rel(0);
        stash_pair(0, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
        stash_pair(0, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
        nv4f_lds_sync();
        if (1 < steps) wfetch_rel(1);

        if (live1) {
            // Decouple L1-hot X loads from DRAM wfetch to avoid loadcnt FIFO serialization.
            auto run_step = [&](int rel, int buf) {
                nv4f_i32x2 rx0[NK], rx1[NK];
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    const int off = xoff(rel, kk);
                    rx0[kk] = *reinterpret_cast<const nv4f_i32x2*>(xrow0 + off);
                    rx1[kk] = *reinterpret_cast<const nv4f_i32x2*>(xrow1 + off);
                }
                stash_pair(buf ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
                stash_pair(buf ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
                wfetch_rel(rel + 2);
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + b_tile(j) * 32 + lane]);
                        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx0[kk], b, acc[0][j]);
                        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx1[kk], b, acc[1][j]);
                    }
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
                    const int off = xoff(t, kk);
                    const nv4f_i32x2 rx0 = *reinterpret_cast<const nv4f_i32x2*>(xrow0 + off);
                    const nv4f_i32x2 rx1 = *reinterpret_cast<const nv4f_i32x2*>(xrow1 + off);
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + b_tile(j) * 32 + lane]);
                        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx0, b, acc[0][j]);
                        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx1, b, acc[1][j]);
                    }
                }
                if (hn) {
                    stash_pair(buf ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
                    stash_pair(buf ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
                    if (hw2) wfetch_rel(t + 2);
                    nv4f_lds_sync();
                }
            }
        } else if (live0) {
            auto run_step = [&](int rel, int buf) {
                nv4f_i32x2 rx0[NK];
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    rx0[kk] = *reinterpret_cast<const nv4f_i32x2*>(xrow0 + xoff(rel, kk));
                }
                stash_pair(buf ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
                stash_pair(buf ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
                wfetch_rel(rel + 2);
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + b_tile(j) * 32 + lane]);
                        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx0[kk], b, acc[0][j]);
                    }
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
                    const nv4f_i32x2 rx0 = *reinterpret_cast<const nv4f_i32x2*>(xrow0 + xoff(t, kk));
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + b_tile(j) * 32 + lane]);
                        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx0, b, acc[0][j]);
                    }
                }
                if (hn) {
                    stash_pair(buf ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
                    stash_pair(buf ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
                    if (hw2) wfetch_rel(t + 2);
                    nv4f_lds_sync();
                }
            }
        } else {
            for (int s = 0; s < steps; ++s) {
                if (s + 1 < steps) {
                    const int buf = s & 1;
                    stash_pair(buf ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
                    stash_pair(buf ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
                    if (s + 2 < steps) wfetch_rel(s + 2);
                    nv4f_lds_sync();
                }
            }
            if constexpr (!FUSE_Q256) return;
        }
    }

    if constexpr (FUSE_Q256 && PAIR) {
        if (live0) {
            const int c16 = lane & 15;
            const int hi8 = 8 * (lane >> 4);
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
                    const int row = r0_base + hi8 + e;
                    if (row >= a.m) continue;
                    const float xr = a.xsc[row];
                    const float gt = acc[0][j][e] * xr * fg;
                    const float up = acc[0][j + 2][e] * xr * fu;
                    out[static_cast<long long>(row) * ldo + f] = nv4f_bf16_bits(gt / (1.0f + __expf(-gt)) * up);
                }
                if (live1) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int row = r1_base + hi8 + e;
                        if (row >= a.m) continue;
                        const float xr = a.xsc[row];
                        const float gt = acc[1][j][e] * xr * fg;
                        const float up = acc[1][j + 2][e] * xr * fu;
                        out[static_cast<long long>(row) * ldo + f] = nv4f_bf16_bits(gt / (1.0f + __expf(-gt)) * up);
                    }
                }
            }
        }
        nv4f_pair_q256_tail<256, 512>(a, q256, bx, by, &ws[0][0]);
        return;
    }

    if (!live0) return;
    const int c16 = lane & 15;
    const int hi8 = 8 * (lane >> 4);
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
                const int row = r0_base + hi8 + e;
                if (row >= a.m) continue;
                const float xr = a.xsc[row];
                const float gt = acc[0][j][e] * xr * fg;
                const float up = acc[0][j + 2][e] * xr * fu;
                out[static_cast<long long>(row) * ldo + f] = nv4f_bf16_bits(gt / (1.0f + __expf(-gt)) * up);
            }
            if (live1) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = r1_base + hi8 + e;
                    if (row >= a.m) continue;
                    const float xr = a.xsc[row];
                    const float gt = acc[1][j][e] * xr * fg;
                    const float up = acc[1][j + 2][e] * xr * fu;
                    out[static_cast<long long>(row) * ldo + f] = nv4f_bf16_bits(gt / (1.0f + __expf(-gt)) * up);
                }
            }
        }
    } else {
        nv4f_store_row<TN, false>(a, acc[0], bx * 8 + wn * TN, TN, r0_base + hi8, c16);
        if (live1) nv4f_store_row<TN, false>(a, acc[1], bx * 8 + wn * TN, TN, r1_base + hi8, c16);
    }
}

// 8-wave (256-thread, 2 CTAs/CU) BM=128 BN=128 (WM=4, WN=2, TM=2, TN=4) 128-K-per-sync B-in-LDS LUT DTVB
// with decoupled X loads, B double-buffering, and wave-uniform round-robin TM specialization.
// Wins on wide high-CTA projections (shortlist, lm_head) at M=33..128 (32 KiB LDS, 0 spills).
template <bool PAIR, int BAND = 4, bool NT = false>
__device__ __forceinline__ void nv4_fp8_w128_8w_tm2(const Nv4Fp8Args& a) {
    constexpr int BN_TILES = 8, WM = 4, TN = 4, NK = 8, SLICE = BN_TILES * 32, BM = 128;
    __shared__ __attribute__((aligned(16))) nv4f_u32x2 ws[2][NK * SLICE];

    int bx, by;
    nv4f_band<BAND>(bx, by);
    const int m0 = __builtin_amdgcn_readfirstlane(by * BM);
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int wm = wave >> 1, wn = wave & 1;
    const int K = a.k, blocks = K / kNv4Fp8Block;

    const int c = tid & 127, hk = tid >> 7;
    const uint8_t* wptr = nullptr;
    int sdelta = 0;
    float cfold = 0.0f;
    bool live_w = false;
    if constexpr (PAIR) {
        const int is_up = c >= 64 ? 1 : 0, ch = c & 63;
        const int t_load = bx * 4 + (ch >> 4);
        live_w = t_load < a.tiles;
        const int c_in = ch & 15;
        const long long tile_bytes = static_cast<long long>(blocks) * kNv4Fp8Record;
        const uint8_t* rec =
            (is_up ? a.mem[1].pack : a.mem[0].pack) + static_cast<long long>(live_w ? t_load : 0) * tile_bytes;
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

    const int r0_base = m0 + wm * 16, r1_base = m0 + (WM + wm) * 16;
    const bool live0 = r0_base < a.m, live1 = r1_base < a.m;
    const int r0 = r0_base + (lane & 15), r1 = r1_base + (lane & 15);
    const uint8_t* xrow0 = a.x + static_cast<long long>(r0 < a.m ? r0 : a.m - 1) * K + 8 * (lane >> 4);
    const uint8_t* xrow1 = a.x + static_cast<long long>(r1 < a.m ? r1 : a.m - 1) * K + 8 * (lane >> 4);

    nv4f_u32x4 rw0, rw1;
    uint32_t rs = 0;
    auto wfetch_rel = [&](int rel) {
        if (live_w) {
            const int q_base = rel * 2;
            const long long rb = static_cast<long long>(q_base >> 2) * kNv4Fp8Record;
            const int sub = q_base & 3;
            rw0 = nv4f_wload<NT>(wptr + rb + sub * 512);
            rw1 = nv4f_wload<NT>(wptr + rb + (sub + 1) * 512);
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
    auto b_tile = [&](int j) -> int {
        if constexpr (PAIR) return (j < 2) ? (wn * 2 + j) : (4 + wn * 2 + (j - 2));
        else return wn * 4 + j;
    };

    nv4f_f32x8 acc[2][TN];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = nv4f_f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    const int steps = K / 128;
    if (steps > 0) {
        wfetch_rel(0);
        stash_all(0);
        nv4f_lds_sync();
        if (1 < steps) wfetch_rel(1);

        if (live1) {
            auto run_step = [&](int rel, int buf) {
                nv4f_i32x2 rx0[NK], rx1[NK];
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    const int off = xoff(rel, kk);
                    rx0[kk] = *reinterpret_cast<const nv4f_i32x2*>(xrow0 + off);
                    rx1[kk] = *reinterpret_cast<const nv4f_i32x2*>(xrow1 + off);
                }
                stash_all(buf ^ 1);
                wfetch_rel(rel + 2);
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    nv4f_i32x2 b0 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + b_tile(0) * 32 + lane]);
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        nv4f_i32x2 b1{};
                        if (j + 1 < TN) b1 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + b_tile(j + 1) * 32 + lane]);
                        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx0[kk], b0, acc[0][j]);
                        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx1[kk], b0, acc[1][j]);
                        b0 = b1;
                    }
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
                const bool hn = (s + t + 1 < steps), hw2 = (s + t + 2 < steps);
                for (int kk = 0; kk < NK; ++kk) {
                    const int off = xoff(t, kk);
                    const nv4f_i32x2 rx0 = *reinterpret_cast<const nv4f_i32x2*>(xrow0 + off);
                    const nv4f_i32x2 rx1 = *reinterpret_cast<const nv4f_i32x2*>(xrow1 + off);
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + b_tile(j) * 32 + lane]);
                        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx0, b, acc[0][j]);
                        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx1, b, acc[1][j]);
                    }
                }
                if (hn) {
                    stash_all(buf ^ 1);
                    if (hw2) wfetch_rel(t + 2);
                    nv4f_lds_sync();
                }
            }
        } else if (live0) {
            auto run_step = [&](int rel, int buf) {
                nv4f_i32x2 rx0[NK];
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) rx0[kk] = *reinterpret_cast<const nv4f_i32x2*>(xrow0 + xoff(rel, kk));
                stash_all(buf ^ 1);
                wfetch_rel(rel + 2);
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    nv4f_i32x2 b0 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + b_tile(0) * 32 + lane]);
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        nv4f_i32x2 b1{};
                        if (j + 1 < TN) b1 = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + b_tile(j + 1) * 32 + lane]);
                        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx0[kk], b0, acc[0][j]);
                        b0 = b1;
                    }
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
                const bool hn = (s + t + 1 < steps), hw2 = (s + t + 2 < steps);
                for (int kk = 0; kk < NK; ++kk) {
                    const nv4f_i32x2 rx0 = *reinterpret_cast<const nv4f_i32x2*>(xrow0 + xoff(t, kk));
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + b_tile(j) * 32 + lane]);
                        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx0, b, acc[0][j]);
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

    if (!live0) return;
    const int c16 = lane & 15, hi8 = 8 * (lane >> 4);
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
                const int row = r0_base + hi8 + e;
                if (row >= a.m) continue;
                const float xr = a.xsc[row];
                const float gt = acc[0][j][e] * xr * fg, up = acc[0][j + 2][e] * xr * fu;
                out[static_cast<long long>(row) * ldo + f] = nv4f_bf16_bits(gt / (1.0f + __expf(-gt)) * up);
            }
            if (live1) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = r1_base + hi8 + e;
                    if (row >= a.m) continue;
                    const float xr = a.xsc[row];
                    const float gt = acc[1][j][e] * xr * fg, up = acc[1][j + 2][e] * xr * fu;
                    out[static_cast<long long>(row) * ldo + f] = nv4f_bf16_bits(gt / (1.0f + __expf(-gt)) * up);
                }
            }
        }
    } else {
        nv4f_store_row<TN, false>(a, acc[0], bx * 8 + wn * TN, TN, r0_base + hi8, c16);
        if (live1) nv4f_store_row<TN, false>(a, acc[1], bx * 8 + wn * TN, TN, r1_base + hi8, c16);
    }
}

#endif

}  // namespace rocm
}  // namespace tf
