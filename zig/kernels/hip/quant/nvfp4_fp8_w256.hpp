#pragma once

// 16-wave (512-thread) BM=256 BN=128 (WM=8, WN=2, TM=2, TN=4) 128-K-per-sync B-in-LDS LUT DTVB
// with exact 1-load/thread PIECES=2 and wave-uniform round-robin TM specialization:
//   i=0 covers rows m0 + wm*16, i=1 covers rows m0 + (8 + wm)*16.
// Eliminates M=129 and M=193 cliffs with 1x weight reads across M=129..256 (32 KiB LDS, 0 spills).
// Accumulation order and epilogue math are bit-for-bit identical to nv4_fp8_dtvb.

namespace tf {
namespace rocm {

#if TF_DEVICE_WMMA_GFX12

template <bool PAIR, int BAND = 4>
__device__ __forceinline__ void nv4_fp8_w256x128_16w_rr(const Nv4Fp8Args& a) {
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
        wptr = rec + c_in * 16 + hk * 256 + pc * 512;
        sdelta = 2048 - c_in * 8 - hk * 128 - pc * 512 + pc * 2;
        cfold = live_w ? (1.0f / (is_up ? a.mem[1].cfold : a.mem[0].cfold)[t_load * 16 + c_in]) : 0.0f;
    } else {
        const int t_load = bx * 8 + (c >> 4);
        live_w = t_load < a.tiles;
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
        if (live_w) {
            const int q_base = rel * 2;
            const long long rb = static_cast<long long>(q_base >> 2) * kNv4Fp8Record;
            const int sub = q_base & 3;
            rw = *reinterpret_cast<const nv4f_u32x4*>(wptr + rb + sub * 512);
            rs = *reinterpret_cast<const uint16_t*>(wptr + rb + sdelta + sub * 2);
        } else {
            rw = nv4f_u32x4{0, 0, 0, 0};
            rs = 0;
        }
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
            nv4f_i32x2 rx0 = *reinterpret_cast<const nv4f_i32x2*>(xrow0);
            nv4f_i32x2 rx1 = *reinterpret_cast<const nv4f_i32x2*>(xrow1);
            auto run_step = [&](int rel, int buf, bool has_next, bool has_w2) {
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    if (has_next) {
                        if (kk == 2) stash_pair(buf ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
                        else if (kk == 4) stash_pair(buf ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
                    }
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + b_tile(j) * 32 + lane]);
                        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx0, b, acc[0][j]);
                        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx1, b, acc[1][j]);
                    }
                    if (kk + 1 < NK) {
                        const int off = xoff(rel, kk + 1);
                        rx0 = *reinterpret_cast<const nv4f_i32x2*>(xrow0 + off);
                        rx1 = *reinterpret_cast<const nv4f_i32x2*>(xrow1 + off);
                    } else if (has_next) {
                        const int off = xoff(rel + 1, 0);
                        rx0 = *reinterpret_cast<const nv4f_i32x2*>(xrow0 + off);
                        rx1 = *reinterpret_cast<const nv4f_i32x2*>(xrow1 + off);
                    }
                    if (kk == 4 && has_w2) wfetch_rel(rel + 2);
                }
                if (has_next) nv4f_lds_sync();
            };
            int s = 0;
            for (; s + 2 <= steps - 2; s += 2) {
                run_step(0, 0, true, true);
                run_step(1, 1, true, true);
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
                    for (int j = 0; j < TN; ++j) {
                        const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + b_tile(j) * 32 + lane]);
                        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx0, b, acc[0][j]);
                        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx1, b, acc[1][j]);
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
                    stash_pair(buf ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
                    stash_pair(buf ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
                    if (hw2) wfetch_rel(t + 2);
                    nv4f_lds_sync();
                }
            }
        } else if (live0) {
            nv4f_i32x2 rx0 = *reinterpret_cast<const nv4f_i32x2*>(xrow0);
            auto run_step = [&](int rel, int buf, bool has_next, bool has_w2) {
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    if (has_next) {
                        if (kk == 2) stash_pair(buf ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
                        else if (kk == 4) stash_pair(buf ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
                    }
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + b_tile(j) * 32 + lane]);
                        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx0, b, acc[0][j]);
                    }
                    if (kk + 1 < NK) rx0 = *reinterpret_cast<const nv4f_i32x2*>(xrow0 + xoff(rel, kk + 1));
                    else if (has_next) rx0 = *reinterpret_cast<const nv4f_i32x2*>(xrow0 + xoff(rel + 1, 0));
                    if (kk == 4 && has_w2) wfetch_rel(rel + 2);
                }
                if (has_next) nv4f_lds_sync();
            };
            int s = 0;
            for (; s + 2 <= steps - 2; s += 2) {
                run_step(0, 0, true, true);
                run_step(1, 1, true, true);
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
                    for (int j = 0; j < TN; ++j) {
                        const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + b_tile(j) * 32 + lane]);
                        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx0, b, acc[0][j]);
                    }
                    if (kk + 1 < NK) rx0 = *reinterpret_cast<const nv4f_i32x2*>(xrow0 + xoff(t, kk + 1));
                    else if (hn) rx0 = *reinterpret_cast<const nv4f_i32x2*>(xrow0 + xoff(t + 1, 0));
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
            return;
        }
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
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int t_out = bx * 8 + wn * TN + j;
            if (t_out >= a.tiles) break;
            const Nv4Fp8Tile ot = nv4f_tile(a, t_out);
            const int col = ot.col + c16;
            const float fc = ot.cfold[c16] * ot.global;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = r0_base + hi8 + e;
                if (row >= a.m) continue;
                const float v = acc[0][j][e] * a.xsc[row] * fc;
                const long long at = static_cast<long long>(row) * ot.ldo + col;
                if (a.epi == 0) {
                    static_cast<float*>(ot.out)[at] = v;
                } else {
                    uint16_t b = nv4f_bf16_bits(v);
                    if (a.softcap > 0.0f) b = nv4f_bf16_bits(a.softcap * tanhf(nv4f_bf2f(b) / a.softcap));
                    static_cast<uint16_t*>(ot.out)[at] = b;
                }
            }
            if (live1) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = r1_base + hi8 + e;
                    if (row >= a.m) continue;
                    const float v = acc[1][j][e] * a.xsc[row] * fc;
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

#endif

}  // namespace rocm
}  // namespace tf
