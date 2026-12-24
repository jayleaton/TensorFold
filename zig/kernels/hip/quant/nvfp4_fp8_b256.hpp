#pragma once

// BM=128, BN=128, 128-K/sync, 512 threads (WM=8, WN=2, TM=1, TN=4), exact 1-load/thread, 32 KiB LDS, BLK256=true.
// Accumulation order and epilogue math are bit-for-bit identical to nv4_fp8_wn1<..., BLK256=true>.

namespace tf {
namespace rocm {

#if TF_DEVICE_WMMA_GFX12

template <int BAND = 4, bool NT = false, bool RX2 = true>
__device__ __forceinline__ void nv4_fp8_w128_wn2_16w_b256(const Nv4Fp8Args& a) {
    constexpr int BN_TILES = 8;
    constexpr int BN = 128;
    constexpr int BM = 128;
    constexpr int TN = 4;
    constexpr int NK = 8;
    constexpr int SLICE = BN_TILES * 32;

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

    const int pc = tid >= (BN * 2) ? 1 : 0;
    const int rem_p = pc ? (tid - BN * 2) : tid;
    const int hk = rem_p >= BN ? 1 : 0;
    const int c = hk ? (rem_p - BN) : rem_p;
    const int t_load = bx * BN_TILES + (c >> 4);
    const bool live_w = t_load < a.tiles;
    const uint8_t* wptr = nullptr;
    int sdelta = 0;
    float cfold = 0.0f;
    if (live_w) {
        const Nv4Fp8Tile wt = nv4f_tile(a, t_load);
        const int c_in = c & 15;
        wptr = wt.rec + c_in * 16 + hk * 256 + pc * 512;
        sdelta = 2048 - c_in * 8 - hk * 128 - pc * 512 + pc * 2;
        cfold = 1.0f / wt.cfold[c_in];
    }
    const int w_lds0 = (pc * 4 + 2 * hk) * SLICE + ((c >> 4) * 32) + (c & 15);

    const int wrow0 = m0 + wm * 16;
    const bool any_live = wrow0 < a.m;
    const int rem = a.m - 1 - wrow0;
    const int r = wrow0 + (lane & 15);
    const uint8_t* xrow = a.x + static_cast<long long>(r < a.m ? r : a.m - 1) * K + 8 * (lane >> 4);
    const int rbase = wrow0 + 8 * (lane >> 4);
    const int n_base = wn * 4;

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
        stash_pair(buf, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
        stash_pair(buf, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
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
            auto run_step = [&](int rel, int buf) {
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    nv4f_i32x2 rx_nxt{};
                    if constexpr (RX2) {
                        rx_nxt = *reinterpret_cast<const nv4f_i32x2*>(xrow + ((kk + 1 < NK) ? xoff(rel, kk + 1) : xoff(rel + 1, 0)));
                    }
                    if (kk == 2) stash_pair(buf ^ 1, w_lds0, w_lds0 + 16, rw[0], rw[1], nv4f_e4m3f(rs & 0xffu) * cfold);
                    else if (kk == 4) stash_pair(buf ^ 1, w_lds0 + SLICE, w_lds0 + SLICE + 16, rw[2], rw[3], nv4f_e4m3f((rs >> 8) & 0xffu) * cfold);
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + (n_base + j) * 32 + lane]);
                        acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx, b, acc[j]);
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
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const nv4f_i32x2 b = __builtin_bit_cast(nv4f_i32x2, ws[buf][kk * SLICE + (n_base + j) * 32 + lane]);
                        acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(rx, b, acc[j]);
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
    nv4f_store_row<TN, true>(a, tot, bx * BN_TILES + n_base, TN, rbase, lane & 15);
}

#endif

}  // namespace rocm
}  // namespace tf
