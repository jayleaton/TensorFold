// 0-spill 32KB-LDS KV tiles, 5-wave PC decode (1-chunk & partial, BF16 + i8_wht), and V-staged i8_wht verify.
// Bit-exact with attention_q8.hpp / attention_qk.hpp; all kernels fit <=32768 B LDS (2 CTAs/WGP) with 0 spills.
#pragma once

namespace mg_attn {

#if TF_DEVICE_WMMA_GFX12

// Low-VGPR pure-LDS K+V tile: pipelines 2 LDS V fragments at a time (8 VGPRs vs 64 VGPRs in tile_step).
template <bool PART, bool SCHED, class F, class KF, class VF, class SF>
__device__ __forceinline__ void tile_step_lds_kv(const bf16x8 (&qf)[8], f32x8 (&o)[8], float& m, float& l, int k0, int lo, int P,
                                                 float sl, KF kf, VF vf, SF sf) {
    const int hi = (threadIdx.x & 31) >> 4;
    f32x8 s[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) s[b] = f32x8{};
#pragma unroll
    for (int st = 0; st < 8; ++st)
#pragma unroll
        for (int b = 0; b < 4; ++b) s[b] = mma(kf(b, st), qf[st], s[b]);
#pragma unroll
    for (int st = 0; st < 8; ++st) {
        __builtin_amdgcn_sched_group_barrier(kDs, 4, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
    }
    if constexpr (SF::on) {
#pragma unroll
        for (int b = 0; b < 4; ++b) s[b] *= sf.k(b);
    }
    if constexpr (PART) {
#pragma unroll
        for (int b = 0; b < 4; ++b)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int key = k0 + 16 * b + 8 * hi + i;
                if (key < lo || key > P) s[b][i] = -INFINITY;
            }
    }
    float tm = -INFINITY;
#pragma unroll
    for (int b = 0; b < 4; ++b)
#pragma unroll
        for (int i = 0; i < 8; ++i) tm = fmaxf(tm, s[b][i]);
    tm = fmaxf(tm, swap16(tm));
    const float mn = fmaxf(m, tm);
    const float msub = mn == -INFINITY ? 0.f : mn * sl;
    const float alpha = __builtin_amdgcn_exp2f(m * sl - msub);
    float ls = 0.f;
#pragma unroll
    for (int b = 0; b < 4; ++b)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s[b][i] = __builtin_amdgcn_exp2f(fmaf(s[b][i], sl, -msub));
            ls += s[b][i];
        }
    l = fmaf(l, alpha, ls);
    m = mn;
    if (__builtin_amdgcn_ballot_w32(alpha != 1.f)) {
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] *= alpha;
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        bf16x8 pf;
        if constexpr (SF::on) {
            f32x8 pv = s[b] * sf.v(b);
            if constexpr (PART) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int key = k0 + 16 * b + 8 * hi + i;
                    if (key < lo || key > P) pv[i] = 0.f;
                }
            }
            pf = pack8(pv);
        } else {
            pf = pack8(s[b]);
        }
        bf16x8 v0 = vf(b, 0);
        bf16x8 v1 = vf(b, 1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            bf16x8 vn{};
            if (j + 2 < 8) vn = vf(b, j + 2);
            bf16x8 vc = v0;
            if constexpr (PART) vc = keep_keys<F>(vc, k0 + 16 * b + 8 * hi, lo, P);
            o[j] = mma(vc, pf, o[j]);
            v0 = v1;
            v1 = vn;
        }
        if constexpr (SCHED) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                __builtin_amdgcn_sched_group_barrier(kDs, 1, 0);
                __builtin_amdgcn_sched_group_barrier(0x008, 1, 0);
            }
        }
    }
}

template <class F, bool SCHED = false, class KF, class VF, class SF = NoScale>
__device__ __forceinline__ void tile_lds_kv(const bf16x8 (&qf)[8], f32x8 (&o)[8], float& m, float& l, int k0, int lo, int P, float sl,
                                            KF kf, VF vf, SF sf = {}) {
    if (k0 >= lo && k0 + 63 <= P) tile_step_lds_kv<false, SCHED, F>(qf, o, m, l, k0, lo, P, sl, kf, vf, sf);
    else tile_step_lds_kv<true, SCHED, F>(qf, o, m, l, k0, lo, P, sl, kf, vf, sf);
}

// Stages V page into LDS without scales (scales read via PoolScale to keep total LDS at 32768 B = 2 CTAs/WGP).
template <int T, CacheFmt C>
struct StageVOnly {
    static constexpr int KC = (C == CacheFmt::Bf16) ? (1024 / T) : ((512 + T - 1) / T);
    u32x4 rv[KC];
    __device__ __forceinline__ void fetch(const __bf16* vpool, long long base, int ltid) {
        if constexpr (C == CacheFmt::Bf16) {
            const u32x4* vp = reinterpret_cast<const u32x4*>(vpool + base);
#pragma unroll
            for (int i = 0; i < KC; ++i) rv[i] = vp[ltid + i * T];
        } else {
            const u32x4* vp = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint8_t*>(vpool) + base);
#pragma unroll
            for (int i = 0; i < KC; ++i)
                if (KC * T == 512 || ltid + i * T < 512) rv[i] = vp[ltid + i * T];
        }
    }
    __device__ __forceinline__ void stash(u32x4* sV, int ltid) const {
        if constexpr (C == CacheFmt::Bf16) {
#pragma unroll
            for (int i = 0; i < KC; ++i) sV[ltid + i * T] = rv[i];
        } else {
#pragma unroll
            for (int i = 0; i < KC; ++i) {
                const int e = ltid + i * T;
                if (KC * T != 512 && e >= 512) continue;
                sV[2 * e] = q8x8<C>(rv[i].x, rv[i].y);
                sV[2 * e + 1] = q8x8<C>(rv[i].z, rv[i].w);
            }
        }
    }
};

// Stages K page into LDS without sS (keeps total sK+sV LDS at 32768 B = 2 CTAs/WGP for both BF16 and i8_wht).
template <int T, CacheFmt C>
struct StageKNoScale {
    static constexpr int KC = (C == CacheFmt::Bf16) ? (1024 / T) : ((512 + T - 1) / T);
    u32x4 rk[KC];
    __device__ __forceinline__ void fetch(const __bf16* kpool, long long base, int ltid) {
        if constexpr (C == CacheFmt::Bf16) {
            const u32x4* kp = reinterpret_cast<const u32x4*>(kpool + base);
#pragma unroll
            for (int i = 0; i < KC; ++i) rk[i] = kp[ltid + i * T];
        } else {
            const u32x4* kp = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint8_t*>(kpool) + base);
#pragma unroll
            for (int i = 0; i < KC; ++i)
                if (KC * T == 512 || ltid + i * T < 512) rk[i] = kp[ltid + i * T];
        }
    }
    __device__ __forceinline__ void stash(u32x4* sK, int ltid) const {
        if constexpr (C == CacheFmt::Bf16) {
#pragma unroll
            for (int i = 0; i < KC; ++i) sK[ltid + i * T] = rk[i];
        } else {
#pragma unroll
            for (int i = 0; i < KC; ++i) {
                const int e = ltid + i * T;
                if (KC * T != 512 && e >= 512) continue;
                sK[2 * e] = q8x8<C>(rk[i].x, rk[i].y);
                sK[2 * e + 1] = q8x8<C>(rk[i].z, rk[i].w);
            }
        }
    }
};

// 5-wave (160-thread) producer-consumer 1-chunk decode (32768 B LDS = 2 CTAs/WGP for BF16 + i8_wht, 0 spills):
// Wave 0 runs QK+KV write + pure-LDS WMMA; Waves 1..4 prefetch/dequant K+V one tile ahead and run 4x-parallel epilogue.
template <class F, CacheFmt C>
__device__ __forceinline__ void decode_pc5_q8_qk(const DecodeQ8Args& a, const QkParams& qk) {
    __shared__ u32x4 sK[1024];
    __shared__ u32x4 sV[1024];

    const int row = blockIdx.z, kvh = blockIdx.y;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const RowMeta mt = a.meta[row];
    const int P = mt.pos, lo = row_lo(P, a.window);
    const unsigned* table = a.tables + static_cast<long long>(mt.seq) * a.table_ld;
    const int t0 = lo >> 6, t1 = min(P >> 6, last_tile<F>(P));
    const int tw = P >> 6;

    if (wave == 0) {
        float c0 = 0.f, s0 = 0.f, c1 = 0.f, s1 = 0.f;
        if (qk.inv) rope_cs(qk.inv, P, lane, c0, s0, c1, s1);
        write_kv_fused<C, true>(a, qk, row, kvh, P, table, c0, s0, c1, s1);
        bf16x8 qf[8];
        load_q_qk<C>(a.q, a.q_ld, qk, row, kvh, c0, s0, c1, s1, qf);
        asm volatile("s_wait_storecnt 0" ::: "memory");
        if (t0 == tw) __syncthreads();

        f32x8 o[8];
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) o[jj] = f32x8{};
        float m = -INFINITY, l = 0.f;

        for (int t = t0; t <= t1; ++t) {
            __syncthreads();
            __syncthreads();
            const int k0 = t * 64;
            const auto kf = [&](int b, int s) { return __builtin_bit_cast(bf16x8, sK[(8 * b + s) * 32 + lane]); };
            const auto vf = [&](int b, int j) { return __builtin_bit_cast(bf16x8, sV[(4 * j + b) * 32 + lane]); };
            if constexpr (C != CacheFmt::Bf16) {
                const long long sbase = page_base(page_of(table, a.wrap, k0), a.count, kvh) / kD;
                tile_lds_kv<F, true>(qf, o, m, l, k0, lo, P, a.scale_log2, kf, vf, PoolScale{a.kscale + sbase, a.vscale + sbase});
            } else {
                tile_lds_kv<F, false>(qf, o, m, l, k0, lo, P, a.scale_log2, kf, vf);
            }
        }

        const int c16 = lane & 15, hi = lane >> 4;
        l += swap16(l);
        float* sml = reinterpret_cast<float*>(sV);
        if (hi == 0) {
            sml[c16 * 2] = m == -INFINITY ? -INFINITY : m * a.scale_log2;
            sml[c16 * 2 + 1] = l;
        }
        float* so = reinterpret_cast<float*>(sK);
        float* dst = so + c16 * (kD + 4) + 8 * hi;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) *reinterpret_cast<f32x8*>(dst + 16 * jj) = o[jj];
        __syncthreads();
    } else {
        const int hwave = wave - 1;
        const int ltid = threadIdx.x - 32;
        StageKNoScale<128, C> stK;
        StageVOnly<128, C> stV;
        if (t0 >= tw) __syncthreads();
        if (t0 <= t1) {
            const long long base = page_base(page_of(table, a.wrap, t0 * 64), a.count, kvh);
            stK.fetch(a.kpool, base, ltid);
            stV.fetch(a.vpool, base, ltid);
        }
        for (int t = t0; t <= t1; ++t) {
            __syncthreads();
            stK.stash(sK, ltid);
            stV.stash(sV, ltid);
            __syncthreads();
            if (t < t1) {
                const long long base = page_base(page_of(table, a.wrap, (t + 1) * 64), a.count, kvh);
                stK.fetch(a.kpool, base, ltid);
                stV.fetch(a.vpool, base, ltid);
            }
        }
        __syncthreads();

        const float* so = reinterpret_cast<const float*>(sK);
        const float* sml = reinterpret_cast<const float*>(sV);
        constexpr bool WHT = (C == CacheFmt::I8);
        const int d0 = lane * 4;
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const int h0 = half * 8 + hwave * 2;
            const int h1 = h0 + 1;
            float v0[4], v1[4];
            auto load_fin = [&](int h_loc, float (&v)[4]) {
                if (sml[h_loc * 2] > -INFINITY) {
                    const float4 po = *reinterpret_cast<const float4*>(so + h_loc * (kD + 4) + d0);
                    const float lval = sml[h_loc * 2 + 1];
                    v[0] = po.x / lval; v[1] = po.y / lval; v[2] = po.z / lval; v[3] = po.w / lval;
                } else {
                    v[0] = 0.f; v[1] = 0.f; v[2] = 0.f; v[3] = 0.f;
                }
                if constexpr (WHT) {
                    { const float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3]; v[0] = a0 + a1; v[1] = a0 - a1; v[2] = a2 + a3; v[3] = a2 - a3; }
                    { const float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3]; v[0] = a0 + a2; v[2] = a0 - a2; v[1] = a1 + a3; v[3] = a1 - a3; }
#pragma unroll
                    for (int msk = 1; msk < 32; msk <<= 1) {
                        const bool hi = (lane & msk) != 0;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const float y = __shfl_xor(v[k], msk, 32);
                            v[k] = hi ? (y - v[k]) : (v[k] + y);
                        }
                    }
#pragma unroll
                    for (int k = 0; k < 4; ++k) v[k] *= 0.08838834764831844f;
                }
                if (a.gate) {
                    const int h = kvh * kG + h_loc;
                    const uint2 gv = *reinterpret_cast<const uint2*>(a.gate + static_cast<long long>(row) * a.g_ld + h * kD + d0);
                    const uint16_t* g16 = reinterpret_cast<const uint16_t*>(&gv);
#pragma unroll
                    for (int k = 0; k < 4; ++k) v[k] *= 1.f / (1.f + __expf(-bf16_bits_to_f32(g16[k])));
                }
            };
            load_fin(h0, v0);
            load_fin(h1, v1);
            float amax = fmaxf(fmaxf(fabsf(v0[0]), fabsf(v0[1])), fmaxf(fabsf(v0[2]), fabsf(v0[3])));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1[0]), fabsf(v1[1])), fmaxf(fabsf(v1[2]), fabsf(v1[3]))));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
            const float s = amax > 0.f ? amax / 448.f : 1.f;
            const float inv_s = 1.f / s;
            const int blk = kvh * 8 + half * 4 + hwave;
            if (lane == 0) a.xsc[static_cast<long long>(blk) * a.rows + row] = s;
            uint8_t* xq_blk = a.xq + static_cast<long long>(row) * (kHeads * kD) + blk * 256;
            unsigned p0 = __builtin_amdgcn_cvt_pk_fp8_f32(v0[0] * inv_s, v0[1] * inv_s, 0, false);
            p0 = __builtin_amdgcn_cvt_pk_fp8_f32(v0[2] * inv_s, v0[3] * inv_s, p0, true);
            unsigned p1 = __builtin_amdgcn_cvt_pk_fp8_f32(v1[0] * inv_s, v1[1] * inv_s, 0, false);
            p1 = __builtin_amdgcn_cvt_pk_fp8_f32(v1[2] * inv_s, v1[3] * inv_s, p1, true);
            *reinterpret_cast<uint32_t*>(xq_blk + lane * 4) = p0;
            *reinterpret_cast<uint32_t*>(xq_blk + kD + lane * 4) = p1;
        }
    }
}

// 5-wave (160-thread) PC partial decode: grid (max_chunks, 2, rows), 32768 B LDS (2 CTAs/WGP), 0 spills.
template <class F, CacheFmt C>
__device__ __forceinline__ void decode_pc5_partial_qk(const DecodeArgs& a, const QkParams& qk) {
    __shared__ u32x4 sK[1024];
    __shared__ u32x4 sV[1024];

    const int row = blockIdx.z, kvh = blockIdx.y;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const RowMeta mt = a.meta[row];
    const int P = mt.pos, lo = row_lo(P, a.window), Ck = chunk_keys(P, a.window);
    const int j = blockIdx.x;
    const int c = lo / Ck + j;
    if (c > P / Ck) return;
    const unsigned* table = a.tables + static_cast<long long>(mt.seq) * a.table_ld;
    const int t0 = max(c * Ck, lo) >> 6;
    const int t1 = min(min(c * Ck + Ck - 1, P) >> 6, last_tile<F>(P));
    const bool wrote = (c == P / Ck);
    const int tw = P >> 6;

    if (wave == 0) {
        float c0 = 0.f, s0 = 0.f, c1 = 0.f, s1 = 0.f;
        if (qk.inv) rope_cs(qk.inv, P, lane, c0, s0, c1, s1);
        if (wrote) write_kv_fused<C, true>(a, qk, row, kvh, P, table, c0, s0, c1, s1);
        bf16x8 qf[8];
        load_q_qk<C>(a.q, a.q_ld, qk, row, kvh, c0, s0, c1, s1, qf);
        if (wrote) asm volatile("s_wait_storecnt 0" ::: "memory");
        if (wrote && t0 == tw) __syncthreads();

        f32x8 o[8];
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) o[jj] = f32x8{};
        float m = -INFINITY, l = 0.f;
        for (int t = t0; t <= t1; ++t) {
            __syncthreads();
            __syncthreads();
            const int k0 = t * 64;
            const auto kf = [&](int b, int s) { return __builtin_bit_cast(bf16x8, sK[(8 * b + s) * 32 + lane]); };
            const auto vf = [&](int b, int jj) { return __builtin_bit_cast(bf16x8, sV[(4 * jj + b) * 32 + lane]); };
            if constexpr (C != CacheFmt::Bf16) {
                const long long sbase = page_base(page_of(table, a.wrap, k0), a.count, kvh) / kD;
                tile_lds_kv<F, true>(qf, o, m, l, k0, lo, P, a.scale_log2, kf, vf, PoolScale{a.kscale + sbase, a.vscale + sbase});
            } else {
                tile_lds_kv<F, false>(qf, o, m, l, k0, lo, P, a.scale_log2, kf, vf);
            }
        }
        store_partial(a, row, kvh, j, m, l, o);
    } else {
        const int ltid = threadIdx.x - 32;
        StageKNoScale<128, C> stK;
        StageVOnly<128, C> stV;
        if (wrote && t0 == tw) __syncthreads();
        if (t0 <= t1) {
            const long long base = page_base(page_of(table, a.wrap, t0 * 64), a.count, kvh);
            stK.fetch(a.kpool, base, ltid);
            stV.fetch(a.vpool, base, ltid);
        }
        for (int t = t0; t <= t1; ++t) {
            __syncthreads();
            stK.stash(sK, ltid);
            stV.stash(sV, ltid);
            __syncthreads();
            if (t < t1) {
                const long long base = page_base(page_of(table, a.wrap, (t + 1) * 64), a.count, kvh);
                stK.fetch(a.kpool, base, ltid);
                stV.fetch(a.vpool, base, ltid);
            }
        }
    }
}

// 16-wave 0-spill 32KB-LDS V-staged 1-chunk verify (2 CTAs/WGP, BF16 + i8_wht).
template <class F, CacheFmt C = CacheFmt::I8, int W = kVerifyWaves>
__device__ __forceinline__ void verify_q8_qk_sv(const DecodeQ8Args& a, const QkParams& qk) {
    __shared__ u32x4 sK[1024];
    __shared__ u32x4 sV[1024];
    const int kvh = blockIdx.y, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int2 g = a.groups[blockIdx.z];
    const RowMeta first = a.meta[g.x];
    const int glo = row_lo(first.pos, a.window);
    const int plast = a.meta[g.x + g.y - 1].pos;
    const bool live = wave < g.y;
    const int row = g.x + min(wave, g.y - 1);
    const int P = a.meta[row].pos, lo = row_lo(P, a.window), tl = last_tile<F>(P);
    const unsigned* table = a.tables + static_cast<long long>(first.seq) * a.table_ld;
    float c0 = 0.f, s0 = 0.f, c1 = 0.f, s1 = 0.f;
    if (qk.inv) rope_cs(qk.inv, P, lane, c0, s0, c1, s1);
    if (live) write_kv_fused<C, true>(a, qk, row, kvh, P, table, c0, s0, c1, s1);
    bf16x8 qf[8];
    load_q_qk<C>(a.q, a.q_ld, qk, row, kvh, c0, s0, c1, s1, qf);
    if (live) asm volatile("s_wait_storecnt 0" ::: "memory");
    __syncthreads();
    f32x8 o[8];
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) o[jj] = f32x8{};
    float m = -INFINITY, l = 0.f;
    const int t0 = glo >> 6, t1 = plast >> 6;
    StageKNoScale<W * 32, C> stK;
    StageVOnly<W * 32, C> stV;
    long long base = page_base(page_of(table, a.wrap, t0 * 64), a.count, kvh);
    stK.fetch(a.kpool, base, threadIdx.x);
    stV.fetch(a.vpool, base, threadIdx.x);
    for (int t = t0; t <= t1; ++t) {
        __syncthreads();
        stK.stash(sK, threadIdx.x);
        stV.stash(sV, threadIdx.x);
        __syncthreads();
        const long long sbase = base / kD;
        if (t < t1) {
            base = page_base(page_of(table, a.wrap, (t + 1) * 64), a.count, kvh);
            stK.fetch(a.kpool, base, threadIdx.x);
            stV.fetch(a.vpool, base, threadIdx.x);
        }
        const int k0 = t * 64;
        if (!live || k0 + 63 < lo || k0 > P || t > tl) continue;
        const auto kf = [&](int b, int s) { return __builtin_bit_cast(bf16x8, sK[(8 * b + s) * 32 + lane]); };
        const auto vf = [&](int b, int j) { return __builtin_bit_cast(bf16x8, sV[(4 * j + b) * 32 + lane]); };
        if constexpr (C != CacheFmt::Bf16) {
            tile_lds_kv<F, true>(qf, o, m, l, k0, lo, P, a.scale_log2, kf, vf, PoolScale{a.kscale + sbase, a.vscale + sbase});
        } else {
            tile_lds_kv<F, false>(qf, o, m, l, k0, lo, P, a.scale_log2, kf, vf);
        }
    }
    if (live) store_q8_1chunk<C == CacheFmt::I8>(a, row, kvh, o, m, l);
}

// 4/8/16-wave 0-spill 32KB-LDS V-staged i8_wht multi-chunk verify (2 CTAs/WGP, eliminates Wx i8x8 V dequant).
template <class F, int W = kVerifyWaves>
__device__ __forceinline__ void verify_i8_qk_sv(const DecodeArgs& a, const QkParams& qk) {
    __shared__ u32x4 sK[1024];
    __shared__ u32x4 sV[1024];
    const int kvh = blockIdx.y, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int2 g = a.groups[blockIdx.z];
    const RowMeta first = a.meta[g.x];
    const int glo = row_lo(first.pos, a.window);
    const int plast = a.meta[g.x + g.y - 1].pos;
    const int S = super_keys_for(a.window, plast);
    const int sc = glo / S + blockIdx.x;
    if (sc * S > plast) return;
    const bool live = wave < g.y;
    const int row = g.x + min(wave, g.y - 1);
    const int P = a.meta[row].pos;
    const unsigned* table = a.tables + static_cast<long long>(first.seq) * a.table_ld;
    float c0 = 0.f, s0 = 0.f, c1 = 0.f, s1 = 0.f;
    if (qk.inv) rope_cs(qk.inv, P, lane, c0, s0, c1, s1);
    const bool wrote = live && (P / S == sc);
    if (wrote) write_kv_fused<CacheFmt::I8, true>(a, qk, row, kvh, P, table, c0, s0, c1, s1);
    bf16x8 qf[8];
    load_q_qk<CacheFmt::I8>(a.q, a.q_ld, qk, row, kvh, c0, s0, c1, s1, qf);
    if (first.pos / S <= sc) {
        if (wrote) asm volatile("s_wait_storecnt 0" ::: "memory");
        __syncthreads();
    }
    const int lo = row_lo(P, a.window), Ck = chunk_keys(P, a.window), tl = last_tile<F>(P);
    f32x8 o[8];
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) o[jj] = f32x8{};
    float m = -INFINITY, l = 0.f;
    int cur = -1;
    const int t0 = max(sc * S, glo) >> 6, t1 = min(sc * S + S - 1, plast) >> 6;
    StageKNoScale<W * 32, CacheFmt::I8> stK;
    StageVOnly<W * 32, CacheFmt::I8> stV;
    long long base = page_base(page_of(table, a.wrap, t0 * 64), a.count, kvh);
    stK.fetch(a.kpool, base, threadIdx.x);
    stV.fetch(a.vpool, base, threadIdx.x);
    for (int t = t0; t <= t1; ++t) {
        __syncthreads();
        stK.stash(sK, threadIdx.x);
        stV.stash(sV, threadIdx.x);
        __syncthreads();
        const long long sbase = base / kD;
        if (t < t1) {
            base = page_base(page_of(table, a.wrap, (t + 1) * 64), a.count, kvh);
            stK.fetch(a.kpool, base, threadIdx.x);
            stV.fetch(a.vpool, base, threadIdx.x);
        }
        const int k0 = t * 64;
        if (!live || k0 + 63 < lo || k0 > P) continue;
        if (k0 / Ck != cur) {
            if (cur >= 0) {
                store_partial(a, row, kvh, cur - lo / Ck, m, l, o);
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) o[jj] = f32x8{};
                m = -INFINITY;
                l = 0.f;
            }
            cur = k0 / Ck;
        }
        if (t <= tl) {
            const auto kf = [&](int b, int s) { return __builtin_bit_cast(bf16x8, sK[(8 * b + s) * 32 + lane]); };
            const auto vf = [&](int b, int j) { return __builtin_bit_cast(bf16x8, sV[(4 * j + b) * 32 + lane]); };
            tile_lds_kv<F, true>(qf, o, m, l, k0, lo, P, a.scale_log2, kf, vf, PoolScale{a.kscale + sbase, a.vscale + sbase});
        }
    }
    if (cur >= 0) store_partial(a, row, kvh, cur - lo / Ck, m, l, o);
}

#endif  // TF_DEVICE_WMMA_GFX12

}  // namespace mg_attn
