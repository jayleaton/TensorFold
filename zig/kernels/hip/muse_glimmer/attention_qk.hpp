// Fused QK RMSNorm + RoPE + optional WHT-128 + KV page write inside Muse Glimmer decode/verify attention.
// Bit-exact with tf_mg_qk_kv / tf_mg_qk_kv_i8_wht + attention[_q8]: eliminates 52 kernel launches and d.qn traffic.
#pragma once

#include "muse_glimmer/attention_q8.hpp"

namespace mg_attn {

#if TF_DEVICE_WMMA_GFX12

__device__ __forceinline__ void rope_cs(const float* inv, int P, int lane, float& c0, float& s0, float& c1, float& s1) {
    const float fp = static_cast<float>(P);
    const float f0 = fp * inv[lane];
    const float f1 = fp * inv[lane + 32];
    c0 = cosf(f0);
    s0 = sinf(f0);
    c1 = cosf(f1);
    s1 = sinf(f1);
}

__device__ __forceinline__ float wsum32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}

__device__ __forceinline__ float wmax32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
    return v;
}

__device__ __forceinline__ void fwht128_w32(float& v0, float& v1, float& v2, float& v3, int lane) {
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const bool hi = (lane & step) != 0;
        const float y0 = __shfl_xor(v0, step, 32), y1 = __shfl_xor(v1, step, 32);
        const float y2 = __shfl_xor(v2, step, 32), y3 = __shfl_xor(v3, step, 32);
        v0 = hi ? (y0 - v0) : (v0 + y0);
        v1 = hi ? (y1 - v1) : (v1 + y1);
        v2 = hi ? (y2 - v2) : (v2 + y2);
        v3 = hi ? (y3 - v3) : (v3 + y3);
    }
    {
        const float a0 = v0, a1 = v1, a2 = v2, a3 = v3;
        v0 = a0 + a1; v1 = a0 - a1; v2 = a2 + a3; v3 = a2 - a3;
    }
    {
        const float a0 = v0, a1 = v1, a2 = v2, a3 = v3;
        v0 = a0 + a2; v2 = a0 - a2; v1 = a1 + a3; v3 = a1 - a3;
    }
    v0 *= 0.08838834764831844f;
    v1 *= 0.08838834764831844f;
    v2 *= 0.08838834764831844f;
    v3 *= 0.08838834764831844f;
}

__device__ __forceinline__ int8_t qi8_wht(float v, float inv) {
    return static_cast<int8_t>(static_cast<int>(rintf(fminf(fmaxf(v * inv, -127.f), 127.f))));
}

// Writes normed (+ RoPE + optional WHT-128) K and V of (row, kvh) into its page. Caller waits on storecnt before reads.
template <CacheFmt C, bool WGP_VIS, class A>
__device__ __forceinline__ void write_kv_fused(const A& a, const QkParams& qk, int row, int kvh, int P,
                                               const unsigned* table, float c0, float s0, float c1, float s1) {
    const int lane = threadIdx.x & 31;
    const long long base_at = static_cast<long long>(row) * (2 * kD) + kvh * kD;
    const __bf16* ksrc = qk.k + base_at;
    float v0 = static_cast<float>(ksrc[lane]);
    float v1 = static_cast<float>(ksrc[lane + 32]);
    float v2 = static_cast<float>(ksrc[lane + 64]);
    float v3 = static_cast<float>(ksrc[lane + 96]);
    const float total = ((wsum32(v0 * v0) + wsum32(v1 * v1)) + wsum32(v2 * v2)) + wsum32(v3 * v3);
    const float inv_rms = rsqrtf(total / kD + qk.eps);
    v0 *= inv_rms; v1 *= inv_rms; v2 *= inv_rms; v3 *= inv_rms;
    if (qk.inv) {
        const float o0 = v0 * c0 - v2 * s0, o2 = v2 * c0 + v0 * s0;
        const float o1 = v1 * c1 - v3 * s1, o3 = v3 * c1 + v1 * s1;
        v0 = o0; v1 = o1; v2 = o2; v3 = o3;
    }
    const long long base = page_base(page_of(table, a.wrap, P), a.count, kvh);
    const int slot = P & 63;
    auto st16 = [](uint16_t* p, uint16_t val) {
        if constexpr (WGP_VIS) __hip_atomic_store(p, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        else *p = val;
    };
    auto st8 = [](int8_t* p, int8_t val) {
        if constexpr (WGP_VIS) __hip_atomic_store(p, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        else *p = val;
    };
    auto st32 = [](float* p, float val) {
        if constexpr (WGP_VIS) __hip_atomic_store(p, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        else *p = val;
    };
    const __bf16* vsrc = qk.v + base_at;
    if constexpr (C == CacheFmt::Bf16) {
        uint16_t* kp = reinterpret_cast<uint16_t*>(const_cast<__bf16*>(a.kpool)) + base;
        uint16_t* vp = reinterpret_cast<uint16_t*>(const_cast<__bf16*>(a.vpool)) + base;
        auto to_b16 = [](float x) -> uint16_t { return __builtin_bit_cast(uint16_t, static_cast<__bf16>(x)); };
        st16(kp + k_at(slot, lane), to_b16(v0));
        st16(kp + k_at(slot, lane + 32), to_b16(v1));
        st16(kp + k_at(slot, lane + 64), to_b16(v2));
        st16(kp + k_at(slot, lane + 96), to_b16(v3));
        const uint16_t* vs16 = reinterpret_cast<const uint16_t*>(vsrc);
        st16(vp + v_at(slot, lane), vs16[lane]);
        st16(vp + v_at(slot, lane + 32), vs16[lane + 32]);
        st16(vp + v_at(slot, lane + 64), vs16[lane + 64]);
        st16(vp + v_at(slot, lane + 96), vs16[lane + 96]);
    } else if constexpr (C == CacheFmt::I8) {
        fwht128_w32(v0, v1, v2, v3, lane);
        const float kamax = wmax32(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        const float kinv = kamax > 0.f ? 127.f / kamax : 0.f;
        int8_t* kp = reinterpret_cast<int8_t*>(const_cast<__bf16*>(a.kpool)) + base;
        st8(kp + k_at(slot, lane), qi8_wht(v0, kinv));
        st8(kp + k_at(slot, lane + 32), qi8_wht(v1, kinv));
        st8(kp + k_at(slot, lane + 64), qi8_wht(v2, kinv));
        st8(kp + k_at(slot, lane + 96), qi8_wht(v3, kinv));
        if (lane == 0) st32(const_cast<float*>(a.kscale) + base / kD + slot, kamax / 127.f);

        float w0 = static_cast<float>(vsrc[lane]), w1 = static_cast<float>(vsrc[lane + 32]);
        float w2 = static_cast<float>(vsrc[lane + 64]), w3 = static_cast<float>(vsrc[lane + 96]);
        fwht128_w32(w0, w1, w2, w3, lane);
        const float vamax = wmax32(fmaxf(fmaxf(fabsf(w0), fabsf(w1)), fmaxf(fabsf(w2), fabsf(w3))));
        const float vinv = vamax > 0.f ? 127.f / vamax : 0.f;
        int8_t* vp = reinterpret_cast<int8_t*>(const_cast<__bf16*>(a.vpool)) + base;
        st8(vp + v_at(slot, lane), qi8_wht(w0, vinv));
        st8(vp + v_at(slot, lane + 32), qi8_wht(w1, vinv));
        st8(vp + v_at(slot, lane + 64), qi8_wht(w2, vinv));
        st8(vp + v_at(slot, lane + 96), qi8_wht(w3, vinv));
        if (lane == 0) st32(const_cast<float*>(a.vscale) + base / kD + slot, vamax / 127.f);
    }
}

// Loads raw Q directly into WMMA fragments with exact RMSNorm, RoPE (via wave-broadcast cos/sin), and optional WHT-128.
template <CacheFmt C>
__device__ __forceinline__ void load_q_qk(const __bf16* q_raw, int q_ld, const QkParams& qk, int row, int kvh,
                                          float c0, float s0, float c1, float s1, bf16x8 (&qf)[8]) {
    const int lane = threadIdx.x & 31, c16 = lane & 15, hi = lane >> 4;
    const __bf16* qr = q_raw + static_cast<long long>(row) * q_ld + (kvh * kG + c16) * kD + 8 * hi;
    f32x8 q[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const bf16x8 b = *reinterpret_cast<const bf16x8*>(qr + 16 * s);
#pragma unroll
        for (int i = 0; i < 8; ++i) q[s][i] = static_cast<float>(b[i]);
    }
    float blk_sum[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        float t[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a0 = q[2 * b][i], a1 = q[2 * b + 1][i];
            const float p16 = a0 * a0 + a1 * a1;
            t[i] = p16 + swap16(p16);
        }
        const float u0 = t[0] + t[4], u1 = t[1] + t[5], u2 = t[2] + t[6], u3 = t[3] + t[7];
        blk_sum[b] = (u0 + u2) + (u1 + u3);
    }
    const float total = ((blk_sum[0] + blk_sum[1]) + blk_sum[2]) + blk_sum[3];
    const float inv_rms = rsqrtf(total / kD + qk.eps);
#pragma unroll
    for (int s = 0; s < 8; ++s)
#pragma unroll
        for (int i = 0; i < 8; ++i) q[s][i] = (q[s][i] * inv_rms) * qk.qk_scale;
    if (qk.inv) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float cs_src = s < 2 ? c0 : c1;
            const float sn_src = s < 2 ? s0 : s1;
            const int base_lane = (s & 1) * 16 + 8 * hi;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float cs = __shfl(cs_src, base_lane + i, 32);
                const float sn = __shfl(sn_src, base_lane + i, 32);
                const float lo_v = q[s][i], hi_v = q[s + 4][i];
                q[s][i] = lo_v * cs - hi_v * sn;
                q[s + 4][i] = hi_v * cs + lo_v * sn;
            }
        }
    }
    if constexpr (C == CacheFmt::I8) {
#pragma unroll
        for (int s = 0; s < 8; ++s) {
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const float x0 = q[s][i], x1 = q[s][i + 1];
                q[s][i] = x0 + x1; q[s][i + 1] = x0 - x1;
            }
#pragma unroll
            for (int i = 0; i < 8; i += 4)
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const float x0 = q[s][i + k], x1 = q[s][i + k + 2];
                    q[s][i + k] = x0 + x1; q[s][i + k + 2] = x0 - x1;
                }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float x0 = q[s][k], x1 = q[s][k + 4];
                q[s][k] = x0 + x1; q[s][k + 4] = x0 - x1;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float y = swap16(q[s][i]);
                q[s][i] = hi ? (y - q[s][i]) : (q[s][i] + y);
            }
        }
#pragma unroll
        for (int s = 0; s < 8; s += 2) { const f32x8 x0 = q[s], x1 = q[s + 1]; q[s] = x0 + x1; q[s + 1] = x0 - x1; }
#pragma unroll
        for (int s = 0; s < 8; s += 4)
#pragma unroll
            for (int k = 0; k < 2; ++k) { const f32x8 x0 = q[s + k], x1 = q[s + k + 2]; q[s + k] = x0 + x1; q[s + k + 2] = x0 - x1; }
#pragma unroll
        for (int k = 0; k < 4; ++k) { const f32x8 x0 = q[k], x1 = q[k + 4]; q[k] = x0 + x1; q[k + 4] = x0 - x1; }
#pragma unroll
        for (int s = 0; s < 8; ++s)
#pragma unroll
            for (int i = 0; i < 8; ++i) q[s][i] *= 0.08838834764831844f;
    }
#pragma unroll
    for (int s = 0; s < 8; ++s)
#pragma unroll
        for (int i = 0; i < 8; ++i) qf[s][i] = static_cast<__bf16>(q[s][i]);
}

template <class F, CacheFmt C>
__device__ __forceinline__ void decode_q8_qk(const DecodeQ8Args& a, const QkParams& qk) {
    const int row = blockIdx.z, kvh = blockIdx.y, lane = threadIdx.x & 31;
    const RowMeta mt = a.meta[row];
    const int P = mt.pos, lo = row_lo(P, a.window);
    const unsigned* table = a.tables + static_cast<long long>(mt.seq) * a.table_ld;
    float c0 = 0.f, s0 = 0.f, c1 = 0.f, s1 = 0.f;
    if (qk.inv) rope_cs(qk.inv, P, lane, c0, s0, c1, s1);
    write_kv_fused<C, false>(a, qk, row, kvh, P, table, c0, s0, c1, s1);
    bf16x8 qf[8];
    load_q_qk<C>(a.q, a.q_ld, qk, row, kvh, c0, s0, c1, s1, qf);
    asm volatile("s_wait_storecnt 0" ::: "memory");
    f32x8 o[8];
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) o[jj] = f32x8{};
    float m = -INFINITY, l = 0.f;
    const int t0 = lo >> 6, t1 = min(P >> 6, last_tile<F>(P));
#pragma unroll 1
    for (int t = t0; t <= t1; ++t) {
        const int k0 = t * 64;
        const long long base = page_base(page_of(table, a.wrap, k0), a.count, kvh);
        const auto kf = [&](int b, int s) { return as_bf16<C>(page_frag<C>(a.kpool, base, 8 * b + s)); };
        const auto vf = [&](int b, int jj) { return page_frag<C>(a.vpool, base, 4 * jj + b); };
        if constexpr (C != CacheFmt::Bf16) tile_lr<F, kVm, C>(qf, o, m, l, k0, lo, P, a.scale_log2, kf, vf, PoolScale{a.kscale + base / kD, a.vscale + base / kD});
        else tile_lr<F, kVm, C>(qf, o, m, l, k0, lo, P, a.scale_log2, kf, vf);
    }
    store_q8_1chunk<C == CacheFmt::I8>(a, row, kvh, o, m, l);
}

template <class F, CacheFmt C>
__device__ __forceinline__ void decode_4c_q8_qk(const DecodeQ8Args& a, const QkParams& qk) {
    __shared__ float sml[4][16][2];
    __shared__ __attribute__((aligned(16))) float so[4][16][kD + 4];
    const int row = blockIdx.z, kvh = blockIdx.y;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c16 = lane & 15, hi = lane >> 4;
    const RowMeta mt = a.meta[row];
    const int P = mt.pos, lo = row_lo(P, a.window), Ck = chunk_keys(P, a.window);
    const int n = row_chunks(P, a.window) - (F::merge_drop_last ? 1 : 0);
    const int c = lo / Ck + wave;
    if (c <= P / Ck) {
        const unsigned* table = a.tables + static_cast<long long>(mt.seq) * a.table_ld;
        float c0 = 0.f, s0 = 0.f, c1 = 0.f, s1 = 0.f;
        if (qk.inv) rope_cs(qk.inv, P, lane, c0, s0, c1, s1);
        const bool wrote = (c == P / Ck);
        if (wrote) write_kv_fused<C, false>(a, qk, row, kvh, P, table, c0, s0, c1, s1);
        bf16x8 qf[8];
        load_q_qk<C>(a.q, a.q_ld, qk, row, kvh, c0, s0, c1, s1, qf);
        if (wrote) asm volatile("s_wait_storecnt 0" ::: "memory");
        f32x8 o[8];
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) o[jj] = f32x8{};
        float m = -INFINITY, l = 0.f;
        const int t0 = max(c * Ck, lo) >> 6, t1 = min(min(c * Ck + Ck - 1, P) >> 6, last_tile<F>(P));
#pragma unroll 1
        for (int t = t0; t <= t1; ++t) {
            const int k0 = t * 64;
            const long long base = page_base(page_of(table, a.wrap, k0), a.count, kvh);
            const auto kf = [&](int b, int s) { return as_bf16<C>(page_frag<C>(a.kpool, base, 8 * b + s)); };
            const auto vf = [&](int b, int jj) { return page_frag<C>(a.vpool, base, 4 * jj + b); };
            if constexpr (C != CacheFmt::Bf16) tile_lr<F, kVm, C>(qf, o, m, l, k0, lo, P, a.scale_log2, kf, vf, PoolScale{a.kscale + base / kD, a.vscale + base / kD});
            else tile_lr<F, kVm, C>(qf, o, m, l, k0, lo, P, a.scale_log2, kf, vf);
        }
        l += swap16(l);
        if (hi == 0) {
            sml[wave][c16][0] = m == -INFINITY ? -INFINITY : m * a.scale_log2;
            sml[wave][c16][1] = l;
        }
        float* dst = &so[wave][c16][8 * hi];
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) *reinterpret_cast<f32x8*>(dst + 16 * jj) = o[jj];
    }
    __syncthreads();
    constexpr bool WHT = (C == CacheFmt::I8);
#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        const int h0 = half * 8 + wave * 2;
        const int h1 = h0 + 1;
        float v0[4], v1[4];
        merge_lds16_head4<F, WHT>(so, sml, a.gate, a.g_ld, row, kvh, h0, n, lane, v0);
        merge_lds16_head4<F, WHT>(so, sml, a.gate, a.g_ld, row, kvh, h1, n, lane, v1);
        float amax = fmaxf(fmaxf(fabsf(v0[0]), fabsf(v0[1])), fmaxf(fabsf(v0[2]), fabsf(v0[3])));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1[0]), fabsf(v1[1])), fmaxf(fabsf(v1[2]), fabsf(v1[3]))));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        const float s = amax > 0.f ? amax / 448.f : 1.f;
        const float inv_s = 1.f / s;
        const int blk = kvh * 8 + half * 4 + wave;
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

template <class F, CacheFmt C>
__device__ __forceinline__ void decode_lr_qk(const DecodeArgs& a, const QkParams& qk) {
    const int row = blockIdx.z, kvh = blockIdx.y, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const RowMeta mt = a.meta[row];
    const int P = mt.pos, lo = row_lo(P, a.window), Ck = chunk_keys(P, a.window);
    const int j = blockIdx.x * 4 + wave;
    const int c = lo / Ck + j;
    if (c > P / Ck) return;
    const unsigned* table = a.tables + static_cast<long long>(mt.seq) * a.table_ld;
    float c0 = 0.f, s0 = 0.f, c1 = 0.f, s1 = 0.f;
    if (qk.inv) rope_cs(qk.inv, P, lane, c0, s0, c1, s1);
    const bool wrote = (c == P / Ck);
    if (wrote) write_kv_fused<C, false>(a, qk, row, kvh, P, table, c0, s0, c1, s1);
    bf16x8 qf[8];
    load_q_qk<C>(a.q, a.q_ld, qk, row, kvh, c0, s0, c1, s1, qf);
    if (wrote) asm volatile("s_wait_storecnt 0" ::: "memory");
    f32x8 o[8];
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) o[jj] = f32x8{};
    float m = -INFINITY, l = 0.f;
    const int t0 = max(c * Ck, lo) >> 6, t1 = min(min(c * Ck + Ck - 1, P) >> 6, last_tile<F>(P));
#pragma unroll 1
    for (int t = t0; t <= t1; ++t) {
        const int k0 = t * 64;
        const long long base = page_base(page_of(table, a.wrap, k0), a.count, kvh);
        const auto kf = [&](int b, int s) { return as_bf16<C>(page_frag<C>(a.kpool, base, 8 * b + s)); };
        const auto vf = [&](int b, int jj) { return page_frag<C>(a.vpool, base, 4 * jj + b); };
        if constexpr (C != CacheFmt::Bf16) tile_lr<F, kVm, C>(qf, o, m, l, k0, lo, P, a.scale_log2, kf, vf, PoolScale{a.kscale + base / kD, a.vscale + base / kD});
        else tile_lr<F, kVm, C>(qf, o, m, l, k0, lo, P, a.scale_log2, kf, vf);
    }
    store_partial(a, row, kvh, j, m, l, o);
}

template <class F, CacheFmt C, int W = kVerifyWaves>
__device__ __forceinline__ void verify_q8_qk(const DecodeQ8Args& a, const QkParams& qk) {
    __shared__ u32x4 sK[1024];
    __shared__ u32x4 sS[C != CacheFmt::Bf16 ? 32 : 1];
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
    typename StageOf<C, W * 32>::type st;
    long long base = page_base(page_of(table, a.wrap, t0 * 64), a.count, kvh);
    fetch_tile<C>(st, a, base);
    for (int t = t0; t <= t1; ++t) {
        __syncthreads();
        stash_tile<C>(st, sK, sS);
        __syncthreads();
        const long long vbase = base;
        if (t < t1) {
            base = page_base(page_of(table, a.wrap, (t + 1) * 64), a.count, kvh);
            fetch_tile<C>(st, a, base);
        }
        const int k0 = t * 64;
        if (!live || k0 + 63 < lo || k0 > P || t > tl) continue;
        lds_tile<C, F>(a, qf, o, m, l, k0, lo, P, sK, vbase, sS);
    }
    if (live) store_q8_1chunk<C == CacheFmt::I8>(a, row, kvh, o, m, l);
}

template <class F, CacheFmt C, int W = kVerifyWaves>
__device__ __forceinline__ void verify_qk(const DecodeArgs& a, const QkParams& qk) {
    __shared__ u32x4 sK[1024];
    __shared__ u32x4 sS[C != CacheFmt::Bf16 ? 32 : 1];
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
    if (wrote) write_kv_fused<C, true>(a, qk, row, kvh, P, table, c0, s0, c1, s1);
    bf16x8 qf[8];
    load_q_qk<C>(a.q, a.q_ld, qk, row, kvh, c0, s0, c1, s1, qf);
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
    typename StageOf<C, W * 32>::type st;
    long long base = page_base(page_of(table, a.wrap, t0 * 64), a.count, kvh);
    fetch_tile<C>(st, a, base);
    for (int t = t0; t <= t1; ++t) {
        __syncthreads();
        stash_tile<C>(st, sK, sS);
        __syncthreads();
        const long long vbase = base;
        if (t < t1) {
            base = page_base(page_of(table, a.wrap, (t + 1) * 64), a.count, kvh);
            fetch_tile<C>(st, a, base);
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
        if (t <= tl) lds_tile<C, F>(a, qf, o, m, l, k0, lo, P, sK, vbase, sS);
    }
    if (cur >= 0) store_partial(a, row, kvh, cur - lo / Ck, m, l, o);
}

#endif  // TF_DEVICE_WMMA_GFX12

}  // namespace mg_attn

#include "muse_glimmer/attention_pc5.hpp"
