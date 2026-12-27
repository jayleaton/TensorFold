// Fused BF16 DFlash2 drafter kernels: 8-wave RMSNorm, dyn_conv + quant/RMS/mask, fused QK RoPE, attn_merge + quant.
#pragma once

namespace {

__device__ __forceinline__ float draft_rne_bf16_f(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xffff0000u);
}

__device__ __forceinline__ uint32_t draft_pack2_bf16(float a, float b) {
#if TF_DEVICE_WMMA_GFX12
    uint32_t ua = __float_as_uint(a), ub = __float_as_uint(b);
    ua += 0x7fffu + ((ua >> 16) & 1u);
    ub += 0x7fffu + ((ub >> 16) & 1u);
    return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
#else
    return static_cast<uint32_t>(float_to_bf16(a)) | (static_cast<uint32_t>(float_to_bf16(b)) << 16);
#endif
}

__device__ __forceinline__ float draft_bf_step(float acc, float a, float b) {
    return draft_rne_bf16_f(acc + draft_rne_bf16_f(a * b));
}

__device__ __forceinline__ float draft_block_sum(float v, float* red) {
    v = wave_sum(v);
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    if (lane == 0) red[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += red[w];
    return s;
}

__device__ __forceinline__ float draft_block_amax(float m, float* red) {
    m = wave_max(m);
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    if (lane == 0) red[wave] = m;
    __syncthreads();
    float mx = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) mx = fmaxf(mx, red[w]);
    return mx;
}

__device__ __forceinline__ uint2 draft_pack_e4m3_8(const uint32_t (&w4)[4], float inv) {
#if TF_DEVICE_WMMA_GFX12
    unsigned p0 = __builtin_amdgcn_cvt_pk_fp8_f32(
        bf16_to_float(static_cast<uint16_t>(w4[0] & 0xffffu)) * inv,
        bf16_to_float(static_cast<uint16_t>(w4[0] >> 16)) * inv, 0, false);
    p0 = __builtin_amdgcn_cvt_pk_fp8_f32(
        bf16_to_float(static_cast<uint16_t>(w4[1] & 0xffffu)) * inv,
        bf16_to_float(static_cast<uint16_t>(w4[1] >> 16)) * inv, p0, true);
    unsigned p1 = __builtin_amdgcn_cvt_pk_fp8_f32(
        bf16_to_float(static_cast<uint16_t>(w4[2] & 0xffffu)) * inv,
        bf16_to_float(static_cast<uint16_t>(w4[2] >> 16)) * inv, 0, false);
    p1 = __builtin_amdgcn_cvt_pk_fp8_f32(
        bf16_to_float(static_cast<uint16_t>(w4[3] & 0xffffu)) * inv,
        bf16_to_float(static_cast<uint16_t>(w4[3] >> 16)) * inv, p1, true);
    return make_uint2(p0, p1);
#else
    (void)w4;
    (void)inv;
    return make_uint2(0, 0);
#endif
}

// Compute 8 BF16 elements of dyn_conv at row `t`, col `c`, returning 4 packed u32 BF16 pairs.
__device__ __forceinline__ void draft_dyn_conv8(const uint16_t* x16, const uint16_t* d16, const float* base0,
                                                const float* base1, const uint16_t* r16, long long row0, long long row1,
                                                long long dyn_row, int groups, int c, int g, bool has_l1,
                                                uint32_t (&out4)[4]) {
    const float dyn0 = bf16_to_float(d16[dyn_row + g]);
    const float dyn1 = has_l1 ? bf16_to_float(d16[dyn_row + groups + g]) : 0.0f;
    const uint4 x0v = *reinterpret_cast<const uint4*>(x16 + row0 + c);
    const uint4 x1v = has_l1 ? *reinterpret_cast<const uint4*>(x16 + row1 + c) : make_uint4(0, 0, 0, 0);
    const uint4 rv = r16 ? *reinterpret_cast<const uint4*>(r16 + row0 + c) : make_uint4(0, 0, 0, 0);
    const float4 b0a = *reinterpret_cast<const float4*>(base0 + c);
    const float4 b0b = *reinterpret_cast<const float4*>(base0 + c + 4);
    const float4 b1a = has_l1 ? *reinterpret_cast<const float4*>(base1 + c) : make_float4(0, 0, 0, 0);
    const float4 b1b = has_l1 ? *reinterpret_cast<const float4*>(base1 + c + 4) : make_float4(0, 0, 0, 0);
    const float b0[8] = {b0a.x, b0a.y, b0a.z, b0a.w, b0b.x, b0b.y, b0b.z, b0b.w};
    const float b1[8] = {b1a.x, b1a.y, b1a.z, b1a.w, b1b.x, b1b.y, b1b.z, b1b.w};
    const uint16_t* x0 = reinterpret_cast<const uint16_t*>(&x0v);
    const uint16_t* x1 = reinterpret_cast<const uint16_t*>(&x1v);
    const uint16_t* rp = reinterpret_cast<const uint16_t*>(&rv);
    float vf[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float xf0 = bf16_to_float(x0[j]);
        float tot = draft_bf_step(draft_bf_step(0.0f, b0[j], xf0), dyn0, xf0);
        if (has_l1) {
            const float xf1 = bf16_to_float(x1[j]);
            tot = draft_bf_step(draft_bf_step(tot, b1[j], xf1), dyn1, xf1);
        }
        if (r16 != nullptr) tot = draft_rne_bf16_f(tot + bf16_to_float(rp[j]));
        vf[j] = tot;
    }
    out4[0] = draft_pack2_bf16(vf[0], vf[1]);
    out4[1] = draft_pack2_bf16(vf[2], vf[3]);
    out4[2] = draft_pack2_bf16(vf[4], vf[5]);
    out4[3] = draft_pack2_bf16(vf[6], vf[7]);
}

#if TF_DEVICE_WMMA_GFX12
template <int kHpw>
__device__ __forceinline__ void draft_attn_merge_q8_impl(const float* PM, const float* PL, const float* PO, int heads,
                                                         uint8_t* Q_OUT, float* SC_OUT) {
    __shared__ float red[8];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int m = blockIdx.x;
    float vals[kHpw][kDpl];
    float amax = 0.0f;
#pragma unroll
    for (int hi = 0; hi < kHpw; ++hi) {
        const int h = wave * kHpw + hi;
        const long long base = (static_cast<long long>(m) * heads + h) * kChunks;
        float out[kDpl];
        const float pl0 = PL[base];
        const float pl1 = PL[base + 1];
        if (pl1 == 0.0f) {
            if (pl0 != 0.0f) {
                const float inv = 1.0f / pl0;
                const float4 po = *reinterpret_cast<const float4*>(PO + base * kHead + lane * kDpl);
                out[0] = po.x * inv;
                out[1] = po.y * inv;
                out[2] = po.z * inv;
                out[3] = po.w * inv;
            } else {
                out[0] = out[1] = out[2] = out[3] = 0.0f / 0.0f;
            }
        } else {
            float mx = -INFINITY, sum = 0.0f;
            out[0] = out[1] = out[2] = out[3] = 0.0f;
            for (int chunk = 0; chunk < kChunks; ++chunk) {
                const long long slot = base + chunk;
                const float pl = (chunk == 0) ? pl0 : ((chunk == 1) ? pl1 : PL[slot]);
                if (pl == 0.0f) {
                    if (chunk > 0) break;
                    continue;
                }
                const float pm = PM[slot];
                const float next = fmaxf(mx, pm);
                const float a = __builtin_amdgcn_exp2f((mx - next) * 1.4426950408889634f);
                const float b = __builtin_amdgcn_exp2f((pm - next) * 1.4426950408889634f);
                sum = sum * a + pl * b;
                const float4 po = *reinterpret_cast<const float4*>(PO + slot * kHead + lane * kDpl);
                out[0] = fmaf(b, po.x, out[0] * a);
                out[1] = fmaf(b, po.y, out[1] * a);
                out[2] = fmaf(b, po.z, out[2] * a);
                out[3] = fmaf(b, po.w, out[3] * a);
                mx = next;
            }
            const float inv = 1.0f / sum;
            out[0] *= inv;
            out[1] *= inv;
            out[2] *= inv;
            out[3] *= inv;
        }
#pragma unroll
        for (int i = 0; i < kDpl; ++i) {
            const float v = bf16_to_float(float_to_bf16(out[i]));
            vals[hi][i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
    }
    const float mx_row = draft_block_amax(amax, red);
    const float s = mx_row > 0.0f ? mx_row / 448.0f : 1.0f;
    const float inv_s = 1.0f / s;
    if (threadIdx.x == 0) SC_OUT[m] = s;
#pragma unroll
    for (int hi = 0; hi < kHpw; ++hi) {
        const int h = wave * kHpw + hi;
        unsigned p = __builtin_amdgcn_cvt_pk_fp8_f32(vals[hi][0] * inv_s, vals[hi][1] * inv_s, 0, false);
        p = __builtin_amdgcn_cvt_pk_fp8_f32(vals[hi][2] * inv_s, vals[hi][3] * inv_s, p, true);
        const long long at = (static_cast<long long>(m) * heads + h) * kHead + lane * kDpl;
        *reinterpret_cast<uint32_t*>(Q_OUT + at) = p;
    }
}
#endif

}  // namespace

extern "C" {

// Fast 8-wave vectorized BF16 RMSNorm for drafter rows (D <= 8192, D % 8 == 0, 16-byte aligned). Grid (rows).
__global__ void __launch_bounds__(256)
tf_draft_rms(const uint16_t* X, const float* W, uint16_t* OUT, int D, float eps) {
    __shared__ float red[8];
    const long long row = static_cast<long long>(blockIdx.x) * D;
    const uint16_t* xr = X + row;
    uint16_t* yr = OUT + row;
    const int n8 = D >> 3;
    uint32_t sv[4][4];
    float sq = 0.0f;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int c8 = threadIdx.x + it * 256;
        if (c8 < n8) {
            const uint4 v = *reinterpret_cast<const uint4*>(xr + (c8 << 3));
            sv[it][0] = v.x;
            sv[it][1] = v.y;
            sv[it][2] = v.z;
            sv[it][3] = v.w;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float a = bf16_to_float(static_cast<uint16_t>(sv[it][w] & 0xffffu));
                const float b = bf16_to_float(static_cast<uint16_t>(sv[it][w] >> 16));
                sq = fmaf(a, a, sq);
                sq = fmaf(b, b, sq);
            }
        }
    }
    const float inv = rsqrtf(draft_block_sum(sq, red) / static_cast<float>(D) + eps);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int c8 = threadIdx.x + it * 256;
        if (c8 < n8) {
            const int c = c8 << 3;
            const float4 wa = *reinterpret_cast<const float4*>(W + c);
            const float4 wb = *reinterpret_cast<const float4*>(W + c + 4);
            const float ws[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
            const uint16_t* h = reinterpret_cast<const uint16_t*>(sv[it]);
            uint16_t ov[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) ov[j] = float_to_bf16(bf16_to_float(h[j]) * inv * ws[j]);
            *reinterpret_cast<uint4*>(yr + c) = *reinterpret_cast<const uint4*>(ov);
        }
    }
}

// Fused branch-0 BF16 dyn_conv (res=null) + per-row E4M3 quant_x (D <= 8192, D % 8 == 0, group % 8 == 0). Grid (rows).
__global__ void __launch_bounds__(256)
tf_draft_dyn_conv_q8(const uint16_t* X, const uint16_t* DYN, const float* BASE, uint8_t* Q, float* SC, int D,
                     int group, int block_rows) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ float red[8];
    const int t = blockIdx.x;
    const bool pow2 = (group & (group - 1)) == 0;
    const int g_shift = __ffs(group) - 1;
    const int groups = pow2 ? (D >> g_shift) : (D / group);
    const bool has_l1 = (t % block_rows) > 0;
    const long long row0 = static_cast<long long>(t) * D, row1 = row0 - D;
    const long long dyn_row = static_cast<long long>(t) * (4 * groups);
    const float* base0 = BASE;
    const float* base1 = BASE + D;
    const int n8 = D >> 3;
    uint32_t sv[4][4];
    float amax = 0.0f;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int c8 = threadIdx.x + it * 256;
        if (c8 < n8) {
            const int c = c8 << 3;
            const int g = pow2 ? (c >> g_shift) : (c / group);
            draft_dyn_conv8(X, DYN, base0, base1, nullptr, row0, row1, dyn_row, groups, c, g, has_l1, sv[it]);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                amax = fmaxf(amax, fabsf(bf16_to_float(static_cast<uint16_t>(sv[it][w] & 0xffffu))));
                amax = fmaxf(amax, fabsf(bf16_to_float(static_cast<uint16_t>(sv[it][w] >> 16))));
            }
        }
    }
    const float m = draft_block_amax(amax, red);
    const float s = m > 0.0f ? m / 448.0f : 1.0f;
    const float inv = 1.0f / s;
    if (threadIdx.x == 0) SC[t] = s;
    uint8_t* qr = Q + row0;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int c8 = threadIdx.x + it * 256;
        if (c8 < n8) {
            *reinterpret_cast<uint2*>(qr + (c8 << 3)) = draft_pack_e4m3_8(sv[it], inv);
        }
    }
#else
    (void)X; (void)DYN; (void)BASE; (void)Q; (void)SC; (void)D; (void)group; (void)block_rows;
#endif
}

// Fused branch-1 BF16 dyn_conv (+ RES -> H_OUT) + 8-wave RMSNorm (-> X_OUT), D <= 8192. Grid (rows).
__global__ void __launch_bounds__(256)
tf_draft_dyn_conv_rms(const uint16_t* X, const uint16_t* DYN, const float* BASE, const uint16_t* RES, const float* W,
                      uint16_t* H_OUT, uint16_t* X_OUT, int D, int group, int block_rows, float eps) {
    __shared__ float red[8];
    const int t = blockIdx.x;
    const bool pow2 = (group & (group - 1)) == 0;
    const int g_shift = __ffs(group) - 1;
    const int groups = pow2 ? (D >> g_shift) : (D / group);
    const bool has_l1 = (t % block_rows) > 0;
    const long long row0 = static_cast<long long>(t) * D, row1 = row0 - D;
    const long long dyn_row = static_cast<long long>(t) * (4 * groups) + 2 * groups;
    const float* base0 = BASE + 2 * D;
    const float* base1 = base0 + D;
    const int n8 = D >> 3;
    uint32_t sv[4][4];
    float sq = 0.0f;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int c8 = threadIdx.x + it * 256;
        if (c8 < n8) {
            const int c = c8 << 3;
            const int g = pow2 ? (c >> g_shift) : (c / group);
            draft_dyn_conv8(X, DYN, base0, base1, RES, row0, row1, dyn_row, groups, c, g, has_l1, sv[it]);
            *reinterpret_cast<uint4*>(H_OUT + row0 + c) = make_uint4(sv[it][0], sv[it][1], sv[it][2], sv[it][3]);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float a = bf16_to_float(static_cast<uint16_t>(sv[it][w] & 0xffffu));
                const float b = bf16_to_float(static_cast<uint16_t>(sv[it][w] >> 16));
                sq = fmaf(a, a, sq);
                sq = fmaf(b, b, sq);
            }
        }
    }
    const float inv = rsqrtf(draft_block_sum(sq, red) / static_cast<float>(D) + eps);
    uint16_t* xr = X_OUT + row0;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int c8 = threadIdx.x + it * 256;
        if (c8 < n8) {
            const int c = c8 << 3;
            const float4 wa = *reinterpret_cast<const float4*>(W + c);
            const float4 wb = *reinterpret_cast<const float4*>(W + c + 4);
            const uint16_t* h = reinterpret_cast<const uint16_t*>(sv[it]);
            *reinterpret_cast<uint4*>(xr + c) = make_uint4(
                draft_pack2_bf16(bf16_to_float(h[0]) * inv * wa.x, bf16_to_float(h[1]) * inv * wa.y),
                draft_pack2_bf16(bf16_to_float(h[2]) * inv * wa.z, bf16_to_float(h[3]) * inv * wa.w),
                draft_pack2_bf16(bf16_to_float(h[4]) * inv * wb.x, bf16_to_float(h[5]) * inv * wb.y),
                draft_pack2_bf16(bf16_to_float(h[6]) * inv * wb.z, bf16_to_float(h[7]) * inv * wb.w));
        }
    }
}

// Fused last-layer branch-1 dyn_conv + mask_rows + final RMSNorm (-> X_OUT) + optional E4M3 (Q_OUT, SC_OUT).
__global__ void __launch_bounds__(256)
tf_draft_dyn_conv_mask_rms_q8(const uint16_t* X, const uint16_t* DYN, const float* BASE, const uint16_t* RES,
                              const float* W, uint16_t* X_OUT, uint8_t* Q_OUT, float* SC_OUT, int D, int group,
                              int block_rows, float eps) {
    __shared__ float red[8];
    const int out_r = blockIdx.x;
    const int t = (out_r / (block_rows - 1)) * block_rows + 1 + (out_r % (block_rows - 1));
    const bool pow2 = (group & (group - 1)) == 0;
    const int g_shift = __ffs(group) - 1;
    const int groups = pow2 ? (D >> g_shift) : (D / group);
    const long long row0 = static_cast<long long>(t) * D, row1 = row0 - D;
    const long long out_off = static_cast<long long>(out_r) * D;
    const long long dyn_row = static_cast<long long>(t) * (4 * groups) + 2 * groups;
    const float* base0 = BASE + 2 * D;
    const float* base1 = base0 + D;
    const int n8 = D >> 3;
    uint32_t sv[4][4];
    float sq = 0.0f;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int c8 = threadIdx.x + it * 256;
        if (c8 < n8) {
            const int c = c8 << 3;
            const int g = pow2 ? (c >> g_shift) : (c / group);
            draft_dyn_conv8(X, DYN, base0, base1, RES, row0, row1, dyn_row, groups, c, g, true, sv[it]);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float a = bf16_to_float(static_cast<uint16_t>(sv[it][w] & 0xffffu));
                const float b = bf16_to_float(static_cast<uint16_t>(sv[it][w] >> 16));
                sq = fmaf(a, a, sq);
                sq = fmaf(b, b, sq);
            }
        }
    }
    const float inv = rsqrtf(draft_block_sum(sq, red) / static_cast<float>(D) + eps);
    uint16_t* xr = X_OUT + out_off;
    float amax = 0.0f;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int c8 = threadIdx.x + it * 256;
        if (c8 < n8) {
            const int c = c8 << 3;
            const float4 wa = *reinterpret_cast<const float4*>(W + c);
            const float4 wb = *reinterpret_cast<const float4*>(W + c + 4);
            const float ws[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
            const uint16_t* h = reinterpret_cast<const uint16_t*>(sv[it]);
            uint16_t ov[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint16_t b16 = float_to_bf16(bf16_to_float(h[j]) * inv * ws[j]);
                ov[j] = b16;
                if (Q_OUT != nullptr) amax = fmaxf(amax, fabsf(bf16_to_float(b16)));
            }
            const uint32_t* p = reinterpret_cast<const uint32_t*>(ov);
            *reinterpret_cast<uint4*>(xr + c) = make_uint4(p[0], p[1], p[2], p[3]);
            if (Q_OUT != nullptr) {
                sv[it][0] = p[0];
                sv[it][1] = p[1];
                sv[it][2] = p[2];
                sv[it][3] = p[3];
            }
        }
    }
#if TF_DEVICE_WMMA_GFX12
    if (Q_OUT != nullptr) {
        __syncthreads();
        const float m = draft_block_amax(amax, red);
        const float s = m > 0.0f ? m / 448.0f : 1.0f;
        const float inv_s = 1.0f / s;
        if (threadIdx.x == 0) SC_OUT[out_r] = s;
        uint8_t* qr = Q_OUT + out_off;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int c8 = threadIdx.x + it * 256;
            if (c8 < n8) {
                *reinterpret_cast<uint2*>(qr + (c8 << 3)) = draft_pack_e4m3_8(sv[it], inv_s);
            }
        }
    }
#else
    (void)SC_OUT;
#endif
}

// Fused Q + K head-128 RMSNorm + RoPE (BF16 -> FP32, 0 LDS, 0 barriers). Grid (cdiv(rows * (q_heads + kv_heads), 8)).
__global__ void __launch_bounds__(256)
tf_draft_qk_rope(const uint16_t* Q, const uint16_t* K, const float* QW, const float* KW, float eps, int rows,
                 int q_heads, int kv_heads, float theta, const int* pos, float* Q_OUT, float* K_OUT) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int g = blockIdx.x * 8 + wave;
    const int q_total = rows * q_heads;
    const int total = q_total + rows * kv_heads;
    if (g >= total) return;
    const bool is_q = g < q_total;
    const int idx = is_q ? g : (g - q_total);
    const int heads = is_q ? q_heads : kv_heads;
    const int r = idx / heads;
    const uint16_t* src = (is_q ? Q : K) + static_cast<long long>(idx) * kHead;
    const float* w = is_q ? QW : KW;
    float* dst = (is_q ? Q_OUT : K_OUT) + static_cast<long long>(idx) * kHead;
    const float v0 = bf16_to_float(src[lane]);
    const float v1 = bf16_to_float(src[lane + 32]);
    const float v2 = bf16_to_float(src[lane + 64]);
    const float v3 = bf16_to_float(src[lane + 96]);
    const float sq = ((v0 * v0 + v1 * v1) + v2 * v2) + v3 * v3;
    const float inv = rsqrtf(wave_sum(sq) * (1.0f / 128.0f) + eps);
    const float x0 = draft_rne_bf16_f(v0 * inv * w[lane]);
    const float x1 = draft_rne_bf16_f(v1 * inv * w[lane + 32]);
    const float x2 = draft_rne_bf16_f(v2 * inv * w[lane + 64]);
    const float x3 = draft_rne_bf16_f(v3 * inv * w[lane + 96]);
    const float p = static_cast<float>(pos[r]);
    const float neg_l2 = -log2f(theta) * (1.0f / 64.0f);
    const float f0 = exp2f(neg_l2 * static_cast<float>(lane));
    const float f1 = exp2f(neg_l2 * static_cast<float>(lane + 32));
    float sn0, cs0, sn1, cs1;
    __sincosf(p * f0, &sn0, &cs0);
    __sincosf(p * f1, &sn1, &cs1);
    dst[lane] = draft_rne_bf16_f(x0 * cs0 - x2 * sn0);
    dst[lane + 64] = draft_rne_bf16_f(x0 * sn0 + x2 * cs0);
    dst[lane + 32] = draft_rne_bf16_f(x1 * cs1 - x3 * sn1);
    dst[lane + 96] = draft_rne_bf16_f(x1 * sn1 + x3 * cs1);
}

// Fused attn_merge + per-row E4M3 quantization for o_proj (heads in {8, 16, 32, 64}, BF16 rounding). Grid (rows).
__global__ void __launch_bounds__(256)
tf_draft_attn_merge_q8(const float* PM, const float* PL, const float* PO, int heads, uint8_t* Q_OUT, float* SC_OUT) {
#if TF_DEVICE_WMMA_GFX12
    const int hpw = heads >> 3;
    if (hpw == 2) {
        draft_attn_merge_q8_impl<2>(PM, PL, PO, heads, Q_OUT, SC_OUT);
    } else if (hpw == 1) {
        draft_attn_merge_q8_impl<1>(PM, PL, PO, heads, Q_OUT, SC_OUT);
    } else if (hpw == 4) {
        draft_attn_merge_q8_impl<4>(PM, PL, PO, heads, Q_OUT, SC_OUT);
    } else if (hpw == 8) {
        draft_attn_merge_q8_impl<8>(PM, PL, PO, heads, Q_OUT, SC_OUT);
    }
#else
    (void)PM; (void)PL; (void)PO; (void)heads; (void)Q_OUT; (void)SC_OUT;
#endif
}

}  // extern "C"
