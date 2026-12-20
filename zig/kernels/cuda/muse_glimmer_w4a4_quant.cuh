// Muse Glimmer 1.5 W4A4 row quantization and fused norm-quant helpers (included by muse_glimmer_w4a4.cu).
#pragma once

namespace tf_mg4 {

__device__ __forceinline__ void unpack8(uint4 v, float (&f)[8]) {
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 p = __bfloat1622float2(h[i]);
        f[2 * i] = p.x;
        f[2 * i + 1] = p.y;
    }
}

// The larger, or a NaN when either is: a row or block holding a NaN keeps it.
__device__ __forceinline__ float max_nan(float a, float b) { return (a > b || a != a) ? a : b; }

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
// Eight finite floats * mul to packed e2m1 nibbles on sm_12xa, clearing -0 (0x8) to +0 (0x0) to match nvfp4q::e2m1.
__device__ __forceinline__ uint32_t cvt_e2m1x8(const float* v, float mul) {
    uint32_t w;
    asm("{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "  mov.b32 %0, {b0, b1, b2, b3};\n"
        "}\n"
        : "=r"(w)
        : "f"(__fmul_rn(v[0], mul)), "f"(__fmul_rn(v[1], mul)), "f"(__fmul_rn(v[2], mul)), "f"(__fmul_rn(v[3], mul)),
          "f"(__fmul_rn(v[4], mul)), "f"(__fmul_rn(v[5], mul)), "f"(__fmul_rn(v[6], mul)), "f"(__fmul_rn(v[7], mul)));
    const uint32_t nz = (w | (w >> 1) | (w >> 2)) & 0x11111111u;
    return w & ((~0x88888888u) | (nz << 3));
}

// Subtract decoded signed e2m1 nibbles * deq from f[0..7] without FMA contraction (bit-identical to scalar e2m1_mag).
__device__ __forceinline__ void sub_e2m1x8(float* f, uint32_t w, float deq) {
    uint32_t h[4];
    asm("{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(w));
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 p = __half22float2(*reinterpret_cast<const __half2*>(&h[k]));
        f[2 * k] = __fsub_rn(f[2 * k], __fmul_rn(p.x, deq));
        f[2 * k + 1] = __fsub_rn(f[2 * k + 1], __fmul_rn(p.y, deq));
    }
}
#endif

// One 16-input block of floats as e2m1 codes under global scale g; f becomes the residual f - decoded when RES.
template <bool RES>
__device__ __forceinline__ uint32_t block4f(float (&f)[16], float g, uint2& w) {
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) amax = max_nan(amax, fabsf(f[j]));
    const nvfp4q::Scale sc = nvfp4q::block_scale(amax, g);
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    if (sc.sf8 == 0x7fu || sc.mul != sc.mul) {
        w = make_uint2(0x77777777u, 0x77777777u);
        if constexpr (RES) {
#pragma unroll
            for (int j = 0; j < 16; ++j) f[j] = sc.mul;
        }
        return sc.sf8;
    }
    const uint32_t c0 = cvt_e2m1x8(f, sc.mul);
    const uint32_t c1 = cvt_e2m1x8(f + 8, sc.mul);
    w = make_uint2(c0, c1);
    if constexpr (RES) {
        const float deq = sc.mul != 0.0f ? __fdiv_rn(1.0f, sc.mul) : 0.0f;
        sub_e2m1x8(f, c0, deq);
        sub_e2m1x8(f + 8, c1, deq);
    }
    return sc.sf8;
#else
    uint32_t c[2] = {0u, 0u};
#pragma unroll
    for (int j = 0; j < 16; ++j) c[j / 8] |= nvfp4q::e2m1(f[j] * sc.mul) << (4 * (j % 8));
    w = make_uint2(c[0], c[1]);
    if constexpr (RES) {
        const float deq = sc.mul != 0.0f ? __fdiv_rn(1.0f, sc.mul) : 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint32_t q = (c[j / 8] >> (4 * (j % 8))) & 15u;
            const float v = nvfp4q::e2m1_mag(q) * deq;
            f[j] -= (q & 8u) ? -v : v;
        }
    }
    return sc.sf8;
#endif
}

// One 16-input bf16 block as e2m1 codes under global scale g: its e4m3 scale byte and two code words.
__device__ __forceinline__ uint32_t block4(const uint4* src, float g, uint2& w) {
    float f[16];
    unpack8(src[0], *reinterpret_cast<float(*)[8]>(f));
    unpack8(src[1], *reinterpret_cast<float(*)[8]>(f + 8));
    return block4f<false>(f, g, w);
}

// Row `row`'s 16-input block `blk` in gemm's tiles: [M/128][K/64] blocks of 128 swizzled 32 B rows, 128 scale words.
__device__ __forceinline__ void put(uint8_t* codes, uint8_t* scales, int row, int blk, int K, uint2 w, uint32_t sf) {
    const int kg = blk >> 2, q = blk & 3, r = row & 127;
    const size_t at = static_cast<size_t>(row >> 7) * (K / 64) + kg;
    *reinterpret_cast<uint2*>(codes + (at * 128 + r) * 32 + mma4::chunk<mma4::A4>(r, q >> 1) * 16 + (q & 1) * 8) = w;
    scales[(at * 128 + r) * 4 + q] = static_cast<uint8_t>(sf);
}

__device__ __forceinline__ void load8w(const float* __restrict__ w, float (&v)[8]) {
    const float4 a = reinterpret_cast<const float4*>(w)[0], b = reinterpret_cast<const float4*>(w)[1];
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
}

// RMS: x is the branch's input, first normed as tf_rms_rows_bf16 (wb, eps_b) stores it, its bf16 kept in registers.
template <bool RMS>
__device__ __forceinline__ void add_rms_quant2(const __nv_bfloat16* __restrict__ x, const float* __restrict__ wb,
                                               float eps_b, const __nv_bfloat16* __restrict__ r,
                                               const float* __restrict__ w, __nv_bfloat16* __restrict__ h,
                                               __nv_bfloat16* __restrict__ y, int width, float eps,
                                               uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                               float* __restrict__ inv) {
    constexpr int NT = tf_rms_tail::NT, MOST = tf_rms_tail::MOST;
    tf_common::pdl_wait();  // the previous kernel's rows first
    tf_common::pdl_launch();
    const int row = blockIdx.x;
    const int64_t at = static_cast<int64_t>(row) * width;
    const int chunks = width / 8;
    float v[MOST][8], wv[MOST][8], bv[RMS ? MOST : 1][8];
    uint4 xp[MOST], rp[MOST];
#pragma unroll
    for (int j = 0; j < MOST; ++j) {  // every load issued before any is used
        const int c = threadIdx.x + j * NT;
        if (c < chunks) {
            xp[j] = reinterpret_cast<const uint4*>(x + at)[c];
            if constexpr (RMS) load8w(wb + 8 * c, bv[j]);
            rp[j] = reinterpret_cast<const uint4*>(r + at)[c];
            load8w(w + 8 * c, wv[j]);
        }
    }
    if constexpr (RMS) {
        float part = 0.f;
#pragma unroll
        for (int j = 0; j < MOST; ++j)
            if (threadIdx.x + j * NT < chunks) {
                tf_common::unpack8(xp[j], v[j]);
#pragma unroll
                for (int i = 0; i < 8; ++i) part = __fmaf_rn(v[j][i], v[j][i], part);
            }
        const float rb = tf_rms_tail::inv_rms<false>(part, width, eps_b);
#pragma unroll
        for (int j = 0; j < MOST; ++j) {
            float b[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) b[i] = __fmul_rn(__fmul_rn(v[j][i], rb), bv[j][i]);
            xp[j] = tf_common::pack8(b);  // the branch as tf_rms_rows_bf16 stores it
        }
    }
#pragma unroll
    for (int j = 0; j < MOST; ++j) {
        const int c = threadIdx.x + j * NT;
        if (c < chunks) {
            float rv[8];
            tf_common::unpack8(xp[j], v[j]);
            tf_common::unpack8(rp[j], rv);
#pragma unroll
            for (int i = 0; i < 8; ++i) v[j][i] = __fadd_rn(v[j][i], rv[i]);
            const uint4 hp = tf_common::pack8(v[j]);
            reinterpret_cast<uint4*>(h + at)[c] = hp;
            tf_common::unpack8(hp, v[j]);  // the norm reads h as stored
        }
    }
    float part = 0.f;
#pragma unroll
    for (int j = 0; j < MOST; ++j)
        if (threadIdx.x + j * NT < chunks)
#pragma unroll
            for (int i = 0; i < 8; ++i) part = __fmaf_rn(v[j][i], v[j][i], part);
    const float rs = tf_rms_tail::inv_rms<true>(part, width, eps);
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < MOST; ++j) {
        const int c = threadIdx.x + j * NT;
        float o[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = __fmul_rn(__fmul_rn(v[j][i], rs), wv[j][i]);
        const uint4 yp = tf_common::pack8(o);
        if (c < chunks) {
            if (y != nullptr) reinterpret_cast<uint4*>(y + at)[c] = yp;
            tf_common::unpack8(yp, v[j]);  // the quantizer reads y as stored
#pragma unroll
            for (int i = 0; i < 8; ++i) amax = tf_mg4::max_nan(amax, fabsf(v[j][i]));
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = tf_mg4::max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    __shared__ float red[NT / 32];
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
    __syncthreads();
    amax = red[0];
#pragma unroll
    for (int k = 1; k < NT / 32; ++k) amax = tf_mg4::max_nan(amax, red[k]);
    const float g = 2688.0f / fmaxf(amax, 1e-12f);
    if (threadIdx.x == 0) inv[row] = 1.0f / g;
    // a 16-input block is chunks 2b and 2b + 1: this lane's and its odd neighbour's, at the same j
#pragma unroll
    for (int j = 0; j < MOST; ++j) {
        const int c = threadIdx.x + j * NT;
        float f[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            f[i] = v[j][i];
            f[8 + i] = __shfl_xor_sync(0xffffffffu, v[j][i], 1);
        }
        if (c < chunks && (c & 1) == 0) {
            const int blk = c / 2, at2 = (blk >> 2) * 8 + (blk & 3);
            uint2 q;
            uint32_t sf = tf_mg4::block4f<true>(f, g, q);
            tf_mg4::put(codes, scales, row, at2, 2 * width, q, sf);
            sf = tf_mg4::block4f<false>(f, g, q);
            tf_mg4::put(codes, scales, row, at2 + 4, 2 * width, q, sf);
        }
    }
}

}  // namespace tf_mg4
