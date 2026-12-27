// Muse Glimmer 1.5's image tower steps beside cuBLASLt: position taps, 2-D rotary, merge and fp32 residual.

#include <cuda_bf16.h>
#include <stdint.h>

#include "common/glue_math.cuh"
#include "vit_norm.cuh"

using namespace tf_glue;

namespace {

constexpr int NT = 256;

// OCP e4m3fn: no infinities, S.1111.111 NaN.
__device__ __forceinline__ float e4m3(unsigned b) {
    const unsigned e = (b >> 3) & 0xf, m = b & 7;
    float mag;
    if (e == 0xf && m == 7) mag = nanf("");
    else if (e == 0) mag = static_cast<float>(m) * 0x1p-9f;
    else mag = ldexpf(1.0f + static_cast<float>(m) * 0.125f, static_cast<int>(e) - 7);
    return (b & 0x80) ? -mag : mag;
}

__device__ __forceinline__ float e8m0(unsigned s) {
    return s == 0xff ? nanf("") : ldexpf(1.0f, static_cast<int>(s) - 127);
}

__device__ __forceinline__ float e2m1(unsigned n) {
    constexpr float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = lut[n & 7];
    return (n & 8) ? -v : v;
}

}  // namespace

// Grid-stride over [rows, cols]: MXFP8 e4m3 codes times one e8m0 scale per 32 inputs, to bf16 (exact).
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_mxfp8(const uint8_t* __restrict__ codes,
                                                              const uint8_t* __restrict__ scales,
                                                              __nv_bfloat16* __restrict__ out, int64_t rows, int cols) {
    const int64_t n = rows * cols;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * NT + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * NT) {
        const int64_t r = i / cols;
        const int c = static_cast<int>(i % cols);
        out[i] = __float2bfloat16_rn(__fmul_rn(e4m3(codes[i]), e8m0(scales[r * (cols / 32) + c / 32])));
    }
}

// Grid-stride over packed bytes: NVFP4 e2m1 pairs (low nibble first) times an e4m3 scale per 16 times scale_2.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_nvfp4(const uint8_t* __restrict__ packed,
                                                              const uint8_t* __restrict__ scales, float scale2,
                                                              __nv_bfloat16* __restrict__ out, int64_t rows, int cols) {
    const int64_t n = rows * cols / 2;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * NT + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * NT) {
        const int64_t e = 2 * i;
        const int64_t r = e / cols;
        const int c = static_cast<int>(e % cols);
        const float sc = __fmul_rn(e4m3(scales[r * (cols / 16) + c / 16]), scale2);
        const unsigned b = packed[i];
        out[e] = __float2bfloat16_rn(__fmul_rn(e2m1(b & 0xf), sc));
        out[e + 1] = __float2bfloat16_rn(__fmul_rn(e2m1(b >> 4), sc));
    }
}

// Block (row r, column block): o = bf16(x + bf16(sum of the four grid_sample taps in fp32, tap order)); x may be o.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_pos_add(const __nv_bfloat16* __restrict__ x,
                                                                const __nv_bfloat16* __restrict__ table,
                                                                const int* __restrict__ idx, const float* __restrict__ w,
                                                                __nv_bfloat16* __restrict__ o, int d) {
    const int64_t r = blockIdx.x;
    const int c = blockIdx.y * NT + threadIdx.x;
    if (c >= d) return;
    float p = 0.0f;
#pragma unroll
    for (int t = 0; t < 4; ++t) p = __fadd_rn(p, __fmul_rn(bf(table[(int64_t)idx[r * 4 + t] * d + c]), w[r * 4 + t]));
    o[r * d + c] = __float2bfloat16_rn(__fadd_rn(bf(x[r * d + c]), rbf(p)));
}

// Block (row r): q and k heads of qkv rotated in place, rotate_half in fp32; cs and sn bf16 [rows, half].
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_rope(__nv_bfloat16* __restrict__ qkv,
                                                             const __nv_bfloat16* __restrict__ cs,
                                                             const __nv_bfloat16* __restrict__ sn, int heads, int dim) {
    const int64_t r = blockIdx.x;
    const int half = dim / 2;
    __nv_bfloat16* row = qkv + r * 3 * heads * dim;
    for (int e = threadIdx.x; e < 2 * heads * half; e += NT) {
        const int h = e / half, i = e % half;
        __nv_bfloat16* v = row + h * dim;
        const float c = bf(cs[r * half + i]), s = bf(sn[r * half + i]);
        const float a = bf(v[i]), b = bf(v[i + half]);
        v[i] = __float2bfloat16_rn(__fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s)));
        v[i + half] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(b, c), __fmul_rn(a, s)));
    }
}

// Block (merged row o): y[o, c 4 + q] = x[src[4 o + q], c], the 2 x 2 merge's channel-major gather.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_merge(const __nv_bfloat16* __restrict__ x,
                                                              const uint32_t* __restrict__ src,
                                                              __nv_bfloat16* __restrict__ y, int c) {
    const int64_t o = blockIdx.x;
    for (int e = threadIdx.x; e < 4 * c; e += NT) {
        const int ch = e / 4, q = e % 4;
        y[o * 4 * c + e] = x[(int64_t)src[o * 4 + q] * c + ch];
    }
}

// Block a row: vit_norm.cuh's LayerNorm of fp32 rows X into bf16 Y (the projections' input), D <= 2048.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_layer_norm_f32(const float* __restrict__ X, const __nv_bfloat16* __restrict__ W,
                                                                       const __nv_bfloat16* __restrict__ B, __nv_bfloat16* __restrict__ Y, int D,
                                                                       float eps) {
    tf_vit_norm::layer_norm<8>(X, W, B, Y, D, eps, tf_vit_norm::ALL);
}

// Block a row: the same LayerNorm of bf16 rows X into fp32 rows Y (ln_pre into the residual), D <= 2048.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_layer_norm_to_f32(const __nv_bfloat16* __restrict__ X,
                                                                          const __nv_bfloat16* __restrict__ W,
                                                                          const __nv_bfloat16* __restrict__ B, float* __restrict__ Y, int D,
                                                                          float eps) {
    tf_vit_norm::layer_norm<8>(X, W, B, Y, D, eps, tf_vit_norm::ALL);
}

// Block (row r, column block): h[r, c] = h[r, c] + (acc[r, c] + b[c]), all fp32.
extern "C" __global__ void __launch_bounds__(NT) tf_mgv_residual(float* __restrict__ h, const float* __restrict__ acc,
                                                                 const __nv_bfloat16* __restrict__ b, int n) {
    const int64_t r = blockIdx.x;
    const int c = blockIdx.y * NT + threadIdx.x;
    if (c >= n) return;
    h[r * n + c] = __fadd_rn(h[r * n + c], __fadd_rn(acc[r * n + c], bf(b[c])));
}
