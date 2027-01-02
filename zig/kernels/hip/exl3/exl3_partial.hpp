// Wave-partial EXL3 linear and cross-rank wave finishing for bit-exact K-sharded TP (0-ULP with single-rank linear).
#pragma once

namespace {

// K-sharded EXL3 linear emitting unrotated wave partials [LW, M, N] in fp32 (no fwht128, kHadScale, or svh).
// Rank r runs LW = WK_full / world waves over K_part = K_full / world so local wave w matches global wave r * LW + w.
template <int K2, int LW>
__device__ __forceinline__ void linear_partial_body(const __half* xh_, const uint32_t* T, long long stride_k,
                                                    long long stride_nb, float* parts, int M, int K, int N) {
    constexpr int TW = 4 * K2;
    __shared__ __attribute__((aligned(16))) uint32_t stage[LW][8 * TW];
    __shared__ __attribute__((aligned(16))) uint4 xstage[LW][32];
    const _Float16* xh = reinterpret_cast<const _Float16*>(xh_);
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int per_wave = (K >> 4) / LW, kt0 = wave * per_wave;
    const int nb = blockIdx.x;
    const uint32_t* tiles = T + (long long)nb * stride_nb;
    const int col_base = nb * 128 + (lane & 15);
    const int h = lane >> 4;
    const long long wave_base = (long long)wave * M * N;
    const int step_m = static_cast<int>(gridDim.y) * 16;
    for (int m0 = static_cast<int>(blockIdx.y) * 16; m0 < M; m0 += step_m) {
        const int R = min(16, M - m0);
        f32x8 acc[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) acc[t] = (f32x8){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (R == 1) {
            strip_1row_fast<K2>(tiles, stride_k, kt0, per_wave, xh + (size_t)m0 * K, stage[wave], lane, acc);
        } else {
            const int ar = m0 + min(lane >> 1, R - 1);
            strip_rows_fast<K2>(tiles, stride_k, kt0, per_wave, xh + (size_t)ar * K, R, stage[wave], xstage[wave],
                                lane, acc);
        }
#pragma unroll
        for (int hp = 0; hp < 2; ++hp) {
            const int rlo = 8 * hp;
            if (rlo >= R) break;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int rr = rlo + 2 * i + h;
                if (rr < R) {
                    const long long dst = wave_base + (long long)(m0 + rr) * N + col_base;
#pragma unroll
                    for (int t = 0; t < 8; ++t) parts[dst + t * 16] = acc[t][4 * hp + i];
                }
            }
        }
        __builtin_amdgcn_wave_barrier();
    }
}

}  // namespace

#define TF_EXL3_LINEAR_PARTIAL(K2_, LW_)                                                                               \
    extern "C" __global__ void __launch_bounds__(LW_ * 32) tf_exl3_linear_partial_k##K2_##_w##LW_(                     \
        const __half* xh, const uint32_t* T, long long stride_k, long long stride_nb, float* parts, int M, int K,      \
        int N) {                                                                                                       \
        linear_partial_body<K2_, LW_>(xh, T, stride_k, stride_nb, parts, M, K, N);                                     \
    }
TF_EXL3_LINEAR_PARTIAL(4, 1)
TF_EXL3_LINEAR_PARTIAL(4, 2)
TF_EXL3_LINEAR_PARTIAL(4, 4)
TF_EXL3_LINEAR_PARTIAL(6, 1)
TF_EXL3_LINEAR_PARTIAL(6, 2)
TF_EXL3_LINEAR_PARTIAL(6, 4)
TF_EXL3_LINEAR_PARTIAL(8, 1)
TF_EXL3_LINEAR_PARTIAL(8, 2)
TF_EXL3_LINEAR_PARTIAL(8, 4)
TF_EXL3_LINEAR_PARTIAL(10, 1)
TF_EXL3_LINEAR_PARTIAL(10, 2)
TF_EXL3_LINEAR_PARTIAL(10, 4)
TF_EXL3_LINEAR_PARTIAL(12, 1)
TF_EXL3_LINEAR_PARTIAL(12, 2)
TF_EXL3_LINEAR_PARTIAL(12, 4)
TF_EXL3_LINEAR_PARTIAL(16, 1)
TF_EXL3_LINEAR_PARTIAL(16, 2)
TF_EXL3_LINEAR_PARTIAL(16, 4)
#undef TF_EXL3_LINEAR_PARTIAL

// Sums WK gathered wave partials [WK, M, N] in wave order 0..WK-1, runs fwht128 + kHadScale * svh, and stores y.
extern "C" __global__ void __launch_bounds__(128)
tf_exl3_finish_waves(const float* __restrict__ parts, const __half* __restrict__ svh, void* y, int y_kind, int M,
                     int N, int wk) {
    const int nb = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (nb * 128 >= N) return;
    const int col = nb * 128 + 4 * lane;
    const long long stride_w = (long long)M * N;
    float s[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) s[j] = __half2float(svh[col + j]);
    for (int r = blockIdx.y; r < M; r += gridDim.y) {
        const long long base = (long long)r * N + col;
        const float4 u = *reinterpret_cast<const float4*>(parts + base);
        float v[4] = {u.x, u.y, u.z, u.w};
        for (int w = 1; w < wk; ++w) {
            const float4 q = *reinterpret_cast<const float4*>(parts + (long long)w * stride_w + base);
            v[0] += q.x;
            v[1] += q.y;
            v[2] += q.z;
            v[3] += q.w;
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) store(y, y_kind, base + j, v[j] * kHadScale * s[j]);
    }
}
