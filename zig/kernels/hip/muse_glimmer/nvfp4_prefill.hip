// Muse Glimmer NVFP4 prompt products (muse_glimmer/nvfp4_prefill.hpp); gfx12 only, other chips get empty bodies.

#include "muse_glimmer/nvfp4_prefill.hpp"

using namespace mg_pre;

#if TF_DEVICE_WMMA_GFX12
#define TF_MG_PRE_WAVES __attribute__((amdgpu_waves_per_eu(8, 8)))
#else
#define TF_MG_PRE_WAVES
#endif

extern "C" __global__ __launch_bounds__(THREADS) TF_MG_PRE_WAVES void tf_mg_pre_gemm_bf16(Args a) {
#if TF_DEVICE_WMMA_GFX12
    gemm<false, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(THREADS) TF_MG_PRE_WAVES void tf_mg_pre_swiglu_bf16(Args a) {
#if TF_DEVICE_WMMA_GFX12
    gemm<true, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(32 * TALL) TF_MG_PRE_WAVES void tf_mg_pre_gemm_bf16_tall(Args a) {
#if TF_DEVICE_WMMA_GFX12
    gemm<false, false, Exact, TALL>(a);
#endif
}

extern "C" __global__ __launch_bounds__(32 * TALL) TF_MG_PRE_WAVES void tf_mg_pre_swiglu_bf16_tall(Args a) {
#if TF_DEVICE_WMMA_GFX12
    gemm<true, false, Exact, TALL>(a);
#endif
}

extern "C" __global__ __launch_bounds__(THREADS) TF_MG_PRE_WAVES void tf_mg_pre_gemm_fp8(Args a) {
#if TF_DEVICE_WMMA_GFX12
    gemm<false, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(THREADS) TF_MG_PRE_WAVES void tf_mg_pre_swiglu_fp8(Args a) {
#if TF_DEVICE_WMMA_GFX12
    gemm<true, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(32 * TALL) TF_MG_PRE_WAVES void tf_mg_pre_swiglu_fp8_tall(Args a) {
#if TF_DEVICE_WMMA_GFX12
    swiglu_fp8_tall(a);
#endif
}

extern "C" __global__ __launch_bounds__(32 * TALL) TF_MG_PRE_WAVES void tf_mg_pre_swiglu_fp8_q128(Args a) {
#if TF_DEVICE_WMMA_GFX12
    swiglu_fp8_q128(a);
#endif
}

extern "C" __global__ __launch_bounds__(256) void tf_mg_pre_quant_rows(const uint16_t* x, int ldx, int k, uint8_t* q, float* sc) {
#if TF_DEVICE_WMMA_GFX12
    quant_rows(x, ldx, k, q, sc);
#endif
}

extern "C" __global__ __launch_bounds__(32 * TALL) TF_MG_PRE_WAVES void tf_mg_pre_gemm_i8(Args a) {
#if TF_DEVICE_WMMA_GFX12
    gemm_i8<false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(32 * TALL) TF_MG_PRE_WAVES void tf_mg_pre_swiglu_i8(Args a) {
#if TF_DEVICE_WMMA_GFX12
    gemm_i8<true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(32 * TALL) TF_MG_PRE_WAVES void tf_mg_pre_gemm_i8_w128(Args a) {
#if TF_DEVICE_WMMA_GFX12
    gemm_i8<false, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(32 * TALL) TF_MG_PRE_WAVES void tf_mg_pre_swiglu_i8_w128(Args a) {
#if TF_DEVICE_WMMA_GFX12
    gemm_i8<true, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_mg_pre_quant_i8_128(const uint16_t* x, int ldx, int m, int k, uint8_t* q, float* xsc_t) {
#if TF_DEVICE_WMMA_GFX12
    quant_i8_128(x, ldx, m, k, q, xsc_t);
#endif
}
