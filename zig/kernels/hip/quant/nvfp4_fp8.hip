// ModelOpt NVFP4 W4A8 FP8 WMMA kernels on gfx12 (quant/nvfp4_fp8.hpp); other chips get empty bodies.

#include "quant/nvfp4_fp8.hpp"

extern "C" __global__ __launch_bounds__(256) void tf_nv4_col_fold(const uint8_t* pack, int n, int k, float* c_out) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_col_fold(pack, n, k, c_out);
#endif
}

extern "C" __global__ __launch_bounds__(256) void tf_nv4_quant_x(const uint16_t* x, int ldx, int k, uint8_t* q, float* sc) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_quant_x(x, ldx, k, q, sc);
#endif
}

extern "C" __global__ __launch_bounds__(64) void tf_nv4_quant_x_blk256(const uint16_t* x, int ldx, int k, uint8_t* q, float* sc) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_quant_x_blk256(x, ldx, k, q, sc);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f16_b256(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_lds128<1, false, 8, true, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f32_b256(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_lds128<2, false, 8, true, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void tf_nv4_f64_b256_w32(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb<2, 4, 1, 1, 2, false, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 3) void tf_nv4_f64_b256(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb<4, 4, 2, 1, 2, false, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 3) void tf_nv4_f128_b256(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb<2, 8, 1, 1, 2, false, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f128_b256_w64(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb<4, 8, 1, 1, 4, false, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void tf_nv4_f64_w32(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb<2, 4, 1, 1, 2, false, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 3) void tf_nv4_f128_w32(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb<2, 8, 1, 1, 2, false, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f16(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_lds128<1, false, 8, false, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f16_pair(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_lds128<1, true, 8, false, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f32(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_lds128<2, false, 8, false, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f32_pair(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_lds128<2, true, 8, false, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 3) void tf_nv4_f64(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb<4, 4, 2, 1, 2, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 3) void tf_nv4_f64_pair(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb<4, 4, 2, 1, 2, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f96(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_lds128<6, false, 8, false, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f96_pair(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_lds128<6, true, 8, false, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 3) void tf_nv4_f128(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb<4, 8, 1, 1, 4, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 3) void tf_nv4_f128_pair(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb<4, 8, 1, 1, 4, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f192(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb<4, 4, 2, 3, 2, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f192_pair(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb<4, 4, 2, 3, 2, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f256(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb<4, 8, 1, 2, 4, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f256_pair(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb<4, 8, 1, 2, 4, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 3) void tf_nv4_f128_2x2(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb<4, 4, 2, 2, 2, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f64_w128(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb_w128<4, 2, 1, 4, false, 2>(a);
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void tf_nv4_f64_4w(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb_4w64<4>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f128_k256_2x2(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb_k256<4, 2, 2, 2, false, 0>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f128_k256_1x4(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb_k256<8, 1, 1, 4, false, 0>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f128_b256_k256(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb_k256<8, 1, 1, 4, true, 2>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f64_w128_b256(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_w64x128_b256<0>(a);
#endif
}

extern "C" __global__ __launch_bounds__(192, 2) void tf_nv4_f96_w96_6w(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_w96x96_6w<4>(a);
#endif
}

extern "C" __global__ __launch_bounds__(384, 2) void tf_nv4_f96_w128_12w(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_w96x128_12w<false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(384, 2) void tf_nv4_f96_w128_12w_pair(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_w96x128_12w<true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f64_w128_pair(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb_w128<4, 2, 1, 4, true, 2>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f128_w128(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb_w128<4, 2, 2, 4, false, 0>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f128_w128_pair(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb_w128<4, 2, 2, 4, true, 0>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 1) void tf_nv4_f192_w128(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb_w128<4, 2, 3, 4, false, 1>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 1) void tf_nv4_f192_w128_pair(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb_w128<4, 2, 3, 4, true, 1>(a);
#endif
}
