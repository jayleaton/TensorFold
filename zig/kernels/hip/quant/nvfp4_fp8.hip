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
    tf::rocm::nv4_fp8_lds128<1, false, 8, true, false, false, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f16_b256_post_q8(tf::rocm::Nv4Fp8Args a,
                                                                            tf::rocm::Nv4Fp8PostQ8 post) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_lds128<1, false, 8, true, false, true>(a, &post);
#endif
}

extern "C" __global__ __launch_bounds__(512, 2) void tf_nv4_f64_w128_16w_b256_post_q8(tf::rocm::Nv4Fp8Args a,
                                                                                      tf::rocm::Nv4Fp8PostQ8 post) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_ol64<8, 4, 4, 2, true, 4, false, true>(a, &post);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f32_b256(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_lds128<2, false, 8, true, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void tf_nv4_f64_b256_w32(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb<2, 4, 1, 1, 2, false, true, true>(a);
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
    tf::rocm::nv4_fp8_dtvb<2, 4, 1, 1, 2, false, false, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 3) void tf_nv4_f128_w32(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_dtvb<2, 8, 1, 1, 2, false, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f16(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_lds128<1, false, 8, false, false, false, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f16_pair(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_lds128<1, true, 8, false, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f32(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_lds128<2, false, 8, false, false, false, true>(a);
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

extern "C" __global__ __launch_bounds__(576) void tf_nv4_f32_b144_18w(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_ol64<9, 2, 9, 1, false, 4, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(576) void tf_nv4_f96_b144_18w(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_b144_18w<4, true, true, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(768) void tf_nv4_f128_b144_24w(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_b144_wn3<8, 4>(a);
#endif
}

extern "C" __global__ __launch_bounds__(320) void tf_nv4_f160_b144_10w(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_wn1<9, 10, false, 4>(a);
#endif
}

extern "C" __global__ __launch_bounds__(384) void tf_nv4_f192_b144_12w(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_wn1<9, 12, false, 4, false, true, true>(a);
#endif
}

extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(448, 448), amdgpu_waves_per_eu(8, 8))) void tf_nv4_f224_b144_14w(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_wn1<9, 14, false, 4>(a);
#endif
}

extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(8, 8))) void tf_nv4_f256_b144_16w(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_wn1<9, 16, false, 4, false, true, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f128_b96_8w(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_wn1<6, 8, false, 4>(a);
#endif
}

extern "C" __global__ __launch_bounds__(384) void tf_nv4_f192_b96_12w(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_wn1<6, 12, false, 4, false, true, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_nv4_f256_b96_16w_rr(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_wn2_16w_rr<6, 4>(a);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_nv4_f128_b112_16w(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_b112_wn2<16, 4>(a);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_nv4_f256_b112_16w_rr(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_wn2_16w_rr<7, 4>(a);
#endif
}

extern "C" __global__ __launch_bounds__(384) void tf_nv4_f192_b112_12w(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_wn1<7, 12, false, 4>(a);
#endif
}

extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(448, 448), amdgpu_waves_per_eu(8, 8))) void tf_nv4_f224_b112_14w(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_wn1<7, 14, false, 4, false, true, true>(a);
#endif
}

extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(8, 8))) void tf_nv4_f256_b112_16w(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_wn1<7, 16, false, 4, false, true, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(320) void tf_nv4_f160_b112_10w_b256(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_wn1<7, 10, true, 4>(a);
#endif
}

extern "C" __global__ __launch_bounds__(384) void tf_nv4_f192_b112_12w_b256(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_wn1<7, 12, true, 4>(a);
#endif
}

extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(448, 448), amdgpu_waves_per_eu(8, 8))) void tf_nv4_f224_b112_14w_b256(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_wn1<7, 14, true, 4, false, true, true>(a);
#endif
}

extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(8, 8))) void tf_nv4_f256_b112_16w_b256(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_wn1<7, 16, true, 4, false, true, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_nv4_f128_w128_16w_b256(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_w128_wn2_16w_b256<4>(a);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_nv4_f256_w128_16w(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_w256x128_16w_rr<false, 4>(a);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_nv4_f256_w128_16w_pair(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_w256x128_16w_rr<true, 4, false, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(512, 2) void tf_nv4_f128_w128_16w(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_w128_tm1<8, false, 4, false, true, false, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_nv4_f128_w128_16w_pair(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_w128_tm1<8, true, 4>(a);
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

extern "C" __global__ __launch_bounds__(256, 4) void tf_nv4_f64_b64_8w_b256(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_ol64<4, 4, 2, 2, true, 4, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(512, 2) void tf_nv4_f64_w128_16w_b256(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_ol64<8, 4, 4, 2, true, 4, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(512, 2) void tf_nv4_f64_w128_16w(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_ol64<8, 4, 4, 2, false, 4, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_nv4_f64_w128_16w_pair(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_pair_ol64<4, 4, 4, 4, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f64_w128_pair(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_f64_pair_dec<4>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f128_w128(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_w128_8w_tm2<false, 4, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_nv4_f128_w128_pair(tf::rocm::Nv4Fp8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_w128_8w_tm2<true, 4, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_nv4_f64_w128_16w_pair_q256(tf::rocm::Nv4Fp8Args a,
                                                                                 tf::rocm::Nv4Fp8PairQ256 q256) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_pair_ol64<4, 4, 4, 4, false, true>(a, &q256);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_nv4_f256_w128_16w_pair_q256(tf::rocm::Nv4Fp8Args a,
                                                                                  tf::rocm::Nv4Fp8PairQ256 q256) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_w256x128_16w_rr<true, 4, false, false, true>(a, &q256);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_nv4_f128_w128_16w_pair_q256(tf::rocm::Nv4Fp8Args a,
                                                                                  tf::rocm::Nv4Fp8PairQ256 q256) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_w128_tm1<8, true, 4, false, true, true>(a, &q256);
#endif
}

extern "C" __global__ __launch_bounds__(256, 1) void tf_nv4_f128_w128_8w_pair_q256(tf::rocm::Nv4Fp8Args a,
                                                                                   tf::rocm::Nv4Fp8PairQ256 q256) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::nv4_fp8_w128_8w_tm2<true, 8, true, true, true>(a, &q256);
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
