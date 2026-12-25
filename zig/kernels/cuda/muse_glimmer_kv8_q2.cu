// Muse Glimmer 1.5 FP8 WHT prefill attention with fused sigmoid gate and direct two-term NVFP4 output (sm_12xa).
#include "muse_glimmer_kv8_fp8.cuh"
#include "muse_glimmer_wattn_fp8.cuh"

// Global NoPE FP8 E4M3 WHT-128 prefill GQA (FP8 Q input) with fused gate and direct two-term NVFP4 output (sm_12xa).
extern "C" __global__ void __launch_bounds__(256, 1)
tf_mg_pattn_gqa_128_fp8_wht_gate_q2(const uint8_t* __restrict__ q, const uint8_t* __restrict__ kc,
                                    const uint8_t* __restrict__ vc, const __nv_bfloat16* __restrict__ gate, int gate_ld,
                                    uint8_t* __restrict__ codes_out, uint8_t* __restrict__ scales_out, float g_out,
                                    int p0, int W, int H, int HK, int G, float scale, const int* __restrict__ PT,
                                    long long PS, int out_row0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    tf_mg_kv8::gqa_rows_fp8_wht<true, true, true>(q, kc, vc, nullptr, p0, W, H, HK, G, scale, PT, PS, gate, gate_ld,
                                                  codes_out, scales_out, g_out, out_row0);
#else
    (void)q; (void)kc; (void)vc; (void)gate; (void)gate_ld; (void)codes_out; (void)scales_out; (void)g_out; (void)p0;
    (void)W; (void)H; (void)HK; (void)G; (void)scale; (void)PT; (void)PS; (void)out_row0;
    __trap();
#endif
}

// 3-CTA/SM sliding-window FP8 E4M3 WHT-128 prefill GQA (FP8 Q input) with gate and direct NVFP4 output (sm_12xa).
extern "C" __global__ void __launch_bounds__(128, 3)
tf_mg_wattn_gqa_128_fp8_wht_gate_q2(const uint8_t* __restrict__ q, const uint8_t* __restrict__ kv_buf,
                                    const __nv_bfloat16* __restrict__ gate, int gate_ld,
                                    uint8_t* __restrict__ codes_out, uint8_t* __restrict__ scales_out, float g_out,
                                    int p0, int W, int H, int HK, int G, float scale, int win, int k0_base,
                                    int n_tiles, int out_row0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    tf_mg_kv8::wattn_rows_fp8_wht<true, true, true>(q, kv_buf, nullptr, p0, W, H, HK, G, scale, win, k0_base, n_tiles,
                                                    gate, gate_ld, codes_out, scales_out, g_out, out_row0);
#else
    (void)q; (void)kv_buf; (void)gate; (void)gate_ld; (void)codes_out; (void)scales_out; (void)g_out; (void)p0;
    (void)W; (void)H; (void)HK; (void)G; (void)scale; (void)win; (void)k0_base; (void)n_tiles; (void)out_row0;
    __trap();
#endif
}
