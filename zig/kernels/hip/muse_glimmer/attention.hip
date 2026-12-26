// Muse Glimmer GQA-16 attention entry points (muse_glimmer/attention.hpp); gfx12 only, other chips get empty bodies.

#include "muse_glimmer/attention.hpp"
#include "muse_glimmer/attention_f8mm.hpp"
#include "muse_glimmer/attention_i8mm.hpp"
#include "muse_glimmer/attention_merge_q8.hpp"
#include "muse_glimmer/attention_q8.hpp"
#include "muse_glimmer/attention_qk.hpp"

using namespace mg_attn;

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6, 6))) void tf_mg_attn_prefill_bf16(PrefillArgs a) {
#if TF_DEVICE_WMMA_GFX12
    prefill<Exact, CacheFmt::Bf16>(a);
#endif
}

extern "C" __global__ __launch_bounds__(128) void tf_mg_attn_decode_bf16(DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    decode_lr<Exact, CacheFmt::Bf16>(a);
#endif
}

extern "C" __global__ __launch_bounds__(32) void tf_mg_attn_decode_bf16_q8(DecodeQ8Args a) {
#if TF_DEVICE_WMMA_GFX12
    decode_q8<Exact, CacheFmt::Bf16>(a);
#endif
}

extern "C" __global__ __launch_bounds__(128) void tf_mg_attn_decode_4c_bf16_q8(DecodeQ8Args a) {
#if TF_DEVICE_WMMA_GFX12
    decode_4c_q8<Exact, CacheFmt::Bf16>(a);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_mg_attn_verify_bf16(DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    verify<Exact, CacheFmt::Bf16>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256) void tf_mg_attn_verify_bf16_8w(DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    verify<Exact, CacheFmt::Bf16, 8>(a);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_mg_attn_verify_bf16_q8(DecodeQ8Args a) {
#if TF_DEVICE_WMMA_GFX12
    verify_q8<Exact, CacheFmt::Bf16>(a);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_mg_attn_merge(MergeArgs a) { merge<Exact, false>(a); }

extern "C" __global__ __launch_bounds__(512) void tf_mg_attn_merge_wht(MergeArgs a) { merge<Exact, true>(a); }

extern "C" __global__ __launch_bounds__(32) void tf_mg_attn_merge128(MergeArgs a) { merge128<Exact, false>(a); }

extern "C" __global__ __launch_bounds__(32) void tf_mg_attn_merge128_wht(MergeArgs a) { merge128<Exact, true>(a); }

extern "C" __global__ __launch_bounds__(64) void tf_mg_attn_merge256_q8(MergeQ8Args a) {
#if TF_DEVICE_WMMA_GFX12
    merge256_q8<Exact, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(64) void tf_mg_attn_merge256_q8_wht(MergeQ8Args a) {
#if TF_DEVICE_WMMA_GFX12
    merge256_q8<Exact, true>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256) void tf_mg_kv_write_bf16(KvWriteArgs a) { kv_write<Exact>(a); }

// FP8 (e4m3) KV with per-key scales.
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6, 6))) void tf_mg_attn_prefill_fp8(PrefillArgs a) {
#if TF_DEVICE_WMMA_GFX12
    prefill<Exact, CacheFmt::Fp8>(a);
#endif
}

extern "C" __global__ __launch_bounds__(128) void tf_mg_attn_decode_fp8(DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    decode_lr<Exact, CacheFmt::Fp8>(a);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_mg_attn_verify_fp8(DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    verify<Exact, CacheFmt::Fp8>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256) void tf_mg_kv_write_fp8(KvWriteArgs a) {
#if TF_DEVICE_WMMA_GFX12
    kv_write_fp8<Exact>(a);
#endif
}

// WHT-128 rotated symmetric INT8 KV with per-key f32 scales; the prefill multiplies its codes in INT8.
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6, 6))) void tf_mg_attn_prefill_i8_wht(PrefillArgs a) {
#if TF_DEVICE_WMMA_GFX12
    prefill_i8mm<ExactI8>(a);
#endif
}

extern "C" __global__ __launch_bounds__(128) void tf_mg_attn_decode_i8(DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    decode_lr<Exact, CacheFmt::I8>(a);
#endif
}

extern "C" __global__ __launch_bounds__(128) void tf_mg_attn_decode_4c_i8_q8(DecodeQ8Args a) {
#if TF_DEVICE_WMMA_GFX12
    decode_4c_q8<Exact, CacheFmt::I8>(a);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_mg_attn_verify_i8(DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    verify<Exact, CacheFmt::I8>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256) void tf_mg_attn_verify_i8_8w(DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    verify<Exact, CacheFmt::I8, 8>(a);
#endif
}

extern "C" __global__ __launch_bounds__(128) void tf_mg_attn_verify_i8_4w(DecodeArgs a) {
#if TF_DEVICE_WMMA_GFX12
    verify<Exact, CacheFmt::I8, 4>(a);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_mg_attn_verify_i8_q8(DecodeQ8Args a) {
#if TF_DEVICE_WMMA_GFX12
    verify_q8<Exact, CacheFmt::I8>(a);
#endif
}

// FP8 products over the FP8 cache (muse_glimmer/attention_f8mm.hpp): opt-in, lossy, needs the KL gate.
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6, 6))) void tf_mg_attn_prefill_f8mm(PrefillArgs a) {
#if TF_DEVICE_WMMA_GFX12
    prefill_f8mm<ExactF8>(a);
#endif
}

// Fused QK norm + RoPE + optional WHT-128 + KV write inside decode/verify attention (distinct sequences per launch).
extern "C" __global__ __launch_bounds__(160) void tf_mg_attn_decode_bf16_q8_qk(DecodeQ8Args a, QkParams qk) {
#if TF_DEVICE_WMMA_GFX12
    decode_pc5_q8_qk<Exact, CacheFmt::Bf16>(a, qk);
#endif
}

extern "C" __global__ __launch_bounds__(160) void tf_mg_attn_decode_i8_q8_qk(DecodeQ8Args a, QkParams qk) {
#if TF_DEVICE_WMMA_GFX12
    decode_pc5_q8_qk<Exact, CacheFmt::I8>(a, qk);
#endif
}

extern "C" __global__ __launch_bounds__(128) void tf_mg_attn_decode_4c_bf16_q8_qk(DecodeQ8Args a, QkParams qk) {
#if TF_DEVICE_WMMA_GFX12
    decode_4c_q8_qk<Exact, CacheFmt::Bf16>(a, qk);
#endif
}

extern "C" __global__ __launch_bounds__(128) void tf_mg_attn_decode_4c_i8_q8_qk(DecodeQ8Args a, QkParams qk) {
#if TF_DEVICE_WMMA_GFX12
    decode_4c_q8_qk<Exact, CacheFmt::I8>(a, qk);
#endif
}

extern "C" __global__ __launch_bounds__(128) void tf_mg_attn_decode_bf16_qk(DecodeArgs a, QkParams qk) {
#if TF_DEVICE_WMMA_GFX12
    decode_lr_qk<Exact, CacheFmt::Bf16>(a, qk);
#endif
}

extern "C" __global__ __launch_bounds__(128) void tf_mg_attn_decode_i8_qk(DecodeArgs a, QkParams qk) {
#if TF_DEVICE_WMMA_GFX12
    decode_lr_qk<Exact, CacheFmt::I8>(a, qk);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_mg_attn_verify_bf16_q8_qk(DecodeQ8Args a, QkParams qk) {
#if TF_DEVICE_WMMA_GFX12
    verify_q8_qk<Exact, CacheFmt::Bf16>(a, qk);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_mg_attn_verify_i8_q8_qk(DecodeQ8Args a, QkParams qk) {
#if TF_DEVICE_WMMA_GFX12
    verify_i8_q8_qk_sv<Exact>(a, qk);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_mg_attn_verify_bf16_qk(DecodeArgs a, QkParams qk) {
#if TF_DEVICE_WMMA_GFX12
    verify_qk<Exact, CacheFmt::Bf16>(a, qk);
#endif
}

extern "C" __global__ __launch_bounds__(256) void tf_mg_attn_verify_bf16_8w_qk(DecodeArgs a, QkParams qk) {
#if TF_DEVICE_WMMA_GFX12
    verify_qk<Exact, CacheFmt::Bf16, 8>(a, qk);
#endif
}

extern "C" __global__ __launch_bounds__(512) void tf_mg_attn_verify_i8_qk(DecodeArgs a, QkParams qk) {
#if TF_DEVICE_WMMA_GFX12
    verify_qk<Exact, CacheFmt::I8>(a, qk);
#endif
}

extern "C" __global__ __launch_bounds__(256) void tf_mg_attn_verify_i8_8w_qk(DecodeArgs a, QkParams qk) {
#if TF_DEVICE_WMMA_GFX12
    verify_qk<Exact, CacheFmt::I8, 8>(a, qk);
#endif
}

extern "C" __global__ __launch_bounds__(128) void tf_mg_attn_verify_i8_4w_qk(DecodeArgs a, QkParams qk) {
#if TF_DEVICE_WMMA_GFX12
    verify_qk<Exact, CacheFmt::I8, 4>(a, qk);
#endif
}
