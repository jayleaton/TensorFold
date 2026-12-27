// Fused Pair2 QKVG epilogue: QK-norm, RoPE (sliding) or NoPE WHT-128 (full), compact gate, and KV cache write.
#pragma once

#include "muse_glimmer_kv8_fp8.cuh"
#include "muse_glimmer_w4a4_pair2.cuh"

namespace tf_mg4 {

// Precompute [M, 64] cos and sin tables for prompt positions (p0 + row, or pos_arr[row] when multi-chain).
__device__ __forceinline__ void rope_cs_body(const float* __restrict__ inv, float* __restrict__ cos_out,
                                             float* __restrict__ sin_out, int p0, int M,
                                             const int* __restrict__ pos_arr) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= M * 64) return;
    const int row = idx >> 6, d = idx & 63;
    const int pos = pos_arr ? pos_arr[row] : (p0 + row);
    const float a = __fmul_rn(static_cast<float>(pos), inv[d]);
    cos_out[idx] = cosf(a);
    sin_out[idx] = sinf(a);
}

// Fused Pair2Snake [Q (H) | Gate (H) | K (HK) | V (HK)] projection (head_dim=128); q_fp8 writes FP8 WHT-128 Q directly.
template <bool SLIDING, bool B1 = false>
__device__ __forceinline__ void gemm2_qkvg(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                           const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                           const uint8_t* __restrict__ ws, float alpha,
                                           const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                                           const float* __restrict__ rope_cos, const float* __restrict__ rope_sin,
                                           void* __restrict__ q_out, __nv_bfloat16* __restrict__ gate_out,
                                           void* __restrict__ kc_out, void* __restrict__ vc_out,
                                           const int* __restrict__ pt, long long page_bytes, int p0, int ring, int M,
                                           int H, int HK, int K, float eps, int group, int q_fp8,
                                           const int* __restrict__ pos_arr, const int* __restrict__ slot_arr,
                                           int per_slot) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    using G = Pair2Snake;
    constexpr int BM = G::BM, BN = G::BN, MT = G::MT, NT = G::NT, NB = G::NB;
    constexpr int D = 128;
    const int N = (2 * H + 2 * HK) * D;
    float acc[MT][NT][4];
    int tid, m0, n0;
#if TF_QMM_FRAG
    if (!run_pair2_snake<G, BF16>(Operands{codes, xs, w, ws, nullptr, nullptr, M, N, K}, group, acc)) return;
    tid = static_cast<int>(fresh_tid());
    const int2 at = tile_of_snake(static_cast<int>(fresh_ctaid()), M, N, BM, BN, group);
    m0 = at.x;
    n0 = at.y;
#else
    tid = threadIdx.x;
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, N, BM, BN, group);
    m0 = at.x;
    n0 = at.y;
    if (!Mainloop<G, BF16, B1>::run(Operands{codes, xs, w, ws, nullptr, nullptr, M, N, K}, m0, n0, acc)) return;
#endif
    const int lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int n_tile = n0 >> 7;

    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    extern __shared__ __align__(128) unsigned char smem_raw[];
    uint32_t (*s_bf16)[68] = reinterpret_cast<uint32_t (*)[68]>(smem_raw);
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r_loc = i * 16 + g + h * 8;
            const int row = m0 + r_loc;
            const float iv = (row < M && inv) ? inv[row] : 1.0f;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int col2 = (G::template frag<BF16>(warp, j) % (NB * 8)) * 4 + t;
                uint32_t out2 = 0u;
                if (row < M) {
                    const __nv_bfloat162 b2 =
                        __floats2bfloat162_rn(acc[i][j][2 * h] * alpha * iv, acc[i][j][2 * h + 1] * alpha * iv);
                    out2 = *reinterpret_cast<const uint32_t*>(&b2);
                }
                s_bf16[r_loc][col2] = out2;
            }
        }
    asm volatile("bar.sync 1, 256;\n" ::: "memory");

    if (n_tile >= H && n_tile < 2 * H) {
        const int g_n0 = (n_tile - H) * D;
        const int gate_ld = H * D;
        const int r_off = tid >> 4, c4 = tid & 15;
#pragma unroll
        for (int rr = 0; rr < 128; rr += 16) {
            const int r_loc = rr + r_off, row = m0 + r_loc;
            if (row < M) {
                st_cs_u4(reinterpret_cast<uint4*>(gate_out + static_cast<size_t>(row) * gate_ld + g_n0 + c4 * 8),
                         *reinterpret_cast<const uint4*>(&s_bf16[r_loc][c4 * 4]));
            }
        }
        tf_common::pdl_launch();
        return;
    }

    const bool is_q = n_tile < H;
    const bool is_k = (n_tile >= 2 * H) && (n_tile < 2 * H + HK);
    const int kh = is_k ? (n_tile - 2 * H) : (n_tile - 2 * H - HK);

    if constexpr (SLIDING) {
        if (!is_q && !is_k) {
            __nv_bfloat16* vr = reinterpret_cast<__nv_bfloat16*>(vc_out);
#pragma unroll 1
            for (int rr = 0; rr < 16; ++rr) {
                const int r_loc = warp * 16 + rr, row = m0 + r_loc;
                if (row >= M) break;
                const int pos = pos_arr ? pos_arr[row] : (p0 + row);
                const int sl = slot_arr ? slot_arr[row] : 0;
                const int r_ring = ring > 0 ? (pos < ring ? pos : pos % ring) : pos;
                const int64_t rr_slot = static_cast<int64_t>(sl) * ring + r_ring;
                *reinterpret_cast<uint2*>(vr + (rr_slot * HK + kh) * D + 4 * lane) =
                    *reinterpret_cast<const uint2*>(&s_bf16[r_loc][2 * lane]);
            }
            tf_common::pdl_launch();
            return;
        }
    }

    float nw[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    const float* np = is_q ? q_norm : k_norm;
    const bool do_norm = (is_q || is_k) && (np != nullptr);
    if (do_norm) {
        const float4 n4 = *reinterpret_cast<const float4*>(np + 4 * lane);
        nw[0] = n4.x;
        nw[1] = n4.y;
        nw[2] = n4.z;
        nw[3] = n4.w;
    }
    const bool do_rope = SLIDING && (rope_cos != nullptr);
    const float rsign = (lane < 16) ? -1.0f : 1.0f;
    const int r_off = 4 * (lane & 15);

#pragma unroll 1
    for (int rr = 0; rr < 16; ++rr) {
        const int r_loc = warp * 16 + rr, row = m0 + r_loc;
        if (row >= M) break;
        const uint2 raw = *reinterpret_cast<const uint2*>(&s_bf16[r_loc][2 * lane]);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        float v[4] = {f0.x, f0.y, f1.x, f1.y};
        if (do_norm) {
            float part = __fadd_rn(__fadd_rn(__fmul_rn(v[0], v[0]), __fmul_rn(v[1], v[1])),
                                   __fadd_rn(__fmul_rn(v[2], v[2]), __fmul_rn(v[3], v[3])));
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) part = __fadd_rn(part, __shfl_xor_sync(0xffffffffu, part, m));
            if (lane == 0) part = tf_common::rms_scale(part, D, eps);
            const float rstd = __shfl_sync(0xffffffffu, part, 0);
#pragma unroll
            for (int e = 0; e < 4; ++e) v[e] = __fmul_rn(__fmul_rn(v[e], rstd), nw[e]);
        }
        if constexpr (SLIDING) {
            if (do_rope) {
                const float4 cv = *reinterpret_cast<const float4*>(rope_cos + static_cast<size_t>(row) * 64 + r_off);
                const float4 sv = *reinterpret_cast<const float4*>(rope_sin + static_cast<size_t>(row) * 64 + r_off);
                const float c4[4] = {cv.x, cv.y, cv.z, cv.w};
                const float s4[4] = {sv.x, sv.y, sv.z, sv.w};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float yp = __shfl_xor_sync(0xffffffffu, v[e], 16);
                    v[e] = __fadd_rn(__fmul_rn(v[e], c4[e]), __fmul_rn(__fmul_rn(rsign, yp), s4[e]));
                }
            }
            if (is_q) {
                if (q_fp8) {
                    tf_mg_kv8::wht128_warp4(v, lane);
                    *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(q_out) +
                                                 (static_cast<int64_t>(row) * H + n_tile) * D + 4 * lane) =
                        tf_mg_kv8::pack_e4m3_4_nan_safe(v[0], v[1], v[2], v[3]);
                } else {
                    const uint2 out2 =
                        make_uint2(tf_prefill_attention::pack(v[0], v[1]), tf_prefill_attention::pack(v[2], v[3]));
                    *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(q_out) +
                                              (static_cast<int64_t>(row) * H + n_tile) * D + 4 * lane) = out2;
                }
            } else {
                const uint2 out2 =
                    make_uint2(tf_prefill_attention::pack(v[0], v[1]), tf_prefill_attention::pack(v[2], v[3]));
                const int pos = pos_arr ? pos_arr[row] : (p0 + row);
                const int sl = slot_arr ? slot_arr[row] : 0;
                const int r_ring = ring > 0 ? (pos < ring ? pos : pos % ring) : pos;
                const int64_t rr_slot = static_cast<int64_t>(sl) * ring + r_ring;
                *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(kc_out) +
                                          (rr_slot * HK + kh) * D + 4 * lane) = out2;
            }
            continue;
        }
        tf_mg_kv8::wht128_warp4(v, lane);
        if (is_q) {
            if (q_fp8) {
                *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(q_out) +
                                             (static_cast<int64_t>(row) * H + n_tile) * D + 4 * lane) =
                    tf_mg_kv8::pack_e4m3_4_nan_safe(v[0], v[1], v[2], v[3]);
            } else {
                const uint2 out2 =
                    make_uint2(tf_prefill_attention::pack(v[0], v[1]), tf_prefill_attention::pack(v[2], v[3]));
                *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(q_out) +
                                          (static_cast<int64_t>(row) * H + n_tile) * D + 4 * lane) = out2;
            }
        } else {
            const uint32_t pk = tf_mg_kv8::pack_e4m3_4_nan_safe(v[0], v[1], v[2], v[3]);
            const int pos = pos_arr ? pos_arr[row] : (p0 + row);
            const int sl = slot_arr ? slot_arr[row] : 0;
            const int* pt_row = pt ? (pt + static_cast<size_t>(sl) * per_slot) : nullptr;
            const int64_t pg = pt_row ? static_cast<int64_t>(pt_row[pos / tf_mg_kv8::PAGE])
                                      : static_cast<int64_t>(pos / tf_mg_kv8::PAGE);
            const int into = pos % tf_mg_kv8::PAGE;
            uint8_t* dst = reinterpret_cast<uint8_t*>(
                               reinterpret_cast<char*>(is_k ? kc_out : vc_out) + pg * page_bytes) +
                           (static_cast<int64_t>(into) * HK + kh) * D;
            *reinterpret_cast<uint32_t*>(dst + 4 * lane) = pk;
        }
    }
    tf_common::pdl_launch();
#else
    (void)codes; (void)xs; (void)inv; (void)w; (void)ws; (void)alpha;
    (void)q_norm; (void)k_norm; (void)rope_cos; (void)rope_sin;
    (void)q_out; (void)gate_out; (void)kc_out; (void)vc_out;
    (void)pt; (void)page_bytes; (void)p0; (void)ring; (void)M; (void)H; (void)HK; (void)K; (void)eps; (void)group;
    (void)q_fp8; (void)pos_arr; (void)slot_arr; (void)per_slot;
    __trap();
#endif
}

}  // namespace tf_mg4
