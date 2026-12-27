// Muse Glimmer 1.5's DFlash-2 drafter: its block attention and top-16 partials (muse_glimmer_draft.cuh).
#include "muse_glimmer_draft.cuh"
#include "muse_glimmer_draft_bf16.cuh"

extern "C" __global__ void __launch_bounds__(tf_mg_draft::THREADS)
    tf_mg_draft_attn_part(const __nv_bfloat16* __restrict__ Q, const tf_mg_draft::Segment* __restrict__ segs,
                          float* __restrict__ PM, float* __restrict__ PL, float* __restrict__ PO, int kv_heads, int cap,
                          float scale) {
    tf_mg_draft::attn_part(Q, segs, PM, PL, PO, kv_heads, cap, scale);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
extern "C" __global__ void __launch_bounds__(tf_mg_draft::THREADS1, 3)
#else
extern "C" __global__ void __launch_bounds__(tf_mg_draft::THREADS1, 2)
#endif
    tf_mg_draft_attn_1pass(const __nv_bfloat16* __restrict__ Q, const tf_mg_draft::Segment* __restrict__ segs,
                           __nv_bfloat16* __restrict__ O, int kv_heads, float scale) {
    tf_mg_draft::attn_1pass(Q, segs, O, kv_heads, scale);
}

extern "C" __global__ void __launch_bounds__(tf_mg_draft::THREADS)
    tf_mg_draft_topk_part(const uint16_t* __restrict__ logits, tf_mg_draft::TopkArgs a, float* __restrict__ pv,
                          int* __restrict__ pi, int* __restrict__ pbad) {
    tf_mg_draft::topk_part(logits, a, pv, pi, pbad);
}

// Vectorized 8-bf16/thread causal conv, bit-exact to tf_rcd_conv when width % 8 == 0 and (width / groups) % 8 == 0.
extern "C" __global__ void __launch_bounds__(tf_mg_draft::THREADS)
    tf_mg_draft_conv_vec8(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ D,
                          const __nv_bfloat16* __restrict__ base, __nv_bfloat16* __restrict__ Y, int rows, int width,
                          int block, int groups, int side, int taps) {
    const int ch = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    const int r = blockIdx.y;
    if (ch >= width || r >= rows) return;
    const int g = ch / (width / groups);
    const __nv_bfloat16* d = D + static_cast<size_t>(r) * 2 * taps * groups + static_cast<size_t>(side) * taps * groups;
    const __nv_bfloat16* bs = base + static_cast<size_t>(side) * taps * width;
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int lim = min(taps, (r % block) + 1);
    for (int t = 0; t < lim; ++t) {
        const uint4 xv = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(r - t) * width + ch);
        const uint4 bv = *reinterpret_cast<const uint4*>(bs + static_cast<size_t>(t) * width + ch);
        float xf[8], bf[8];
        tf_common::unpack8(xv, xf);
        tf_common::unpack8(bv, bf);
        const float dv = __bfloat162float(d[t * groups + g]);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float prod = __bfloat162float(__float2bfloat16_rn(__fmul_rn(bf[e], xf[e])));
            const float sum = __bfloat162float(__float2bfloat16_rn(__fadd_rn(y[e], prod)));
            y[e] = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(dv, xf[e], sum)));
        }
    }
    *reinterpret_cast<uint4*>(Y + static_cast<size_t>(r) * width + ch) = tf_common::pack8(y);
}

extern "C" __global__ void __launch_bounds__(tf_mg_draft::THREADS)
    tf_mg_draft_sel_edges(const int32_t* __restrict__ ids, const uint32_t* __restrict__ top_ids,
                          const __nv_bfloat16* __restrict__ hid, const __nv_bfloat16* __restrict__ pred_cb,
                          const __nv_bfloat16* __restrict__ succ_cb, float* __restrict__ edges, int depth, int block,
                          int vocab) {
    tf_mg_draft::sel_edges(ids, top_ids, hid, pred_cb, succ_cb, edges, depth, block, vocab);
}

extern "C" __global__ void __launch_bounds__(tf_mg_draft::BF16_THREADS, 2)
    tf_mg_draft_bf16_mm_sk(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W,
                           float* __restrict__ partials, __nv_bfloat16* __restrict__ out, int M, int N, int K,
                           int splits) {
    tf_mg_draft::bf16_mm_sk(X, W, partials, out, M, N, K, splits);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_mg_draft_bf16_sk_fixup(const float* __restrict__ partials, __nv_bfloat16* __restrict__ out, int M, int N,
                              int splits) {
    tf_mg_draft::bf16_sk_fixup(partials, out, M, N, splits);
}
