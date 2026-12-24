// Muse Glimmer 1.5 CUDA kernels: NVFP4 embedding lookup and KV cache compaction.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include "common/fp_pairs.cuh"

namespace tf_muse_glimmer {

constexpr int NT = 256;
constexpr int KEEP_BATCH = 16;

struct KeepPath {
    uint32_t r[16];
};

struct KeepSwaBatch {
    int slot[KEEP_BATCH];
    int base[KEEP_BATCH];
    int keep_len[KEEP_BATCH];
    uint8_t r[KEEP_BATCH][16];
};

struct KeepI8Batch {
    const int* pt[KEEP_BATCH];
    int base[KEEP_BATCH];
    int keep_len[KEEP_BATCH];
    uint8_t r[KEEP_BATCH][16];
};

__device__ __forceinline__ float e2m1(uint32_t nib) {
    static constexpr float lut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return lut[nib & 0xFu];
}

}  // namespace tf_muse_glimmer

using namespace tf_muse_glimmer;

// out[r, 16*g + i] = bf16(e2m1(nibble) * e4m3(scales[tok, g]) * scale2), tok = ids[r], d % 16 == 0.
extern "C" __global__ void __launch_bounds__(NT) tf_mg_embed_nvfp4(
    const int* __restrict__ ids,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    float scale2,
    __nv_bfloat16* __restrict__ out,
    int d) {
    const int64_t r = blockIdx.x;
    const int g = blockIdx.y * NT + threadIdx.x;
    const int ng = d >> 4;
    if (g >= ng) return;
    const int64_t tok = ids[r];
    const float sc = __fmul_rn(tf_common::e4m3f(scales[tok * ng + g]), scale2);
    const uint2 packed = *reinterpret_cast<const uint2*>(codes + (tok * ng + g) * 8);
    const uint32_t words[2] = { packed.x, packed.y };
    uint4 o0, o1;
    __nv_bfloat162* dst[2] = {
        reinterpret_cast<__nv_bfloat162*>(&o0),
        reinterpret_cast<__nv_bfloat162*>(&o1),
    };
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        const uint32_t v = words[w];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = __fmul_rn(e2m1(v >> (8 * i)), sc);
            const float b = __fmul_rn(e2m1(v >> (8 * i + 4)), sc);
            dst[w][i] = __floats2bfloat162_rn(a, b);
        }
    }
    __nv_bfloat16* row = out + r * d + g * 16;
    *reinterpret_cast<uint4*>(row) = o0;
    *reinterpret_cast<uint4*>(row + 8) = o1;
}

// Forward in-place compaction of sliding-window KV rings across all (layer, K/V) planes for one slot.
extern "C" __global__ void __launch_bounds__(32) tf_mg_keep_swa(
    __nv_bfloat16* __restrict__ rings, int slots, int ring_len, int kv_width,
    int slot, int base, KeepPath path, int keep_len) {
    const int plane = blockIdx.x;
    const int vecs = kv_width >> 3;
    uint4* p = reinterpret_cast<uint4*>(
        rings + (static_cast<int64_t>(plane) * slots + slot) * ring_len * kv_width);
    for (int i = 0; i < keep_len; ++i) {
        const int sr = static_cast<int>(path.r[i]);
        if (sr == i) continue;
        const int dp = (base + i) % ring_len;
        const int sp = (base + sr) % ring_len;
        for (int j = threadIdx.x; j < vecs; j += 32) {
            p[static_cast<int64_t>(dp) * vecs + j] = p[static_cast<int64_t>(sp) * vecs + j];
        }
    }
}

// Forward in-place compaction of paged i8_wht global KV caches across all full layers for one stream.
extern "C" __global__ void __launch_bounds__(32) tf_mg_keep_i8(
    uint8_t* __restrict__ arena, const int* __restrict__ pt,
    long long page_bytes, long long layer_page_bytes, int page_len,
    int kv_width, int kv_heads, int base, KeepPath path, int keep_len) {
    const int layer = blockIdx.x;
    const int64_t cb = static_cast<int64_t>(page_len) * kv_width;
    const int64_t sb = static_cast<int64_t>(page_len) * kv_heads * 4;
    const int vecs = kv_width >> 4;
    for (int i = 0; i < keep_len; ++i) {
        const int sr = static_cast<int>(path.r[i]);
        if (sr == i) continue;
        const int dp = base + i;
        const int sp = base + sr;
        const int dpg = pt[dp / page_len], din = dp % page_len;
        const int spg = pt[sp / page_len], sin = sp % page_len;
        uint8_t* db = arena + static_cast<int64_t>(dpg) * page_bytes + static_cast<int64_t>(layer) * layer_page_bytes;
        const uint8_t* sb_p =
            arena + static_cast<int64_t>(spg) * page_bytes + static_cast<int64_t>(layer) * layer_page_bytes;
        for (int j = threadIdx.x; j < vecs; j += 32) {
            reinterpret_cast<uint4*>(db + static_cast<int64_t>(din) * kv_width)[j] =
                reinterpret_cast<const uint4*>(sb_p + static_cast<int64_t>(sin) * kv_width)[j];
            reinterpret_cast<uint4*>(db + cb + static_cast<int64_t>(din) * kv_width)[j] =
                reinterpret_cast<const uint4*>(sb_p + cb + static_cast<int64_t>(sin) * kv_width)[j];
        }
        for (int j = threadIdx.x; j < kv_heads; j += 32) {
            reinterpret_cast<float*>(db + 2 * cb)[static_cast<int64_t>(din) * kv_heads + j] =
                reinterpret_cast<const float*>(sb_p + 2 * cb)[static_cast<int64_t>(sin) * kv_heads + j];
            reinterpret_cast<float*>(db + 2 * cb + sb)[static_cast<int64_t>(din) * kv_heads + j] =
                reinterpret_cast<const float*>(sb_p + 2 * cb + sb)[static_cast<int64_t>(sin) * kv_heads + j];
        }
    }
}

// Batched forward in-place SWA KV ring compaction across up to 16 streams (grid.y = items).
extern "C" __global__ void __launch_bounds__(32) tf_mg_keep_swa_batch(
    __nv_bfloat16* __restrict__ rings, int slots, int ring_len, int kv_width, KeepSwaBatch batch) {
    const int plane = blockIdx.x;
    const int item = blockIdx.y;
    const int slot = batch.slot[item];
    const int base = batch.base[item];
    const int keep_len = batch.keep_len[item];
    const int vecs = kv_width >> 3;
    uint4* p = reinterpret_cast<uint4*>(
        rings + (static_cast<int64_t>(plane) * slots + slot) * ring_len * kv_width);
    for (int i = 0; i < keep_len; ++i) {
        const int sr = static_cast<int>(batch.r[item][i]);
        if (sr == i) continue;
        const int dp = (base + i) % ring_len;
        const int sp = (base + sr) % ring_len;
        for (int j = threadIdx.x; j < vecs; j += 32) {
            p[static_cast<int64_t>(dp) * vecs + j] = p[static_cast<int64_t>(sp) * vecs + j];
        }
    }
}

// Batched forward in-place paged i8_wht KV compaction across up to 16 streams (grid.y = items).
extern "C" __global__ void __launch_bounds__(32) tf_mg_keep_i8_batch(
    uint8_t* __restrict__ arena, long long page_bytes, long long layer_page_bytes,
    int page_len, int kv_width, int kv_heads, KeepI8Batch batch) {
    const int layer = blockIdx.x;
    const int item = blockIdx.y;
    const int* __restrict__ pt = batch.pt[item];
    const int base = batch.base[item];
    const int keep_len = batch.keep_len[item];
    const int64_t cb = static_cast<int64_t>(page_len) * kv_width;
    const int64_t sb = static_cast<int64_t>(page_len) * kv_heads * 4;
    const int vecs = kv_width >> 4;
    for (int i = 0; i < keep_len; ++i) {
        const int sr = static_cast<int>(batch.r[item][i]);
        if (sr == i) continue;
        const int dp = base + i;
        const int sp = base + sr;
        const int dpg = pt[dp / page_len], din = dp % page_len;
        const int spg = pt[sp / page_len], sin = sp % page_len;
        uint8_t* db = arena + static_cast<int64_t>(dpg) * page_bytes + static_cast<int64_t>(layer) * layer_page_bytes;
        const uint8_t* sb_p =
            arena + static_cast<int64_t>(spg) * page_bytes + static_cast<int64_t>(layer) * layer_page_bytes;
        for (int j = threadIdx.x; j < vecs; j += 32) {
            reinterpret_cast<uint4*>(db + static_cast<int64_t>(din) * kv_width)[j] =
                reinterpret_cast<const uint4*>(sb_p + static_cast<int64_t>(sin) * kv_width)[j];
            reinterpret_cast<uint4*>(db + cb + static_cast<int64_t>(din) * kv_width)[j] =
                reinterpret_cast<const uint4*>(sb_p + cb + static_cast<int64_t>(sin) * kv_width)[j];
        }
        for (int j = threadIdx.x; j < kv_heads; j += 32) {
            reinterpret_cast<float*>(db + 2 * cb)[static_cast<int64_t>(din) * kv_heads + j] =
                reinterpret_cast<const float*>(sb_p + 2 * cb)[static_cast<int64_t>(sin) * kv_heads + j];
            reinterpret_cast<float*>(db + 2 * cb + sb)[static_cast<int64_t>(din) * kv_heads + j] =
                reinterpret_cast<const float*>(sb_p + 2 * cb + sb)[static_cast<int64_t>(sin) * kv_heads + j];
        }
    }
}

// Scatter tapped hidden rows h[rows, hidden] into tap_buf[slot, pos % tap_rows, ti, :], hidden % 8 == 0.
extern "C" __global__ void __launch_bounds__(NT) tf_mg_tap_scatter(
    const __nv_bfloat16* __restrict__ h,
    const int* __restrict__ slot_ptr,
    const int* __restrict__ pos_ptr,
    __nv_bfloat16* __restrict__ tap_buf,
    int hidden, int tap_rows, int n_taps, int ti) {
    const int64_t row = blockIdx.x;
    const int64_t slot = slot_ptr[row];
    const int64_t at = pos_ptr[row] % tap_rows;
    const int64_t dst_row = (slot * tap_rows + at) * n_taps + ti;
    const int vecs = hidden >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(h + row * hidden);
    uint4* dst = reinterpret_cast<uint4*>(tap_buf + dst_row * hidden);
    for (int j = blockIdx.y * NT + threadIdx.x; j < vecs; j += gridDim.y * NT) {
        dst[j] = src[j];
    }
}

// Gather tapped rows tap_buf[src_rows[r], :] into out[r, :], width in bf16 elements (width % 8 == 0).
extern "C" __global__ void __launch_bounds__(NT) tf_mg_tap_gather(
    const __nv_bfloat16* __restrict__ tap_buf,
    const uint32_t* __restrict__ src_rows,
    __nv_bfloat16* __restrict__ out,
    int width) {
    const int64_t r = blockIdx.x;
    const int64_t sr = src_rows[r];
    const int vecs = width >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(tap_buf + sr * width);
    uint4* dst = reinterpret_cast<uint4*>(out + r * width);
    for (int j = blockIdx.y * NT + threadIdx.x; j < vecs; j += gridDim.y * NT) {
        dst[j] = src[j];
    }
}
