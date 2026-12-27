// gfx12 BF16 WMMA partial for DFlash2 drafter block attention (block_rows == 16, gqa == 4, kind == 2).

#include "common/arch.hpp"
#include "ops/common.hpp"
#include "tiles/wmma12_gemm.hpp"
#include "draft/bf16_direct.hpp"

struct DraftSegment {
    unsigned long long ring;
    long long begin, position;
};

namespace {

constexpr int kHead = 128;
constexpr int kChunk = 256;
constexpr int kChunks = 9;
constexpr int kKTile = 32;
constexpr int kStride16 = kHead + 8;  // 136 uint16 (16-byte aligned; 4-way spread on uint4 LDS reads)

__device__ __forceinline__ int sv_col_swiz(int d, int k_blk) {
    return k_blk ^ (((d >> 1) ^ (d >> 3)) & 3);
}

__device__ __forceinline__ int sv_k_swiz(int d, int k) {
    return (sv_col_swiz(d, k >> 3) << 3) | (k & 7);
}

__device__ __forceinline__ uint32_t pack2(float a, float b) {
#if TF_DEVICE_WMMA_GFX12
    uint32_t ua = __float_as_uint(a), ub = __float_as_uint(b);
    ua += 0x7fffu + ((ua >> 16) & 1u);
    ub += 0x7fffu + ((ub >> 16) & 1u);
    return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
#else
    return static_cast<uint32_t>(float_to_bf16(a)) | (static_cast<uint32_t>(float_to_bf16(b)) << 16);
#endif
}

__device__ __forceinline__ uint4 pack8_f4(float4 a, float4 b) {
    return make_uint4(pack2(a.x, a.y), pack2(a.z, a.w), pack2(b.x, b.y), pack2(b.z, b.w));
}

__device__ __forceinline__ float unpack_u4(uint4 u, int idx) {
    const uint32_t w = (idx < 2) ? u.x : (idx < 4) ? u.y : (idx < 6) ? u.z : u.w;
    return bf16_to_float(static_cast<uint16_t>((idx & 1) ? (w >> 16) : (w & 0xffffu)));
}

template <int BM_, int BN_, int BK_, int WM_, int WN_>
struct DraftW12GeoSwiz {
    static constexpr int BM = BM_, BN = BN_, BK = BK_, WM = WM_, WN = WN_;
    static constexpr bool Padded = false;
    static constexpr int Ld = BK;
    static constexpr int Threads = 32 * WM * WN;
    static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0 && BK % 64 == 0);
    static_assert(2 * (BM + BN) * Ld * 2 <= 64 * 1024);
};

typedef float d_f32x8 __attribute__((ext_vector_type(8)));

// Cold non-finite V fallback (returned by value to keep the caller at priv=0, spill=0).
__device__ __attribute__((noinline)) d_f32x8 draft_v_bad_tile(const uint16_t (*sv)[32], uint4 pb0_u, uint4 pb1_u, int h,
                                                              int do_t, d_f32x8 acc) {
    const int d0 = do_t * 16 + h * 8;
#pragma unroll 1
    for (int kt = 0; kt < 2; ++kt) {
        const uint4 pbu = (kt == 0) ? pb0_u : pb1_u;
#pragma unroll 1
        for (int hk = 0; hk < 2; ++hk) {
#pragma unroll 1
            for (int e = 0; e < 8; ++e) {
                const int k = kt * 16 + hk * 8 + e;
                const float pm = unpack_u4(pbu, e);
                const float pm_other = __shfl_xor(pm, 16, 32);
                const float p = (hk == h) ? pm : pm_other;
                if (p == 0.0f) continue;
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    const int d = d0 + jj;
                    acc[jj] = fmaf(p, bf16_to_float(sv[d][sv_k_swiz(d, k)]), acc[jj]);
                }
            }
        }
    }
    return acc;
}

}  // namespace

extern "C" {

// 4 waves = 4 GQA heads of one (stream, kv_head) over a 256-key chunk; grid (streams, kv_heads, active_chunks).
__global__ void __launch_bounds__(128, 4)
tf_draft_attn_partial_wmma(const float* __restrict__ Q, const float* __restrict__ KB, const uint16_t* __restrict__ VB,
                           const unsigned* __restrict__ mask, const DraftSegment* __restrict__ segments, int kind,
                           int block_rows, int heads, int kv_heads, int W, int window, int layer,
                           float* __restrict__ PM, float* __restrict__ PL, float* __restrict__ PO) {
#if TF_DEVICE_WMMA_GFX12
    typedef __bf16 d_bf16x8 __attribute__((ext_vector_type(8)));
    __shared__ alignas(16) uint16_t sk[kKTile][kStride16];
    __shared__ alignas(16) uint16_t sv[kHead][kKTile];
    __shared__ int v_bad[2];
    (void)kind;
    (void)block_rows;

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int c16 = lane & 15, h = lane >> 4;
    const int stream = blockIdx.x, kvh = blockIdx.y, chunk = blockIdx.z;
    const int head_id = kvh * 4 + wave;
    const int m_q = stream * 16 + c16;
    const DraftSegment sg = segments[stream];
    const int width = kv_heads * kHead;
    const uint16_t* __restrict__ RK =
        reinterpret_cast<const uint16_t*>(sg.ring) + static_cast<long long>(layer) * 2 * W * width + kvh * kHead;
    const uint16_t* __restrict__ RV = RK + static_cast<long long>(W) * width;

    long long first_min = max(sg.begin, sg.position - window + 1);
    if (first_min > sg.position) first_min = sg.position;
    const int ring_total = static_cast<int>(sg.position - first_min);
    const int total_keys = ring_total + 16;
    const int chunk_start = chunk * kChunk;
    const int chunk_n = max(min(total_keys - chunk_start, kChunk), 0);
    const long long slot = (static_cast<long long>(m_q) * heads + head_id) * kChunks + chunk;
    if (chunk_n == 0) {
        if (h == 0) {
            PM[slot] = -INFINITY;
            PL[slot] = 0.0f;
        }
        return;
    }

    long long fl = max(sg.begin, sg.position + c16 - window + 1);
    if (fl > sg.position) fl = sg.position;
    const int q_skip = static_cast<int>(fl - first_min);
    const unsigned q_seen = mask != nullptr ? mask[m_q] : 0u;
    const float* qrow = Q + (static_cast<long long>(m_q) * heads + head_id) * kHead;

    d_bf16x8 q_reg[8];
#pragma unroll
    for (int ds = 0; ds < 8; ++ds) {
        const float4 qa = *reinterpret_cast<const float4*>(qrow + ds * 16 + h * 8);
        const float4 qb = *reinterpret_cast<const float4*>(qrow + ds * 16 + h * 8 + 4);
        q_reg[ds] = __builtin_bit_cast(d_bf16x8, pack8_f4(qa, qb));
    }

    d_f32x8 acc_o[8];
#pragma unroll
    for (int do_t = 0; do_t < 8; ++do_t) acc_o[do_t] = d_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    float mx = -INFINITY, sum = 0.0f;
    constexpr float kInvSqrtDLog2 = 0.08838834764831844f * 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    const int st_k = tid >> 4, st_c16 = (tid & 15) * 8;
    const int k_even_base = st_k & ~1;
    const uint16_t* __restrict__ RK_c = RK + st_c16;
    const uint16_t* __restrict__ RV_c = RV + st_c16;
    const float* __restrict__ KB_c = KB + (static_cast<long long>(stream * 16) * kv_heads + kvh) * kHead + st_c16;
    const uint16_t* __restrict__ VB_c = VB + (static_cast<long long>(stream * 16) * kv_heads + kvh) * kHead + st_c16;
    int tile_w = static_cast<int>((first_min + chunk_start) % W);
    int parity = 0;
    if (tid == 0) v_bad[0] = 0;

    for (int t0 = 0; t0 < chunk_n; t0 += kKTile) {
        const int tn = min(kKTile, chunk_n - t0), t_base = chunk_start + t0;
        int local_bad = 0;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint4 v_reg[2];
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int it = half * 2 + sub;
                const int k = it * 8 + st_k;
                uint4 kv = make_uint4(0, 0, 0, 0);
                uint4 vv = make_uint4(0, 0, 0, 0);
                if (k < tn) {
                    const int idx = t_base + k;
                    if (idx < ring_total) {
                        int rslot = tile_w + k;
                        if (rslot >= W) rslot -= W;
                        const long long roff = static_cast<long long>(rslot) * width;
                        kv = *reinterpret_cast<const uint4*>(RK_c + roff);
                        vv = *reinterpret_cast<const uint4*>(RV_c + roff);
                    } else {
                        const long long boff = static_cast<long long>(idx - ring_total) * width;
                        const float* kp = KB_c + boff;
                        kv = pack8_f4(*reinterpret_cast<const float4*>(kp), *reinterpret_cast<const float4*>(kp + 4));
                        vv = *reinterpret_cast<const uint4*>(VB_c + boff);
                    }
                }
                *reinterpret_cast<uint4*>(&sk[k][st_c16]) = kv;
                v_reg[sub] = vv;
            }
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int it = half * 2 + sub;
                const uint32_t ws[4] = {v_reg[sub].x, v_reg[sub].y, v_reg[sub].z, v_reg[sub].w};
                const int k_even = it * 8 + k_even_base;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t w = ws[j];
                    local_bad |= (((w & 0x7f80u) == 0x7f80u) | (((w >> 16) & 0x7f80u) == 0x7f80u));
                    const uint32_t o = __shfl_xor(w, 16, 32);
                    const uint32_t packed = h ? __builtin_amdgcn_perm(w, o, 0x07060302u)
                                              : __builtin_amdgcn_perm(o, w, 0x05040100u);
                    const int d = st_c16 + j * 2 + h;
                    const int kp = sv_k_swiz(d, k_even);
                    *reinterpret_cast<uint32_t*>(&sv[d][kp]) = packed;
                }
            }
        }
        tile_w += kKTile;
        if (tile_w >= W) tile_w -= W;
        if (local_bad) v_bad[parity] = 1;
        __syncthreads();
        if (tid == 0) v_bad[parity ^ 1] = 0;

        d_f32x8 s0 = {0, 0, 0, 0, 0, 0, 0, 0}, s1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int ds = 0; ds < 8; ++ds) {
            const d_bf16x8 ka0 =
                __builtin_bit_cast(d_bf16x8, *reinterpret_cast<const uint4*>(&sk[c16][ds * 16 + h * 8]));
            const d_bf16x8 ka1 =
                __builtin_bit_cast(d_bf16x8, *reinterpret_cast<const uint4*>(&sk[16 + c16][ds * 16 + h * 8]));
            s0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ka0, q_reg[ds], s0);
            s1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ka1, q_reg[ds], s1);
        }

        float local_mx = -INFINITY;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int k0 = h * 8 + e, idx0 = t_base + k0;
            const bool v0 =
                k0 < tn && (idx0 < ring_total ? (idx0 >= q_skip) : (!mask || ((q_seen >> (idx0 - ring_total)) & 1u)));
            s0[e] = v0 ? s0[e] * kInvSqrtDLog2 : -INFINITY;
            local_mx = fmaxf(local_mx, s0[e]);
            const int k1 = 16 + h * 8 + e, idx1 = t_base + k1;
            const bool v1 =
                k1 < tn && (idx1 < ring_total ? (idx1 >= q_skip) : (!mask || ((q_seen >> (idx1 - ring_total)) & 1u)));
            s1[e] = v1 ? s1[e] * kInvSqrtDLog2 : -INFINITY;
            local_mx = fmaxf(local_mx, s1[e]);
        }
        const float tmx = fmaxf(local_mx, __shfl_xor(local_mx, 16, 32));
        const bool tile_has = tmx > -INFINITY;
        uint4 pb0_u = make_uint4(0, 0, 0, 0), pb1_u = make_uint4(0, 0, 0, 0);
        if (tile_has) {
            const float new_mx = fmaxf(mx, tmx);
            const float alpha = __builtin_amdgcn_exp2f(mx - new_mx);
            auto ex = [&](float s) { return __builtin_amdgcn_exp2f(s - new_mx); };
            pb0_u = make_uint4(pack2(ex(s0[0]), ex(s0[1])), pack2(ex(s0[2]), ex(s0[3])),
                               pack2(ex(s0[4]), ex(s0[5])), pack2(ex(s0[6]), ex(s0[7])));
            pb1_u = make_uint4(pack2(ex(s1[0]), ex(s1[1])), pack2(ex(s1[2]), ex(s1[3])),
                               pack2(ex(s1[4]), ex(s1[5])), pack2(ex(s1[6]), ex(s1[7])));
            float local_sum = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) local_sum += unpack_u4(pb0_u, e) + unpack_u4(pb1_u, e);
            sum = fmaf(sum, alpha, local_sum + __shfl_xor(local_sum, 16, 32));
            if (__builtin_amdgcn_ballot_w32(alpha != 1.0f)) {
#pragma unroll
                for (int do_t = 0; do_t < 8; ++do_t) acc_o[do_t] *= alpha;
            }
            mx = new_mx;
        }

        if (__builtin_expect(!v_bad[parity], 1)) {
            if (__any(tile_has)) {
                const d_bf16x8 pb0 = __builtin_bit_cast(d_bf16x8, pb0_u);
                const d_bf16x8 pb1 = __builtin_bit_cast(d_bf16x8, pb1_u);
#pragma unroll
                for (int do_t = 0; do_t < 8; ++do_t) {
                    const int d = do_t * 16 + c16;
                    const int c0 = sv_col_swiz(d, h) << 3;
                    const int c1 = sv_col_swiz(d, 2 + h) << 3;
                    const d_bf16x8 va0 = __builtin_bit_cast(d_bf16x8, *reinterpret_cast<const uint4*>(&sv[d][c0]));
                    const d_bf16x8 va1 = __builtin_bit_cast(d_bf16x8, *reinterpret_cast<const uint4*>(&sv[d][c1]));
                    acc_o[do_t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va0, pb0, acc_o[do_t]);
                    acc_o[do_t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va1, pb1, acc_o[do_t]);
                }
            }
        } else {
#pragma unroll
            for (int do_t = 0; do_t < 8; ++do_t)
                acc_o[do_t] = draft_v_bad_tile(sv, pb0_u, pb1_u, h, do_t, acc_o[do_t]);
        }
        if (t0 + kKTile < chunk_n) __syncthreads();
        parity ^= 1;
    }

    if (h == 0) {
        PM[slot] = sum > 0.0f ? mx * kLn2 : -INFINITY;
        PL[slot] = sum;
    }
    float* po_dst = PO + slot * kHead;
#pragma unroll
    for (int do_t = 0; do_t < 8; ++do_t) {
        const int d0 = do_t * 16 + h * 8;
        *reinterpret_cast<float4*>(po_dst + d0 + 0) =
            make_float4(acc_o[do_t][0], acc_o[do_t][1], acc_o[do_t][2], acc_o[do_t][3]);
        *reinterpret_cast<float4*>(po_dst + d0 + 4) =
            make_float4(acc_o[do_t][4], acc_o[do_t][5], acc_o[do_t][6], acc_o[do_t][7]);
    }
#else
    (void)Q; (void)KB; (void)VB; (void)mask; (void)segments; (void)kind; (void)block_rows;
    (void)heads; (void)kv_heads; (void)W; (void)window; (void)layer; (void)PM; (void)PL; (void)PO;
#endif
}

struct DraftBf16Args {
    const uint16_t* x;
    const uint32_t* words;
    uint16_t* out16;
    int m, n, k;
};
static_assert(sizeof(DraftBf16Args) == 40, "launches/draft.zig mirrors DraftBf16Args");

struct DraftBf16Act {
    static __device__ __forceinline__ const uint16_t* row(const DraftBf16Args& a, int r) {
        return a.x + static_cast<long long>(r) * a.k;
    }
};

struct DraftBf16Epi {
    static __device__ __forceinline__ void store(const DraftBf16Args& a, int r, int c, float v) {
        const uint32_t u = __float_as_uint(v);
        a.out16[static_cast<long long>(r) * a.n + c] =
            v != v ? 0x7fc0 : static_cast<uint16_t>((u + (((u >> 16) & 1u) + 0x7fffu)) >> 16);
    }
};

// Batch-invariant gfx12 BF16 WMMA GEMM tiles for DFlash2 BF16 projections (exact K-order across all shapes).
__global__ void __launch_bounds__(128) tf_draft_bf16_gemm_16x64(DraftBf16Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::wmma12_gemm_tile<tf::rocm::W12Geo<16, 64, 64, 1, 4>, DraftBf16Act, DraftBf16Epi>(a);
#else
    (void)a;
#endif
}

__global__ void __launch_bounds__(128) tf_draft_bf16_gemm_32x32(DraftBf16Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::wmma12_gemm_tile<tf::rocm::W12Geo<32, 32, 64, 2, 2>, DraftBf16Act, DraftBf16Epi, tf::rocm::W12Step, tf::rocm::W12Exact, true>(a);
#else
    (void)a;
#endif
}

__global__ void __launch_bounds__(128) tf_draft_bf16_gemm_32x32_k128(DraftBf16Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::wmma12_gemm_tile<DraftW12GeoSwiz<32, 32, 128, 2, 2>, DraftBf16Act, DraftBf16Epi, tf::rocm::W12Step, tf::rocm::W12Exact, true>(a);
#else
    (void)a;
#endif
}

__global__ void __launch_bounds__(128) tf_draft_bf16_gemm_32x32_k256(DraftBf16Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::wmma12_gemm_tile<DraftW12GeoSwiz<32, 32, 256, 2, 2>, DraftBf16Act, DraftBf16Epi, tf::rocm::W12Step, tf::rocm::W12Exact, true>(a);
#else
    (void)a;
#endif
}

__global__ void __launch_bounds__(128) tf_draft_bf16_gemm_64x64(DraftBf16Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::wmma12_gemm_tile<DraftW12GeoSwiz<64, 64, 64, 2, 2>, DraftBf16Act, DraftBf16Epi, tf::rocm::W12Step, tf::rocm::W12Exact, true>(a);
#else
    (void)a;
#endif
}

__global__ void __launch_bounds__(256) tf_draft_bf16_gemm_64x64_k128(DraftBf16Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::wmma12_gemm_tile<DraftW12GeoSwiz<64, 64, 128, 2, 4>, DraftBf16Act, DraftBf16Epi, tf::rocm::W12Step, tf::rocm::W12Exact, true>(a);
#else
    (void)a;
#endif
}

}  // extern "C"

namespace {

// Decoupled W-in-LDS + direct-X BF16 WMMA tile: issues L1/L2 X loads before next-step W prefetch.
template <int BN_TILES, int BK, int WM, int WN, int TM>
__device__ __forceinline__ void draft_bf16_wlds_dec(const DraftBf16Args& a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int BN = BN_TILES * 16;
    constexpr int BM = WM * TM * 16;
    constexpr int TN = BN_TILES / WN;
    constexpr int THR = WM * WN * 32;
    constexpr int PR = BK / 8;
    constexpr int WP = BN * PR;
    constexpr int WPT = (WP + THR - 1) / THR;
    constexpr int NK = BK / 16;
    static_assert(BN_TILES % WN == 0 && BK % 64 == 0);
    __shared__ alignas(16) uint16_t ws[2][BN * BK];

    int bx, by;
    tf::rocm::w12_band(bx, by);
    const int m0 = by * BM;
    const int n0 = bx * BN;
    if (m0 >= a.m) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int K = a.k;

    const uint16_t* wbase = reinterpret_cast<const uint16_t*>(a.words);
    const tf::rocm::u32x4* wsrc[WPT];
#pragma unroll
    for (int q = 0; q < WPT; ++q) {
        const int p = min(tid + q * THR, WP - 1);
        const int c = n0 + p / PR;
        wsrc[q] = reinterpret_cast<const tf::rocm::u32x4*>(
                      wbase + static_cast<long long>(c < a.n ? c : a.n - 1) * K) +
                  (p % PR);
    }

    tf::rocm::u32x4 rw[WPT];
    auto fetch_w = [&](int s) {
#pragma unroll
        for (int q = 0; q < WPT; ++q) rw[q] = wsrc[q][s * PR];
    };
    auto stash_w = [&](int buf) {
#pragma unroll
        for (int q = 0; q < WPT; ++q) {
            const int p = tid + q * THR;
            if (WP % THR == 0 || p < WP) {
                const int r = p / PR;
                const int c = p % PR;
                *reinterpret_cast<tf::rocm::u32x4*>(&ws[buf][r * BK + 8 * (c ^ (r & 7))]) = rw[q];
            }
        }
    };

    const int wr = wave / WN;
    const int wc = wave % WN;
    const int wrow0 = m0 + wr * TM * 16;
    const bool live_row = (wrow0 < a.m);
    const uint16_t* xrow[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int r = wrow0 + i * 16 + (lane & 15);
        xrow[i] = a.x + static_cast<long long>(r < a.m ? r : a.m - 1) * K + 8 * (lane >> 4);
    }
    const int bcol0 = wc * TN * 16 + (lane & 15);
    const int k_half = lane >> 4;

    tf::rocm::f32x8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = tf::rocm::f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    const int steps = K / BK;
    if (steps > 0) {
        fetch_w(0);
        stash_w(0);
        tf::rocm::w12_sync<tf::rocm::W12Exact>();
        if (1 < steps) fetch_w(1);

        if (live_row) {
            for (int s = 0; s < steps; ++s) {
                const int buf = s & 1;
                tf::rocm::bf16x8 av[TM][NK];
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
#pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        av[i][kk] = *reinterpret_cast<const tf::rocm::bf16x8*>(xrow[i] + s * BK + kk * 16);
                    }
                }
                if (s + 1 < steps) stash_w(buf ^ 1);
                if (s + 2 < steps) fetch_w(s + 2);
#pragma unroll
                for (int kk = 0; kk < NK; ++kk) {
                    const int chunk_c = kk * 2 + k_half;
                    tf::rocm::bf16x8 bv[TN];
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const int bc = bcol0 + j * 16;
                        bv[j] = *reinterpret_cast<const tf::rocm::bf16x8*>(
                            &ws[buf][bc * BK + 8 * (chunk_c ^ (bc & 7))]);
                    }
#pragma unroll
                    for (int i = 0; i < TM; ++i)
#pragma unroll
                        for (int j = 0; j < TN; ++j)
                            acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av[i][kk], bv[j], acc[i][j]);
                }
                if (s + 1 < steps) tf::rocm::w12_sync<tf::rocm::W12Exact>();
            }
        } else {
            for (int s = 0; s < steps; ++s) {
                const int buf = s & 1;
                if (s + 1 < steps) stash_w(buf ^ 1);
                if (s + 2 < steps) fetch_w(s + 2);
                if (s + 1 < steps) tf::rocm::w12_sync<tf::rocm::W12Exact>();
            }
        }
    }

    if (live_row) {
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int rbase = wrow0 + i * 16 + 8 * (lane >> 4);
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int col = n0 + wc * TN * 16 + j * 16 + (lane & 15);
                if (col >= a.n) continue;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = rbase + e;
                    if (row < a.m) DraftBf16Epi::store(a, row, col, acc[i][j][e]);
                }
            }
        }
    }
#else
    (void)a;
#endif
}

}  // namespace

extern "C" {

__global__ void __launch_bounds__(256) tf_draft_bf16_gemm_128x64(DraftBf16Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::wmma12_gemm_tile<tf::rocm::W12Geo<128, 64, 64, 4, 2>, DraftBf16Act, DraftBf16Epi, tf::rocm::W12Step, tf::rocm::W12Exact, true>(a);
#else
    (void)a;
#endif
}

__global__ void __launch_bounds__(256) tf_draft_bf16_gemm_128x64_k128(DraftBf16Args a) {
    draft_bf16_wlds_dec<4, 128, 4, 2, 2>(a);
}

__global__ void __launch_bounds__(256) tf_draft_bf16_gemm_128x128(DraftBf16Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf::rocm::wmma12_gemm_tile<tf::rocm::W12Geo<128, 128, 64, 2, 4>, DraftBf16Act, DraftBf16Epi>(a);
#else
    (void)a;
#endif
}

__global__ void __launch_bounds__(256) tf_draft_bf16_gemm_16x16_wk8(DraftBf16Args a) {
    draft_bf16_direct_ksplit<1, 1, 8, DraftBf16Args, DraftBf16Epi>(a);
}

__global__ void __launch_bounds__(256) tf_draft_bf16_gemm_32x16_wk8(DraftBf16Args a) {
    draft_bf16_direct_ksplit<2, 1, 8, DraftBf16Args, DraftBf16Epi>(a);
}

}  // extern "C"
