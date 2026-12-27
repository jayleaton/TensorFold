// Batched multi-row decode/verify GQA attention over paged i8_wht KV caches (supports chain and tree masks).
#pragma once

#include "common/l2_policy.cuh"
#include "muse_glimmer_kv8_gqa.cuh"

namespace tf_mg_kv8 {

constexpr int GQA_MAXSEG = 16;

struct GqaSegsI8 {
    const int* META[GQA_MAXSEG];
    const int* PT[GQA_MAXSEG];
    int ROW0[GQA_MAXSEG];
    int ROWS[GQA_MAXSEG];
};

// Multi-stream decode/verify GQA on INT8 MMA (1..16 rows/segment, 2 blocks/SM), bit-exact vs 1-row plain decode.
__device__ __forceinline__ void gqa_segs_i8_wht(const GqaSegsI8& sg, const __nv_bfloat16* __restrict__ q,
                                                const int8_t* __restrict__ kc, const int8_t* __restrict__ vc,
                                                const float* __restrict__ ks_ptr, const float* __restrict__ vs_ptr,
                                                __nv_bfloat16* __restrict__ out, int H, int HK, int G, float scale,
                                                long long PS) {
    using namespace tf_prefill_attention;
    constexpr int WARPS = 4, THREADS = 32 * WARPS;
    extern __shared__ uint4 smem[];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, qd = lane % 4, mt = lane / 8;
    const int seg = blockIdx.x, hy = blockIdx.y;
    const int groups = G / WARPS;
    const int hk = hy / groups, head = hk * G + (hy % groups) * WARPS + warp;
    const int row_base = sg.ROW0[seg], W = sg.ROWS[seg];
    if (W <= 0) return;
    const int p0 = sg.META[seg][0];
    const int* PT = sg.PT[seg];
    const int tiles = (p0 + W - 1) / BN + 1, items = 2 * tiles, limit = p0 + W;

    auto stage = [&](int item) {
        const int key0 = (item / 2) * BN, into = key0 % PAGE;
        const int64_t page = (PT ? static_cast<int64_t>(PT[key0 / PAGE]) : static_cast<int64_t>(key0 / PAGE)) * PS;
        const char* codes = reinterpret_cast<const char*>((item & 1) ? vc : kc) + page;
        const char* scales = reinterpret_cast<const char*>((item & 1) ? vs_ptr : ks_ptr) + page;
        uint4* dst = smem + (item & 1) * I8_SLOT;
#pragma unroll
        for (int j = 0; j < I8_CODES / THREADS; ++j) {
            const int i = threadIdx.x + j * THREADS, r = i / 8, u = i % 8;
            cp16z(dst + sw<64>(r, u), codes + (static_cast<int64_t>(into + r) * HK + hk) * D + u * 16,
                  key0 + r < limit);
        }
        if (threadIdx.x < BN)
            cp4z(reinterpret_cast<float*>(dst + I8_CODES) + threadIdx.x,
                 scales + (static_cast<int64_t>(into + threadIdx.x) * HK + hk) * 4,
                 key0 + static_cast<int>(threadIdx.x) < limit);
    };

    const int r0 = g, r1 = g + 8;
    const int pos0 = p0 + r0, pos1 = p0 + r1;
    __nv_bfloat16* out_seg = out + static_cast<int64_t>(row_base) * H * D;

    uint32_t qa[4][4];
    float sq0, sq1;
    tf_common::pdl_wait_ptrs(q, kc, vc, ks_ptr, vs_ptr);
    {
        const char* qb = reinterpret_cast<const char*>(q + static_cast<int64_t>(row_base) * H * D + static_cast<int64_t>(head) * D + 4 * qd);
        const int64_t ld = static_cast<int64_t>(H) * D * 2;
        float mx[2] = {0.0f, 0.0f}, inv[2];
        auto load = [&](int s, int k) {
            return *reinterpret_cast<const uint2*>(qb + min(s ? r1 : r0, W - 1) * ld + 32 * k);
        };
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint2 w = load(i / 8, i % 8);
            const float lo = fmax_nan(fabsf(lo16(w.x)), fabsf(hi16(w.x)));
            const float hi = fmax_nan(fabsf(lo16(w.y)), fabsf(hi16(w.y)));
            mx[i / 8] = fmax_nan(mx[i / 8], fmax_nan(lo, hi));
        }
        const float m0 = quad_max(mx[0]), m1 = quad_max(mx[1]);
        inv[0] = m0 > 0.0f ? __fdiv_rn(127.0f, m0) : 0.0f;
        inv[1] = m1 > 0.0f ? __fdiv_rn(127.0f, m1) : 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint2 w = load(i / 8, i % 8);
            qa[(i % 8) / 2][2 * (i % 2) + i / 8] = round4(lo16(w.x), hi16(w.x), lo16(w.y), hi16(w.y), inv[i / 8]);
        }
        sq0 = __fmul_rn(__fmul_rn(m0, LOG2E / 127.0f), scale);
        sq1 = __fmul_rn(__fmul_rn(m1, LOG2E / 127.0f), scale);
    }

    float o[8][2][4];
#pragma unroll
    for (int i = 0; i < 64; ++i) o[i / 8][(i / 4) % 2][i % 4] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    stage(0);
    commit();
    auto take = [&](int it) -> const uint4* {
        cp_wait<0>();
        __syncthreads();
        if (it + 1 < items) stage(it + 1);
        commit();
        return smem + (it & 1) * I8_SLOT;
    };

    auto step = [&](int t, auto masked) {
        constexpr bool MASK = decltype(masked)::value;
        const int kb = t * BN + 2 * qd;
        const uint4* ks = take(2 * t);
        const float* kf = reinterpret_cast<const float*>(ks + I8_CODES);
        float sc[8][4], tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < 8; n += 2) {
            int si[2][4] = {};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t b[4];
                ldmatrix4(b, ks + sw<64>(8 * (n + mt / 2) + lane % 8, 2 * k + mt % 2));
                mma_s8s8(si[0], qa[k], b[0], b[1]);
                mma_s8s8(si[1], qa[k], b[2], b[3]);
            }
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int c = 8 * (n + u);
                const float s0 = kf[c + 2 * qd], s1 = kf[c + 2 * qd + 1];
                float(&x)[4] = sc[n + u];
                x[0] = (!MASK || kb + c <= pos0) ? __fmul_rn(__fmul_rn(static_cast<float>(si[u][0]), s0), sq0) : -INFINITY;
                x[1] = (!MASK || kb + c + 1 <= pos0) ? __fmul_rn(__fmul_rn(static_cast<float>(si[u][1]), s1), sq0) : -INFINITY;
                x[2] = (!MASK || kb + c <= pos1) ? __fmul_rn(__fmul_rn(static_cast<float>(si[u][2]), s0), sq1) : -INFINITY;
                x[3] = (!MASK || kb + c + 1 <= pos1) ? __fmul_rn(__fmul_rn(static_cast<float>(si[u][3]), s1), sq1) : -INFINITY;
                tm0 = fmaxf(tm0, fmaxf(x[0], x[1]));
                tm1 = fmaxf(tm1, fmaxf(x[2], x[3]));
            }
        }
        const float qm0 = quad_fmax(tm0), qm1 = quad_fmax(tm1);
        const bool act0 = !MASK || qm0 != -INFINITY;
        const bool act1 = !MASK || qm1 != -INFINITY;
        const float n0 = act0 ? fmaxf(m0, qm0) : m0;
        const float n1 = act1 ? fmaxf(m1, qm1) : m1;
        const float a0 = act0 ? (m0 == -INFINITY ? 0.0f : ex2(__fsub_rn(m0, n0))) : 1.0f;
        const float a1 = act1 ? (m1 == -INFINITY ? 0.0f : ex2(__fsub_rn(m1, n1))) : 1.0f;
        m0 = n0;
        m1 = n1;

        const uint4* vs = take(2 * t + 1);
        const float* vf = reinterpret_cast<const float*>(vs + I8_CODES);
        float p0s = 0.0f, p1s = 0.0f;
        uint32_t b0 = 0u, b1 = 0u;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const float s0 = vf[8 * n + 2 * qd], s1 = vf[8 * n + 2 * qd + 1];
            const int kc_base = kb + 8 * n;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const bool act = e < 2 ? act0 : act1;
                const bool ok = !MASK || (act && kc_base + (e & 1) <= (e < 2 ? pos0 : pos1));
                const float p = ok ? ex2(__fsub_rn(sc[n][e], e < 2 ? n0 : n1)) : 0.0f;
                (e < 2 ? p0s : p1s) = __fadd_rn(e < 2 ? p0s : p1s, p);
                const float w = ok ? __fmul_rn(p, (e & 1) ? s1 : s0) : 0.0f;
                sc[n][e] = w;
                uint32_t& b = e < 2 ? b0 : b1;
                b = max(b, __float_as_uint(w));
            }
        }
        const float qs0 = quad_sum(p0s), qs1 = quad_sum(p1s);
        if (act0) l0 = __fmaf_rn(l0, a0, qs0);
        if (act1) l1 = __fmaf_rn(l1, a1, qs1);
        const float w0 = quad_umax(b0), w1 = quad_umax(b1);
        const float i0 = inv255(w0), i1 = inv255(w1);
        const float u0 = __fmul_rn(w0, 1.0f / 255.0f), u1 = __fmul_rn(w1, 1.0f / 255.0f);
        uint32_t pa[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float(&a)[4] = sc[4 * j + 2 * h];
                const float(&b)[4] = sc[4 * j + 2 * h + 1];
                pa[j][2 * h] = round4(a[0], a[1], b[0], b[1], i0);
                pa[j][2 * h + 1] = round4(a[2], a[3], b[2], b[3], i1);
            }
        if (__any_sync(0xffffffffu, a0 != 1.0f || a1 != 1.0f)) {
#pragma unroll
            for (int i = 0; i < 64; ++i) {
                float& v = o[i / 8][(i / 4) % 2][i % 4];
                v = __fmul_rn(v, i % 4 < 2 ? a0 : a1);
            }
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            int pv[2][4] = {};
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t b[4];
                ldmatrix4t(b, vs + sw<64>(8 * (4 * j + mt) + lane % 8, c));
                mma_u8s8(pv[0], pa[j], prmt(b[0], b[1], 0x6420u), prmt(b[2], b[3], 0x6420u));
                mma_u8s8(pv[1], pa[j], prmt(b[0], b[1], 0x7531u), prmt(b[2], b[3], 0x7531u));
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const bool act = i % 4 < 2 ? act0 : act1;
                if (!MASK || act)
                    o[c][i / 4][i % 4] =
                        __fmaf_rn(static_cast<float>(pv[i / 4][i % 4]), i % 4 < 2 ? u0 : u1, o[c][i / 4][i % 4]);
            }
        }
    };

    const int whole = min(tiles, (p0 + 1) / BN);
    int t = 0;
    for (; t < whole; ++t) step(t, std::false_type{});
    for (; t < tiles; ++t) step(t, std::true_type{});

    wht128_out(o, qd);
    const float d0 = __fmul_rn(tdiv(1.0f, l0), WHT_SCALE), d1 = __fmul_rn(tdiv(1.0f, l1), WHT_SCALE);
#pragma unroll
    for (int c = 0; c < 8; ++c)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = r ? r1 : r0, d = head * D + 16 * c + 4 * qd;
            const float f = r ? d1 : d0;
            if (row >= W) continue;
            const float y0 = __fmul_rn(o[c][0][2 * r], f), y1 = __fmul_rn(o[c][1][2 * r], f);
            const float y2 = __fmul_rn(o[c][0][2 * r + 1], f), y3 = __fmul_rn(o[c][1][2 * r + 1], f);
            *reinterpret_cast<uint2*>(out_seg + static_cast<int64_t>(row) * H * D + d) =
                make_uint2(pack(y0, y1), pack(y2, y3));
        }
    tf_common::pdl_launch();
}

}  // namespace tf_mg_kv8

#include "muse_glimmer_kv8_tree.cuh"
