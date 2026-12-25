// Batched decode/verify chain and exact logical-tile tree GQA over paged fp8_wht KV caches (sm_89+).
#pragma once

#include "muse_glimmer_kv8_fp8.cuh"
#include "muse_glimmer_kv8_segs.cuh"

namespace tf_mg_kv8 {

constexpr int FP8_DEC_CODES = 512;  // 64 keys * 128 bytes / 16 B = 512 uint4 (8192 bytes)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890

// Multi-stream decode/verify GQA on FP8 E4M3 MMA (1..16 chain rows/segment), bit-exact vs 1-row plain decode.
__device__ __forceinline__ void gqa_segs_fp8_wht(const GqaSegsI8& sg, const __nv_bfloat16* __restrict__ q,
                                                 const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                                                 __nv_bfloat16* __restrict__ out, int H, int HK, int G, float scale,
                                                 long long PS) {
    using namespace tf_prefill_attention;
    constexpr int WARPS = 4, THREADS = 32 * WARPS;
    constexpr float LOG2_PS = 8.0f;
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
        uint4* dst = smem + (item & 1) * FP8_DEC_CODES;
#pragma unroll
        for (int j = 0; j < FP8_DEC_CODES / THREADS; ++j) {
            const int i = threadIdx.x + j * THREADS, r = i / 8, u = i % 8;
            cp16z(dst + sw<64>(r, u), codes + (static_cast<int64_t>(into + r) * HK + hk) * D + u * 16,
                  key0 + r < limit);
        }
    };

    const int r0 = g, r1 = g + 8;
    const int pos0 = p0 + r0, pos1 = p0 + r1;
    const __nv_bfloat16* q_seg = q + static_cast<int64_t>(row_base) * H * D;
    __nv_bfloat16* out_seg = out + static_cast<int64_t>(row_base) * H * D;

    uint32_t qa[4][4];
    {
        const char* qb = reinterpret_cast<const char*>(q_seg + static_cast<int64_t>(head) * D + 4 * qd);
        const int64_t ld = static_cast<int64_t>(H) * D * 2;
        const int rows2[2] = {min(r0, W - 1), min(r1, W - 1)};
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint2 w = *reinterpret_cast<const uint2*>(qb + rows2[i >> 3] * ld + 32 * (i & 7));
            qa[(i & 7) >> 1][2 * (i & 1) + (i >> 3)] = pack_e4m3_4_nan_safe(lo16(w.x), hi16(w.x), lo16(w.y), hi16(w.y));
        }
    }

    const float sq = __fmul_rn(scale, LOG2E);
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
        return smem + (it & 1) * FP8_DEC_CODES;
    };

    auto step = [&](int t, auto masked) {
        constexpr bool MASK = decltype(masked)::value;
        const int kb = t * BN + 2 * qd;
        const uint4* ks = take(2 * t);
        float sc[8][4], tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < 8; n += 2) {
            float sf[2][4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t b[4];
                ldmatrix4(b, ks + sw<64>(8 * (n + mt / 2) + lane % 8, 2 * k + mt % 2));
                if (k == 0) {
                    mma_e4m3_0(sf[0], qa[0], b[0], b[1]);
                    mma_e4m3_0(sf[1], qa[0], b[2], b[3]);
                } else {
                    mma_e4m3(sf[0], qa[k], b[0], b[1]);
                    mma_e4m3(sf[1], qa[k], b[2], b[3]);
                }
            }
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int c = 8 * (n + u);
                float(&x)[4] = sc[n + u];
                x[0] = (!MASK || kb + c <= pos0) ? sf[u][0] : -INFINITY;
                x[1] = (!MASK || kb + c + 1 <= pos0) ? sf[u][1] : -INFINITY;
                x[2] = (!MASK || kb + c <= pos1) ? sf[u][2] : -INFINITY;
                x[3] = (!MASK || kb + c + 1 <= pos1) ? sf[u][3] : -INFINITY;
                tm0 = fmaxf(tm0, fmaxf(x[0], x[1]));
                tm1 = fmaxf(tm1, fmaxf(x[2], x[3]));
            }
        }
        const float raw0 = quad_fmax(tm0), raw1 = quad_fmax(tm1);
        const bool act0 = !MASK || raw0 != -INFINITY;
        const bool act1 = !MASK || raw1 != -INFINITY;
        const float qm0 = act0 ? __fmul_rn(raw0, sq) : -INFINITY;
        const float qm1 = act1 ? __fmul_rn(raw1, sq) : -INFINITY;
        const float n0 = act0 ? fmaxf(m0, qm0) : m0;
        const float n1 = act1 ? fmaxf(m1, qm1) : m1;
        const float a0 = act0 ? (m0 == -INFINITY ? 0.0f : ex2(__fsub_rn(m0, n0))) : 1.0f;
        const float a1 = act1 ? (m1 == -INFINITY ? 0.0f : ex2(__fsub_rn(m1, n1))) : 1.0f;
        const float c0 = __fsub_rn(LOG2_PS, n0), c1 = __fsub_rn(LOG2_PS, n1);
        m0 = n0;
        m1 = n1;

        const uint4* vs = take(2 * t + 1);
        float p0s = 0.0f, p1s = 0.0f;
        uint32_t pa[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int nA = 4 * j + 2 * h, nB = nA + 1;
                const int kA = kb + 8 * nA, kB = kb + 8 * nB;
                const float a00 = (!MASK || (act0 && kA <= pos0)) ? ex2(__fmaf_rn(sc[nA][0], sq, c0)) : 0.0f;
                const float a01 = (!MASK || (act0 && kA + 1 <= pos0)) ? ex2(__fmaf_rn(sc[nA][1], sq, c0)) : 0.0f;
                const float a10 = (!MASK || (act1 && kA <= pos1)) ? ex2(__fmaf_rn(sc[nA][2], sq, c1)) : 0.0f;
                const float a11 = (!MASK || (act1 && kA + 1 <= pos1)) ? ex2(__fmaf_rn(sc[nA][3], sq, c1)) : 0.0f;
                const float b00 = (!MASK || (act0 && kB <= pos0)) ? ex2(__fmaf_rn(sc[nB][0], sq, c0)) : 0.0f;
                const float b01 = (!MASK || (act0 && kB + 1 <= pos0)) ? ex2(__fmaf_rn(sc[nB][1], sq, c0)) : 0.0f;
                const float b10 = (!MASK || (act1 && kB <= pos1)) ? ex2(__fmaf_rn(sc[nB][2], sq, c1)) : 0.0f;
                const float b11 = (!MASK || (act1 && kB + 1 <= pos1)) ? ex2(__fmaf_rn(sc[nB][3], sq, c1)) : 0.0f;
                p0s = __fadd_rn(p0s, __fadd_rn(__fadd_rn(a00, a01), __fadd_rn(b00, b01)));
                p1s = __fadd_rn(p1s, __fadd_rn(__fadd_rn(a10, a11), __fadd_rn(b10, b11)));
                pa[j][2 * h] = pack_e4m3_4(a00, a01, b00, b01);
                pa[j][2 * h + 1] = pack_e4m3_4(a10, a11, b10, b11);
            }
        }
        const float qs0 = quad_sum(p0s), qs1 = quad_sum(p1s);
        if (act0) l0 = __fmaf_rn(l0, a0, qs0);
        if (act1) l1 = __fmaf_rn(l1, a1, qs1);
        if (__any_sync(0xffffffffu, a0 != 1.0f || a1 != 1.0f)) {
#pragma unroll
            for (int i = 0; i < 64; ++i) {
                float& v = o[i / 8][(i / 4) % 2][i % 4];
                v = __fmul_rn(v, i % 4 < 2 ? a0 : a1);
            }
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t b[4];
                ldmatrix4t(b, vs + sw<64>(8 * (4 * j + mt) + lane % 8, c));
                mma_e4m3(o[c][0], pa[j], prmt(b[0], b[1], 0x6420u), prmt(b[2], b[3], 0x6420u));
                mma_e4m3(o[c][1], pa[j], prmt(b[0], b[1], 0x7531u), prmt(b[2], b[3], 0x7531u));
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
}

// Exact logical-tile tree verify GQA on FP8 E4M3 MMA: 100% bit-identical to 1-row plain decode for every tree and p0.
__device__ __forceinline__ void gqa_tree_segs_fp8_wht(const GqaSegsI8& sg, const __nv_bfloat16* __restrict__ q,
                                                      const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                                                      const uint16_t* __restrict__ anc_mask,
                                                      __nv_bfloat16* __restrict__ out, int H, int HK, int G,
                                                      float scale, long long PS) {
    using namespace tf_prefill_attention;
    constexpr int WARPS = 4, THREADS = 32 * WARPS;
    constexpr float LOG2_PS = 8.0f;
    extern __shared__ uint4 smem[];
    // Slot 0 [0..8192): ks0 / vs0. Slot 1 [8192..16384): vs (prefix) or ks1/vs1 rows 0..15 [8192..10240) + scratch.
    // Slot 2 [16384..24576): vs_leaf (assembled logical V tile for each tree leaf). Total: 24576 B <= pattn_smem.
    float (*tbuf)[16][16] = reinterpret_cast<float (*)[16][16]>(reinterpret_cast<char*>(smem) + 10240);
    int8_t (*leaf_lut)[16] = reinterpret_cast<int8_t (*)[16]>(reinterpret_cast<char*>(smem) + 14336);
    int8_t* row_owner = reinterpret_cast<int8_t*>(reinterpret_cast<char*>(smem) + 14592);
    int8_t* row_len = reinterpret_cast<int8_t*>(reinterpret_cast<char*>(smem) + 14608);
    int* n_leaves_s = reinterpret_cast<int*>(reinterpret_cast<char*>(smem) + 14624);
    uint4* vs_leaf = smem + 2 * FP8_DEC_CODES;

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, qd = lane % 4, mt = lane / 8;
    const int flat = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
    const int hy = flat % static_cast<int>(gridDim.y), seg = flat / static_cast<int>(gridDim.y);
    const int groups = G / WARPS;
    const int hk = hy / groups, head = hk * G + (hy % groups) * WARPS + warp;
    const int row_base = sg.ROW0[seg], W = sg.ROWS[seg];
    if (W <= 0) return;
    const int p0 = sg.META[seg][0];
    const int* PT = sg.PT[seg];
    const int limit = p0 + W;
    const int whole = p0 / BN;
    const int rem = p0 - whole * BN;
    const bool has_t1 = (rem + W) > BN;

    auto stage_tile = [&](int tile, int is_v, int slot_idx, auto rows16_only) {
        constexpr bool R16 = decltype(rows16_only)::value;
        constexpr int NCODES = R16 ? (16 * 8) : FP8_DEC_CODES;
        const int key0 = tile * BN, into = key0 % PAGE;
        const int64_t page = (PT ? static_cast<int64_t>(PT[key0 / PAGE]) : static_cast<int64_t>(key0 / PAGE)) * PS;
        const char* codes = reinterpret_cast<const char*>(is_v ? vc : kc) + page;
        uint4* dst = smem + slot_idx * FP8_DEC_CODES;
#pragma unroll
        for (int j = 0; j < NCODES / THREADS; ++j) {
            const int i = threadIdx.x + j * THREADS, r = i / 8, u = i % 8;
            cp16z(dst + sw<64>(r, u), codes + (static_cast<int64_t>(into + r) * HK + hk) * D + u * 16,
                  key0 + r < limit);
        }
    };

    const int r0 = g, r1 = g + 8;
    const __nv_bfloat16* q_seg = q + static_cast<int64_t>(row_base) * H * D;
    __nv_bfloat16* out_seg = out + static_cast<int64_t>(row_base) * H * D;

    uint32_t qa[4][4];
    {
        const char* qb = reinterpret_cast<const char*>(q_seg + static_cast<int64_t>(head) * D + 4 * qd);
        const int64_t ld = static_cast<int64_t>(H) * D * 2;
        const int rows2[2] = {min(r0, W - 1), min(r1, W - 1)};
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint2 w = *reinterpret_cast<const uint2*>(qb + rows2[i >> 3] * ld + 32 * (i & 7));
            qa[(i & 7) >> 1][2 * (i & 1) + (i >> 3)] = pack_e4m3_4_nan_safe(lo16(w.x), hi16(w.x), lo16(w.y), hi16(w.y));
        }
    }

    const float sq = __fmul_rn(scale, LOG2E);
    float o[8][2][4];
#pragma unroll
    for (int i = 0; i < 64; ++i) o[i / 8][(i / 4) % 2][i % 4] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    // 1. Whole prefix tiles [0 .. whole - 1]: bit-identical to 1-row plain decode.
    bool prefetched_k = false;
    if (whole > 0) {
        stage_tile(0, 0, 0, std::false_type{});
        commit();
        for (int t = 0; t < whole; ++t) {
            cp_wait<0>();
            __syncthreads();
            stage_tile(t, 1, 1, std::false_type{});
            commit();
            const uint4* ks = smem;
            float sc[8][4], tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
            for (int n = 0; n < 8; n += 2) {
                float sf[2][4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint32_t b[4];
                    ldmatrix4(b, ks + sw<64>(8 * (n + mt / 2) + lane % 8, 2 * k + mt % 2));
                    if (k == 0) {
                        mma_e4m3_0(sf[0], qa[0], b[0], b[1]);
                        mma_e4m3_0(sf[1], qa[0], b[2], b[3]);
                    } else {
                        mma_e4m3(sf[0], qa[k], b[0], b[1]);
                        mma_e4m3(sf[1], qa[k], b[2], b[3]);
                    }
                }
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    sc[n + u][0] = sf[u][0];
                    sc[n + u][1] = sf[u][1];
                    sc[n + u][2] = sf[u][2];
                    sc[n + u][3] = sf[u][3];
                    tm0 = fmaxf(tm0, fmaxf(sf[u][0], sf[u][1]));
                    tm1 = fmaxf(tm1, fmaxf(sf[u][2], sf[u][3]));
                }
            }
            const float qm0 = __fmul_rn(quad_fmax(tm0), sq);
            const float qm1 = __fmul_rn(quad_fmax(tm1), sq);
            const float n0 = fmaxf(m0, qm0), n1 = fmaxf(m1, qm1);
            const float a0 = m0 == -INFINITY ? 0.0f : ex2(__fsub_rn(m0, n0));
            const float a1 = m1 == -INFINITY ? 0.0f : ex2(__fsub_rn(m1, n1));
            const float c0 = __fsub_rn(LOG2_PS, n0), c1 = __fsub_rn(LOG2_PS, n1);
            m0 = n0;
            m1 = n1;

            cp_wait<0>();
            __syncthreads();
            if (t + 1 < whole) {
                stage_tile(t + 1, 0, 0, std::false_type{});
            } else {
                stage_tile(whole, 0, 0, std::false_type{});
                prefetched_k = true;
            }
            commit();
            const uint4* vs = smem + FP8_DEC_CODES;
            float p0s = 0.0f, p1s = 0.0f;
            uint32_t pa[2][4];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int nA = 4 * j + 2 * h, nB = nA + 1;
                    const float a00 = ex2(__fmaf_rn(sc[nA][0], sq, c0));
                    const float a01 = ex2(__fmaf_rn(sc[nA][1], sq, c0));
                    const float a10 = ex2(__fmaf_rn(sc[nA][2], sq, c1));
                    const float a11 = ex2(__fmaf_rn(sc[nA][3], sq, c1));
                    const float b00 = ex2(__fmaf_rn(sc[nB][0], sq, c0));
                    const float b01 = ex2(__fmaf_rn(sc[nB][1], sq, c0));
                    const float b10 = ex2(__fmaf_rn(sc[nB][2], sq, c1));
                    const float b11 = ex2(__fmaf_rn(sc[nB][3], sq, c1));
                    p0s = __fadd_rn(p0s, __fadd_rn(__fadd_rn(a00, a01), __fadd_rn(b00, b01)));
                    p1s = __fadd_rn(p1s, __fadd_rn(__fadd_rn(a10, a11), __fadd_rn(b10, b11)));
                    pa[j][2 * h] = pack_e4m3_4(a00, a01, b00, b01);
                    pa[j][2 * h + 1] = pack_e4m3_4(a10, a11, b10, b11);
                }
            }
            l0 = __fmaf_rn(l0, a0, quad_sum(p0s));
            l1 = __fmaf_rn(l1, a1, quad_sum(p1s));
            if (__any_sync(0xffffffffu, a0 != 1.0f || a1 != 1.0f)) {
#pragma unroll
                for (int i = 0; i < 64; ++i) {
                    float& v = o[i / 8][(i / 4) % 2][i % 4];
                    v = __fmul_rn(v, i % 4 < 2 ? a0 : a1);
                }
            }
#pragma unroll
            for (int c = 0; c < 8; ++c) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint32_t b[4];
                    ldmatrix4t(b, vs + sw<64>(8 * (4 * j + mt) + lane % 8, c));
                    mma_e4m3(o[c][0], pa[j], prmt(b[0], b[1], 0x6420u), prmt(b[2], b[3], 0x6420u));
                    mma_e4m3(o[c][1], pa[j], prmt(b[0], b[1], 0x7531u), prmt(b[2], b[3], 0x7531u));
                }
            }
        }
    }

    // 2. Tail Q*K scores on physical tile `whole` (and `whole + 1` rows 0..15 if rem + W > 64).
    if (!prefetched_k) stage_tile(whole, 0, 0, std::false_type{});
    if (has_t1) {
        if (prefetched_k) __syncthreads();
        stage_tile(whole + 1, 0, 1, std::true_type{});
    }
    if (!prefetched_k || has_t1) commit();
    cp_wait<0>();
    __syncthreads();

    float sc_pre[8][4];
    {
        const uint4* ks = smem;
#pragma unroll
        for (int n = 0; n < 8; n += 2) {
            float sf[2][4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t b[4];
                ldmatrix4(b, ks + sw<64>(8 * (n + mt / 2) + lane % 8, 2 * k + mt % 2));
                if (k == 0) {
                    mma_e4m3_0(sf[0], qa[0], b[0], b[1]);
                    mma_e4m3_0(sf[1], qa[0], b[2], b[3]);
                } else {
                    mma_e4m3(sf[0], qa[k], b[0], b[1]);
                    mma_e4m3(sf[1], qa[k], b[2], b[3]);
                }
            }
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                sc_pre[n + u][0] = sf[u][0];
                sc_pre[n + u][1] = sf[u][1];
                sc_pre[n + u][2] = sf[u][2];
                sc_pre[n + u][3] = sf[u][3];
                const int c0 = 8 * (n + u) + 2 * qd, c1 = c0 + 1;
                if (c0 >= rem && c0 - rem < W) {
                    tbuf[warp][r0][c0 - rem] = sf[u][0];
                    tbuf[warp][r1][c0 - rem] = sf[u][2];
                }
                if (c1 >= rem && c1 - rem < W) {
                    tbuf[warp][r0][c1 - rem] = sf[u][1];
                    tbuf[warp][r1][c1 - rem] = sf[u][3];
                }
            }
        }
    }
    if (has_t1) {
        const uint4* ks = smem + FP8_DEC_CODES;
        float sf[2][4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t b[4];
            ldmatrix4(b, ks + sw<64>(8 * (mt / 2) + lane % 8, 2 * k + mt % 2));
            if (k == 0) {
                mma_e4m3_0(sf[0], qa[0], b[0], b[1]);
                mma_e4m3_0(sf[1], qa[0], b[2], b[3]);
            } else {
                mma_e4m3(sf[0], qa[k], b[0], b[1]);
                mma_e4m3(sf[1], qa[k], b[2], b[3]);
            }
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int k0 = BN + 8 * u + 2 * qd - rem, k1 = k0 + 1;
            if (k0 >= 0 && k0 < W) {
                tbuf[warp][r0][k0] = sf[u][0];
                tbuf[warp][r1][k0] = sf[u][2];
            }
            if (k1 >= 0 && k1 < W) {
                tbuf[warp][r0][k1] = sf[u][1];
                tbuf[warp][r1][k1] = sf[u][3];
            }
        }
    }
    __syncthreads();

    // 3. Stage tail V into slot 0 (and slot 1 rows 0..15 if has_t1) and partition tree rows into leaf paths.
    stage_tile(whole, 1, 0, std::false_type{});
    if (has_t1) stage_tile(whole + 1, 1, 1, std::true_type{});
    commit();
    if (threadIdx.x == 0) {
        uint32_t masks[16];
        const uint32_t wmask = (W >= 16) ? 0xffffu : ((1u << W) - 1u);
        for (int r = 0; r < W; ++r)
            masks[r] = (anc_mask ? static_cast<uint32_t>(anc_mask[row_base + r]) : ((1u << (r + 1)) - 1u)) & wmask;
        int nl = 0;
        uint8_t lnodes[16];
        for (int r = 0; r < W; ++r) {
            bool is_leaf = true;
            for (int q_i = 0; q_i < W; ++q_i) {
                if (q_i != r && (masks[r] & masks[q_i]) == masks[r]) {
                    is_leaf = false;
                    break;
                }
            }
            if (is_leaf) lnodes[nl++] = static_cast<uint8_t>(r);
        }
        *n_leaves_s = nl;
        for (int li = 0; li < nl; ++li) {
            uint32_t m = masks[lnodes[li]];
            for (int d = 0; d < 16; ++d) {
                if (m) {
                    leaf_lut[li][d] = static_cast<int8_t>(__ffs(static_cast<int>(m)) - 1);
                    m &= (m - 1u);
                } else {
                    leaf_lut[li][d] = -1;
                }
            }
        }
        for (int r = 0; r < 16; ++r) {
            int8_t owner = -1, rlen = 0;
            if (r < W) {
                rlen = static_cast<int8_t>(__popc(masks[r]));
                for (int li = 0; li < nl; ++li) {
                    if ((masks[r] & masks[lnodes[li]]) == masks[r]) {
                        owner = static_cast<int8_t>(li);
                        break;
                    }
                }
            }
            row_owner[r] = owner;
            row_len[r] = rlen;
        }
    }
    cp_wait<0>();
    __syncthreads();

    const uint4* vs0 = smem;
    const uint4* vs1 = smem + FP8_DEC_CODES;
    const int n_leaves = *n_leaves_s;
    const int n_lt = has_t1 ? 2 : 1;
    const int lim0 = rem + static_cast<int>(row_len[r0]);
    const int lim1 = rem + static_cast<int>(row_len[r1]);

    // 4. Per-leaf logical V assembly in SMEM slot 2: exact same MMA accumulation order as 1-row plain decode.
#pragma unroll 1
    for (int li = 0; li < n_leaves; ++li) {
        const bool own0 = static_cast<int>(row_owner[r0]) == li;
        const bool own1 = static_cast<int>(row_owner[r1]) == li;
#pragma unroll 1
        for (int lt = 0; lt < n_lt; ++lt) {
#pragma unroll
            for (int j = 0; j < FP8_DEC_CODES / THREADS; ++j) {
                const int i = threadIdx.x + j * THREADS, r_key = i / 8, u = i % 8;
                const int col = lt * BN + r_key;
                uint4 val = make_uint4(0u, 0u, 0u, 0u);
                if (col < rem) {
                    val = vs0[sw<64>(col, u)];
                } else {
                    const int d = col - rem;
                    const int pk = (d < 16) ? static_cast<int>(leaf_lut[li][d]) : -1;
                    if (pk >= 0) {
                        const int pc = rem + pk;
                        val = (pc < BN) ? vs0[sw<64>(pc, u)] : vs1[sw<64>(pc - BN, u)];
                    }
                }
                vs_leaf[sw<64>(r_key, u)] = val;
            }
            __syncthreads();

            auto score_of = [&](int n, int e, bool own, int lim, int row) -> float {
                if (!own) return -INFINITY;
                const int col = lt * BN + 8 * n + 2 * qd + (e & 1);
                if (col >= lim) return -INFINITY;
                if (col < rem) return sc_pre[n][e];
                const int pk = static_cast<int>(leaf_lut[li][col - rem]);
                return pk >= 0 ? tbuf[warp][row][pk] : -INFINITY;
            };

            float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                tm0 = fmaxf(tm0, fmaxf(score_of(n, 0, own0, lim0, r0), score_of(n, 1, own0, lim0, r0)));
                tm1 = fmaxf(tm1, fmaxf(score_of(n, 2, own1, lim1, r1), score_of(n, 3, own1, lim1, r1)));
            }
            const float raw0 = quad_fmax(tm0), raw1 = quad_fmax(tm1);
            const bool act0 = own0 && (raw0 != -INFINITY);
            const bool act1 = own1 && (raw1 != -INFINITY);
            const float qm0 = act0 ? __fmul_rn(raw0, sq) : -INFINITY;
            const float qm1 = act1 ? __fmul_rn(raw1, sq) : -INFINITY;
            const float n0 = act0 ? fmaxf(m0, qm0) : m0;
            const float n1 = act1 ? fmaxf(m1, qm1) : m1;
            const float a0 = act0 ? (m0 == -INFINITY ? 0.0f : ex2(__fsub_rn(m0, n0))) : 1.0f;
            const float a1 = act1 ? (m1 == -INFINITY ? 0.0f : ex2(__fsub_rn(m1, n1))) : 1.0f;
            const float c0 = __fsub_rn(LOG2_PS, n0), c1 = __fsub_rn(LOG2_PS, n1);
            if (act0) m0 = n0;
            if (act1) m1 = n1;

            float p0s = 0.0f, p1s = 0.0f;
            uint32_t pa[2][4];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int nA = 4 * j + 2 * h, nB = nA + 1;
                    const float sA0 = score_of(nA, 0, act0, lim0, r0), sA1 = score_of(nA, 1, act0, lim0, r0);
                    const float sA2 = score_of(nA, 2, act1, lim1, r1), sA3 = score_of(nA, 3, act1, lim1, r1);
                    const float sB0 = score_of(nB, 0, act0, lim0, r0), sB1 = score_of(nB, 1, act0, lim0, r0);
                    const float sB2 = score_of(nB, 2, act1, lim1, r1), sB3 = score_of(nB, 3, act1, lim1, r1);
                    const float a00 = (sA0 != -INFINITY) ? ex2(__fmaf_rn(sA0, sq, c0)) : 0.0f;
                    const float a01 = (sA1 != -INFINITY) ? ex2(__fmaf_rn(sA1, sq, c0)) : 0.0f;
                    const float a10 = (sA2 != -INFINITY) ? ex2(__fmaf_rn(sA2, sq, c1)) : 0.0f;
                    const float a11 = (sA3 != -INFINITY) ? ex2(__fmaf_rn(sA3, sq, c1)) : 0.0f;
                    const float b00 = (sB0 != -INFINITY) ? ex2(__fmaf_rn(sB0, sq, c0)) : 0.0f;
                    const float b01 = (sB1 != -INFINITY) ? ex2(__fmaf_rn(sB1, sq, c0)) : 0.0f;
                    const float b10 = (sB2 != -INFINITY) ? ex2(__fmaf_rn(sB2, sq, c1)) : 0.0f;
                    const float b11 = (sB3 != -INFINITY) ? ex2(__fmaf_rn(sB3, sq, c1)) : 0.0f;
                    p0s = __fadd_rn(p0s, __fadd_rn(__fadd_rn(a00, a01), __fadd_rn(b00, b01)));
                    p1s = __fadd_rn(p1s, __fadd_rn(__fadd_rn(a10, a11), __fadd_rn(b10, b11)));
                    pa[j][2 * h] = pack_e4m3_4(a00, a01, b00, b01);
                    pa[j][2 * h + 1] = pack_e4m3_4(a10, a11, b10, b11);
                }
            }
            const float qs0 = quad_sum(p0s), qs1 = quad_sum(p1s);
            if (act0) l0 = __fmaf_rn(l0, a0, qs0);
            if (act1) l1 = __fmaf_rn(l1, a1, qs1);
            if (__any_sync(0xffffffffu, a0 != 1.0f || a1 != 1.0f)) {
#pragma unroll
                for (int i = 0; i < 64; ++i) {
                    float& v = o[i / 8][(i / 4) % 2][i % 4];
                    v = __fmul_rn(v, i % 4 < 2 ? a0 : a1);
                }
            }
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                float tmp0[4] = {o[c][0][0], o[c][0][1], o[c][0][2], o[c][0][3]};
                float tmp1[4] = {o[c][1][0], o[c][1][1], o[c][1][2], o[c][1][3]};
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint32_t b[4];
                    ldmatrix4t(b, vs_leaf + sw<64>(8 * (4 * j + mt) + lane % 8, c));
                    mma_e4m3(tmp0, pa[j], prmt(b[0], b[1], 0x6420u), prmt(b[2], b[3], 0x6420u));
                    mma_e4m3(tmp1, pa[j], prmt(b[0], b[1], 0x7531u), prmt(b[2], b[3], 0x7531u));
                }
                if (act0) {
                    o[c][0][0] = tmp0[0];
                    o[c][0][1] = tmp0[1];
                    o[c][1][0] = tmp1[0];
                    o[c][1][1] = tmp1[1];
                }
                if (act1) {
                    o[c][0][2] = tmp0[2];
                    o[c][0][3] = tmp0[3];
                    o[c][1][2] = tmp1[2];
                    o[c][1][3] = tmp1[3];
                }
            }
            __syncthreads();
        }
    }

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
}

#endif  // __CUDA_ARCH__ >= 890

}  // namespace tf_mg_kv8
