// Exact logical-tile tree verify GQA attention over paged i8_wht KV caches (100% bit-identical to 1-row plain decode).
#pragma once

namespace tf_mg_kv8 {

// Exact logical-tile tree verify GQA on INT8 MMA: 100% bit-identical to 1-row plain decode for every tree and p0.
__device__ __forceinline__ void gqa_tree_segs_i8_wht(const GqaSegsI8& sg, const __nv_bfloat16* __restrict__ q,
                                                     const int8_t* __restrict__ kc, const int8_t* __restrict__ vc,
                                                     const float* __restrict__ ks_ptr, const float* __restrict__ vs_ptr,
                                                     const uint16_t* __restrict__ anc_mask,
                                                     __nv_bfloat16* __restrict__ out, int H, int HK, int G, float scale,
                                                     long long PS) {
    using namespace tf_prefill_attention;
    constexpr int WARPS = 4, THREADS = 32 * WARPS;
    extern __shared__ uint4 smem[];
    // Tail scratch overlaid in slot 1 [10496..16640); static SMEM holds Q codes + quad scales/softmax + CTA meta.
    float (*tbuf)[16][16] = reinterpret_cast<float (*)[16][16]>(reinterpret_cast<char*>(smem) + 10496);
    uint8_t (*tu)[16][16] = reinterpret_cast<uint8_t (*)[16][16]>(reinterpret_cast<char*>(smem) + 14592);
    int8_t (*pklut)[16][16] = reinterpret_cast<int8_t (*)[16][16]>(reinterpret_cast<char*>(smem) + 15616);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, qd = lane % 4, mt = lane / 8;
    const int flat = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
    const int hy = flat % static_cast<int>(gridDim.y), seg = flat / static_cast<int>(gridDim.y);
    const int hk = hy / (G / WARPS);
    const int W0 = sg.ROWS[seg];
    if (W0 <= 0) return;
    const int p0 = sg.META[seg][0], limit = p0 + W0, whole = p0 / BN;
    __shared__ __align__(16) uint4 qa_s[4][THREADS];
    __shared__ float qml_s[WARPS][8][6];
    __shared__ const int* pt_s;
    __shared__ int meta_s[4];
    if (threadIdx.x == 0) {
        pt_s = sg.PT[seg];
        meta_s[0] = W0;
        meta_s[1] = p0 - whole * BN;
        meta_s[2] = sg.ROW0[seg];
        meta_s[3] = ((p0 - whole * BN) + W0) > BN ? 1 : 0;
    }

    auto stage_tile = [&](int tile, int is_v, int slot_idx, auto rows16_only) {
        constexpr bool R16 = decltype(rows16_only)::value;
        constexpr int NCODES = R16 ? (16 * 8) : I8_CODES, NSCALE = R16 ? 16 : BN;
        const int key0 = tile * BN, into = key0 % PAGE;
        const int* pt = pt_s;
        const int64_t page = (pt ? static_cast<int64_t>(pt[key0 / PAGE]) : static_cast<int64_t>(key0 / PAGE)) * PS;
        const char* codes = reinterpret_cast<const char*>(is_v ? vc : kc) + page;
        uint4* dst = smem + slot_idx * I8_SLOT;
#pragma unroll 1
        for (int j = 0; j < NCODES / THREADS; ++j) {
            const int i = threadIdx.x + j * THREADS, r = i / 8, u = i % 8;
            cp16z(dst + sw<64>(r, u), codes + (static_cast<int64_t>(into + r) * HK + hk) * D + u * 16,
                  key0 + r < limit);
        }
        if (threadIdx.x < NSCALE) {
            const char* scales = reinterpret_cast<const char*>(is_v ? vs_ptr : ks_ptr) + page;
            cp4z(reinterpret_cast<float*>(dst + I8_CODES) + threadIdx.x,
                 scales + (static_cast<int64_t>(into + threadIdx.x) * HK + hk) * 4,
                 key0 + static_cast<int>(threadIdx.x) < limit);
        }
    };

    const int r0 = g, r1 = g + 8;
    tf_common::pdl_wait_ptrs(q, kc, vc, ks_ptr, vs_ptr);
    {
        const int head_q = hk * G + (hy % (G / WARPS)) * WARPS + warp;
        const char* qb = reinterpret_cast<const char*>(q + (static_cast<int64_t>(sg.ROW0[seg]) * H + head_q) * D + 4 * qd);
        const int64_t ld = static_cast<int64_t>(H) * D * 2;
        float mx[2] = {0.0f, 0.0f}, inv[2];
        auto load = [&](int s, int k) {
            return *reinterpret_cast<const uint2*>(qb + min(s ? r1 : r0, W0 - 1) * ld + 32 * k);
        };
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint2 w = load(i / 8, i % 8);
            const float lo = fmax_nan(fabsf(lo16(w.x)), fabsf(hi16(w.x)));
            const float hi = fmax_nan(fabsf(lo16(w.y)), fabsf(hi16(w.y)));
            mx[i / 8] = fmax_nan(mx[i / 8], fmax_nan(lo, hi));
        }
        const float m0_q = quad_max(mx[0]), m1_q = quad_max(mx[1]);
        inv[0] = m0_q > 0.0f ? __fdiv_rn(127.0f, m0_q) : 0.0f;
        inv[1] = m1_q > 0.0f ? __fdiv_rn(127.0f, m1_q) : 0.0f;
        uint32_t qa[4][4];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint2 w = load(i / 8, i % 8);
            qa[(i % 8) / 2][2 * (i % 2) + i / 8] = round4(lo16(w.x), hi16(w.x), lo16(w.y), hi16(w.y), inv[i / 8]);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) qa_s[k][threadIdx.x] = make_uint4(qa[k][0], qa[k][1], qa[k][2], qa[k][3]);
        if (qd == 0) {
            qml_s[warp][g][0] = __fmul_rn(__fmul_rn(m0_q, LOG2E / 127.0f), scale);
            qml_s[warp][g][1] = __fmul_rn(__fmul_rn(m1_q, LOG2E / 127.0f), scale);
            qml_s[warp][g][2] = -INFINITY;
            qml_s[warp][g][3] = -INFINITY;
            qml_s[warp][g][4] = 0.0f;
            qml_s[warp][g][5] = 0.0f;
        }
    }
    __syncthreads();

    float o[8][2][4];
#pragma unroll
    for (int i = 0; i < 64; ++i) o[i / 8][(i / 4) % 2][i % 4] = 0.0f;
    auto scale_o = [&](float a0, float a1) {
        if (__any_sync(0xffffffffu, a0 != 1.0f || a1 != 1.0f)) {
#pragma unroll
            for (int i = 0; i < 64; ++i) {
                float& v = o[i / 8][(i / 4) % 2][i % 4];
                v = __fmul_rn(v, i % 4 < 2 ? a0 : a1);
            }
        }
    };

    auto qk_tile = [&](const uint4* ks, int (&si)[8][4]) {
        int lx = lane & 7;
        asm volatile("" : "+r"(lx));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4 qv = qa_s[k][threadIdx.x];
            const uint32_t qk[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
            for (int n = 0; n < 8; n += 2) {
                uint32_t b[4];
                ldmatrix4(b, ks + sw<64>(8 * (n + mt / 2) + lx, 2 * k + mt % 2));
                mma_s8s8(si[n], qk, b[0], b[1]);
                mma_s8s8(si[n + 1], qk, b[2], b[3]);
            }
        }
    };

    // 1. Whole prefix tiles [0 .. whole - 1]: identical to plain decode; prefetch tile `whole` K on last iter.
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
            const float* kf = reinterpret_cast<const float*>(ks + I8_CODES);
            int si[8][4] = {};
            qk_tile(ks, si);
            const float sq0 = qml_s[warp][g][0], sq1 = qml_s[warp][g][1];
            float sc[8][4], tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int c = 8 * n;
                const float s0 = kf[c + 2 * qd], s1 = kf[c + 2 * qd + 1];
                float(&x)[4] = sc[n];
                x[0] = __fmul_rn(__fmul_rn(static_cast<float>(si[n][0]), s0), sq0);
                x[1] = __fmul_rn(__fmul_rn(static_cast<float>(si[n][1]), s1), sq0);
                x[2] = __fmul_rn(__fmul_rn(static_cast<float>(si[n][2]), s0), sq1);
                x[3] = __fmul_rn(__fmul_rn(static_cast<float>(si[n][3]), s1), sq1);
                tm0 = fmaxf(tm0, fmaxf(x[0], x[1]));
                tm1 = fmaxf(tm1, fmaxf(x[2], x[3]));
            }
            const float qm0 = quad_fmax(tm0), qm1 = quad_fmax(tm1);
            const float m0 = qml_s[warp][g][2], m1 = qml_s[warp][g][3];
            const float n0 = fmaxf(m0, qm0), n1 = fmaxf(m1, qm1);
            const float a0 = m0 == -INFINITY ? 0.0f : ex2(__fsub_rn(m0, n0));
            const float a1 = m1 == -INFINITY ? 0.0f : ex2(__fsub_rn(m1, n1));
            if (qd == 0) {
                qml_s[warp][g][2] = n0;
                qml_s[warp][g][3] = n1;
            }

            cp_wait<0>();
            __syncthreads();
            if (t + 1 < whole) {
                stage_tile(t + 1, 0, 0, std::false_type{});
            } else {
                stage_tile(whole, 0, 0, std::false_type{});
                prefetched_k = true;
            }
            commit();
            const uint4* vs = smem + I8_SLOT;
            const float* vf = reinterpret_cast<const float*>(vs + I8_CODES);
            float p0s = 0.0f, p1s = 0.0f;
            uint32_t b0 = 0u, b1 = 0u;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const float s0 = vf[8 * n + 2 * qd], s1 = vf[8 * n + 2 * qd + 1];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float p = ex2(__fsub_rn(sc[n][e], e < 2 ? n0 : n1));
                    (e < 2 ? p0s : p1s) = __fadd_rn(e < 2 ? p0s : p1s, p);
                    const float w = __fmul_rn(p, (e & 1) ? s1 : s0);
                    sc[n][e] = w;
                    uint32_t& b = e < 2 ? b0 : b1;
                    b = max(b, __float_as_uint(w));
                }
            }
            const float qs0 = quad_sum(p0s), qs1 = quad_sum(p1s);
            if (qd == 0) {
                qml_s[warp][g][4] = __fmaf_rn(qml_s[warp][g][4], a0, qs0);
                qml_s[warp][g][5] = __fmaf_rn(qml_s[warp][g][5], a1, qs1);
            }
            const float w0 = quad_umax(b0), w1 = quad_umax(b1);
            const float i0 = inv255(w0), i1 = inv255(w1);
            const float u0 = __fmul_rn(w0, 1.0f / 255.0f), u1 = __fmul_rn(w1, 1.0f / 255.0f);
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float(&a)[4] = sc[4 * j + 2 * h];
                    const float(&b)[4] = sc[4 * j + 2 * h + 1];
                    const uint32_t p0 = round4(a[0], a[1], b[0], b[1], i0);
                    const uint32_t p1 = round4(a[2], a[3], b[2], b[3], i1);
                    sc[j][2 * h] = __uint_as_float(p0);
                    sc[j][2 * h + 1] = __uint_as_float(p1);
                }
            scale_o(a0, a1);
            const uint32_t pa[2][4] = {
                {__float_as_uint(sc[0][0]), __float_as_uint(sc[0][1]), __float_as_uint(sc[0][2]),
                 __float_as_uint(sc[0][3])},
                {__float_as_uint(sc[1][0]), __float_as_uint(sc[1][1]), __float_as_uint(sc[1][2]),
                 __float_as_uint(sc[1][3])},
            };
            int lxv = lane & 7;
            asm volatile("" : "+r"(lxv));
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                int pv[2][4] = {};
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint32_t b[4];
                    ldmatrix4t(b, vs + sw<64>(8 * (4 * j + mt) + lxv, c));
                    mma_u8s8(pv[0], pa[j], prmt(b[0], b[1], 0x6420u), prmt(b[2], b[3], 0x6420u));
                    mma_u8s8(pv[1], pa[j], prmt(b[0], b[1], 0x7531u), prmt(b[2], b[3], 0x7531u));
                }
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    o[c][i / 4][i % 4] =
                        __fmaf_rn(static_cast<float>(pv[i / 4][i % 4]), i % 4 < 2 ? u0 : u1, o[c][i / 4][i % 4]);
            }
        }
    }

    // 2. Tail Q*K scores on physical tile `whole` (and `whole + 1` rows 0..15 if rem + W > 64).
    if (!prefetched_k) stage_tile(whole, 0, 0, std::false_type{});
    const bool has_t1 = meta_s[3] != 0;
    if (has_t1) {
        if (prefetched_k) __syncthreads();
        stage_tile(whole + 1, 0, 1, std::true_type{});
    }
    if (!prefetched_k || has_t1) commit();
    cp_wait<0>();
    __syncthreads();
    const int W_init = meta_s[0], rem = meta_s[1];

    const float sq0 = qml_s[warp][g][0], sq1 = qml_s[warp][g][1];
    if (has_t1) {
        const uint4* ks = smem + I8_SLOT;
        const float* kf = reinterpret_cast<const float*>(ks + I8_CODES);
        int lx = lane & 7;
        asm volatile("" : "+r"(lx));
        int si[2][4] = {};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4 qv = qa_s[k][threadIdx.x];
            const uint32_t qk[4] = {qv.x, qv.y, qv.z, qv.w};
            uint32_t b[4];
            ldmatrix4(b, ks + sw<64>(8 * (mt / 2) + lx, 2 * k + mt % 2));
            mma_s8s8(si[0], qk, b[0], b[1]);
            mma_s8s8(si[1], qk, b[2], b[3]);
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int c = 8 * u, k0 = BN + c + 2 * qd - rem, k1 = k0 + 1;
            const float s0 = kf[c + 2 * qd], s1 = kf[c + 2 * qd + 1];
            if (k0 >= 0 && k0 < W_init) {
                tbuf[warp][r0][k0] = __fmul_rn(__fmul_rn(static_cast<float>(si[u][0]), s0), sq0);
                tbuf[warp][r1][k0] = __fmul_rn(__fmul_rn(static_cast<float>(si[u][2]), s0), sq1);
            }
            if (k1 >= 0 && k1 < W_init) {
                tbuf[warp][r0][k1] = __fmul_rn(__fmul_rn(static_cast<float>(si[u][1]), s1), sq0);
                tbuf[warp][r1][k1] = __fmul_rn(__fmul_rn(static_cast<float>(si[u][3]), s1), sq1);
            }
        }
    }
    float sc[8][4];
    {
        const uint4* ks = smem;
        const float* kf = reinterpret_cast<const float*>(ks + I8_CODES);
        int si[8][4] = {};
        qk_tile(ks, si);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int c = 8 * n, c0 = c + 2 * qd, c1 = c0 + 1;
            const float s0 = kf[c0], s1 = kf[c1];
            float(&x)[4] = sc[n];
            x[0] = __fmul_rn(__fmul_rn(static_cast<float>(si[n][0]), s0), sq0);
            x[1] = __fmul_rn(__fmul_rn(static_cast<float>(si[n][1]), s1), sq0);
            x[2] = __fmul_rn(__fmul_rn(static_cast<float>(si[n][2]), s0), sq1);
            x[3] = __fmul_rn(__fmul_rn(static_cast<float>(si[n][3]), s1), sq1);
            if (c0 >= rem && c0 - rem < W_init) {
                tbuf[warp][r0][c0 - rem] = x[0];
                tbuf[warp][r1][c0 - rem] = x[2];
            }
            if (c1 >= rem && c1 - rem < W_init) {
                tbuf[warp][r0][c1 - rem] = x[1];
                tbuf[warp][r1][c1 - rem] = x[3];
            }
        }
    }
    __syncthreads();

    // Stage V of physical tile `whole` into slot 0 (and `whole + 1` rows 0..15 into slot 1 if has_t1).
    stage_tile(whole, 1, 0, std::false_type{});
    if (has_t1) stage_tile(whole + 1, 1, 1, std::true_type{});
    commit();
    if (lane < 16) {
        const uint32_t wmask = (W_init >= 16) ? 0xffffu : ((1u << W_init) - 1u);
        uint32_t m = (lane < W_init) ? ((anc_mask ? static_cast<uint32_t>(anc_mask[meta_s[2] + lane])
                                                  : ((1u << (lane + 1)) - 1u)) &
                                        wmask)
                                     : 0u;
#pragma unroll 1
        for (int d = 0; d < 16; ++d) {
            if (m) {
                pklut[warp][lane][d] = static_cast<int8_t>(__ffs(static_cast<int>(m)) - 1);
                m &= (m - 1u);
            } else {
                pklut[warp][lane][d] = -1;
            }
        }
    }
    cp_wait<0>();
    __syncthreads();

    // Bit-identical to round4's per-element MAGIC FMA rounding.
    auto quant_u8 = [](float v, float inv_w) -> uint8_t {
        constexpr float MAGIC = 12582912.0f;
        return static_cast<uint8_t>(__float_as_uint(__fmaf_rn(v, inv_w, MAGIC)) & 0xffu);
    };
    auto pk_of = [&](int row, int d) -> int {
        return (d >= 0 && d < 16) ? static_cast<int>(pklut[warp][row][d]) : -1;
    };
    auto clear_tu = [&]() {
        for (int k = qd; k < 16; k += 4) {
            tu[warp][r0][k] = 0;
            tu[warp][r1][k] = 0;
        }
        __syncwarp();
    };
    auto pack_t1_row = [&](int row) -> uint32_t {
        const int k0 = BN + 2 * qd - rem, k1 = k0 + 1, k2 = k0 + 8, k3 = k2 + 1;
        const uint32_t b0v = (k0 >= 0 && k0 < W_init) ? tu[warp][row][k0] : 0u;
        const uint32_t b1v = (k1 >= 0 && k1 < W_init) ? tu[warp][row][k1] : 0u;
        const uint32_t b2v = (k2 >= 0 && k2 < W_init) ? tu[warp][row][k2] : 0u;
        const uint32_t b3v = (k3 >= 0 && k3 < W_init) ? tu[warp][row][k3] : 0u;
        return b0v | (b1v << 8) | (b2v << 16) | (b3v << 24);
    };

    // 3a. Logical tail tile 0 (cols 0..63); sc[8][4] dies once pa0/pa1 are packed.
    {
        const uint4* vs0 = smem;
        const float* vf0 = reinterpret_cast<const float*>(vs0 + I8_CODES);
        const uint4* vs1 = smem + I8_SLOT;
        const float* vf1 = reinterpret_cast<const float*>(vs1 + I8_CODES);
        float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int col = 8 * n + 2 * qd + (e & 1);
                if (col >= rem) {
                    const int row = (e >= 2) ? r1 : r0;
                    const int pk = pk_of(row, col - rem);
                    sc[n][e] = pk >= 0 ? tbuf[warp][row][pk] : -INFINITY;
                }
            }
            tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
            tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
        }
        const float qm0 = quad_fmax(tm0), qm1 = quad_fmax(tm1);
        const bool act0 = qm0 != -INFINITY, act1 = qm1 != -INFINITY;
        const float m0 = qml_s[warp][g][2], m1 = qml_s[warp][g][3];
        const float n0 = act0 ? fmaxf(m0, qm0) : m0, n1 = act1 ? fmaxf(m1, qm1) : m1;
        const float a0 = act0 ? (m0 == -INFINITY ? 0.0f : ex2(__fsub_rn(m0, n0))) : 1.0f;
        const float a1 = act1 ? (m1 == -INFINITY ? 0.0f : ex2(__fsub_rn(m1, n1))) : 1.0f;
        if (qd == 0) {
            qml_s[warp][g][2] = n0;
            qml_s[warp][g][3] = n1;
        }
        float p0s = 0.0f, p1s = 0.0f;
        uint32_t b0 = 0u, b1 = 0u;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int col = 8 * n + 2 * qd + (e & 1);
                const bool is_r1 = e >= 2, act = is_r1 ? act1 : act0;
                float vsc = 0.0f;
                bool ok = false;
                if (col < rem) {
                    ok = act;
                    vsc = vf0[col];
                } else {
                    const int pk = pk_of(is_r1 ? r1 : r0, col - rem);
                    if (pk >= 0 && act) {
                        ok = true;
                        const int pc = rem + pk;
                        vsc = (pc < BN) ? vf0[pc] : vf1[pc - BN];
                    }
                }
                const float p = ok ? ex2(__fsub_rn(sc[n][e], is_r1 ? n1 : n0)) : 0.0f;
                (is_r1 ? p1s : p0s) = __fadd_rn(is_r1 ? p1s : p0s, p);
                const float w = ok ? __fmul_rn(p, vsc) : 0.0f;
                sc[n][e] = w;
                uint32_t& b = is_r1 ? b1 : b0;
                b = max(b, __float_as_uint(w));
            }
        }
        const float qs0 = quad_sum(p0s), qs1 = quad_sum(p1s);
        if (qd == 0) {
            if (act0) qml_s[warp][g][4] = __fmaf_rn(qml_s[warp][g][4], a0, qs0);
            if (act1) qml_s[warp][g][5] = __fmaf_rn(qml_s[warp][g][5], a1, qs1);
        }
        const float w0 = quad_umax(b0), w1 = quad_umax(b1), i0 = inv255(w0), i1 = inv255(w1);
        const float u0 = __fmul_rn(w0, 1.0f / 255.0f), u1 = __fmul_rn(w1, 1.0f / 255.0f);
        clear_tu();
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int col = 8 * n + 2 * qd + (e & 1);
                if (col >= rem) {
                    const bool is_r1 = e >= 2;
                    const int row = is_r1 ? r1 : r0, pk = pk_of(row, col - rem);
                    if (pk >= 0) tu[warp][row][pk] = quant_u8(sc[n][e], is_r1 ? i1 : i0);
                }
            }
        }
        __syncwarp();

#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int n0i = 4 * j + 2 * h, n1i = n0i + 1;
                const int c0 = 8 * n0i + 2 * qd, c1 = c0 + 1, c2 = 8 * n1i + 2 * qd, c3 = c2 + 1;
                auto pack_row = [&](int row, float inv_w, int off) -> uint32_t {
                    auto bv = [&](int c, int o_idx) -> uint32_t {
                        return c < rem ? quant_u8(sc[o_idx >> 2][o_idx & 3], inv_w)
                                       : ((c - rem < W_init) ? tu[warp][row][c - rem] : 0u);
                    };
                    return bv(c0, (n0i << 2) | off) | (bv(c1, (n0i << 2) | (off + 1)) << 8) |
                           (bv(c2, (n1i << 2) | off) << 16) | (bv(c3, (n1i << 2) | (off + 1)) << 24);
                };
                sc[j][2 * h] = __uint_as_float(pack_row(r0, i0, 0));
                sc[j][2 * h + 1] = __uint_as_float(pack_row(r1, i1, 2));
            }
        const uint32_t pa0[2][4] = {
            {__float_as_uint(sc[0][0]), __float_as_uint(sc[0][1]), __float_as_uint(sc[0][2]), __float_as_uint(sc[0][3])},
            {__float_as_uint(sc[1][0]), __float_as_uint(sc[1][1]), __float_as_uint(sc[1][2]), __float_as_uint(sc[1][3])},
        };
        const uint32_t pa1[4] = {has_t1 ? pack_t1_row(r0) : 0u, has_t1 ? pack_t1_row(r1) : 0u, 0u, 0u};
        scale_o(a0, a1);
        int lxv = lane & 7;
        asm volatile("" : "+r"(lxv));
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            int pv[2][4] = {};
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t b[4];
                ldmatrix4t(b, vs0 + sw<64>(8 * (4 * j + mt) + lxv, c));
                mma_u8s8(pv[0], pa0[j], prmt(b[0], b[1], 0x6420u), prmt(b[2], b[3], 0x6420u));
                mma_u8s8(pv[1], pa0[j], prmt(b[0], b[1], 0x7531u), prmt(b[2], b[3], 0x7531u));
            }
            if (has_t1) {
                uint32_t b[4];
                ldmatrix4t(b, vs1 + sw<64>(8 * mt + lxv, c));
                mma_u8s8(pv[0], pa1, prmt(b[0], b[1], 0x6420u), prmt(b[2], b[3], 0x6420u));
                mma_u8s8(pv[1], pa1, prmt(b[0], b[1], 0x7531u), prmt(b[2], b[3], 0x7531u));
            }
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (i % 4 < 2 ? act0 : act1)
                    o[c][i / 4][i % 4] =
                        __fmaf_rn(static_cast<float>(pv[i / 4][i % 4]), i % 4 < 2 ? u0 : u1, o[c][i / 4][i % 4]);
        }
    }

    // 3b. Logical tail tile 1 (only cols 64..79 can have col - rem < W_init <= 16; pc = rem + pk >= 64 always).
    if (has_t1) {
        const uint4* vs1 = smem + I8_SLOT;
        const float* vf1 = reinterpret_cast<const float*>(vs1 + I8_CODES);
        float sc1[2][4], tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int col = BN + 8 * n + 2 * qd + (e & 1), row = (e >= 2) ? r1 : r0, pk = pk_of(row, col - rem);
                sc1[n][e] = pk >= 0 ? tbuf[warp][row][pk] : -INFINITY;
            }
            tm0 = fmaxf(tm0, fmaxf(sc1[n][0], sc1[n][1]));
            tm1 = fmaxf(tm1, fmaxf(sc1[n][2], sc1[n][3]));
        }
        const float qm0 = quad_fmax(tm0), qm1 = quad_fmax(tm1);
        const bool act0 = qm0 != -INFINITY, act1 = qm1 != -INFINITY;
        const float m0 = qml_s[warp][g][2], m1 = qml_s[warp][g][3];
        const float n0 = act0 ? fmaxf(m0, qm0) : m0, n1 = act1 ? fmaxf(m1, qm1) : m1;
        const float a0 = act0 ? (m0 == -INFINITY ? 0.0f : ex2(__fsub_rn(m0, n0))) : 1.0f;
        const float a1 = act1 ? (m1 == -INFINITY ? 0.0f : ex2(__fsub_rn(m1, n1))) : 1.0f;
        if (qd == 0) {
            qml_s[warp][g][2] = n0;
            qml_s[warp][g][3] = n1;
        }
        float p0s = 0.0f, p1s = 0.0f;
        uint32_t b0 = 0u, b1 = 0u;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int col = BN + 8 * n + 2 * qd + (e & 1);
                const bool is_r1 = e >= 2, act = is_r1 ? act1 : act0;
                const int pk = pk_of(is_r1 ? r1 : r0, col - rem);
                const bool ok = pk >= 0 && act;
                const float p = ok ? ex2(__fsub_rn(sc1[n][e], is_r1 ? n1 : n0)) : 0.0f;
                (is_r1 ? p1s : p0s) = __fadd_rn(is_r1 ? p1s : p0s, p);
                const float w = ok ? __fmul_rn(p, vf1[rem + pk - BN]) : 0.0f;
                sc1[n][e] = w;
                uint32_t& b = is_r1 ? b1 : b0;
                b = max(b, __float_as_uint(w));
            }
        }
        const float qs0 = quad_sum(p0s), qs1 = quad_sum(p1s);
        if (qd == 0) {
            if (act0) qml_s[warp][g][4] = __fmaf_rn(qml_s[warp][g][4], a0, qs0);
            if (act1) qml_s[warp][g][5] = __fmaf_rn(qml_s[warp][g][5], a1, qs1);
        }
        const float w0 = quad_umax(b0), w1 = quad_umax(b1), i0 = inv255(w0), i1 = inv255(w1);
        const float u0 = __fmul_rn(w0, 1.0f / 255.0f), u1 = __fmul_rn(w1, 1.0f / 255.0f);
        clear_tu();
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int col = BN + 8 * n + 2 * qd + (e & 1), row = (e >= 2) ? r1 : r0, pk = pk_of(row, col - rem);
                if (pk >= 0) tu[warp][row][pk] = quant_u8(sc1[n][e], (e >= 2) ? i1 : i0);
            }
        __syncwarp();

        const uint32_t pa1[4] = {pack_t1_row(r0), pack_t1_row(r1), 0u, 0u};
        scale_o(a0, a1);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            int pv[2][4] = {};
            uint32_t b[4];
            ldmatrix4t(b, vs1 + sw<64>(8 * mt + lane % 8, c));
            mma_u8s8(pv[0], pa1, prmt(b[0], b[1], 0x6420u), prmt(b[2], b[3], 0x6420u));
            mma_u8s8(pv[1], pa1, prmt(b[0], b[1], 0x7531u), prmt(b[2], b[3], 0x7531u));
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (i % 4 < 2 ? act0 : act1)
                    o[c][i / 4][i % 4] =
                        __fmaf_rn(static_cast<float>(pv[i / 4][i % 4]), i % 4 < 2 ? u0 : u1, o[c][i / 4][i % 4]);
        }
    }

    int tid_e, by_e, bx_e;
    asm volatile("mov.u32 %0, %%tid.x; mov.u32 %1, %%ctaid.y; mov.u32 %2, %%ctaid.x;"
                 : "=r"(tid_e), "=r"(by_e), "=r"(bx_e));
    const int warp_e = tid_e / 32, lane_e = tid_e % 32, g_e = lane_e / 4, qd_e = lane_e % 4;
    wht128_out(o, qd_e);
    __syncwarp();
    const int flat_e = by_e * static_cast<int>(gridDim.x) + bx_e;
    const int hy_e = flat_e % static_cast<int>(gridDim.y), seg_e = flat_e / static_cast<int>(gridDim.y);
    const int head = (hy_e / (G / WARPS)) * G + (hy_e % (G / WARPS)) * WARPS + warp_e;
    const int W = sg.ROWS[seg_e];
    __nv_bfloat16* out_seg = out + static_cast<int64_t>(sg.ROW0[seg_e]) * H * D;
    const float d0 = __fmul_rn(tdiv(1.0f, qml_s[warp_e][g_e][4]), WHT_SCALE);
    const float d1 = __fmul_rn(tdiv(1.0f, qml_s[warp_e][g_e][5]), WHT_SCALE);
#pragma unroll
    for (int c = 0; c < 8; ++c)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = r ? (g_e + 8) : g_e, d = head * D + 16 * c + 4 * qd_e;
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
