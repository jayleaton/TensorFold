// Exact logical-tile tree verify SWA GQA attention (100% bit-identical to 1-row plain decode for every tree and p0).
#pragma once

// Bit-exact quad-sum matching rowsum(c)'s butterfly reduction order.
__device__ __forceinline__ float wgqa_qsum(float c) {
    const float x = __fadd_rn(c, __shfl_xor_sync(0xffffffffu, c, 2));
    return __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, 1));
}

// Bit-exact score fold + in-place BF16 P pack into sc[n][0..1] in exact rowsum binary-tree order.
template <bool MASK>
__device__ __forceinline__ void wgqa_fold_pack(float (&sc)[8][4], int t_base, int qd, int lo0, int lo1, int pos,
                                               float scale, float& m0, float& m1, float& l0, float& l1, float& a0,
                                               float& a1) {
    float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        if constexpr (MASK) {
            const int c = t_base + 2 * qd + 8 * n;
            sc[n][0] = c >= lo0 && c <= pos ? __fmul_rn(sc[n][0], scale) : -INFINITY;
            sc[n][1] = c + 1 >= lo0 && c + 1 <= pos ? __fmul_rn(sc[n][1], scale) : -INFINITY;
            sc[n][2] = c >= lo1 && c <= pos ? __fmul_rn(sc[n][2], scale) : -INFINITY;
            sc[n][3] = c + 1 >= lo1 && c + 1 <= pos ? __fmul_rn(sc[n][3], scale) : -INFINITY;
        } else {
#pragma unroll
            for (int e = 0; e < 4; ++e) sc[n][e] = __fmul_rn(sc[n][e], scale);
        }
        tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
        tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
    }
    for (int x = 1; x <= 2; x *= 2) {
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, x));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, x));
    }
    const bool act0 = tm0 != -INFINITY, act1 = tm1 != -INFINITY;
    const float n0 = act0 ? fmaxf(m0, tm0) : m0, n1 = act1 ? fmaxf(m1, tm1) : m1;
    a0 = act0 ? (m0 == -INFINITY ? 0.0f : texp(__fsub_rn(m0, n0))) : 1.0f;
    a1 = act1 ? (m1 == -INFINITY ? 0.0f : texp(__fsub_rn(m1, n1))) : 1.0f;
    m0 = n0;
    m1 = n1;
    bool use_ftz = false;
    if constexpr (!MASK) {
        float lo = INFINITY;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            sc[n][0] = __fmul_rn(__fsub_rn(sc[n][0], m0), LOG2E);
            sc[n][1] = __fmul_rn(__fsub_rn(sc[n][1], m0), LOG2E);
            sc[n][2] = __fmul_rn(__fsub_rn(sc[n][2], m1), LOG2E);
            sc[n][3] = __fmul_rn(__fsub_rn(sc[n][3], m1), LOG2E);
            lo = fminf(lo, fminf(fminf(sc[n][0], sc[n][1]), fminf(sc[n][2], sc[n][3])));
        }
        use_ftz = __all_sync(0xffffffffu, act0 && act1 && lo >= -126.0f);
    }
    auto run_eval = [&](auto ftz_tag) {
        auto eval_one = [&](int n, float& w0, float& w1) {
            float v0, v1, v2, v3;
            if constexpr (MASK) {
                const int c = t_base + 2 * qd + 8 * n;
                v0 = act0 && c >= lo0 && c <= pos ? texp(__fsub_rn(sc[n][0], m0)) : 0.0f;
                v1 = act0 && c + 1 >= lo0 && c + 1 <= pos ? texp(__fsub_rn(sc[n][1], m0)) : 0.0f;
                v2 = act1 && c >= lo1 && c <= pos ? texp(__fsub_rn(sc[n][2], m1)) : 0.0f;
                v3 = act1 && c + 1 >= lo1 && c + 1 <= pos ? texp(__fsub_rn(sc[n][3], m1)) : 0.0f;
            } else if constexpr (decltype(ftz_tag)::value) {
                v0 = sc[n][0], v1 = sc[n][1], v2 = sc[n][2], v3 = sc[n][3];
                asm("ex2.approx.ftz.f32 %0, %0;\n" : "+f"(v0));
                asm("ex2.approx.ftz.f32 %0, %0;\n" : "+f"(v1));
                asm("ex2.approx.ftz.f32 %0, %0;\n" : "+f"(v2));
                asm("ex2.approx.ftz.f32 %0, %0;\n" : "+f"(v3));
            } else {
                asm("ex2.approx.f32 %0, %1;\n" : "=f"(v0) : "f"(sc[n][0]));
                asm("ex2.approx.f32 %0, %1;\n" : "=f"(v1) : "f"(sc[n][1]));
                asm("ex2.approx.f32 %0, %1;\n" : "=f"(v2) : "f"(sc[n][2]));
                asm("ex2.approx.f32 %0, %1;\n" : "=f"(v3) : "f"(sc[n][3]));
                v0 = act0 ? v0 : 0.0f, v1 = act0 ? v1 : 0.0f, v2 = act1 ? v2 : 0.0f, v3 = act1 ? v3 : 0.0f;
            }
            w0 = wgqa_qsum(__fadd_rn(v0, v1));
            w1 = wgqa_qsum(__fadd_rn(v2, v3));
            sc[n][0] = __uint_as_float(pack(v0, v1));
            sc[n][1] = __uint_as_float(pack(v2, v3));
        };
        float w0a, w1a, w0b, w1b;
        eval_one(0, w0a, w1a);
        eval_one(4, w0b, w1b);
        const float s0_04 = __fadd_rn(w0a, w0b), s1_04 = __fadd_rn(w1a, w1b);
        eval_one(2, w0a, w1a);
        eval_one(6, w0b, w1b);
        const float s0_ev = __fadd_rn(s0_04, __fadd_rn(w0a, w0b)), s1_ev = __fadd_rn(s1_04, __fadd_rn(w1a, w1b));
        eval_one(1, w0a, w1a);
        eval_one(5, w0b, w1b);
        const float s0_15 = __fadd_rn(w0a, w0b), s1_15 = __fadd_rn(w1a, w1b);
        eval_one(3, w0a, w1a);
        eval_one(7, w0b, w1b);
        const float s0_od = __fadd_rn(s0_15, __fadd_rn(w0a, w0b)), s1_od = __fadd_rn(s1_15, __fadd_rn(w1a, w1b));
        l0 = __fmaf_rn(l0, a0, __fadd_rn(s0_ev, s0_od));
        l1 = __fmaf_rn(l1, a1, __fadd_rn(s1_ev, s1_od));
    };
    if constexpr (MASK) {
        run_eval(std::false_type{});
    } else if (use_ftz) {
        run_eval(std::true_type{});
    } else {
        run_eval(std::false_type{});
    }
}

// Exact logical-tile tree verify SWA GQA body: 100% bit-identical to 1-row plain decode for every tree and p0.
__device__ __forceinline__ void wgqa_tree_segs_rows(const WgqaSegs& sg, const __nv_bfloat16* __restrict__ q,
                                                    const __nv_bfloat16* __restrict__ kc,
                                                    const __nv_bfloat16* __restrict__ vc,
                                                    const int* __restrict__ slot_ptr,
                                                    const uint16_t* __restrict__ anc_mask,
                                                    const uint8_t* __restrict__ depth_ptr,
                                                    __nv_bfloat16* __restrict__ out, int H, int HK, int G, float scale,
                                                    int win, int ring) {
    constexpr int D = 128, C = 16, K16 = 8, WARPS = WGQA_HEADS, THREADS = 32 * WARPS, ITEM = BN * C;
    extern __shared__ uint4 wsmem[];
    const int lane = threadIdx.x % 32, g = lane / 4, qd = lane % 4, mt = lane / 8;
    const int flat = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
    const int seg = flat / static_cast<int>(gridDim.y);
    const int hk = (flat % static_cast<int>(gridDim.y)) / (G / WARPS);
    if (sg.ROWS[seg] <= 0) return;
    const int r0 = g;

    auto stage_tile = [&](int tile, int is_v, int slot_idx, auto check_limit, auto rows16_only) {
        constexpr bool CHK = decltype(check_limit)::value;
        constexpr bool R16 = decltype(rows16_only)::value;
        constexpr int NSTEP = R16 ? 2 : (ITEM / THREADS);
        const int key0 = tile * BN;
        const int base = ring > 0 ? key0 % ring : key0;
        const int slot = slot_ptr ? slot_ptr[sg.ROW0[seg]] : 0;
        const __nv_bfloat16* src = (is_v ? vc : kc) + static_cast<int64_t>(slot) * ring * HK * D;
        const int lim = sg.META[seg][0] + sg.ROWS[seg];
        int tx;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tx));
        const int r_init = tx >> 4, c = tx & 15, c_sw = c ^ (r_init & 7);
        uint4* dst_base = wsmem + slot_idx * ITEM + c_sw;
#pragma unroll 1
        for (int j = 0; j < NSTEP; ++j) {
            const int r = r_init + 8 * j;
            int row = base + r;
            if (ring > 0 && row >= ring) row -= ring;
            const bool in = !CHK || (key0 + r < lim);
            cp16z(dst_base + r * C, src + ((int64_t)(in ? row : 0) * HK + hk) * D + c * 8, in);
        }
    };

    uint32_t qa[K16][4];
    tf_common::pdl_wait_ptrs(q, kc, vc);
    {
        const int hy = flat % static_cast<int>(gridDim.y), r1 = r0 + 8;
        const int head = hk * G + (hy % (G / WARPS)) * WARPS + static_cast<int>(threadIdx.x >> 5);
        const int row_base = sg.ROW0[seg], W_q = sg.ROWS[seg];
        const int64_t h_stride = static_cast<int64_t>(H) * D;
        const __nv_bfloat16* q_h = q + (static_cast<int64_t>(row_base) * H + head) * D;
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(q_h + static_cast<int64_t>(min(r0, W_q - 1)) * h_stride);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(q_h + static_cast<int64_t>(min(r1, W_q - 1)) * h_stride);
#pragma unroll
        for (int k = 0; k < K16; ++k) {
            qa[k][0] = r0 < W_q ? q0[8 * k + qd] : 0u;
            qa[k][1] = r1 < W_q ? q1[8 * k + qd] : 0u;
            qa[k][2] = r0 < W_q ? q0[8 * k + qd + 4] : 0u;
            qa[k][3] = r1 < W_q ? q1[8 * k + qd + 4] : 0u;
        }
    }
    float o[C][4];
#pragma unroll
    for (int i = 0; i < C; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    // 1. Whole prefix tiles [t0 .. whole - 1]: keys < p0 have identical physical and logical indices.
    {
        const int p0 = sg.META[seg][0];
        const int t0 = win > 0 ? max(p0 - win + 1, 0) / BN : 0;
        const int whole = p0 / BN;
        if (t0 < whole) {
            stage_tile(t0, 0, 0, std::false_type{}, std::false_type{});
            commit();
            auto step_pref = [&](int t, auto masked, int lo0, int lo1) {
                constexpr bool MASK = decltype(masked)::value;
                float sc[8][4];
                cp_wait<0>();
                __syncthreads();
                stage_tile(t, 1, 1, std::false_type{}, std::false_type{});
                commit();
                const uint4* ks = wsmem;
#pragma unroll
                for (int k = 0; k < K16; ++k) {
#pragma unroll
                    for (int n = 0; n < 8; n += 2) {
                        uint32_t b[4];
                        ldmatrix4(b, ks + sw<D>(8 * (n + mt / 2) + lane % 8, 2 * k + mt % 2));
                        if (k == 0) {
                            mma0(sc[n], qa[k], b[0], b[1]);
                            mma0(sc[n + 1], qa[k], b[2], b[3]);
                        } else {
                            mma(sc[n], qa[k], b[0], b[1]);
                            mma(sc[n + 1], qa[k], b[2], b[3]);
                        }
                    }
                }
                float a0, a1;
                wgqa_fold_pack<MASK>(sc, t * BN, qd, lo0, lo1, p0 - 1, scale, m0, m1, l0, l1, a0, a1);
#pragma unroll
                for (int i = 0; i < C; ++i) {
                    o[i][0] = __fmul_rn(o[i][0], a0), o[i][1] = __fmul_rn(o[i][1], a0);
                    o[i][2] = __fmul_rn(o[i][2], a1), o[i][3] = __fmul_rn(o[i][3], a1);
                }
                cp_wait<0>();
                __syncthreads();
                if (t + 1 < whole) {
                    stage_tile(t + 1, 0, 0, std::false_type{}, std::false_type{});
                } else {
                    stage_tile(whole, 0, 0, std::true_type{}, std::false_type{});
                }
                commit();
                const uint4* vs = wsmem + ITEM;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t paj[4] = {__float_as_uint(sc[2 * j][0]), __float_as_uint(sc[2 * j][1]),
                                             __float_as_uint(sc[2 * j + 1][0]), __float_as_uint(sc[2 * j + 1][1])};
#pragma unroll
                    for (int i = 0; i < C; i += 2) {
                        uint32_t b[4];
                        ldmatrix4t(b, vs + sw<D>(16 * j + 8 * (mt % 2) + lane % 8, i + mt / 2));
                        mma(o[i], paj, b[0], b[1]);
                        mma(o[i + 1], paj, b[2], b[3]);
                    }
                }
            };
            const int W_s1 = sg.ROWS[seg], row_s1 = sg.ROW0[seg];
            const int hi_lo = win > 0 ? p0 + W_s1 - 1 - win + 1 : 0;
            const int wlo = min(whole, max(t0, hi_lo > 0 ? (hi_lo + BN - 1) / BN : 0));
            int t = t0;
            if (t < wlo) {
                const int d0 = (depth_ptr && r0 < W_s1) ? static_cast<int>(depth_ptr[row_s1 + r0]) : r0;
                const int d1 = (depth_ptr && r0 + 8 < W_s1) ? static_cast<int>(depth_ptr[row_s1 + r0 + 8]) : r0 + 8;
                const int lo0 = win > 0 ? p0 + d0 - win + 1 : 0;
                const int lo1 = win > 0 ? p0 + d1 - win + 1 : 0;
                for (; t < wlo; ++t) step_pref(t, std::true_type{}, lo0, lo1);
            }
            for (; t < whole; ++t) step_pref(t, std::false_type{}, 0, 0);
        }
    }

    // 2. Tail Q*K scores on `whole + 1` then `whole`; slot 1 [16384..20480), row 80 zero, [24576..29696) tbuf/pklut.
    float (*tbuf)[16][16] = reinterpret_cast<float (*)[16][16]>(reinterpret_cast<char*>(wsmem) + 24576);
    int8_t (*pklut)[16][16] = reinterpret_cast<int8_t (*)[16][16]>(reinterpret_cast<char*>(wsmem) + 28672);
    const int warp = static_cast<int>(threadIdx.x >> 5), r1 = r0 + 8;
    const int row_base = sg.ROW0[seg], W_init = sg.ROWS[seg], p0 = sg.META[seg][0];
    const int whole = p0 / BN, rem = p0 - whole * BN;
    const bool prefetched_k = (win > 0 ? max(p0 - win + 1, 0) / BN : 0) < whole;
    const bool has_t1 = (rem + W_init) > BN;
    if (!prefetched_k) stage_tile(whole, 0, 0, std::true_type{}, std::false_type{});
    if (has_t1) {
        if (prefetched_k) __syncthreads();
        stage_tile(whole + 1, 0, 1, std::true_type{}, std::true_type{});
    }
    if (!prefetched_k || has_t1) commit();
    cp_wait<0>();
    __syncthreads();

    if (has_t1) {
        const uint4* ks = wsmem + ITEM;
        float sc1[2][4];
#pragma unroll
        for (int k = 0; k < K16; ++k) {
            uint32_t b[4];
            ldmatrix4(b, ks + sw<D>(8 * (mt / 2) + lane % 8, 2 * k + mt % 2));
            if (k == 0) {
                mma0(sc1[0], qa[k], b[0], b[1]);
                mma0(sc1[1], qa[k], b[2], b[3]);
            } else {
                mma(sc1[0], qa[k], b[0], b[1]);
                mma(sc1[1], qa[k], b[2], b[3]);
            }
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int k0 = BN + 8 * u + 2 * qd - rem, k1 = k0 + 1;
            if (k0 >= 0 && k0 < W_init) {
                tbuf[warp][r0][k0] = sc1[u][0];
                tbuf[warp][r1][k0] = sc1[u][2];
            }
            if (k1 >= 0 && k1 < W_init) {
                tbuf[warp][r0][k1] = sc1[u][1];
                tbuf[warp][r1][k1] = sc1[u][3];
            }
        }
    }
    float sc[8][4];
    {
        const uint4* ks = wsmem;
#pragma unroll
        for (int k = 0; k < K16; ++k) {
#pragma unroll
            for (int n = 0; n < 8; n += 2) {
                uint32_t b[4];
                ldmatrix4(b, ks + sw<D>(8 * (n + mt / 2) + lane % 8, 2 * k + mt % 2));
                if (k == 0) {
                    mma0(sc[n], qa[k], b[0], b[1]);
                    mma0(sc[n + 1], qa[k], b[2], b[3]);
                } else {
                    mma(sc[n], qa[k], b[0], b[1]);
                    mma(sc[n + 1], qa[k], b[2], b[3]);
                }
            }
        }
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int c0 = 8 * n + 2 * qd, c1 = c0 + 1;
            if (c0 >= rem && c0 - rem < W_init) {
                tbuf[warp][r0][c0 - rem] = sc[n][0];
                tbuf[warp][r1][c0 - rem] = sc[n][2];
            }
            if (c1 >= rem && c1 - rem < W_init) {
                tbuf[warp][r0][c1 - rem] = sc[n][1];
                tbuf[warp][r1][c1 - rem] = sc[n][3];
            }
        }
    }
    __syncthreads();

    // Stage V of physical tile `whole` into slot 0 (and `whole + 1` rows 0..15 into slot 1 if has_t1).
    stage_tile(whole, 1, 0, std::true_type{}, std::false_type{});
    if (has_t1) stage_tile(whole + 1, 1, 1, std::true_type{}, std::true_type{});
    commit();
    // Zero row 80 (256 B) as branchless sentinel for unmapped tree slots.
    if (threadIdx.x < 16) wsmem[80 * 16 + threadIdx.x] = make_uint4(0u, 0u, 0u, 0u);
    if (lane < 16) {
        const uint32_t wmask = (W_init >= 16) ? 0xffffu : ((1u << W_init) - 1u);
        uint32_t m = (lane < W_init)
                         ? ((anc_mask ? static_cast<uint32_t>(anc_mask[row_base + lane]) : ((1u << (lane + 1)) - 1u)) &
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

    const int d0 = (depth_ptr && r0 < W_init) ? static_cast<int>(depth_ptr[row_base + r0]) : r0;
    const int d1 = (depth_ptr && r1 < W_init) ? static_cast<int>(depth_ptr[row_base + r1]) : r1;
    const int lo0 = win > 0 ? p0 + d0 - win + 1 : 0;
    const int lo1 = win > 0 ? p0 + d1 - win + 1 : 0;
    auto pk_of = [&](int row, int d) -> int {
        return (d >= 0 && d < 16) ? static_cast<int>(pklut[warp][row][d]) : -1;
    };
    auto map_k = [&](int row, int col) -> int {
        if (col < rem) return col;
        const int pk = pk_of(row, col - rem);
        return pk >= 0 ? (rem + pk) : -1;
    };
    auto accum_tree_chunk = [&](int col0, const uint32_t (&paj)[4]) {
        const int m0_0 = map_k(r0, col0 + 2 * qd), m0_1 = map_k(r0, col0 + 2 * qd + 1);
        const int m0_2 = map_k(r0, col0 + 8 + 2 * qd), m0_3 = map_k(r0, col0 + 8 + 2 * qd + 1);
        const int m1_0 = map_k(r1, col0 + 2 * qd), m1_1 = map_k(r1, col0 + 2 * qd + 1);
        const int m1_2 = map_k(r1, col0 + 8 + 2 * qd), m1_3 = map_k(r1, col0 + 8 + 2 * qd + 1);
        uint32_t todo = (W_init >= 16) ? 0xffffu : ((1u << W_init) - 1u);
        while (todo) {
            const int r = 31 - __clz(todo);
            const int src_lane = (r & 7) * 4 + qd;
            const int k0 = __shfl_sync(0xffffffffu, r < 8 ? m0_0 : m1_0, src_lane);
            const int k1 = __shfl_sync(0xffffffffu, r < 8 ? m0_1 : m1_1, src_lane);
            const int k2 = __shfl_sync(0xffffffffu, r < 8 ? m0_2 : m1_2, src_lane);
            const int k3 = __shfl_sync(0xffffffffu, r < 8 ? m0_3 : m1_3, src_lane);
            uint32_t eq0 = ((todo >> r0) & 1u) && (m0_0 < 0 || m0_0 == k0) && (m0_1 < 0 || m0_1 == k1) &&
                           (m0_2 < 0 || m0_2 == k2) && (m0_3 < 0 || m0_3 == k3);
            uint32_t eq1 = ((todo >> r1) & 1u) && (m1_0 < 0 || m1_0 == k0) && (m1_1 < 0 || m1_1 == k1) &&
                           (m1_2 < 0 || m1_2 == k2) && (m1_3 < 0 || m1_3 == k3);
            eq0 &= __shfl_xor_sync(0xffffffffu, eq0, 1);
            eq0 &= __shfl_xor_sync(0xffffffffu, eq0, 2);
            eq1 &= __shfl_xor_sync(0xffffffffu, eq1, 1);
            eq1 &= __shfl_xor_sync(0xffffffffu, eq1, 2);
            const uint32_t matched = __reduce_or_sync(0xffffffffu, (eq0 ? (1u << r0) : 0u) | (eq1 ? (1u << r1) : 0u));
            todo &= ~matched;
            if (__all_sync(0xffffffffu, k0 < 0 && k1 < 0 && k2 < 0 && k3 < 0)) continue;
            const int rk0 = k0 < 0 ? 80 : k0, rk1 = k1 < 0 ? 80 : k1;
            const int rk2 = k2 < 0 ? 80 : k2, rk3 = k3 < 0 ? 80 : k3;
            const uint16_t* p0p = reinterpret_cast<const uint16_t*>(wsmem + rk0 * 16) + g;
            const uint16_t* p1p = reinterpret_cast<const uint16_t*>(wsmem + rk1 * 16) + g;
            const uint16_t* p2p = reinterpret_cast<const uint16_t*>(wsmem + rk2 * 16) + g;
            const uint16_t* p3p = reinterpret_cast<const uint16_t*>(wsmem + rk3 * 16) + g;
            const int x0 = rk0 & 7, x1 = rk1 & 7, x2 = rk2 & 7, x3 = rk3 & 7;
#pragma unroll
            for (int i = 0; i < C; ++i) {
                const uint32_t b0 =
                    static_cast<uint32_t>(p0p[(i ^ x0) * 8]) | (static_cast<uint32_t>(p1p[(i ^ x1) * 8]) << 16);
                const uint32_t b1 =
                    static_cast<uint32_t>(p2p[(i ^ x2) * 8]) | (static_cast<uint32_t>(p3p[(i ^ x3) * 8]) << 16);
                float tmp[4] = {o[i][0], o[i][1], o[i][2], o[i][3]};
                mma(tmp, paj, b0, b1);
                if (eq0) {
                    o[i][0] = tmp[0];
                    o[i][1] = tmp[1];
                }
                if (eq1) {
                    o[i][2] = tmp[2];
                    o[i][3] = tmp[3];
                }
            }
        }
    };

    // 3a. Logical tail tile `whole` (columns 0..63).
    {
        const int base_pos = whole * BN;
        float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int col = 8 * n + 2 * qd + (e & 1);
                const int lpos = base_pos + col;
                const bool is_r1 = e >= 2;
                const int lo_r = is_r1 ? lo1 : lo0;
                float raw = -INFINITY;
                bool ok = false;
                if (col < rem) {
                    if (lpos >= lo_r) {
                        raw = sc[n][e];
                        ok = true;
                    }
                } else {
                    const int row = is_r1 ? r1 : r0;
                    const int pk = pk_of(row, col - rem);
                    if (pk >= 0 && lpos >= lo_r) {
                        raw = tbuf[warp][row][pk];
                        ok = true;
                    }
                }
                sc[n][e] = ok ? __fmul_rn(raw, scale) : -INFINITY;
            }
            tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
            tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
        }
        for (int x = 1; x <= 2; x *= 2) {
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, x));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, x));
        }
        const bool act0 = tm0 != -INFINITY, act1 = tm1 != -INFINITY;
        const float n0 = act0 ? fmaxf(m0, tm0) : m0, n1 = act1 ? fmaxf(m1, tm1) : m1;
        const float a0 = act0 ? (m0 == -INFINITY ? 0.0f : texp(__fsub_rn(m0, n0))) : 1.0f;
        const float a1 = act1 ? (m1 == -INFINITY ? 0.0f : texp(__fsub_rn(m1, n1))) : 1.0f;
        m0 = n0, m1 = n1;
        auto eval_tail = [&](int n, float& w0, float& w1) {
            const float v0 = (act0 && sc[n][0] != -INFINITY) ? texp(__fsub_rn(sc[n][0], m0)) : 0.0f;
            const float v1 = (act0 && sc[n][1] != -INFINITY) ? texp(__fsub_rn(sc[n][1], m0)) : 0.0f;
            const float v2 = (act1 && sc[n][2] != -INFINITY) ? texp(__fsub_rn(sc[n][2], m1)) : 0.0f;
            const float v3 = (act1 && sc[n][3] != -INFINITY) ? texp(__fsub_rn(sc[n][3], m1)) : 0.0f;
            w0 = wgqa_qsum(__fadd_rn(v0, v1));
            w1 = wgqa_qsum(__fadd_rn(v2, v3));
            sc[n][0] = __uint_as_float(pack(v0, v1));
            sc[n][1] = __uint_as_float(pack(v2, v3));
        };
        float w0a, w1a, w0b, w1b;
        eval_tail(0, w0a, w1a);
        eval_tail(4, w0b, w1b);
        const float s0_04 = __fadd_rn(w0a, w0b), s1_04 = __fadd_rn(w1a, w1b);
        eval_tail(2, w0a, w1a);
        eval_tail(6, w0b, w1b);
        const float s0_ev = __fadd_rn(s0_04, __fadd_rn(w0a, w0b)), s1_ev = __fadd_rn(s1_04, __fadd_rn(w1a, w1b));
        eval_tail(1, w0a, w1a);
        eval_tail(5, w0b, w1b);
        const float s0_15 = __fadd_rn(w0a, w0b), s1_15 = __fadd_rn(w1a, w1b);
        eval_tail(3, w0a, w1a);
        eval_tail(7, w0b, w1b);
        const float s0_od = __fadd_rn(s0_15, __fadd_rn(w0a, w0b)), s1_od = __fadd_rn(s1_15, __fadd_rn(w1a, w1b));
        l0 = __fmaf_rn(l0, a0, __fadd_rn(s0_ev, s0_od));
        l1 = __fmaf_rn(l1, a1, __fadd_rn(s1_ev, s1_od));

#pragma unroll
        for (int i = 0; i < C; ++i) {
            o[i][0] = __fmul_rn(o[i][0], a0), o[i][1] = __fmul_rn(o[i][1], a0);
            o[i][2] = __fmul_rn(o[i][2], a1), o[i][3] = __fmul_rn(o[i][3], a1);
        }

        const int j_lo = rem / 16;
        const int j_hi = min(3, (rem + W_init - 1) / 16);
        auto get_pa = [&](int j, uint32_t (&paj)[4]) {
            if (j == 0) { paj[0] = __float_as_uint(sc[0][0]), paj[1] = __float_as_uint(sc[0][1]), paj[2] = __float_as_uint(sc[1][0]), paj[3] = __float_as_uint(sc[1][1]); }
            else if (j == 1) { paj[0] = __float_as_uint(sc[2][0]), paj[1] = __float_as_uint(sc[2][1]), paj[2] = __float_as_uint(sc[3][0]), paj[3] = __float_as_uint(sc[3][1]); }
            else if (j == 2) { paj[0] = __float_as_uint(sc[4][0]), paj[1] = __float_as_uint(sc[4][1]), paj[2] = __float_as_uint(sc[5][0]), paj[3] = __float_as_uint(sc[5][1]); }
            else { paj[0] = __float_as_uint(sc[6][0]), paj[1] = __float_as_uint(sc[6][1]), paj[2] = __float_as_uint(sc[7][0]), paj[3] = __float_as_uint(sc[7][1]); }
        };
#pragma unroll 1
        for (int j = 0; j < j_lo; ++j) {
            uint32_t paj[4];
            get_pa(j, paj);
#pragma unroll
            for (int i = 0; i < C; i += 2) {
                uint32_t b[4];
                ldmatrix4t(b, wsmem + sw<D>(16 * j + 8 * (mt % 2) + lane % 8, i + mt / 2));
                mma(o[i], paj, b[0], b[1]);
                mma(o[i + 1], paj, b[2], b[3]);
            }
        }
#pragma unroll 1
        for (int j = j_lo; j <= j_hi; ++j) {
            uint32_t paj[4];
            get_pa(j, paj);
            accum_tree_chunk(16 * j, paj);
        }
    }

    // 3b. Logical tail tile `whole + 1` (only columns 0..15 can have col - rem < W_init <= 16).
    if (has_t1) {
        const int base_pos = (whole + 1) * BN;
        float sc1[2][4];
        float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int lc = 8 * n + 2 * qd + (e & 1);
                const int lpos = base_pos + lc;
                const bool is_r1 = e >= 2;
                const int lo_r = is_r1 ? lo1 : lo0;
                const int row = is_r1 ? r1 : r0;
                const int pk = pk_of(row, BN + lc - rem);
                sc1[n][e] = (pk >= 0 && lpos >= lo_r) ? __fmul_rn(tbuf[warp][row][pk], scale) : -INFINITY;
            }
            tm0 = fmaxf(tm0, fmaxf(sc1[n][0], sc1[n][1]));
            tm1 = fmaxf(tm1, fmaxf(sc1[n][2], sc1[n][3]));
        }
        for (int x = 1; x <= 2; x *= 2) {
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, x));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, x));
        }
        const bool act0 = tm0 != -INFINITY, act1 = tm1 != -INFINITY;
        const float n0 = act0 ? fmaxf(m0, tm0) : m0, n1 = act1 ? fmaxf(m1, tm1) : m1;
        const float a0 = act0 ? (m0 == -INFINITY ? 0.0f : texp(__fsub_rn(m0, n0))) : 1.0f;
        const float a1 = act1 ? (m1 == -INFINITY ? 0.0f : texp(__fsub_rn(m1, n1))) : 1.0f;
        uint32_t pa1[4];
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const float v0 = (act0 && sc1[n][0] != -INFINITY) ? texp(__fsub_rn(sc1[n][0], n0)) : 0.0f;
            const float v1 = (act0 && sc1[n][1] != -INFINITY) ? texp(__fsub_rn(sc1[n][1], n0)) : 0.0f;
            const float v2 = (act1 && sc1[n][2] != -INFINITY) ? texp(__fsub_rn(sc1[n][2], n1)) : 0.0f;
            const float v3 = (act1 && sc1[n][3] != -INFINITY) ? texp(__fsub_rn(sc1[n][3], n1)) : 0.0f;
            s0 = __fadd_rn(s0, wgqa_qsum(__fadd_rn(v0, v1)));
            s1 = __fadd_rn(s1, wgqa_qsum(__fadd_rn(v2, v3)));
            pa1[2 * n] = pack(v0, v1);
            pa1[2 * n + 1] = pack(v2, v3);
        }
        l0 = __fmaf_rn(l0, a0, s0);
        l1 = __fmaf_rn(l1, a1, s1);
        m0 = n0;
        m1 = n1;

#pragma unroll
        for (int i = 0; i < C; ++i) {
            o[i][0] = __fmul_rn(o[i][0], a0), o[i][1] = __fmul_rn(o[i][1], a0);
            o[i][2] = __fmul_rn(o[i][2], a1), o[i][3] = __fmul_rn(o[i][3], a1);
        }

        accum_tree_chunk(BN, pa1);
    }

    int by_e, bx_e;
    asm volatile("mov.u32 %0, %%ctaid.y; mov.u32 %1, %%ctaid.x;" : "=r"(by_e), "=r"(bx_e));
    const int flat_e = by_e * static_cast<int>(gridDim.x) + bx_e;
    const int hy_e = flat_e % static_cast<int>(gridDim.y), seg_e = flat_e / static_cast<int>(gridDim.y);
    const int head = (hy_e / (G / WARPS)) * G + (hy_e % (G / WARPS)) * WARPS + warp;
    const int W = sg.ROWS[seg_e];
    const int64_t h_stride = static_cast<int64_t>(H) * D;
    __nv_bfloat16* out_h = out + (static_cast<int64_t>(sg.ROW0[seg_e]) * H + head) * D;
#pragma unroll
    for (int i = 0; i < C; ++i) {
        const int d = 8 * i + 2 * qd;
        if (r0 < W)
            *reinterpret_cast<uint32_t*>(out_h + static_cast<int64_t>(r0) * h_stride + d) =
                pack(tdiv(o[i][0], l0), tdiv(o[i][1], l0));
        if (r1 < W)
            *reinterpret_cast<uint32_t*>(out_h + static_cast<int64_t>(r1) * h_stride + d) =
                pack(tdiv(o[i][2], l1), tdiv(o[i][3], l1));
    }
    tf_common::pdl_launch();
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define WGQA_TREE_MIN_BLKS 3
#else
#define WGQA_TREE_MIN_BLKS 2
#endif
extern "C" __global__ void __launch_bounds__(WGQA_THREADS, WGQA_TREE_MIN_BLKS)
    tf_wattn_gqa_128_tree_segs(const WgqaSegs sg, const __nv_bfloat16* __restrict__ q,
                               const __nv_bfloat16* __restrict__ kc, const __nv_bfloat16* __restrict__ vc,
                               const int* __restrict__ slot_ptr, const uint16_t* __restrict__ anc_mask,
                               const uint8_t* __restrict__ depth_ptr, __nv_bfloat16* __restrict__ out, int H, int HK,
                               int G, float scale, int win, int ring) {
    wgqa_tree_segs_rows(sg, q, kc, vc, slot_ptr, anc_mask, depth_ptr, out, H, HK, G, scale, win, ring);
}
