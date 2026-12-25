// Exact logical-tile tree verify SWA GQA attention (100% bit-identical to 1-row plain decode for every tree and p0).
#pragma once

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
    // Slot 1 [16384..20480): tile whole+1 rows 0..15; row 80 [20480..20736): zero sentinel; [24576..29696): tbuf/pklut.
    float (*tbuf)[16][16] = reinterpret_cast<float (*)[16][16]>(reinterpret_cast<char*>(wsmem) + 24576);
    int8_t (*pklut)[16][16] = reinterpret_cast<int8_t (*)[16][16]>(reinterpret_cast<char*>(wsmem) + 28672);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, qd = lane % 4, mt = lane / 8;
    const int flat = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
    const int hy = flat % static_cast<int>(gridDim.y), seg = flat / static_cast<int>(gridDim.y);
    const int groups = G / WARPS;
    const int hk = hy / groups, head = hk * G + (hy % groups) * WARPS + warp;
    const int row_base = sg.ROW0[seg], W_init = sg.ROWS[seg];
    if (W_init <= 0) return;
    const int p0 = sg.META[seg][0];
    const int slot = slot_ptr ? slot_ptr[row_base] : 0;

    const int t0 = win > 0 ? max(p0 - win + 1, 0) / BN : 0;
    const int whole = p0 / BN;
    const int rem = p0 - whole * BN;
    const bool has_t1 = (rem + W_init) > BN;
    const int r0 = g, r1 = g + 8;

    auto stage_tile = [&](int tile, int is_v, int slot_idx, auto check_limit, auto rows16_only) {
        constexpr bool CHK = decltype(check_limit)::value;
        constexpr bool R16 = decltype(rows16_only)::value;
        constexpr int NITEMS = R16 ? (16 * C) : ITEM;
        const int key0 = tile * BN;
        const int base = ring > 0 ? key0 % ring : key0;
        const __nv_bfloat16* src = (is_v ? vc : kc) + static_cast<int64_t>(slot) * ring * HK * D;
        const int lim = p0 + W_init;
#pragma unroll
        for (int j = 0; j < NITEMS / THREADS; ++j) {
            const int i = threadIdx.x + j * THREADS, r = i / C, c = i % C;
            int row = base + r;
            if (ring > 0 && row >= ring) row -= ring;
            const bool in = !CHK || (key0 + r < lim);
            cp16z(wsmem + slot_idx * ITEM + sw<D>(r, c), src + ((int64_t)(in ? row : 0) * HK + hk) * D + c * 8, in);
        }
    };

    uint32_t qa[K16][4];
    {
        const __nv_bfloat16* q_s = q + static_cast<int64_t>(row_base) * H * D;
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(q_s + ((int64_t)min(r0, W_init - 1) * H + head) * D);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(q_s + ((int64_t)min(r1, W_init - 1) * H + head) * D);
#pragma unroll
        for (int k = 0; k < K16; ++k) {
            qa[k][0] = r0 < W_init ? q0[8 * k + qd] : 0u;
            qa[k][1] = r1 < W_init ? q1[8 * k + qd] : 0u;
            qa[k][2] = r0 < W_init ? q0[8 * k + qd + 4] : 0u;
            qa[k][3] = r1 < W_init ? q1[8 * k + qd + 4] : 0u;
        }
    }

    float o[C][4];
#pragma unroll
    for (int i = 0; i < C; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    // 1. Whole prefix tiles [t0 .. whole - 1]: keys < p0 have identical physical and logical indices.
    bool prefetched_k = false;
    if (t0 < whole) {
        stage_tile(t0, 0, 0, std::false_type{}, std::false_type{});
        commit();
        auto step_pref = [&](int t, auto masked) {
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
            const int d0 = (MASK && depth_ptr && r0 < W_init) ? static_cast<int>(depth_ptr[row_base + r0]) : r0;
            const int d1 = (MASK && depth_ptr && r1 < W_init) ? static_cast<int>(depth_ptr[row_base + r1]) : r1;
            const int lo0 = win > 0 ? p0 + d0 - win + 1 : 0;
            const int lo1 = win > 0 ? p0 + d1 - win + 1 : 0;
            wgqa_fold<MASK>(sc, t * BN + 2 * qd, lo0, lo1, p0 - 1, p0 - 1, scale, m0, m1, l0, l1, a0, a1);
#pragma unroll
            for (int i = 0; i < C; ++i) {
                o[i][0] = __fmul_rn(o[i][0], a0);
                o[i][1] = __fmul_rn(o[i][1], a0);
                o[i][2] = __fmul_rn(o[i][2], a1);
                o[i][3] = __fmul_rn(o[i][3], a1);
            }
            uint32_t pa[4][4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                pa[j][0] = pack(sc[2 * j][0], sc[2 * j][1]);
                pa[j][1] = pack(sc[2 * j][2], sc[2 * j][3]);
                pa[j][2] = pack(sc[2 * j + 1][0], sc[2 * j + 1][1]);
                pa[j][3] = pack(sc[2 * j + 1][2], sc[2 * j + 1][3]);
            }
            cp_wait<0>();
            __syncthreads();
            if (t + 1 < whole) {
                stage_tile(t + 1, 0, 0, std::false_type{}, std::false_type{});
            } else {
                stage_tile(whole, 0, 0, std::true_type{}, std::false_type{});
                prefetched_k = true;
            }
            commit();
            const uint4* vs = wsmem + ITEM;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int i = 0; i < C; i += 2) {
                    uint32_t b[4];
                    ldmatrix4t(b, vs + sw<D>(16 * j + 8 * (mt % 2) + lane % 8, i + mt / 2));
                    mma(o[i], pa[j], b[0], b[1]);
                    mma(o[i + 1], pa[j], b[2], b[3]);
                }
            }
        };
        const int hi_lo = win > 0 ? p0 + W_init - 1 - win + 1 : 0;
        const int wlo = min(whole, max(t0, hi_lo > 0 ? (hi_lo + BN - 1) / BN : 0));
        int t = t0;
        for (; t < wlo; ++t) step_pref(t, std::true_type{});
        for (; t < whole; ++t) step_pref(t, std::false_type{});
    }

    // 2. Tail Q*K scores on physical tile `whole + 1` (if rem + W_init > 64) then `whole`, keeping peak regs minimal.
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
        float c0[8], c1[8];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            sc[n][0] = (act0 && sc[n][0] != -INFINITY) ? texp(__fsub_rn(sc[n][0], n0)) : 0.0f;
            sc[n][1] = (act0 && sc[n][1] != -INFINITY) ? texp(__fsub_rn(sc[n][1], n0)) : 0.0f;
            sc[n][2] = (act1 && sc[n][2] != -INFINITY) ? texp(__fsub_rn(sc[n][2], n1)) : 0.0f;
            sc[n][3] = (act1 && sc[n][3] != -INFINITY) ? texp(__fsub_rn(sc[n][3], n1)) : 0.0f;
            c0[n] = __fadd_rn(sc[n][0], sc[n][1]);
            c1[n] = __fadd_rn(sc[n][2], sc[n][3]);
        }
        l0 = __fmaf_rn(l0, a0, rowsum(c0));
        l1 = __fmaf_rn(l1, a1, rowsum(c1));
        m0 = n0;
        m1 = n1;

        uint32_t pa[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            pa[j][0] = pack(sc[2 * j][0], sc[2 * j][1]);
            pa[j][1] = pack(sc[2 * j][2], sc[2 * j][3]);
            pa[j][2] = pack(sc[2 * j + 1][0], sc[2 * j + 1][1]);
            pa[j][3] = pack(sc[2 * j + 1][2], sc[2 * j + 1][3]);
        }

#pragma unroll
        for (int i = 0; i < C; ++i) {
            o[i][0] = __fmul_rn(o[i][0], a0);
            o[i][1] = __fmul_rn(o[i][1], a0);
            o[i][2] = __fmul_rn(o[i][2], a1);
            o[i][3] = __fmul_rn(o[i][3], a1);
        }

        const int j_lo = rem / 16;
        const int j_hi = min(3, (rem + W_init - 1) / 16);
        auto get_pa = [&](int j, uint32_t (&paj)[4]) {
            if (j == 0) {
                paj[0] = pa[0][0], paj[1] = pa[0][1], paj[2] = pa[0][2], paj[3] = pa[0][3];
            } else if (j == 1) {
                paj[0] = pa[1][0], paj[1] = pa[1][1], paj[2] = pa[1][2], paj[3] = pa[1][3];
            } else if (j == 2) {
                paj[0] = pa[2][0], paj[1] = pa[2][1], paj[2] = pa[2][2], paj[3] = pa[2][3];
            } else {
                paj[0] = pa[3][0], paj[1] = pa[3][1], paj[2] = pa[3][2], paj[3] = pa[3][3];
            }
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
        float c0[8] = {}, c1[8] = {};
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            sc1[n][0] = (act0 && sc1[n][0] != -INFINITY) ? texp(__fsub_rn(sc1[n][0], n0)) : 0.0f;
            sc1[n][1] = (act0 && sc1[n][1] != -INFINITY) ? texp(__fsub_rn(sc1[n][1], n0)) : 0.0f;
            sc1[n][2] = (act1 && sc1[n][2] != -INFINITY) ? texp(__fsub_rn(sc1[n][2], n1)) : 0.0f;
            sc1[n][3] = (act1 && sc1[n][3] != -INFINITY) ? texp(__fsub_rn(sc1[n][3], n1)) : 0.0f;
            c0[n] = __fadd_rn(sc1[n][0], sc1[n][1]);
            c1[n] = __fadd_rn(sc1[n][2], sc1[n][3]);
        }
        l0 = __fmaf_rn(l0, a0, rowsum(c0));
        l1 = __fmaf_rn(l1, a1, rowsum(c1));
        m0 = n0;
        m1 = n1;

        const uint32_t pa1[4] = {
            pack(sc1[0][0], sc1[0][1]),
            pack(sc1[0][2], sc1[0][3]),
            pack(sc1[1][0], sc1[1][1]),
            pack(sc1[1][2], sc1[1][3]),
        };

#pragma unroll
        for (int i = 0; i < C; ++i) {
            o[i][0] = __fmul_rn(o[i][0], a0);
            o[i][1] = __fmul_rn(o[i][1], a0);
            o[i][2] = __fmul_rn(o[i][2], a1);
            o[i][3] = __fmul_rn(o[i][3], a1);
        }

        accum_tree_chunk(BN, pa1);
    }

    const int W = sg.ROWS[seg];
    __nv_bfloat16* out_s = out + static_cast<int64_t>(sg.ROW0[seg]) * H * D;
#pragma unroll
    for (int i = 0; i < C; ++i) {
        const int d = 8 * i + 2 * qd;
        if (r0 < W)
            *reinterpret_cast<uint32_t*>(out_s + ((int64_t)r0 * H + head) * D + d) =
                pack(tdiv(o[i][0], l0), tdiv(o[i][1], l0));
        if (r1 < W)
            *reinterpret_cast<uint32_t*>(out_s + ((int64_t)r1 * H + head) * D + d) =
                pack(tdiv(o[i][2], l1), tdiv(o[i][3], l1));
    }
}

extern "C" __global__ void __launch_bounds__(WGQA_THREADS, 2)
    tf_wattn_gqa_128_tree_segs(const WgqaSegs sg, const __nv_bfloat16* __restrict__ q,
                               const __nv_bfloat16* __restrict__ kc, const __nv_bfloat16* __restrict__ vc,
                               const int* __restrict__ slot_ptr, const uint16_t* __restrict__ anc_mask,
                               const uint8_t* __restrict__ depth_ptr, __nv_bfloat16* __restrict__ out, int H, int HK,
                               int G, float scale, int win, int ring) {
    wgqa_tree_segs_rows(sg, q, kc, vc, slot_ptr, anc_mask, depth_ptr, out, H, HK, G, scale, win, ring);
}
