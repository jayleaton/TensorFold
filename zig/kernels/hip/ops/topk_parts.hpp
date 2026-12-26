#pragma once

// Two-pass split-vocab exact top-k (included inside draw.hpp's anonymous namespace).

constexpr int kTopkPartThreads = 256;
constexpr int kTopkPartPer = 4096;
constexpr int kTopkPartMaxK = 64;

__device__ __forceinline__ bool topk_pair_better(uint32_t ka, int ia, uint32_t kb, int ib) {
    return ka > kb || (ka == kb && ia < ib);
}

__device__ __forceinline__ uint32_t topk_wave_sort_desc(uint32_t v) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool desc = (lane & size) == 0;
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const uint32_t other = __shfl_xor(v, stride, 32);
            const bool pick_max = (desc == ((lane & stride) == 0));
            v = pick_max ? max(v, other) : min(v, other);
        }
    }
    return v;
}

__device__ __forceinline__ void topk_wave_sort_pairs_desc(uint32_t& k, int& id, uint16_t& b) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool desc = (lane & size) == 0;
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const uint32_t ok = __shfl_xor(k, stride, 32);
            const int oi = __shfl_xor(id, stride, 32);
            const uint16_t ob = static_cast<uint16_t>(__shfl_xor(static_cast<int>(b), stride, 32));
            const bool want_better = (desc == ((lane & stride) == 0));
            const bool other_better = topk_pair_better(ok, oi, k, id);
            if (want_better ? other_better : !other_better) {
                k = ok;
                id = oi;
                b = ob;
            }
        }
    }
}

__device__ __forceinline__ void topk_excl_scan3_256(int g, int e0, int e1, int* wsum, int& og, int& oe0, int& oe1,
                                                    int& tg, int& te0, int& te1) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    int xg = g, xe0 = e0, xe1 = e1;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int ug = __shfl_up(xg, off, 32);
        const int ue0 = __shfl_up(xe0, off, 32);
        const int ue1 = __shfl_up(xe1, off, 32);
        if (lane >= off) {
            xg += ug;
            xe0 += ue0;
            xe1 += ue1;
        }
    }
    if (lane == 31) {
        wsum[wave] = xg;
        wsum[8 + wave] = xe0;
        wsum[16 + wave] = xe1;
    }
    __syncthreads();
    int pg = 0, pe0 = 0, pe1 = 0, sg = 0, se0 = 0, se1 = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const int wg = wsum[w], we0 = wsum[8 + w], we1 = wsum[16 + w];
        if (w < wave) {
            pg += wg;
            pe0 += we0;
            pe1 += we1;
        }
        sg += wg;
        se0 += we0;
        se1 += we1;
    }
    og = pg + xg - g;
    oe0 = pe0 + xe0 - e0;
    oe1 = pe1 + xe1 - e1;
    tg = sg;
    te0 = se0;
    te1 = se1;
}

template <int N>
__device__ __forceinline__ void topk_bitonic_u32(uint32_t* s) {
    const int t = threadIdx.x;
    for (int size = 2; size <= N; size <<= 1) {
        const bool desc = (t & size) == 0;
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
            const int ixj = t ^ stride;
            if (t < N && ixj > t) {
                const uint32_t a = s[t], b = s[ixj];
                if (desc ? (a < b) : (a > b)) {
                    s[t] = b;
                    s[ixj] = a;
                }
            }
        }
    }
    __syncthreads();
}

template <int N>
__device__ __forceinline__ void topk_bitonic_pairs(uint32_t* sk, int* si, uint16_t* sb) {
    const int t = threadIdx.x;
    for (int size = 2; size <= N; size <<= 1) {
        const bool desc = (t & size) == 0;
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
            const int ixj = t ^ stride;
            if (t < N && ixj > t) {
                const uint32_t ka = sk[t], kb = sk[ixj];
                const int ia = si[t], ib = si[ixj];
                if (desc ? topk_pair_better(kb, ib, ka, ia) : topk_pair_better(ka, ia, kb, ib)) {
                    sk[t] = kb;
                    sk[ixj] = ka;
                    si[t] = ib;
                    si[ixj] = ia;
                    const uint16_t ba = sb[t];
                    sb[t] = sb[ixj];
                    sb[ixj] = ba;
                }
            }
        }
    }
    __syncthreads();
}

// Exact 3-barrier wave-merge k-th largest (k <= 32) of 256 u32 keys.
__device__ __forceinline__ uint32_t topk_kth_256_le32(uint32_t tmax, int k, uint32_t (&s_ck)[256],
                                                      uint32_t (&s_meta)[4]) {
    const int t = threadIdx.x;
    const int lane = t & 31, wave = t >> 5;
    s_ck[t] = topk_wave_sort_desc(tmax);
    __syncthreads();
    if (wave < 4) {
        const uint32_t a = s_ck[(wave * 2) * 32 + lane];
        const uint32_t b = s_ck[(wave * 2 + 1) * 32 + (31 - lane)];
        s_ck[wave * 32 + lane] = topk_wave_sort_desc(max(a, b));
    }
    __syncthreads();
    if (wave < 2) {
        const uint32_t a = s_ck[(wave * 2) * 32 + lane];
        const uint32_t b = s_ck[(wave * 2 + 1) * 32 + (31 - lane)];
        s_ck[wave * 32 + lane] = topk_wave_sort_desc(max(a, b));
    }
    __syncthreads();
    if (wave == 0) {
        const uint32_t m = topk_wave_sort_desc(max(s_ck[lane], s_ck[32 + (31 - lane)]));
        if (lane == k - 1) s_meta[0] = m;
    }
    __syncthreads();
    return s_meta[0];
}

// Exact 3-barrier wave-merge top-32 of up to 256 (key, id, bits) pairs (1 element/thread).
__device__ __forceinline__ void topk_merge_pairs_256_le32(uint32_t ck, int ci, uint16_t cb, uint32_t (&s_ck)[256],
                                                          int (&s_ci)[256], uint16_t (&s_cb)[256]) {
    const int t = threadIdx.x;
    const int lane = t & 31, wave = t >> 5;
    topk_wave_sort_pairs_desc(ck, ci, cb);
    s_ck[t] = ck;
    s_ci[t] = ci;
    s_cb[t] = cb;
    __syncthreads();
    if (wave < 4) {
        const int ia = (wave * 2) * 32 + lane, ib = (wave * 2 + 1) * 32 + (31 - lane);
        uint32_t ka = s_ck[ia], kb = s_ck[ib];
        int ida = s_ci[ia], idb = s_ci[ib];
        uint16_t ba = s_cb[ia], bb = s_cb[ib];
        if (topk_pair_better(kb, idb, ka, ida)) { ka = kb; ida = idb; ba = bb; }
        topk_wave_sort_pairs_desc(ka, ida, ba);
        s_ck[wave * 32 + lane] = ka;
        s_ci[wave * 32 + lane] = ida;
        s_cb[wave * 32 + lane] = ba;
    }
    __syncthreads();
    if (wave < 2) {
        const int ia = (wave * 2) * 32 + lane, ib = (wave * 2 + 1) * 32 + (31 - lane);
        uint32_t ka = s_ck[ia], kb = s_ck[ib];
        int ida = s_ci[ia], idb = s_ci[ib];
        uint16_t ba = s_cb[ia], bb = s_cb[ib];
        if (topk_pair_better(kb, idb, ka, ida)) { ka = kb; ida = idb; ba = bb; }
        topk_wave_sort_pairs_desc(ka, ida, ba);
        s_ck[wave * 32 + lane] = ka;
        s_ci[wave * 32 + lane] = ida;
        s_cb[wave * 32 + lane] = ba;
    }
    __syncthreads();
    if (wave == 0) {
        const int ia = lane, ib = 32 + (31 - lane);
        uint32_t ka = s_ck[ia], kb = s_ck[ib];
        int ida = s_ci[ia], idb = s_ci[ib];
        uint16_t ba = s_cb[ia], bb = s_cb[ib];
        if (topk_pair_better(kb, idb, ka, ida)) { ka = kb; ida = idb; ba = bb; }
        topk_wave_sort_pairs_desc(ka, ida, ba);
        s_ci[lane] = ida;
        s_cb[lane] = ba;
    }
    __syncthreads();
}

// Fast 2-barrier wave-merge top-32 of up to 64 pairs already in s_ck/s_ci/s_cb[0..63].
__device__ __forceinline__ void topk_merge_pairs_64_le32(uint32_t (&s_ck)[256], int (&s_ci)[256],
                                                         uint16_t (&s_cb)[256]) {
    const int t = threadIdx.x;
    const int lane = t & 31, wave = t >> 5;
    __syncthreads();
    if (wave < 2) {
        uint32_t ck = s_ck[t];
        int ci = s_ci[t];
        uint16_t cb = s_cb[t];
        topk_wave_sort_pairs_desc(ck, ci, cb);
        s_ck[t] = ck;
        s_ci[t] = ci;
        s_cb[t] = cb;
    }
    __syncthreads();
    if (wave == 0) {
        const int ia = lane, ib = 32 + (31 - lane);
        uint32_t ka = s_ck[ia], kb = s_ck[ib];
        int ida = s_ci[ia], idb = s_ci[ib];
        uint16_t ba = s_cb[ia], bb = s_cb[ib];
        if (topk_pair_better(kb, idb, ka, ida)) { ka = kb; ida = idb; ba = bb; }
        topk_wave_sort_pairs_desc(ka, ida, ba);
        s_ci[lane] = ida;
        s_cb[lane] = ba;
    }
    __syncthreads();
}

// Exact top-k (1 <= k <= 64) over up to 4096 register-held elements (16/thread, half 0 then half 1 in ascending id
// order for equal keys). Writes k winners sorted by (value desc, id asc) into s_ci[0..k-1] and s_cb[0..k-1].
template <typename IdFn>
__device__ __forceinline__ void topk_select_256_fn(const uint16_t (&r_bits)[16], IdFn id_at, int k,
                                                   uint32_t (&s_ck)[256], int (&s_ci)[256], uint16_t (&s_cb)[256],
                                                   int (&s_w)[24], uint32_t (&s_meta)[4]) {
    const int t = threadIdx.x;
    const int lane = t & 31, wave = t >> 5;
    uint32_t tmax = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        if (id_at(j) >= 0) {
            const uint32_t vk = order_key(r_bits[j]) + 1u;
            if (vk > tmax) tmax = vk;
        }
    }
    uint32_t tau = 0;
    if (k <= 16) {
        const uint32_t ws = topk_wave_sort_desc(tmax);
        if (lane < 4) s_ck[wave * 4 + lane] = ws;
        __syncthreads();
        if (t < 32) {
            const uint32_t top32 = topk_wave_sort_desc(s_ck[t]);
            if (t == k - 1) s_meta[0] = top32;
        }
        __syncthreads();
        tau = s_meta[0];
    } else if (k <= 32) {
        tau = topk_kth_256_le32(tmax, k, s_ck, s_meta);
    } else {
        s_ck[t] = tmax;
        topk_bitonic_u32<256>(s_ck);
        tau = s_ck[k - 1];
    }
    if (tau == 0) tau = 1u;

    int my_gt = 0, my_eq0 = 0, my_eq1 = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (id_at(j) >= 0) {
            const uint32_t vk = order_key(r_bits[j]) + 1u;
            my_gt += (vk > tau);
            my_eq0 += (vk == tau);
        }
    }
#pragma unroll
    for (int j = 8; j < 16; ++j) {
        if (id_at(j) >= 0) {
            const uint32_t vk = order_key(r_bits[j]) + 1u;
            my_gt += (vk > tau);
            my_eq1 += (vk == tau);
        }
    }
    s_ck[t] = 0;
    s_ci[t] = -1;
    s_cb[t] = 0;
    int gt_off = 0, eq0_off = 0, eq1_off = 0, tot_gt = 0, tot_eq0 = 0, tot_eq1 = 0;
    topk_excl_scan3_256(my_gt, my_eq0, my_eq1, s_w, gt_off, eq0_off, eq1_off, tot_gt, tot_eq0, tot_eq1);

    if (tot_gt > 256) {
        // Rare adversarial fallback: 2-pass 8-bit radix over register-held elements (zero global reads).
        __syncthreads();
        s_ck[t] = 0;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (id_at(j) >= 0) atomicAdd(&s_ck[order_key(r_bits[j]) >> 8], 1u);
        }
        __syncthreads();
        if (t == 0) {
            int above = 0, b = 255;
            for (; b > 0 && above + static_cast<int>(s_ck[b]) < k; --b) above += static_cast<int>(s_ck[b]);
            s_meta[0] = static_cast<uint32_t>(b);
            s_meta[2] = static_cast<uint32_t>(above);
        }
        __syncthreads();
        const uint32_t high = s_meta[0];
        s_ck[t] = 0;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (id_at(j) >= 0) {
                const uint32_t key = order_key(r_bits[j]);
                if ((key >> 8) == high) atomicAdd(&s_ck[key & 255u], 1u);
            }
        }
        __syncthreads();
        if (t == 0) {
            int above = static_cast<int>(s_meta[2]), b = 255;
            for (; b > 0 && above + static_cast<int>(s_ck[b]) < k; --b) above += static_cast<int>(s_ck[b]);
            s_meta[1] = static_cast<uint32_t>(b);
            s_meta[2] = static_cast<uint32_t>(above);
        }
        __syncthreads();
        tau = ((high << 8) | s_meta[1]) + 1u;
        my_gt = 0;
        my_eq0 = 0;
        my_eq1 = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (id_at(j) >= 0) {
                const uint32_t vk = order_key(r_bits[j]) + 1u;
                my_gt += (vk > tau);
                my_eq0 += (vk == tau);
            }
        }
#pragma unroll
        for (int j = 8; j < 16; ++j) {
            if (id_at(j) >= 0) {
                const uint32_t vk = order_key(r_bits[j]) + 1u;
                my_gt += (vk > tau);
                my_eq1 += (vk == tau);
            }
        }
        s_ck[t] = 0;
        s_ci[t] = -1;
        s_cb[t] = 0;
        topk_excl_scan3_256(my_gt, my_eq0, my_eq1, s_w, gt_off, eq0_off, eq1_off, tot_gt, tot_eq0, tot_eq1);
    }

    if (tot_gt < k) {
        const int take = k - tot_gt;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int id = id_at(j);
            if (id >= 0) {
                const uint32_t vk = order_key(r_bits[j]) + 1u;
                if (vk > tau) {
                    const int slot = gt_off++;
                    s_ck[slot] = vk;
                    s_ci[slot] = id;
                    s_cb[slot] = r_bits[j];
                } else if (vk == tau) {
                    const int rank = eq0_off++;
                    if (rank < take) {
                        const int slot = tot_gt + rank;
                        s_ck[slot] = vk;
                        s_ci[slot] = id;
                        s_cb[slot] = r_bits[j];
                    }
                }
            }
        }
#pragma unroll
        for (int j = 8; j < 16; ++j) {
            const int id = id_at(j);
            if (id >= 0) {
                const uint32_t vk = order_key(r_bits[j]) + 1u;
                if (vk > tau) {
                    const int slot = gt_off++;
                    s_ck[slot] = vk;
                    s_ci[slot] = id;
                    s_cb[slot] = r_bits[j];
                } else if (vk == tau) {
                    const int rank = tot_eq0 + eq1_off++;
                    if (rank < take) {
                        const int slot = tot_gt + rank;
                        s_ck[slot] = vk;
                        s_ci[slot] = id;
                        s_cb[slot] = r_bits[j];
                    }
                }
            }
        }
        if (k <= 32) {
            __syncthreads();
            if (t < 32) {
                uint32_t ck = s_ck[t];
                int ci = s_ci[t];
                uint16_t cb = s_cb[t];
                topk_wave_sort_pairs_desc(ck, ci, cb);
                s_ci[t] = ci;
                s_cb[t] = cb;
            }
        } else {
            topk_bitonic_pairs<64>(s_ck, s_ci, s_cb);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int id = id_at(j);
            if (id >= 0) {
                const uint32_t vk = order_key(r_bits[j]) + 1u;
                if (vk > tau) {
                    const int slot = gt_off++;
                    s_ck[slot] = vk;
                    s_ci[slot] = id;
                    s_cb[slot] = r_bits[j];
                }
            }
        }
        if (tot_gt <= 32 && k <= 32) {
            __syncthreads();
            if (t < 32) {
                uint32_t ck = s_ck[t];
                int ci = s_ci[t];
                uint16_t cb = s_cb[t];
                topk_wave_sort_pairs_desc(ck, ci, cb);
                s_ci[t] = ci;
                s_cb[t] = cb;
            }
        } else if (tot_gt <= 64 && k <= 32) {
            topk_merge_pairs_64_le32(s_ck, s_ci, s_cb);
        } else if (tot_gt <= 64) {
            topk_bitonic_pairs<64>(s_ck, s_ci, s_cb);
        } else if (k <= 32) {
            __syncthreads();
            topk_merge_pairs_256_le32(s_ck[t], s_ci[t], s_cb[t], s_ck, s_ci, s_cb);
        } else {
            topk_bitonic_pairs<256>(s_ck, s_ci, s_cb);
        }
    }
}

// Pass 1 of split-vocab top-k: exact top-k of slice [part * per, min(n, (part + 1) * per)), per <= 4096, k <= 64.
extern "C" __global__ void __launch_bounds__(kTopkPartThreads)
tf_topk_part(const uint16_t* logits, int n, int per, const int* ks, int stride, int* part_ids, uint16_t* part_vals) {
    const int r = blockIdx.y, p = blockIdx.x, k = ks[r];
    if (k <= 0 || k > stride || k > kTopkPartMaxK) return;
    const uint16_t* row = logits + static_cast<long long>(r) * n;
    const int from = p * per;
    const int len = from < n ? min(per, n - from) : 0;
    const int t = threadIdx.x;
    const int base0 = t * 8;
    const int base1 = 2048 + t * 8;
    const bool full = (len == kTopkPartPer && (reinterpret_cast<uintptr_t>(row + from) & 15u) == 0u);
    uint16_t r_bits[16];
    if (full) {
        const uint4 v0 = *reinterpret_cast<const uint4*>(row + from + base0);
        const uint4 v1 = *reinterpret_cast<const uint4*>(row + from + base1);
        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&v0);
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&v1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            r_bits[j] = p0[j];
            r_bits[8 + j] = p1[j];
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            r_bits[j] = (base0 + j < len) ? row[from + base0 + j] : 0;
            r_bits[8 + j] = (base1 + j < len) ? row[from + base1 + j] : 0;
        }
    }
    __shared__ uint32_t s_ck[256];
    __shared__ int s_ci[256];
    __shared__ uint16_t s_cb[256];
    __shared__ int s_w[24];
    __shared__ uint32_t s_meta[4];
    auto id_at = [=](int j) -> int {
        const int loc = (j < 8) ? (base0 + j) : (base1 + (j - 8));
        return (full || loc < len) ? (from + loc) : -1;
    };
    topk_select_256_fn(r_bits, id_at, k, s_ck, s_ci, s_cb, s_w, s_meta);
    if (t < k) {
        const long long out = (static_cast<long long>(r) * gridDim.x + p) * stride + t;
        part_ids[out] = s_ci[t];
        part_vals[out] = s_cb[t];
    }
}

// Pass 2 of split-vocab top-k: exact top-k over parts * k candidates (parts * k <= 4096, k <= 64).
extern "C" __global__ void __launch_bounds__(kTopkPartThreads)
tf_topk_join(const int* part_ids, const uint16_t* part_vals, int parts, const int* ks, int stride, int* ids,
             uint16_t* values) {
    const int r = blockIdx.x, k = ks[r];
    if (k <= 0 || k > stride || k > kTopkPartMaxK) return;
    const long long base = static_cast<long long>(r) * parts * stride;
    const int total = parts * k;
    const int t = threadIdx.x;
    __shared__ uint32_t s_ck[256];
    __shared__ int s_ci[256];
    __shared__ uint16_t s_cb[256];
    if (total <= 256 && k <= 32) {
        uint32_t ck = 0;
        int ci = -1;
        uint16_t cb = 0;
        if (t < total) {
            const int src = (k == stride) ? t : ((t / k) * stride + (t % k));
            ci = part_ids[base + src];
            cb = part_vals[base + src];
            ck = (ci >= 0) ? (order_key(cb) + 1u) : 0u;
        }
        topk_merge_pairs_256_le32(ck, ci, cb, s_ck, s_ci, s_cb);
        if (t < k) {
            const long long out = static_cast<long long>(r) * stride + t;
            ids[out] = s_ci[t];
            values[out] = s_cb[t];
        }
        return;
    }
    uint16_t r_bits[16];
    int r_id[16];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i0 = t * 8 + j;
        const int i1 = 2048 + t * 8 + j;
        if (i0 < total) {
            const int src = (k == stride) ? i0 : ((i0 / k) * stride + (i0 % k));
            r_id[j] = part_ids[base + src];
            r_bits[j] = part_vals[base + src];
        } else {
            r_id[j] = -1;
            r_bits[j] = 0;
        }
        if (i1 < total) {
            const int src = (k == stride) ? i1 : ((i1 / k) * stride + (i1 % k));
            r_id[8 + j] = part_ids[base + src];
            r_bits[8 + j] = part_vals[base + src];
        } else {
            r_id[8 + j] = -1;
            r_bits[8 + j] = 0;
        }
    }
    __shared__ int s_w[24];
    __shared__ uint32_t s_meta[4];
    auto id_at = [&](int j) -> int { return r_id[j]; };
    topk_select_256_fn(r_bits, id_at, k, s_ck, s_ci, s_cb, s_w, s_meta);
    if (t < k) {
        const long long out = static_cast<long long>(r) * stride + t;
        ids[out] = s_ci[t];
        values[out] = s_cb[t];
    }
}

