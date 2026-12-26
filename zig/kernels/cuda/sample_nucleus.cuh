#pragma once

// Vectorized 128-bit BF16 row maximum for aligned contiguous rows.
__device__ __forceinline__ float row_max(const Row& r, Shared& s) {
    float lm = -INFINITY;
    if (r.V >= 8u && (reinterpret_cast<uintptr_t>(r.L) & 15u) == 0u) {
        const unsigned n8 = r.V >> 3;
        const uint4* L4 = reinterpret_cast<const uint4*>(r.L);
        for (unsigned j = r.t; j < n8; j += TG) {
            const uint4 v4 = L4[j];
            const unsigned u[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
            for (int k = 0; k < 4; k++) {
                lm = fmaxf(lm, __uint_as_float(u[k] << 16) * r.inv_t);
                lm = fmaxf(lm, __uint_as_float(u[k] & 0xFFFF0000u) * r.inv_t);
            }
        }
        for (unsigned i = (n8 << 3) + r.t; i < r.V; i += TG) lm = fmaxf(lm, r.v(i));
    } else {
        for (unsigned i = r.t; i < r.V; i += TG) lm = fmaxf(lm, r.v(i));
    }
    lm = warp_max(lm);
    if (r.lane == 0) s.fsh[r.sg] = lm;
    __syncthreads();
    float m = -INFINITY;
    for (unsigned i = 0; i < NSG; i++) m = fmaxf(m, s.fsh[i]);
    __syncthreads();
    return m;
}

// Probability mass past `b`, limited by `top`, `lo` and `cut`.
template <typename RowT>
__device__ float mass(const RowT& r, float m, float norm, float lo, Mark b, Mark top, Mark cut, bool strict, Shared& s) {
    float x = 0.0f;
    for (unsigned i = r.t; i < r.V; i += TG) {
        const float v = r.v(i);
        if (!(v >= lo)) continue;
        const unsigned k = key(v);
        const bool inside = strict ? (k > cut.key || (k == cut.key && i < cut.id)) : at_or_before(k, i, cut);
        if (after(k, i, b) && at_or_before(k, i, top) && inside) x += expf(v - m) / norm;
    }
    return group_sum(x, r, s);
}

// Each probe keeps the original per-thread addition and warp reduction order.
template <bool BY_ID, typename RowT>
__device__ unsigned probe_digit(const RowT& r, float m, float norm, float lo, float top_p, float cum, Mark b, Mark top,
                                unsigned prefix, unsigned shift, unsigned key_cut, Shared& s) {
    float local[16];
#pragma unroll
    for (unsigned d = 0; d < 16u; d++) local[d] = 0.0f;
    for (unsigned i = r.t; i < r.V; i += TG) {
        const float v = r.v(i);
        if (!(v >= lo)) continue;
        const unsigned k = key(v);
        if (!after(k, i, b) || !at_or_before(k, i, top)) continue;
        const float p = expf(v - m) / norm;
#pragma unroll
        for (unsigned d = 0; d < 16u; d++) {
            const unsigned candidate = prefix | (d << shift);
            if (BY_ID && candidate >= r.V) continue;
            const bool inside = BY_ID ? (k > key_cut || (k == key_cut && i < candidate)) : k >= candidate;
            if (inside) local[d] += p;
        }
    }
#pragma unroll
    for (unsigned d = 0; d < 16u; d++) {
        const float part = warp_sum(local[d]);
        if (r.lane == 0) s.probe[d][r.sg] = part;
    }
    __syncthreads();
    if (r.t == 0) {
        unsigned chosen = BY_ID ? 0u : FULL;
        for (unsigned d = 0; d < 16u; d++) {
            const unsigned candidate = prefix | (d << shift);
            if (BY_ID && candidate >= r.V) continue;
            float total = 0.0f;
            for (unsigned g = 0; g < NSG; g++) total += s.probe[d][g];
            const float mass_at_cut = cum + total;
            if (BY_ID ? mass_at_cut < top_p : mass_at_cut >= top_p) chosen = d;
        }
        s.st[0] = chosen;
    }
    __syncthreads();
    return s.st[0];
}

// Four-bit radix probes find the boundary while retaining the reference reduction order.
template <typename RowT>
__device__ Mark extend(const RowT& r, float m, float norm, float lo, float top_p, float cum, Mark b, Mark top,
                       Shared& s) {
    unsigned k = 0u;
    for (int shift = 28; shift >= 0; shift -= 4) {
        const unsigned digit = probe_digit<false>(r, m, norm, lo, top_p, cum, b, top, k, shift, 0u, s);
        if (digit == FULL) return end_mark();
        k |= digit << shift;
    }
    unsigned id = 0u;
    const int high_id_bit = 31 - __clz(r.V - 1u);
    for (int shift = high_id_bit >= 0 ? (high_id_bit / 4) * 4 : -1; shift >= 0; shift -= 4) {
        const unsigned digit = probe_digit<true>(r, m, norm, lo, top_p, cum, b, top, id, shift, k, s);
        id |= digit << shift;
    }
    return Mark{k, id};
}

// The nucleus cut extends the sorted block only when its sequential sum falls short.
template <typename RowT>
__device__ Mark nucleus(const RowT& r, float m, float lo, float top_p, float near, unsigned kc, bool whole, Mark top,
                        Shared& s, unsigned* kept_out = nullptr) {
    float z = 0.0f;
    const unsigned n = first_block(r, m, top_p, near, whole ? 0u : kc, z, s);
    const float norm = whole ? z : mass(r, m, 1.0f, -INFINITY, Mark{0xFFFFFFFFu, 0xFFFFFFFFu}, top,
                                        end_mark(), false, s);
    if (r.t == 0) {
        float cum = 0.0f;
        unsigned keep = 0u;
        for (unsigned j = 0; j < n; j++) {
            cum += expf(val(s.ck[j]) - m) / norm;
            if (cum >= top_p) {
                keep = j + 1;
                break;
            }
        }
        s.st[0] = keep;
        s.fsh2[0] = cum;
    }
    __syncthreads();
    const unsigned keep = s.st[0];
    const float cum = s.fsh2[0];
    const Mark last = keep > 0u ? Mark{s.ck[keep - 1u], s.ci[keep - 1u]} : Mark{s.ck[n - 1u], s.ci[n - 1u]};
    __syncthreads();
    if (kept_out) *kept_out = keep;
    return keep > 0u ? last : extend(r, m, norm, lo, top_p, cum, last, top, s);
}

// Shared warp + block winner reduction for the keyed Gumbel race.
template <bool MAP>
__device__ __forceinline__ void race_finish(unsigned V, float bs, unsigned bk, unsigned bi, const long long* IDS,
                                            unsigned* TOK, Shared& s) {
    const unsigned t = threadIdx.x, lane = t & 31u, sg = t >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float os = __shfl_xor_sync(FULL, bs, off);
        const unsigned ok = __shfl_xor_sync(FULL, bk, off), oi = __shfl_xor_sync(FULL, bi, off);
        if (beats(os, ok, oi, bs, bk, bi)) {
            bs = os;
            bk = ok;
            bi = oi;
        }
    }
    __syncthreads();
    if (lane == 0) {
        s.fsh[sg] = bs;
        s.ush[sg] = bk;
        s.ush2[sg] = bi;
    }
    __syncthreads();
    if (t == 0) {
        for (unsigned g = 0; g < NSG; g++) {
            if (beats(s.fsh[g], s.ush[g], s.ush2[g], bs, bk, bi)) {
                bs = s.fsh[g];
                bk = s.ush[g];
                bi = s.ush2[g];
            }
        }
        const unsigned pick = min(bi, V - 1u);
        *TOK = MAP ? static_cast<unsigned>(IDS[pick]) : pick;
        s.st[3] = bk;
    }
}

// Keyed race directly over the sorted kept candidates in s.ck[0..keep-1] / s.ci[0..keep-1].
template <bool MAP>
__device__ void race_cached(unsigned V, unsigned keep, float lo, Mark top, unsigned long long seed, unsigned position,
                            const long long* IDS, unsigned* TOK, Shared& s) {
    const unsigned t = threadIdx.x;
    float bs = -INFINITY;
    unsigned bk = 0u, bi = 0xFFFFFFFFu;
    if (t < keep) {
        const unsigned k = s.ck[t], i = s.ci[t];
        const float v = val(k);
        if (v >= lo && at_or_before(k, i, top)) {
            bs = v - logf(-logf(race_uniform(seed, position, MAP ? static_cast<unsigned>(IDS[i]) : i)));
            bk = k;
            bi = i;
        }
    }
    race_finish<MAP>(V, bs, bk, bi, IDS, TOK, s);
}

// Single-pass vectorized keyed race when top_k, top_p, min_p and PROB are off (noise <= 16.64 < 17.0, bit-exact).
template <bool MAP>
__device__ void race_fast(const Row& r, unsigned long long seed, unsigned position, const long long* IDS,
                          unsigned* TOK, Shared& s) {
    float bs = -INFINITY, cut = -INFINITY;
    unsigned bk = 0u, bi = 0xFFFFFFFFu;
    auto eval = [&](float v, unsigned i) {
        if (!(v == v) || v + 17.0f < cut) return;
        const unsigned k = key(v);
        const float score = v - logf(-logf(race_uniform(seed, position, MAP ? static_cast<unsigned>(IDS[i]) : i)));
        if (beats(score, k, i, bs, bk, bi)) {
            bs = score;
            bk = k;
            bi = i;
            cut = fmaxf(cut, bs);
        }
    };
    if (r.V >= 8u && (reinterpret_cast<uintptr_t>(r.L) & 15u) == 0u) {
        const unsigned n8 = r.V >> 3;
        const unsigned n8_full = n8 & ~(TG - 1u);
        const uint4* L4 = reinterpret_cast<const uint4*>(r.L);
        unsigned step = 0u;
        for (unsigned j0 = 0u; j0 < n8_full; j0 += TG, ++step) {
            const unsigned j = j0 + r.t;
            const uint4 v4 = L4[j];
            const unsigned u[4] = {v4.x, v4.y, v4.z, v4.w};
            const unsigned base = j << 3;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                eval(__uint_as_float(u[c] << 16) * r.inv_t, base + 2u * c);
                eval(__uint_as_float(u[c] & 0xFFFF0000u) * r.inv_t, base + 2u * c + 1u);
            }
            if (step == 0u) {
                cut = warp_max(cut);
                if (r.lane == 0u) s.fsh[r.sg] = cut;
                __syncthreads();
                for (unsigned g = 0u; g < NSG; ++g) cut = fmaxf(cut, s.fsh[g]);
                __syncthreads();
            } else if ((step & 1u) == 0u) {
                cut = warp_max(cut);
            }
        }
        for (unsigned j = n8_full + r.t; j < n8; j += TG) {
            const uint4 v4 = L4[j];
            const unsigned u[4] = {v4.x, v4.y, v4.z, v4.w};
            const unsigned base = j << 3;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                eval(__uint_as_float(u[c] << 16) * r.inv_t, base + 2u * c);
                eval(__uint_as_float(u[c] & 0xFFFF0000u) * r.inv_t, base + 2u * c + 1u);
            }
        }
        for (unsigned i = (n8 << 3) + r.t; i < r.V; i += TG) eval(r.v(i), i);
    } else {
        for (unsigned i = r.t; i < r.V; i += TG) eval(r.v(i), i);
    }
    race_finish<MAP>(r.V, bs, bk, bi, IDS, TOK, s);
}

// Single-pass vectorized exact top-kc selection for gpu_sample (1 <= kc <= 512, aligned V >= 8192).
__device__ bool topk_fast(const Row& r, unsigned kc, float& m_out, Shared& s) {
    const unsigned t = r.t;
    const unsigned n8 = r.V >> 3;
    const unsigned n8_full = n8 & ~(TG - 1u);
    if (n8_full == 0u || kc == 0u || kc > 512u || (reinterpret_cast<uintptr_t>(r.L) & 15u) != 0u) return false;
    const uint4* L4 = reinterpret_cast<const uint4*>(r.L);
    auto sort_buf = [&](unsigned cnt) {
        unsigned sort_n = 32u;
        while (sort_n < cnt) sort_n <<= 1;
        if (t >= cnt && t < sort_n) {
            s.ck[t] = 0u;
            s.ci[t] = 0xFFFFFFFFu;
        }
        __syncthreads();
        for (unsigned k = 2u; k <= sort_n; k <<= 1) {
            for (unsigned j = k >> 1; j > 0u; j >>= 1) {
                const unsigned p = t ^ j;
                if (p > t && p < sort_n) {
                    const unsigned ka = s.ck[t], kb = s.ck[p], ia = s.ci[t], ib = s.ci[p];
                    const bool a_first = ka > kb || (ka == kb && ia < ib);
                    if (a_first != ((t & k) == 0u)) {
                        s.ck[t] = kb;
                        s.ck[p] = ka;
                        s.ci[t] = ib;
                        s.ci[p] = ia;
                    }
                }
                __syncthreads();
            }
        }
    };
    unsigned k0[8];
    unsigned nan_any = 0u;
    {
        const uint4 v4 = L4[t];
        const unsigned u[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float v0 = __uint_as_float(u[c] << 16) * r.inv_t;
            const float v1 = __uint_as_float(u[c] & 0xFFFF0000u) * r.inv_t;
            if (!(v0 == v0) || !(v1 == v1)) nan_any = 1u;
            k0[2 * c] = key(v0);
            k0[2 * c + 1] = key(v1);
        }
    }
    if (__syncthreads_or(nan_any)) return false;
    unsigned pre = 0u, mask = 0u, need = kc;
    for (int shift = 24; shift >= 16; shift -= 8) {
        if (t < 256u) s.hist[t] = 0u;
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            if ((k0[e] & mask) == pre) atomicAdd(&s.hist[(k0[e] >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (t == 0u) {
            unsigned cum = 0u;
            int b = 255;
            for (; b > 0; --b) {
                const unsigned cnt = s.hist[b];
                if (cum + cnt >= need) break;
                cum += cnt;
            }
            s.st[0] = static_cast<unsigned>(b);
            s.st[1] = cum;
            s.st[2] = s.hist[b];
        }
        __syncthreads();
        pre |= s.st[0] << shift;
        mask |= 255u << shift;
        need -= s.st[1];
        __syncthreads();
    }
    if ((kc - need) + s.st[2] > C) return false;
    if (t == 0u) s.fill[0] = 0u;
    __syncthreads();
    const unsigned base0 = t << 3;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        if (k0[e] >= pre) {
            const unsigned slot = atomicAdd(&s.fill[0], 1u);
            s.ck[slot] = k0[e];
            s.ci[slot] = base0 + static_cast<unsigned>(e);
        }
    }
    __syncthreads();
    sort_buf(s.fill[0]);
    unsigned cut_k = s.ck[kc - 1u];
    if (t == 0u) s.fill[0] = kc;
    __syncthreads();
    auto push = [&](float v, unsigned idx) {
        if (!(v == v)) {
            nan_any = 1u;
            return;
        }
        const unsigned k = key(v);
        if (k > cut_k) {
            const unsigned slot = atomicAdd(&s.fill[0], 1u);
            if (slot < C) {
                s.ck[slot] = k;
                s.ci[slot] = idx;
            }
        }
    };
    for (unsigned j0 = TG; j0 < n8_full; j0 += TG) {
        const unsigned j = j0 + t;
        const uint4 v4 = L4[j];
        const unsigned u[4] = {v4.x, v4.y, v4.z, v4.w};
        const unsigned base = j << 3;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            push(__uint_as_float(u[c] << 16) * r.inv_t, base + 2u * c);
            push(__uint_as_float(u[c] & 0xFFFF0000u) * r.inv_t, base + 2u * c + 1u);
        }
        __syncthreads();
        const unsigned cur_fill = s.fill[0];
        if (cur_fill > C) return false;
        if (cur_fill >= 512u) {
            sort_buf(cur_fill);
            cut_k = s.ck[kc - 1u];
            if (t == 0u) s.fill[0] = kc;
            __syncthreads();
        }
    }
    for (unsigned j = n8_full + t; j < n8; j += TG) {
        const uint4 v4 = L4[j];
        const unsigned u[4] = {v4.x, v4.y, v4.z, v4.w};
        const unsigned base = j << 3;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            push(__uint_as_float(u[c] << 16) * r.inv_t, base + 2u * c);
            push(__uint_as_float(u[c] & 0xFFFF0000u) * r.inv_t, base + 2u * c + 1u);
        }
    }
    for (unsigned i = (n8 << 3) + t; i < r.V; i += TG) push(r.v(i), i);
    if (__syncthreads_or(nan_any)) return false;
    const unsigned final_fill = s.fill[0];
    if (final_fill > C) return false;
    if (final_fill > kc) sort_buf(final_fill);
    m_out = val(s.ck[0]);
    return true;
}
