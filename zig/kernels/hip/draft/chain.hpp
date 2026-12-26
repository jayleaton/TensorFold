#pragma once

// In-graph DFlash2 greedy chain selector (bf16 codebooks, topk <= 20). Grid (streams), block (640 = 20 waves).

extern "C" {

__global__ void __launch_bounds__(640)
tf_draft_chain_probs(const unsigned* __restrict__ frame_ids, const unsigned* __restrict__ top_ids,
                     const uint16_t* __restrict__ top_vals, const uint16_t* __restrict__ hp,
                     const uint16_t* __restrict__ pred_book, const uint16_t* __restrict__ succ_book,
                     int block_rows, int per, int topk, int rank, int vocab,
                     unsigned* __restrict__ out_ids, double* __restrict__ out_probs, unsigned* __restrict__ status) {
    constexpr int kWaves = 20;
    const int s = blockIdx.x;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int wave = t >> 5;
    __shared__ float s_scores[20];
    __shared__ unsigned s_cids[20];
    __shared__ unsigned s_pred;
    __shared__ unsigned s_err;

    if (t == 0) {
        s_pred = frame_ids[s * block_rows];
        s_err = (s_pred >= static_cast<unsigned>(vocab)) ? 1u : 0u;
    }
    __syncthreads();
    if (s_err) {
        if (t == 0) status[s] = 1u;
        return;
    }

    const bool fast256 = (rank == 256) &&
                         (((reinterpret_cast<uintptr_t>(pred_book) | reinterpret_cast<uintptr_t>(succ_book) |
                            reinterpret_cast<uintptr_t>(hp)) &
                           15u) == 0u);

    for (int r = 0; r < per; ++r) {
        const int row = s * per + r;
        const unsigned pred = s_pred;
        const uint16_t* prow = pred_book + static_cast<long long>(pred) * rank;
        const uint16_t* hrow = hp + static_cast<long long>(row) * rank;

        if (fast256) {
            const uint4 pv = *reinterpret_cast<const uint4*>(prow + lane * 8);
            const uint4 hv = *reinterpret_cast<const uint4*>(hrow + lane * 8);
            const uint16_t* pp = reinterpret_cast<const uint16_t*>(&pv);
            const uint16_t* hp8 = reinterpret_cast<const uint16_t*>(&hv);
            float ph[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) ph[i] = bf16_to_float(pp[i]) * bf16_to_float(hp8[i]);

            for (int j = wave; j < topk; j += kWaves) {
                const unsigned cid = top_ids[static_cast<long long>(row) * topk + j];
                const float uval = bf16_to_float(top_vals[static_cast<long long>(row) * topk + j]);
                if (lane == 0) s_cids[j] = cid;
                if (cid >= static_cast<unsigned>(vocab) || isnan(uval) || uval == INFINITY) {
                    if (lane == 0) atomicOr(&s_err, 1u);
                } else {
                    const uint16_t* sr = succ_book + static_cast<long long>(cid) * 256;
                    const uint4 sv = *reinterpret_cast<const uint4*>(sr + lane * 8);
                    const uint16_t* sp = reinterpret_cast<const uint16_t*>(&sv);
                    float acc = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc = fmaf(ph[i], bf16_to_float(sp[i]), acc);
                    acc = wave_sum(acc);
                    if (lane == 0) {
                        const float sc = uval + acc;
                        if (!isfinite(acc) || isnan(sc) || sc == INFINITY) atomicOr(&s_err, 1u);
                        s_scores[j] = sc;
                    }
                }
            }
        } else {
            for (int j = wave; j < topk; j += kWaves) {
                const unsigned cid = top_ids[static_cast<long long>(row) * topk + j];
                const float uval = bf16_to_float(top_vals[static_cast<long long>(row) * topk + j]);
                if (lane == 0) s_cids[j] = cid;
                if (cid >= static_cast<unsigned>(vocab) || isnan(uval) || uval == INFINITY) {
                    if (lane == 0) atomicOr(&s_err, 1u);
                } else {
                    const uint16_t* sr = succ_book + static_cast<long long>(cid) * rank;
                    float acc = 0.0f;
                    for (int k = lane; k < rank; k += 32) {
                        acc = fmaf(bf16_to_float(prow[k]) * bf16_to_float(hrow[k]), bf16_to_float(sr[k]), acc);
                    }
                    acc = wave_sum(acc);
                    if (lane == 0) {
                        const float sc = uval + acc;
                        if (!isfinite(acc) || isnan(sc) || sc == INFINITY) atomicOr(&s_err, 1u);
                        s_scores[j] = sc;
                    }
                }
            }
        }
        __syncthreads();
        if (s_err) {
            if (t == 0) status[s] = 1u;
            return;
        }

        if (wave == 0) {
            const float sc = (lane < topk) ? s_scores[lane] : -INFINITY;
            float best = sc;
            int best_j = (lane < topk && sc > -INFINITY) ? lane : topk;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ob = __shfl_xor(best, off, 32);
                const int oj = __shfl_xor(best_j, off, 32);
                if (oj < topk && (best_j >= topk || ob > best || (ob == best && oj < best_j))) {
                    best = ob;
                    best_j = oj;
                }
            }
            if (best_j >= topk) {
                if (lane == 0) s_err = 1u;
            } else {
                double term = (lane < topk) ? exp(static_cast<double>(sc - best)) : 0.0;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) term += __shfl_xor(term, off, 32);
                if (lane == 0) {
                    const unsigned picked = s_cids[best_j];
                    out_ids[row] = picked;
                    out_probs[row] = (isfinite(term) && term > 0.0) ? (1.0 / term) : 0.0;
                    s_pred = picked;
                }
            }
        }
        __syncthreads();
        if (s_err) {
            if (t == 0) status[s] = 1u;
            return;
        }
    }
    if (t == 0) status[s] = 0u;
}

}  // extern "C"
