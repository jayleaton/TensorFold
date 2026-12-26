#pragma once

// Exact 162-entry (1296 B) lookup table for nv4f_make_lut(s) over all folded E4M3 group scales
// s = nv4f_e4m3f(b) * 2^-p (b in 0..126, 6 * s <= 448). Loaded once per CTA into LDS on 1-CTA/CU kernels,
// replacing 6x v_mul_f32 + 4x v_cvt_pk_fp8_f32 with one ds_load_b64 (zero VMEM / loadcnt contention).

namespace tf {
namespace rocm {

#if TF_DEVICE_WMMA_GFX12

static __device__ __constant__ const nv4f_u32x2 kNv4LutTbl[162] = {
    {0x00000000u, 0x00000000u}, {0x00000000u, 0x00000000u}, {0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u}, {0x00000000u, 0x01000000u}, {0x00000000u, 0x01000000u},
    {0x00000000u, 0x01000000u}, {0x00000000u, 0x01000000u}, {0x00000000u, 0x01000000u},
    {0x00000000u, 0x01000000u}, {0x00000000u, 0x01010000u}, {0x00000000u, 0x01010000u},
    {0x00000000u, 0x01010100u}, {0x00000000u, 0x01010100u}, {0x00000000u, 0x01010100u},
    {0x00000000u, 0x01010100u}, {0x00000000u, 0x01010100u}, {0x00000000u, 0x02010100u},
    {0x00000000u, 0x02010101u}, {0x00000000u, 0x02010101u}, {0x01000000u, 0x02010101u},
    {0x01000000u, 0x02020101u}, {0x01000000u, 0x02020101u}, {0x01000000u, 0x03020101u},
    {0x01000000u, 0x03020101u}, {0x01000000u, 0x03020201u}, {0x01010000u, 0x03020201u},
    {0x01010000u, 0x04020201u}, {0x01010000u, 0x04030201u}, {0x01010000u, 0x04030202u},
    {0x01010000u, 0x05030202u}, {0x01010000u, 0x05040302u}, {0x01010000u, 0x06040302u},
    {0x02010000u, 0x06040302u}, {0x02010100u, 0x07040302u}, {0x02010100u, 0x08050402u},
    {0x02010100u, 0x08060403u}, {0x02020100u, 0x09060403u}, {0x02020100u, 0x0a060503u},
    {0x03020100u, 0x0a070504u}, {0x03020100u, 0x0b080604u}, {0x03020100u, 0x0c080604u},
    {0x03020100u, 0x0e090704u}, {0x04020100u, 0x0f0a0805u}, {0x04030100u, 0x100b0806u},
    {0x04030200u, 0x110c0906u}, {0x05030200u, 0x120d0a06u}, {0x05040200u, 0x120e0a07u},
    {0x06040200u, 0x130f0b08u}, {0x06040200u, 0x14100c08u}, {0x07040200u, 0x16110e09u},
    {0x08050200u, 0x17120f0au}, {0x08060300u, 0x1813100bu}, {0x09060300u, 0x1914110cu},
    {0x0a060300u, 0x1a15120du}, {0x0a070400u, 0x1a16120eu}, {0x0b080400u, 0x1b17130fu},
    {0x0c080400u, 0x1c181410u}, {0x0e090400u, 0x1e191611u}, {0x0f0a0500u, 0x1f1a1712u},
    {0x100b0600u, 0x201b1813u}, {0x110c0600u, 0x211c1914u}, {0x120d0600u, 0x221d1a15u},
    {0x120e0700u, 0x221e1a16u}, {0x130f0800u, 0x231f1b17u}, {0x14100800u, 0x24201c18u},
    {0x16110900u, 0x26211e19u}, {0x17120a00u, 0x27221f1au}, {0x18130b00u, 0x2823201bu},
    {0x19140c00u, 0x2924211cu}, {0x1a150d00u, 0x2a25221du}, {0x1a160e00u, 0x2a26221eu},
    {0x1b170f00u, 0x2b27231fu}, {0x1c181000u, 0x2c282420u}, {0x1e191100u, 0x2e292621u},
    {0x1f1a1200u, 0x2f2a2722u}, {0x201b1300u, 0x302b2823u}, {0x211c1400u, 0x312c2924u},
    {0x221d1500u, 0x322d2a25u}, {0x221e1600u, 0x322e2a26u}, {0x231f1700u, 0x332f2b27u},
    {0x24201800u, 0x34302c28u}, {0x26211900u, 0x36312e29u}, {0x27221a00u, 0x37322f2au},
    {0x28231b00u, 0x3833302bu}, {0x29241c00u, 0x3934312cu}, {0x2a251d00u, 0x3a35322du},
    {0x2a261e00u, 0x3a36322eu}, {0x2b271f00u, 0x3b37332fu}, {0x2c282000u, 0x3c383430u},
    {0x2e292100u, 0x3e393631u}, {0x2f2a2200u, 0x3f3a3732u}, {0x302b2300u, 0x403b3833u},
    {0x312c2400u, 0x413c3934u}, {0x322d2500u, 0x423d3a35u}, {0x322e2600u, 0x423e3a36u},
    {0x332f2700u, 0x433f3b37u}, {0x34302800u, 0x44403c38u}, {0x36312900u, 0x46413e39u},
    {0x37322a00u, 0x47423f3au}, {0x38332b00u, 0x4843403bu}, {0x39342c00u, 0x4944413cu},
    {0x3a352d00u, 0x4a45423du}, {0x3a362e00u, 0x4a46423eu}, {0x3b372f00u, 0x4b47433fu},
    {0x3c383000u, 0x4c484440u}, {0x3e393100u, 0x4e494641u}, {0x3f3a3200u, 0x4f4a4742u},
    {0x403b3300u, 0x504b4843u}, {0x413c3400u, 0x514c4944u}, {0x423d3500u, 0x524d4a45u},
    {0x423e3600u, 0x524e4a46u}, {0x433f3700u, 0x534f4b47u}, {0x44403800u, 0x54504c48u},
    {0x46413900u, 0x56514e49u}, {0x47423a00u, 0x57524f4au}, {0x48433b00u, 0x5853504bu},
    {0x49443c00u, 0x5954514cu}, {0x4a453d00u, 0x5a55524du}, {0x4a463e00u, 0x5a56524eu},
    {0x4b473f00u, 0x5b57534fu}, {0x4c484000u, 0x5c585450u}, {0x4e494100u, 0x5e595651u},
    {0x4f4a4200u, 0x5f5a5752u}, {0x504b4300u, 0x605b5853u}, {0x514c4400u, 0x615c5954u},
    {0x524d4500u, 0x625d5a55u}, {0x524e4600u, 0x625e5a56u}, {0x534f4700u, 0x635f5b57u},
    {0x54504800u, 0x64605c58u}, {0x56514900u, 0x66615e59u}, {0x57524a00u, 0x67625f5au},
    {0x58534b00u, 0x6863605bu}, {0x59544c00u, 0x6964615cu}, {0x5a554d00u, 0x6a65625du},
    {0x5a564e00u, 0x6a66625eu}, {0x5b574f00u, 0x6b67635fu}, {0x5c585000u, 0x6c686460u},
    {0x5e595100u, 0x6e696661u}, {0x5f5a5200u, 0x6f6a6762u}, {0x605b5300u, 0x706b6863u},
    {0x615c5400u, 0x716c6964u}, {0x625d5500u, 0x726d6a65u}, {0x625e5600u, 0x726e6a66u},
    {0x635f5700u, 0x736f6b67u}, {0x64605800u, 0x74706c68u}, {0x66615900u, 0x76716e69u},
    {0x67625a00u, 0x77726f6au}, {0x68635b00u, 0x7873706bu}, {0x69645c00u, 0x7974716cu},
    {0x6a655d00u, 0x7a75726du}, {0x6a665e00u, 0x7a76726eu}, {0x6b675f00u, 0x7b77736fu},
    {0x6c686000u, 0x7c787470u}, {0x6e696100u, 0x7e797671u}, {0x6f6a6200u, 0x7f7a7772u},
    {0x706b6300u, 0x7f7b7873u}, {0x716c6400u, 0x7f7c7974u}, {0x726d6500u, 0x7f7d7a75u},
    {0x726e6600u, 0x7f7e7a76u}, {0x736f6700u, 0x7f7f7b77u}, {0x7f7f7f7fu, 0x7f7f7f7fu},
};

__device__ __forceinline__ void nv4f_load_lut_lds(int tid, nv4f_u32x2* lut_s) {
    if (tid < 162) lut_s[tid] = kNv4LutTbl[tid];
}

__device__ __forceinline__ Nv4Lut nv4f_make_lut_lds(float s, const nv4f_u32x2* lut_s) {
    const uint32_t u = __float_as_uint(s);
    int idx = static_cast<int>(u >> 20) - 911;
    if (idx < 0) idx = 0;
    if (idx > 161) idx = 161;
    const nv4f_u32x2 v = lut_s[idx];
    return Nv4Lut{v[0], v[1]};
}

// 4-step 16-K WMMA on one 64-K record piece q: (0..15, 16..31, 128..143, 144..159), matching nv4_fp8_dtvb.
template <int MT, int QSTRIDE, bool USE_LUT = false>
__device__ __forceinline__ void nv4f_step_q(const nv4f_u32x4& w, float s0, float s1, int h, int c16, int q_idx,
                                            const nv4f_u32x2* xs_buf, nv4f_f32x8 (&acc)[MT]) {
    const unsigned sw0 = nv4f_swap16(w[0]);
    const unsigned sw1 = nv4f_swap16(w[1]);
    const unsigned sw2 = nv4f_swap16(w[2]);
    const unsigned sw3 = nv4f_swap16(w[3]);
    const unsigned ws[4] = {
        h ? sw1 : w[0],
        h ? sw3 : w[2],
        h ? w[1] : sw0,
        h ? w[3] : sw2,
    };
    if constexpr (USE_LUT) {
        const Nv4Lut l0 = nv4f_make_lut(s0);
        const Nv4Lut l1 = nv4f_make_lut(s1);
        const Nv4Lut l0o{nv4f_swap16(l0.t0), nv4f_swap16(l0.t1)};
        const Nv4Lut l1o{nv4f_swap16(l1.t0), nv4f_swap16(l1.t1)};
        const Nv4Lut ls[4] = {h ? l0o : l0, h ? l1o : l1, h ? l0 : l0o, h ? l1 : l1o};
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const nv4f_i32x2 bf = __builtin_bit_cast(nv4f_i32x2, nv4f_dq8_lut(ws[kk], ls[kk]));
            const int slot = h * 16 + (c16 ^ (q_idx * 4 + kk));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const nv4f_i32x2 xa = __builtin_bit_cast(nv4f_i32x2, xs_buf[((mt * QSTRIDE + q_idx) * 4 + kk) * 32 + slot]);
                acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(xa, bf, acc[mt]);
            }
        }
    } else {
        const float s0o = __uint_as_float(nv4f_swap16(__float_as_uint(s0)));
        const float s1o = __uint_as_float(nv4f_swap16(__float_as_uint(s1)));
        const float ss[4] = {h ? s0o : s0, h ? s1o : s1, h ? s0 : s0o, h ? s1 : s1o};
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const nv4f_i32x2 bf = __builtin_bit_cast(nv4f_i32x2, nv4f_dq8_fp8(ws[kk], ss[kk]));
            const int slot = h * 16 + (c16 ^ (q_idx * 4 + kk));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const nv4f_i32x2 xa = __builtin_bit_cast(nv4f_i32x2, xs_buf[((mt * QSTRIDE + q_idx) * 4 + kk) * 32 + slot]);
                acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(xa, bf, acc[mt]);
            }
        }
    }
}

// 0-priv 4-way unrolled 16-K WMMA step using LDS scale LUT (avoids Nv4Lut ls[4] stack allocation).
template <int MT, int QSTRIDE>
__device__ __forceinline__ void nv4f_step_q_lut_lds(const nv4f_u32x4& w, float s0, float s1, int h, int c16, int q_idx,
                                                    const nv4f_u32x2* xs_buf, const nv4f_u32x2* lut_s,
                                                    nv4f_f32x8 (&acc)[MT]) {
    const unsigned sw0 = nv4f_swap16(w[0]);
    const unsigned sw1 = nv4f_swap16(w[1]);
    const unsigned sw2 = nv4f_swap16(w[2]);
    const unsigned sw3 = nv4f_swap16(w[3]);
    const Nv4Lut l0 = nv4f_make_lut_lds(s0, lut_s);
    const Nv4Lut l1 = nv4f_make_lut_lds(s1, lut_s);
    const Nv4Lut l0o{nv4f_swap16(l0.t0), nv4f_swap16(l0.t1)};
    const Nv4Lut l1o{nv4f_swap16(l1.t0), nv4f_swap16(l1.t1)};
    auto do_k = [&](int kk, unsigned word, const Nv4Lut& lut) {
        const nv4f_i32x2 bf = __builtin_bit_cast(nv4f_i32x2, nv4f_dq8_lut(word, lut));
        const int slot = h * 16 + (c16 ^ (q_idx * 4 + kk));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const nv4f_i32x2 xa = __builtin_bit_cast(nv4f_i32x2, xs_buf[((mt * QSTRIDE + q_idx) * 4 + kk) * 32 + slot]);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(xa, bf, acc[mt]);
        }
    };
    do_k(0, h ? sw1 : w[0], h ? l0o : l0);
    do_k(1, h ? sw3 : w[2], h ? l1o : l1);
    do_k(2, h ? w[1] : sw0, h ? l0 : l0o);
    do_k(3, h ? w[3] : sw2, h ? l1 : l1o);
}

#endif

}  // namespace rocm
}  // namespace tf
