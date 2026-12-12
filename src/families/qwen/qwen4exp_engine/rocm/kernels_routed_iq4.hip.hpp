#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_ROUTED_IQ4_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_KERNELS_ROUTED_IQ4_HIP_HPP_

#include "src/families/qwen/hip_common/quant_ops.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

__device__ __forceinline__ void LoadRoutedIq4(const std::uint8_t* blk, int f_c,
                                              uint4& raw_header,
                                              uint4 (&raw_codes)[4]) {
  // IQ4XSBlock is 136 bytes (8-byte aligned): 8-byte header (d, scales_h,
  // scales_l[4]) followed by 8 x 16-byte sub-block code chunks.
  const auto* h2 = reinterpret_cast<const uint2*>(blk);
  raw_header = make_uint4(h2[0].x, h2[0].y, 0u, 0u);
  const auto* c2 = reinterpret_cast<const uint2*>(blk + 8);
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const int idx = ((g * 2) + f_c) * 2;
    raw_codes[g] =
        make_uint4(c2[idx].x, c2[idx].y, c2[idx + 1].x, c2[idx + 1].y);
  }
}

__device__ __forceinline__ std::uint32_t RoutedIq4Scale(uint4 header, int sb32,
                                                        bool row_live) {
  // header.x = {d (lo16), scales_h (hi16)}, header.y = scales_l[0..3].
  // Scale by 64x so small IQ4_XS scales never underflow FP16; the decode
  // magic 0x4C00 (16.0, step 1/64) divides q by 64 identically.
  const __half d_h =
      __builtin_bit_cast(__half, static_cast<std::uint16_t>(header.x));
  const std::uint32_t scales_h = header.x >> 16U;
  const std::uint32_t lo =
      (header.y >> (4U * static_cast<unsigned>(sb32))) & 0x0FU;
  const std::uint32_t hi =
      (scales_h >> (2U * static_cast<unsigned>(sb32))) & 0x03U;
  const int ls = static_cast<int>(lo | (hi << 4U)) - 32;
  const float scale =
      row_live ? (__half2float(d_h) * static_cast<float>(ls)) * 64.0F : 0.0F;
  return __builtin_bit_cast(std::uint32_t, __floats2half2_rn(scale, 0.0F));
}

__device__ __forceinline__ void DecodeRoutedIq4(const std::uint32_t (&words)[4],
                                                std::uint32_t own_scale,
                                                __half2 (&h_lo)[8],
                                                __half2 (&h_hi)[8]) {
  // Each lane decodes its own 32-element sub-block (sb32 = 2G + f_c):
  // low nibbles are elements 0..15, high nibbles are elements 16..31.
  // 0x4C = high byte of 16.0 in FP16 (mantissa step 1/64):
  // 16 + (q+128)/64 - 18 = q/64.
  constexpr std::uint32_t kIqHalfMagic = 0x4C4C4C4CU;
  const __half2 sb = __builtin_bit_cast(__half2, own_scale);
  const __half2 scale2 = __low2half2(sb);
  const __half2 magic = __floats2half2_rn(-18.0F, -18.0F);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const std::uint32_t q_lo =
        gufo::hip::Iq4NlLookup4(words[i] & 0x0F0F0F0FU) ^ 0x80808080U;
    const std::uint32_t q_hi =
        gufo::hip::Iq4NlLookup4((words[i] >> 4U) & 0x0F0F0F0FU) ^ 0x80808080U;
    const std::uint32_t p0 =
        __builtin_amdgcn_perm(q_lo, kIqHalfMagic, 0x01050004U);
    const std::uint32_t p1 =
        __builtin_amdgcn_perm(q_lo, kIqHalfMagic, 0x03070206U);
    h_lo[2 * i] =
        __hmul2(__hadd2(__builtin_bit_cast(__half2, p0), magic), scale2);
    h_lo[2 * i + 1] =
        __hmul2(__hadd2(__builtin_bit_cast(__half2, p1), magic), scale2);
    const std::uint32_t p2 =
        __builtin_amdgcn_perm(q_hi, kIqHalfMagic, 0x01050004U);
    const std::uint32_t p3 =
        __builtin_amdgcn_perm(q_hi, kIqHalfMagic, 0x03070206U);
    h_hi[2 * i] =
        __hmul2(__hadd2(__builtin_bit_cast(__half2, p2), magic), scale2);
    h_hi[2 * i + 1] =
        __hmul2(__hadd2(__builtin_bit_cast(__half2, p3), magic), scale2);
  }
}

}  // namespace
}  // namespace gufo::models::qwen4exp::rocm

#endif
