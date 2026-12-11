#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_KERNELS_HC_MIX_FUSED_HIP_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_KERNELS_HC_MIX_FUSED_HIP_HPP_

// The qwen4exp decode mixer in one launch (HcMixQ8Fused), templated on the
// model Geometry. Device code: include it only from a HIP translation unit,
// which instantiates the geometries it launches (DefaultOps<G>). The helpers
// below repeat the model kernels' lane mappings bit for bit; they live in
// hc_fused_detail so they never collide with a model's own copies.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/families/qwen/qwen4exp_kernels/hc_mix.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace hc_fused_detail {

inline constexpr unsigned kThreads = 256;

__device__ __forceinline__ float SigmoidF(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float SiluF(float x) {
  return x * SigmoidF(x);
}

/// One block_q8_1 (mmq's decode activation format): d and the row sum, then
/// the 32 codes.
struct Q8_1Block {
  __half2 ds;
  std::int8_t qs[32];
};
static_assert(sizeof(Q8_1Block) == 36);

/// Keeps fast-math from folding a stored value's arithmetic into what
/// follows: the quantization must see exactly the float that was stored.
__device__ __forceinline__ float Materialize(float v) {
  asm volatile("" : "+v"(v));
  return v;
}

/// Lane i receives lane (i ^ offset)'s value, as __shfl_xor(v, offset) does
/// across a wave32. On gfx1151 it is a DPP row_xmask (offsets below 16) or
/// v_permlanex16 (16): a register move instead of an LDS crossbar round trip
/// (ds_bpermute). Only the transport differs, so reductions stay bitwise;
/// every lane must be active, as the shuffle's callers already require.
__device__ __forceinline__ int XorLane(int v, int offset) {
#if defined(__gfx1151__)
  switch (offset) {
    case 1:
      return __builtin_amdgcn_update_dpp(0, v, 0x161, 0xF, 0xF, false);
    case 2:
      return __builtin_amdgcn_update_dpp(0, v, 0x162, 0xF, 0xF, false);
    case 4:
      return __builtin_amdgcn_update_dpp(0, v, 0x164, 0xF, 0xF, false);
    case 8:
      return __builtin_amdgcn_update_dpp(0, v, 0x168, 0xF, 0xF, false);
    case 16:
      return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false,
                                          false);
  }
#endif
  return __shfl_xor(v, offset);
}

__device__ __forceinline__ unsigned XorLane(unsigned v, int offset) {
  return static_cast<unsigned>(XorLane(static_cast<int>(v), offset));
}

__device__ __forceinline__ float XorLane(float v, int offset) {
  return __builtin_bit_cast(float, XorLane(__builtin_bit_cast(int, v), offset));
}

/// mmq's quantize_q8_1 for element `i` of contiguous rows (row width a
/// multiple of 32), byte for byte: lane i % 32 of an aligned 32-lane group
/// holds element i, and all 32 lanes call this together. A producer that
/// stores `v` and calls this saves the separate quantization launch while
/// handing the projection identical codes.
__device__ __forceinline__ void QuantizeQ8_1Lane(float v, void* y,
                                                 std::size_t i) {
  const float xi = Materialize(v);
  float amax = fabsf(xi);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, XorLane(amax, offset));
  }
  const float d = amax / 127.0f;
  const std::int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
  // The block sum is d*sum(q), as in quantize_q8_1. The steps are spelled
  // out: after the divergent `q`, a `#pragma unroll` loop stays rolled and
  // dispatches XorLane's switch at run time, doubling HcCombineKernel.
  int sumq = q;
  sumq += XorLane(sumq, 16);
  sumq += XorLane(sumq, 8);
  sumq += XorLane(sumq, 4);
  sumq += XorLane(sumq, 2);
  sumq += XorLane(sumq, 1);
  Q8_1Block* blocks = static_cast<Q8_1Block*>(y);
  blocks[i / 32].qs[i % 32] = q;
  if (i % 32 == 0) {
    blocks[i / 32].ds = make_half2(d, d * sumq);
  }
}

/// Sum over one wave; every lane receives the total. The wave-per-row
/// kernels split rows across lanes (gfx1151 runs wave32).
__device__ __forceinline__ float WaveSum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += XorLane(v, offset);
  }
  return v;
}

/// Block-wide sum over kThreads threads; every thread receives the total.
__device__ inline float BlockSum(float v, float* shared) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += XorLane(v, offset);
  }
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  __syncthreads();
  if (lane == 0) {
    shared[warp] = v;
  }
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < static_cast<int>(blockDim.x / warpSize); ++w) {
    total += shared[w];
  }
  return total;
}

/// Up to kMaxParts inject partials held in registers: every load issues
/// before the first add (indices clamped, so none waits behind a branch),
/// and Sum adds parts[0] + ... + parts[n - 1] in order from zero.
struct InjectParts {
  static constexpr std::uint32_t kMaxParts = 16;
  const float* parts;
  std::uint32_t n;
  float v[kMaxParts];

  __device__ __forceinline__ InjectParts(const float* p, std::uint32_t count)
      : parts(p), n(count) {
    if (n - 1 < kMaxParts) {
#pragma unroll
      for (std::uint32_t i = 0; i < kMaxParts; ++i) {
        v[i] = parts[i < n ? i : n - 1];
      }
    }
  }

  __device__ __forceinline__ float Sum() const {
    float total = Materialize(0.0f);
    if (n - 1 >= kMaxParts) {
      for (std::uint32_t i = 0; i < n; ++i) {
        total += parts[i];
      }
      return total;
    }
#pragma unroll
    for (std::uint32_t i = 0; i < kMaxParts; ++i) {
      if (i < n) {
        total = Materialize(total + v[i]);
      }
    }
    return total;
  }
};

struct Q8_0Block {
  __half d;
  std::int8_t qs[32];
};
static_assert(sizeof(Q8_0Block) == 34, "block_q8_0 must be 34 bytes");

// A decode batch's mixer in one launch (HcMixQ8Fused). Its five kernels,
// HcCombineKernel with Q8_1 rows, qwen4exp_q8_hc_down_kernel,
// SiluScaleQ8Kernel, mul_mat_vec_q8 and HcMixEpilogueKernel<4>, each cost a
// replayed graph ~1.9 us of idle gap. Here every phase is a list of items the
// running blocks take from a counter, starting a phase once the previous one's
// done count is complete. Only a running block ever holds an item, so the
// launch neither needs co-resident blocks nor can deadlock behind other
// work, and the last block to exit zeroes every counter for the next
// launch or graph replay. Each item repeats its kernel's lane mapping,
// rounded products, FMA operands and reduction order.
constexpr std::uint32_t kFusedHidden = kMaxKnownHidden;
constexpr std::uint32_t kFusedStreams = 4;
constexpr std::uint32_t kFusedRank = kMaxKnownHcRank;
constexpr std::uint32_t kFusedDim = kFusedStreams * kFusedHidden;
constexpr std::uint32_t kFusedRankBlocks = kFusedRank / 32;
constexpr std::uint32_t kFusedDimBlocks = kFusedDim / 32;
constexpr std::uint32_t kFusedWaves = kThreads / 32;
/// Down tiles of one row per wave, and mix units of one 32-element block of
/// all four streams (an epilogue wave of one inject part).
constexpr std::uint32_t kFusedDownTiles = kFusedRank / kFusedWaves;
constexpr std::uint32_t kFusedUnits = kFusedHidden / 32;
constexpr std::uint32_t kFusedParts = kFusedHidden / kThreads;
constexpr std::uint32_t kFusedMaxTokens = 8;
/// Most routed slots the fused MoE epilogue sums: 10 is the widest known
/// geometry, so a 16-slot unroll would only cost registers.
constexpr std::uint32_t kFusedMoeSlots = 10;

struct HcFusedState {
  unsigned taken[5];  ///< items taken: combine rows, down tiles, mix units,
                      ///< next-weight chunks, MoE epilogue chunks
  unsigned done[3];   ///< combine rows, down tiles and MoE epilogue chunks
                      ///< finished
  unsigned exited;    ///< blocks finished
  unsigned parts[kFusedParts];  ///< mix units finished per inject part
  float down[kFusedMaxTokens * kFusedRank];  ///< down projection outputs
  /// Epilogue wave sums [t][o][unit], totalled per part of eight units.
  float dots[kFusedMaxTokens * kFusedStreams * kFusedUnits];
};

/// The next item of a phase, for the whole block.
__device__ __forceinline__ unsigned FusedTake(unsigned* counter,
                                              unsigned* item) {
  __syncthreads();  // readers of the previous item
  if (threadIdx.x == 0) {
    *item = atomicAdd(counter, 1u);
  }
  __syncthreads();
  return *item;
}

/// Publishes the block's writes, then counts its item done.
__device__ __forceinline__ void FusedDone(unsigned* counter) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    __hip_atomic_fetch_add(counter, 1u, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_AGENT);
  }
}

/// Waits for `count` done items, then reads their writes from L2.
__device__ __forceinline__ void FusedWait(unsigned* counter, unsigned count) {
  if (threadIdx.x == 0) {
    while (__hip_atomic_load(counter, __ATOMIC_ACQUIRE,
                             __HIP_MEMORY_SCOPE_AGENT) < count) {
      __builtin_amdgcn_s_sleep(1);
    }
  }
  __syncthreads();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

/// Zeroes a counter no other block of this launch uses any more.
__device__ __forceinline__ void FusedClear(unsigned* counter) {
  __hip_atomic_store(counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

/// mmq's scatter_reduce_sum (the warp_reduce_sum<32> pairs and operands;
/// lane l finishes sum l >> (5 - levels)).
template<int kOffset, int kCount>
__device__ __forceinline__ void FusedScatterLevel(float* s, int lane) {
  const bool upper = (lane & kOffset) != 0;
#pragma unroll
  for (int i = 0; i < kCount / 2; ++i) {
    const float keep = upper ? s[kCount / 2 + i] : s[i];
    const float send = upper ? s[i] : s[kCount / 2 + i];
    s[i] = keep + XorLane(send, kOffset);
  }
}

constexpr int FusedScatterLevels(int n) {
  return n <= 1 ? 0 : n <= 2 ? 1 : n <= 4 ? 2 : 3;
}

template<int kN>
__device__ __forceinline__ float FusedScatterSum(const float (&v)[kN],
                                                 int lane) {
  constexpr int kLevels = FusedScatterLevels(kN);
  float s[1 << kLevels];
#pragma unroll
  for (int j = 0; j < (1 << kLevels); ++j) {
    s[j] = j < kN ? v[j] : 0.0f;
  }
  if constexpr (kLevels == 3) {
    FusedScatterLevel<16, 8>(s, lane);
    FusedScatterLevel<8, 4>(s, lane);
    FusedScatterLevel<4, 2>(s, lane);
  } else if constexpr (kLevels == 2) {
    FusedScatterLevel<16, 4>(s, lane);
    FusedScatterLevel<8, 2>(s, lane);
    s[0] += XorLane(s[0], 4);
  } else {
    FusedScatterLevel<16, 2>(s, lane);
    s[0] += XorLane(s[0], 8);
    s[0] += XorLane(s[0], 4);
  }
  s[0] += XorLane(s[0], 2);
  s[0] += XorLane(s[0], 1);
  return s[0];
}

/// Two consecutive ints of a Q8 block's codes (get_int_b2/b4).
__device__ __forceinline__ void FusedCodes(const std::int8_t* qs, int i,
                                           int (&v)[2]) {
  __builtin_memcpy(v, qs + 4 * i, sizeof(v));
}

template<int kTokens, std::uint32_t kGeomHidden, std::uint32_t kGeomRank>
__launch_bounds__(kThreads) __global__
    void HcMixQ8FusedKernel(HcFusedMix a, HcFusedState* st) {
  // This launch's geometry (Flash-Next 2560 x rank 320, Qwen4-35B-A3B 2048 x
  // rank 256), shadowing the namespace maxima HcFusedState is sized for.
  constexpr std::uint32_t kFusedHidden = kGeomHidden;
  constexpr std::uint32_t kFusedRank = kGeomRank;
  constexpr std::uint32_t kFusedDim = kFusedStreams * kFusedHidden;
  constexpr std::uint32_t kFusedRankBlocks = kFusedRank / 32;
  constexpr std::uint32_t kFusedDimBlocks = kFusedDim / 32;
  constexpr std::uint32_t kFusedDownTiles = kFusedRank / kFusedWaves;
  constexpr std::uint32_t kFusedUnits = kFusedHidden / 32;
  constexpr std::uint32_t kFusedParts = kFusedHidden / kThreads;
  static_assert(
      kFusedRankBlocks >= 8 && kFusedRankBlocks <= 16 &&
          kFusedDimBlocks % 32 == 0 &&
          kFusedParts <=
              ::gufo::models::qwen4exp::rocm::hc_fused_detail::kFusedParts,
      "geometry fits the fused state and lane mapping");
  __shared__ float shared[32];
  __shared__ unsigned item;
  __shared__ unsigned last;
  __shared__ Q8_1Block lo_s[kTokens * kFusedRankBlocks];
  __shared__ float gate_s[kTokens][kFusedStreams][32];
  const auto* down = static_cast<const Q8_0Block*>(a.down);
  const auto* up = static_cast<const Q8_0Block*>(a.up);
  const int lane = static_cast<int>(threadIdx.x % 32);
  const unsigned wave = threadIdx.x / 32;
  constexpr unsigned kRows = kTokens * kFusedStreams;

  // MoeEpilogueKernel, grid (t, hidden / kThreads), its k <= 16 route: the
  // block_out rows the combine reads.
  constexpr unsigned kMoeChunks = kFusedHidden / kThreads;
  if (a.moe_out != nullptr) {
    for (unsigned e;
         (e = FusedTake(&st->taken[4], &item)) < kTokens * kMoeChunks;) {
      const std::uint32_t t = e / kMoeChunks;
      const std::uint32_t i = (e % kMoeChunks) * kThreads + threadIdx.x;
      const std::uint32_t k = a.moe_k;
      const std::uint32_t dim = kFusedHidden;
      // 10 slots cover both known geometries (8 and 10 routed experts per
      // token); the launch guard rejects anything wider.
      constexpr std::uint32_t kMaxSlots = kFusedMoeSlots;
      const float* rows = a.moe_out + static_cast<std::size_t>(t) * k * dim + i;
      float w[kMaxSlots];
      float v[kMaxSlots];
#pragma unroll
      for (std::uint32_t s = 0; s < kMaxSlots; ++s) {
        w[s] = s < k ? a.moe_weights[t * k + s] : 0.0f;
        v[s] = s < k ? rows[static_cast<std::size_t>(s) * dim] : 0.0f;
      }
      const std::size_t idx = static_cast<std::size_t>(t) * dim + i;
      const float sh = a.moe_shared[idx];
      const float g =
          a.moe_gate[static_cast<std::size_t>(t) * a.moe_gate_stride];
      float acc = Materialize(0.0f);
#pragma unroll
      for (std::uint32_t s = 0; s < kMaxSlots; ++s) {
        if (s < k) {
          acc = Materialize(acc + w[s] * v[s]);
        }
      }
      a.moe_block_out[idx] = acc + SigmoidF(g) * sh;
      FusedDone(&st->done[2]);
    }
  }

  // HcCombineKernel, grid (t, s), for rows of up to kHeld * kThreads.
  for (unsigned u; (u = FusedTake(&st->taken[0], &item)) < kRows;) {
    if (a.moe_out != nullptr)
      FusedWait(&st->done[2], kTokens * kMoeChunks);
    const std::uint32_t hidden = a.hidden;
    const std::uint32_t streams = a.streams;
    const std::uint32_t t = u / kFusedStreams;
    const std::uint32_t s = u % kFusedStreams;
    const float* parts =
        a.inject + (static_cast<std::size_t>(t) * streams + s) * a.inject_parts;
    const std::size_t base =
        (static_cast<std::size_t>(t) * streams + s) * hidden;
    float* dst = a.res + base;
    const float* src = a.block_out + static_cast<std::size_t>(t) * hidden;
    const float* g = a.gamma + static_cast<std::size_t>(s) * hidden;
    // Elements per thread: 8 at hidden 2,048, 10 at 2,560.
    constexpr std::uint32_t kHeld = (kFusedHidden + kThreads - 1) / kThreads;
    const InjectParts inject_sum(parts, a.inject_parts);
    float r[kHeld];
    float b[kHeld];
    float gv[kHeld];
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      const std::uint32_t k = i < hidden ? i : hidden - 1;
      r[c] = dst[k];
      b[c] = src[k];
      gv[c] = g[k];
    }
    const float w =
        2.0f * SigmoidF(inject_sum.Sum() / static_cast<float>(streams));
    float ss = 0.0f;
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      if (i < hidden) {
        r[c] = r[c] + b[c] * w;
        dst[i] = r[c];
        ss = Materialize(ss + r[c] * r[c]);
      }
    }
    ss = BlockSum(ss, shared);
    const float scale = rsqrtf(ss / static_cast<float>(hidden) + a.eps);
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      if (i < hidden) {
        const float v = r[c] * scale * gv[c];
        a.xn[base + i] = v;
        QuantizeQ8_1Lane(v, a.xn_q8, base + i);
      }
    }
    FusedDone(&st->done[0]);
  }

  // qwen4exp_q8_hc_down_kernel<kTokens>: one row per wave, iterations of loads
  // ahead, the MMVQ products and FMA chain.
  for (unsigned tile;
       (tile = FusedTake(&st->taken[1], &item)) < kFusedDownTiles;) {
    // One row keeps four iterations of loads in flight: its down tiles
    // are latency bound (320 waves). Wider batches hold more registers.
    constexpr int kPrefetch = kTokens == 1 ? 4 : 2;
    const unsigned row = tile * kFusedWaves + wave;
    const auto* input = static_cast<const Q8_1Block*>(a.xn_q8);
    const int part = (lane & 3) * 2;
    // The first iteration's weights do not depend on the combine: they load
    // while it runs (one token: tg128 +0.2%, +0.3% at depth 8,192).
    int v[kPrefetch][2];
    __half dw[kPrefetch];
    const auto load_weights = [&](int first) {
#pragma unroll
      for (int j = 0; j < kPrefetch; ++j) {
        const Q8_0Block& wb = down[row * kFusedDimBlocks + first + 8 * j];
        dw[j] = wb.d;
        FusedCodes(wb.qs, part, v[j]);
      }
    };
    load_weights(lane / 4);
    FusedWait(&st->done[0], kRows);
    float sum[kTokens] = {};
    for (int first = lane / 4; first < static_cast<int>(kFusedDimBlocks);
         first += 8 * kPrefetch) {
      int u[kPrefetch][kTokens][2];
      __half dx[kPrefetch][kTokens];
      if (first != lane / 4)
        load_weights(first);
#pragma unroll
      for (int j = 0; j < kPrefetch; ++j) {
        const int kb = first + 8 * j;
#pragma unroll
        for (int t = 0; t < kTokens; ++t) {
          const Q8_1Block& x = input[t * kFusedDimBlocks + kb];
          dx[j][t] = __low2half(x.ds);
          FusedCodes(x.qs, part, u[j][t]);
        }
      }
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int j = 0; j < kPrefetch; ++j) {
#pragma unroll
        for (int t = 0; t < kTokens; ++t) {
          int dot = __builtin_amdgcn_sudot4(true, v[j][0], true, u[j][t][0], 0,
                                            false);
          dot = __builtin_amdgcn_sudot4(true, v[j][1], true, u[j][t][1], dot,
                                        false);
          if constexpr (kTokens == 1) {
            // What fast-math compiles qwen4exp_q8_hc_down_kernel<1>'s
            // sum + (dw * dx) * dot to, spelled out: one accumulator,
            // fma(dw * dot, dx, sum) in block order.
            const float product =
                __fmul_rn(__half2float(dw[j]), static_cast<float>(dot));
            sum[t] = __fmaf_rn(product, __half2float(dx[j][t]), sum[t]);
            asm volatile("" : "+v"(sum[t]));
          } else {
            const float product =
                __fmul_rn(__half2float(dw[j]), static_cast<float>(dot));
            sum[t] = __fmaf_rn(__half2float(dx[j][t]), product, sum[t]);
          }
        }
      }
    }
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      sum[t] = WaveSum(sum[t]);
      if (lane == 0) {
        st->down[t * kFusedRank + row] = sum[t];
      }
    }
    FusedDone(&st->done[1]);
  }

  // SiluScaleQ8Kernel into LDS (and, for the first unit, the F32 and Q8_1
  // rows), then mul_mat_vec_q8 over the unit's 4 x 32 up rows and the
  // unit's HcMixEpilogueKernel<4> wave. A unit loads its weights as soon as
  // it takes the unit: the combine's few reads then queue behind them, but
  // DRAM no longer idles through the MoE epilogue and the combine (one
  // token: 30.6 -> 28.8 us per launch on rotating weights). Its inject
  // weights and norm wait for the combine.
  constexpr int kAhead = kTokens <= 4 ? 16 : 8;
  bool lo_ready = false;
  bool took_unit = false;
  for (unsigned unit; (unit = FusedTake(&st->taken[2], &item)) < kFusedUnits;) {
    took_unit = true;
    // Four lanes per Q8 block; past eight blocks (rank 320: two more) the
    // first lanes also take the row's remaining blocks.
    const int kb0 = lane / 4;
    const int kqs = (lane % 4) * 2;
    // Rank 320 needs a second Q8 block per lane; rank 256 does not, and the
    // whole second set of loads is dead code there.
    constexpr bool kSecondBlock = kFusedRankBlocks > 8;
    const bool second =
        kSecondBlock && lane < static_cast<int>(kFusedRankBlocks - 8) * 4;
    const int kb1 = second ? kb0 + 8 : kb0;
    const unsigned s = wave / 2;
    const unsigned e0 = (wave % 2) * 16;
    const Q8_0Block* rows =
        up +
        (std::size_t{s} * kFusedHidden + unit * 32 + e0) * kFusedRankBlocks;
    int v0[kAhead][2], v1[kSecondBlock ? kAhead : 1][2];
    __half w0[kAhead], w1[kSecondBlock ? kAhead : 1];
    const auto load = [&](int r0) {
#pragma unroll
      for (int r = 0; r < kAhead; ++r) {
        const Q8_0Block* wr = rows + (r0 + r) * kFusedRankBlocks;
        FusedCodes(wr[kb0].qs, kqs, v0[r]);
        w0[r] = wr[kb0].d;
        if constexpr (kSecondBlock) {
          FusedCodes(wr[kb1].qs, kqs, v1[r]);
          w1[r] = wr[kb1].d;
        }
      }
    };
    load(0);
    FusedWait(&st->done[0], kRows);
    // The epilogue's operands: wave t's norm and inject weights.
    const std::uint32_t hidden = a.hidden;
    const std::uint32_t i = unit * 32 + lane;
    float v[kFusedStreams];
    float wv[kFusedStreams][kFusedStreams];
    if (wave < kTokens) {
      const float* x = a.xn + static_cast<std::size_t>(wave) * kFusedDim;
#pragma unroll
      for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
        v[q] = x[static_cast<std::size_t>(q) * hidden + i];
      }
#pragma unroll
      for (std::uint32_t o = 0; o < kFusedStreams; ++o) {
#pragma unroll
        for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
          wv[o][q] = a.inject_w != nullptr
                         ? a.inject_w[o * kFusedDim +
                                      static_cast<std::size_t>(q) * hidden + i]
                         : 0.0f;
        }
      }
    }
    if (!lo_ready) {
      FusedWait(&st->done[1], kFusedDownTiles);
      // Whole 32-lane groups, which stay within a 320-wide row.
      for (std::uint32_t k = threadIdx.x; k < kTokens * kFusedRank;
           k += kThreads) {
        const float lo = SiluF(st->down[k] * a.scale);
        QuantizeQ8_1Lane(lo, lo_s, k);
        if (unit == 0) {
          a.lo[k] = lo;
          QuantizeQ8_1Lane(lo, a.lo_q8,
                           (k / kFusedRank) * a.lo_q8_cols + k % kFusedRank);
        }
      }
      __syncthreads();
      lo_ready = true;
    }
    int u0[kTokens][2], u1[kSecondBlock ? kTokens : 1][2];
    float d10[kTokens], d11[kSecondBlock ? kTokens : 1];
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      const Q8_1Block& x0 = lo_s[t * kFusedRankBlocks + kb0];
      FusedCodes(x0.qs, kqs, u0[t]);
      d10[t] = __low2float(x0.ds);
      if constexpr (kSecondBlock) {
        const Q8_1Block& x1 = lo_s[t * kFusedRankBlocks + kb1];
        FusedCodes(x1.qs, kqs, u1[t]);
        d11[t] = __low2float(x1.ds);
      }
    }
    const float zero = Materialize(0.0f);
#pragma unroll
    for (int r0 = 0; r0 < 16; r0 += kAhead) {
      if (r0 != 0) {
        load(r0);
      }
#pragma unroll
      for (int r = 0; r < kAhead; ++r) {
        float sum[kTokens];
#pragma unroll
        for (int t = 0; t < kTokens; ++t) {
          int dot =
              __builtin_amdgcn_sudot4(true, v0[r][0], true, u0[t][0], 0, false);
          dot = __builtin_amdgcn_sudot4(true, v0[r][1], true, u0[t][1], dot,
                                        false);
          sum[t] =
              __fmaf_rn(__fmul_rn(__half2float(w0[r]), static_cast<float>(dot)),
                        d10[t], zero);
          if constexpr (kSecondBlock) {
            if (second) {
              dot = __builtin_amdgcn_sudot4(true, v1[r][0], true, u1[t][0], 0,
                                            false);
              dot = __builtin_amdgcn_sudot4(true, v1[r][1], true, u1[t][1], dot,
                                            false);
              sum[t] = __fmaf_rn(
                  __fmul_rn(__half2float(w1[r]), static_cast<float>(dot)),
                  d11[t], sum[t]);
            }
          }
        }
        if constexpr (kTokens == 1) {
          const float value = WaveSum(sum[0]);
          if (lane == 0) {
            gate_s[0][s][e0 + r0 + r] = value;
          }
        } else {
          constexpr int kShift = 5 - FusedScatterLevels(kTokens);
          const float value = FusedScatterSum(sum, lane);
          const int t = lane >> kShift;
          if ((lane & ((1 << kShift) - 1)) == 0 && t < kTokens) {
            gate_s[t][s][e0 + r0 + r] = value;
          }
        }
      }
    }
    __syncthreads();
    if (wave < kTokens) {
      const std::uint32_t t = wave;
      float gv[kFusedStreams];
#pragma unroll
      for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
        gv[q] = gate_s[t][q][lane];
      }
      float acc = 0.0f;
#pragma unroll
      for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
        acc = Materialize(acc + v[q] * SigmoidF(gv[q]));
      }
      const float out = acc / static_cast<float>(kFusedStreams);
      a.mixed[static_cast<std::size_t>(t) * hidden + i] = out;
      if (a.mixed_q8 != nullptr) {
        QuantizeQ8_1Lane(out, a.mixed_q8,
                         static_cast<std::size_t>(t) * hidden + i);
      }
      if (a.inject_w != nullptr) {
#pragma unroll
        for (std::uint32_t o = 0; o < kFusedStreams; ++o) {
          float dot = 0.0f;
#pragma unroll
          for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
            dot = Materialize(dot + wv[o][q] * v[q]);
          }
          dot = WaveSum(dot);
          if (lane == 0) {
            st->dots[(t * kFusedStreams + o) * kFusedUnits + unit] = dot;
          }
        }
      }
    }
    if (a.inject_w == nullptr) {
      continue;
    }
    // The part's last unit totals its eight waves in order, as the
    // epilogue block's thread per logit does.
    const unsigned p = unit / kFusedWaves;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      last =
          __hip_atomic_fetch_add(&st->parts[p], 1u, __ATOMIC_ACQ_REL,
                                 __HIP_MEMORY_SCOPE_AGENT) == kFusedWaves - 1;
    }
    __syncthreads();
    if (last) {
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
      if (threadIdx.x < kRows) {
        const float* dots =
            st->dots + threadIdx.x * kFusedUnits + p * kFusedWaves;
        float total = Materialize(0.0f);
        for (std::uint32_t q = 0; q < kFusedWaves; ++q) {
          total = Materialize(total + dots[q]);
        }
        a.inject_out[threadIdx.x * kFusedParts + p] = total;
      }
      if (threadIdx.x == 0) {
        FusedClear(&st->parts[p]);
      }
    }
  }

  // Blocks without a mix unit idle through the SiLU, up products and
  // epilogue, which read nothing from DRAM: once the down tiles are done
  // they warm the cache with the head of the weights the next kernel reads.
  if (!took_unit && a.next_bytes != 0) {
    FusedWait(&st->done[1], kFusedDownTiles);
    constexpr unsigned kChunk = kThreads * 16 * 4;
    const auto* next = static_cast<const uint4*>(a.next);
    unsigned acc = 0;
    for (unsigned chunk;
         (chunk = FusedTake(&st->taken[3], &item)) * kChunk < a.next_bytes;) {
      const std::size_t base = std::size_t{chunk} * (kChunk / 16);
#pragma unroll
      for (unsigned j = 0; j < 4; ++j) {
        const std::size_t i = base + j * kThreads + threadIdx.x;
        if (i * 16 < a.next_bytes) {
          const uint4 v = next[i];
          acc ^= v.x ^ v.y ^ v.z ^ v.w;
        }
      }
    }
    asm volatile("" : : "v"(acc));  // keeps the loads
  }
  __syncthreads();
  if (threadIdx.x == 0 &&
      __hip_atomic_fetch_add(&st->exited, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1) {
    for (unsigned& counter : st->taken) {
      FusedClear(&counter);
    }
    for (unsigned& counter : st->done) {
      FusedClear(&counter);
    }
    FusedClear(&st->exited);
  }
}

template<int kTokens, std::uint32_t kHidden, std::uint32_t kRank>
inline void LaunchHcMixQ8Fused(const HcFusedMix& mix, HcFusedState* state,
                               std::uint32_t n_tokens, hipStream_t stream) {
  if (n_tokens == kTokens) {
    // A block per down tile and mix unit, so every unit can load its
    // weights early; the first blocks take the combine rows before units.
    hipLaunchKernelGGL((HcMixQ8FusedKernel<kTokens, kHidden, kRank>),
                       dim3(kRank / kFusedWaves + kHidden / 32), dim3(kThreads),
                       0, stream, mix, state);
  } else if constexpr (kTokens < static_cast<int>(kFusedMaxTokens)) {
    LaunchHcMixQ8Fused<kTokens + 1, kHidden, kRank>(mix, state, n_tokens,
                                                    stream);
  }
}

struct Q4KBlock {
  __half2 dm;
  std::uint8_t scales[12];
  std::uint8_t qs[128];
};
static_assert(sizeof(Q4KBlock) == 144, "block_q4_K must be 144 bytes");

__device__ __forceinline__ float HalfWaveSum(float v) {
  v += XorLane(v, 8);
  v += XorLane(v, 4);
  v += XorLane(v, 2);
  v += XorLane(v, 1);
  return v;
}

__device__ __forceinline__ std::uint32_t PackQ4KScalesFromHdr(uint4 hdr,
                                                              int pair) {
  const int shift = 16 * (pair & 1);
  const std::uint32_t lo = (hdr.y >> shift) & 0xFFFFu;
  const std::uint32_t mid = (hdr.z >> shift) & 0xFFFFu;
  if (pair < 2) {
    return (lo & 0x3F3Fu) | ((mid & 0x3F3Fu) << 16);
  }
  const std::uint32_t hi = (hdr.w >> shift) & 0xFFFFu;
  const std::uint32_t sc = (hi & 0x0F0Fu) | ((lo & 0xC0C0u) >> 2);
  const std::uint32_t mn = ((hi >> 4) & 0x0F0Fu) | ((mid & 0xC0C0u) >> 2);
  return sc | (mn << 16);
}

__device__ __forceinline__ void LoadQ4KChunk(const Q4KBlock& b, int pair,
                                             int chunk, int& q0, int& q1,
                                             __half2& dm,
                                             std::uint32_t& packed_sc) {
  // 144-byte Q4KBlock is 16-byte aligned: 1x 128-bit load for dm+scales,
  // 1x 64-bit load for 8 contiguous weight bytes (16x 4-bit weights).
  const uint4 hdr = *reinterpret_cast<const uint4*>(&b);
  const uint2 qpair =
      reinterpret_cast<const uint2*>(b.qs + 32 * pair)[chunk];
  q0 = static_cast<int>(qpair.x);
  q1 = static_cast<int>(qpair.y);
  dm = __builtin_bit_cast(__half2, hdr.x);
  packed_sc = PackQ4KScalesFromHdr(hdr, pair);
}

__device__ __forceinline__ float AccQ4KChunk(float sum, int q0, int q1,
                                             __half2 dm,
                                             std::uint32_t packed_sc, int u0_0,
                                             int u0_1, int u1_0, int u1_1,
                                             __half2 ds0, __half2 ds1,
                                             int chunk) {
  const int v0_lo = q0 & 0x0F0F0F0F;
  const int v1_lo = q1 & 0x0F0F0F0F;
  const int v0_hi = (q0 >> 4) & 0x0F0F0F0F;
  const int v1_hi = (q1 >> 4) & 0x0F0F0F0F;
  int dot0 = __builtin_amdgcn_sudot4(true, v0_lo, true, u0_0, 0, false);
  dot0 = __builtin_amdgcn_sudot4(true, v1_lo, true, u0_1, dot0, false);
  int dot1 = __builtin_amdgcn_sudot4(true, v0_hi, true, u1_0, 0, false);
  dot1 = __builtin_amdgcn_sudot4(true, v1_hi, true, u1_1, dot1, false);
  const float sc0 = static_cast<float>(packed_sc & 0xFFu);
  const float sc1 = static_cast<float>((packed_sc >> 8) & 0xFFu);
  const float m0 = static_cast<float>((packed_sc >> 16) & 0xFFu);
  const float m1 = static_cast<float>((packed_sc >> 24) & 0xFFu);
  const float sumf_d =
      __low2float(ds0) * (static_cast<float>(dot0) * sc0) +
      __low2float(ds1) * (static_cast<float>(dot1) * sc1);
  const float sumf_m =
      chunk == 0 ? (__high2float(ds0) * m0 + __high2float(ds1) * m1) : 0.0f;
  const float2 dmf = __half22float2(dm);
  return __fmaf_rn(-dmf.y, sumf_m, __fmaf_rn(dmf.x, sumf_d, sum));
}

template<int kTokens, std::uint32_t kGeomHidden, std::uint32_t kGeomRank>
__launch_bounds__(kThreads) __global__
    void HcMixQ4KFusedKernel(HcFusedMix a, HcFusedState* st) {
  constexpr std::uint32_t kFusedHidden = kGeomHidden;
  constexpr std::uint32_t kFusedRank = kGeomRank;
  constexpr std::uint32_t kFusedDim = kFusedStreams * kFusedHidden;
  constexpr std::uint32_t kFusedRankBlocks = kFusedRank / 32;
  constexpr std::uint32_t kFusedDimBlocks = kFusedDim / 32;
  constexpr std::uint32_t kFusedDownTiles = kFusedRank / kFusedWaves;
  constexpr std::uint32_t kFusedUnits = kFusedHidden / 32;
  constexpr std::uint32_t kFusedParts = kFusedHidden / kThreads;
  constexpr int kDownQ4Blocks = static_cast<int>(kFusedDim / 256);
  static_assert(kFusedRank == 256 && kFusedDim % 256 == 0,
                "HcMixQ4KFusedKernel requires rank 256 and 256-aligned dim");
  __shared__ float shared[32];
  __shared__ unsigned item;
  __shared__ unsigned last;
  __shared__ Q8_1Block lo_s[kTokens * kFusedRankBlocks];
  __shared__ float gate_s[kTokens][kFusedStreams][32];
  const auto* down = static_cast<const Q4KBlock*>(a.down);
  const auto* up = static_cast<const Q4KBlock*>(a.up);
  const int lane = static_cast<int>(threadIdx.x % 32);
  const unsigned wave = threadIdx.x / 32;
  constexpr unsigned kRows = kTokens * kFusedStreams;

  // Optional fused MoE epilogue.
  constexpr unsigned kMoeChunks = kFusedHidden / kThreads;
  if (a.moe_out != nullptr) {
    for (unsigned e;
         (e = FusedTake(&st->taken[4], &item)) < kTokens * kMoeChunks;) {
      const std::uint32_t t = e / kMoeChunks;
      const std::uint32_t i = (e % kMoeChunks) * kThreads + threadIdx.x;
      const std::uint32_t k = a.moe_k;
      const std::uint32_t dim = kFusedHidden;
      constexpr std::uint32_t kMaxSlots = kFusedMoeSlots;
      const float* rows = a.moe_out + static_cast<std::size_t>(t) * k * dim + i;
      float w[kMaxSlots];
      float v[kMaxSlots];
#pragma unroll
      for (std::uint32_t s = 0; s < kMaxSlots; ++s) {
        w[s] = s < k ? a.moe_weights[t * k + s] : 0.0f;
        v[s] = s < k ? rows[static_cast<std::size_t>(s) * dim] : 0.0f;
      }
      const std::size_t idx = static_cast<std::size_t>(t) * dim + i;
      const float sh = a.moe_shared[idx];
      const float g =
          a.moe_gate[static_cast<std::size_t>(t) * a.moe_gate_stride];
      float acc = Materialize(0.0f);
#pragma unroll
      for (std::uint32_t s = 0; s < kMaxSlots; ++s) {
        if (s < k) {
          acc = Materialize(acc + w[s] * v[s]);
        }
      }
      a.moe_block_out[idx] = acc + SigmoidF(g) * sh;
      FusedDone(&st->done[2]);
    }
  }

  // HcCombine + Q8_1 quantization.
  for (unsigned u; (u = FusedTake(&st->taken[0], &item)) < kRows;) {
    if (a.moe_out != nullptr)
      FusedWait(&st->done[2], kTokens * kMoeChunks);
    const std::uint32_t hidden = a.hidden;
    const std::uint32_t streams = a.streams;
    const std::uint32_t t = u / kFusedStreams;
    const std::uint32_t s = u % kFusedStreams;
    const float* parts =
        a.inject + (static_cast<std::size_t>(t) * streams + s) * a.inject_parts;
    const std::size_t base =
        (static_cast<std::size_t>(t) * streams + s) * hidden;
    float* dst = a.res + base;
    const float* src = a.block_out + static_cast<std::size_t>(t) * hidden;
    const float* g = a.gamma + static_cast<std::size_t>(s) * hidden;
    constexpr std::uint32_t kHeld = (kFusedHidden + kThreads - 1) / kThreads;
    const InjectParts inject_sum(parts, a.inject_parts);
    float r[kHeld];
    float b[kHeld];
    float gv[kHeld];
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      const std::uint32_t k = i < hidden ? i : hidden - 1;
      r[c] = dst[k];
      b[c] = src[k];
      gv[c] = g[k];
    }
    const float w =
        2.0f * SigmoidF(inject_sum.Sum() / static_cast<float>(streams));
    float ss = 0.0f;
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      if (i < hidden) {
        r[c] = r[c] + b[c] * w;
        dst[i] = r[c];
        ss = Materialize(ss + r[c] * r[c]);
      }
    }
    ss = BlockSum(ss, shared);
    const float scale = rsqrtf(ss / static_cast<float>(hidden) + a.eps);
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      if (i < hidden) {
        const float v = r[c] * scale * gv[c];
        a.xn[base + i] = v;
        QuantizeQ8_1Lane(v, a.xn_q8, base + i);
      }
    }
    FusedDone(&st->done[0]);
  }

  // Q4_K down projection [rank=256][dim=8192]: 16 lanes per Q4_K block
  // (2 Q4_K blocks per wave iteration, 2x prefetched to keep VGPR <= 80).
  for (unsigned tile;
       (tile = FusedTake(&st->taken[1], &item)) < kFusedDownTiles;) {
    constexpr int kPrefetch = kTokens == 1 ? 4 : 2;
    const unsigned row = tile * kFusedWaves + wave;
    const auto* input = static_cast<const Q8_1Block*>(a.xn_q8);
    const int blk_lane = lane >> 4;
    const int pair = (lane >> 2) & 3;
    const int chunk = lane & 3;
    const Q4KBlock* row_w = down + std::size_t{row} * kDownQ4Blocks;
    int q0[kPrefetch], q1[kPrefetch];
    __half2 dm[kPrefetch];
    std::uint32_t psc[kPrefetch];
    const auto load_weights = [&](int first_blk) {
#pragma unroll
      for (int j = 0; j < kPrefetch; ++j) {
        const int blk = first_blk + 2 * j;
        if (blk < kDownQ4Blocks) {
          LoadQ4KChunk(row_w[blk], pair, chunk, q0[j], q1[j], dm[j], psc[j]);
        }
      }
    };
    load_weights(blk_lane);
    FusedWait(&st->done[0], kRows);
    float sum[kTokens] = {};
    for (int first_blk = blk_lane; first_blk < kDownQ4Blocks;
         first_blk += 2 * kPrefetch) {
      if (first_blk != blk_lane)
        load_weights(first_blk);
      int u0_0[kPrefetch][kTokens], u0_1[kPrefetch][kTokens];
      int u1_0[kPrefetch][kTokens], u1_1[kPrefetch][kTokens];
      __half2 ds0[kPrefetch][kTokens], ds1[kPrefetch][kTokens];
#pragma unroll
      for (int j = 0; j < kPrefetch; ++j) {
        const int blk = first_blk + 2 * j;
        if (blk < kDownQ4Blocks) {
          const int kb0 = blk * 8 + pair * 2;
#pragma unroll
          for (int t = 0; t < kTokens; ++t) {
            const Q8_1Block& x0 = input[t * kFusedDimBlocks + kb0];
            const Q8_1Block& x1 = input[t * kFusedDimBlocks + kb0 + 1];
            ds0[j][t] = x0.ds;
            ds1[j][t] = x1.ds;
            __builtin_memcpy(&u0_0[j][t], x0.qs + 8 * chunk, sizeof(int));
            __builtin_memcpy(&u0_1[j][t], x0.qs + 8 * chunk + 4, sizeof(int));
            __builtin_memcpy(&u1_0[j][t], x1.qs + 8 * chunk, sizeof(int));
            __builtin_memcpy(&u1_1[j][t], x1.qs + 8 * chunk + 4, sizeof(int));
          }
        }
      }
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int j = 0; j < kPrefetch; ++j) {
        const int blk = first_blk + 2 * j;
        if (blk < kDownQ4Blocks) {
#pragma unroll
          for (int t = 0; t < kTokens; ++t) {
            sum[t] = AccQ4KChunk(sum[t], q0[j], q1[j], dm[j], psc[j],
                                 u0_0[j][t], u0_1[j][t], u1_0[j][t], u1_1[j][t],
                                 ds0[j][t], ds1[j][t], chunk);
          }
        }
      }
    }
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      sum[t] = WaveSum(sum[t]);
      if (lane == 0) {
        st->down[t * kFusedRank + row] = sum[t];
      }
    }
    FusedDone(&st->done[1]);
  }

  // Q4_K up projection [dim=8192][rank=256]: 1 Q4_K block per row, so each
  // wave32 computes 2 rows simultaneously (16 lanes/row, 8 groups for 16 rows).
  constexpr int kUpAhead = kTokens <= 4 ? 8 : 4;
  bool lo_ready = false;
  bool took_unit = false;
  for (unsigned unit; (unit = FusedTake(&st->taken[2], &item)) < kFusedUnits;) {
    took_unit = true;
    const int half_wave = lane >> 4;
    const int pair = (lane >> 2) & 3;
    const int chunk = lane & 3;
    const unsigned s = wave / 2;
    const unsigned e0 = (wave % 2) * 16;
    const Q4KBlock* rows = up + std::size_t{s} * kFusedHidden + unit * 32 + e0;
    int q0[kUpAhead], q1[kUpAhead];
    __half2 dm[kUpAhead];
    std::uint32_t psc[kUpAhead];
    const auto load = [&](int g0) {
#pragma unroll
      for (int g = 0; g < kUpAhead; ++g) {
        const int r = (g0 + g) * 2 + half_wave;
        LoadQ4KChunk(rows[r], pair, chunk, q0[g], q1[g], dm[g], psc[g]);
      }
    };
    load(0);
    FusedWait(&st->done[0], kRows);
    const std::uint32_t hidden = a.hidden;
    const std::uint32_t i = unit * 32 + lane;
    float v[kFusedStreams];
    float wv[kFusedStreams][kFusedStreams];
    if (wave < kTokens) {
      const float* x = a.xn + static_cast<std::size_t>(wave) * kFusedDim;
#pragma unroll
      for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
        v[q] = x[static_cast<std::size_t>(q) * hidden + i];
      }
#pragma unroll
      for (std::uint32_t o = 0; o < kFusedStreams; ++o) {
#pragma unroll
        for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
          wv[o][q] = a.inject_w != nullptr
                         ? a.inject_w[o * kFusedDim +
                                      static_cast<std::size_t>(q) * hidden + i]
                         : 0.0f;
        }
      }
    }
    if (!lo_ready) {
      FusedWait(&st->done[1], kFusedDownTiles);
      for (std::uint32_t k = threadIdx.x; k < kTokens * kFusedRank;
           k += kThreads) {
        const float lo = SiluF(st->down[k] * a.scale);
        QuantizeQ8_1Lane(lo, lo_s, k);
        if (unit == 0) {
          a.lo[k] = lo;
          QuantizeQ8_1Lane(lo, a.lo_q8,
                           (k / kFusedRank) * a.lo_q8_cols + k % kFusedRank);
        }
      }
      __syncthreads();
      lo_ready = true;
    }
    int u0_0[kTokens], u0_1[kTokens], u1_0[kTokens], u1_1[kTokens];
    __half2 ds0[kTokens], ds1[kTokens];
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      const Q8_1Block& x0 = lo_s[t * kFusedRankBlocks + pair * 2];
      const Q8_1Block& x1 = lo_s[t * kFusedRankBlocks + pair * 2 + 1];
      ds0[t] = x0.ds;
      ds1[t] = x1.ds;
      __builtin_memcpy(&u0_0[t], x0.qs + 8 * chunk, sizeof(int));
      __builtin_memcpy(&u0_1[t], x0.qs + 8 * chunk + 4, sizeof(int));
      __builtin_memcpy(&u1_0[t], x1.qs + 8 * chunk, sizeof(int));
      __builtin_memcpy(&u1_1[t], x1.qs + 8 * chunk + 4, sizeof(int));
    }
#pragma unroll
    for (int g0 = 0; g0 < 8; g0 += kUpAhead) {
      if (g0 != 0)
        load(g0);
#pragma unroll
      for (int g = 0; g < kUpAhead; ++g) {
        const int r = (g0 + g) * 2 + half_wave;
#pragma unroll
        for (int t = 0; t < kTokens; ++t) {
          const float acc = AccQ4KChunk(0.0f, q0[g], q1[g], dm[g], psc[g],
                                        u0_0[t], u0_1[t], u1_0[t], u1_1[t],
                                        ds0[t], ds1[t], chunk);
          const float value = HalfWaveSum(acc);
          if ((lane & 15) == 0) {
            gate_s[t][s][e0 + r] = value;
          }
        }
      }
    }
    __syncthreads();
    if (wave < kTokens) {
      const std::uint32_t t = wave;
      float gv[kFusedStreams];
#pragma unroll
      for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
        gv[q] = gate_s[t][q][lane];
      }
      float acc = 0.0f;
#pragma unroll
      for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
        acc = Materialize(acc + v[q] * SigmoidF(gv[q]));
      }
      const float out = acc / static_cast<float>(kFusedStreams);
      a.mixed[static_cast<std::size_t>(t) * hidden + i] = out;
      if (a.mixed_q8 != nullptr) {
        QuantizeQ8_1Lane(out, a.mixed_q8,
                         static_cast<std::size_t>(t) * hidden + i);
      }
      if (a.inject_w != nullptr) {
#pragma unroll
        for (std::uint32_t o = 0; o < kFusedStreams; ++o) {
          float dot = 0.0f;
#pragma unroll
          for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
            dot = Materialize(dot + wv[o][q] * v[q]);
          }
          dot = WaveSum(dot);
          if (lane == 0) {
            st->dots[(t * kFusedStreams + o) * kFusedUnits + unit] = dot;
          }
        }
      }
    }
    if (a.inject_w == nullptr) {
      continue;
    }
    const unsigned p = unit / kFusedWaves;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      last =
          __hip_atomic_fetch_add(&st->parts[p], 1u, __ATOMIC_ACQ_REL,
                                 __HIP_MEMORY_SCOPE_AGENT) == kFusedWaves - 1;
    }
    __syncthreads();
    if (last) {
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
      if (threadIdx.x < kRows) {
        const float* dots =
            st->dots + threadIdx.x * kFusedUnits + p * kFusedWaves;
        float total = Materialize(0.0f);
        for (std::uint32_t q = 0; q < kFusedWaves; ++q) {
          total = Materialize(total + dots[q]);
        }
        a.inject_out[threadIdx.x * kFusedParts + p] = total;
      }
      if (threadIdx.x == 0) {
        FusedClear(&st->parts[p]);
      }
    }
  }

  if (!took_unit && a.next_bytes != 0) {
    FusedWait(&st->done[1], kFusedDownTiles);
    constexpr unsigned kChunk = kThreads * 16 * 4;
    const auto* next = static_cast<const uint4*>(a.next);
    unsigned acc = 0;
    for (unsigned chunk;
         (chunk = FusedTake(&st->taken[3], &item)) * kChunk < a.next_bytes;) {
      const std::size_t base = std::size_t{chunk} * (kChunk / 16);
#pragma unroll
      for (unsigned j = 0; j < 4; ++j) {
        const std::size_t i = base + j * kThreads + threadIdx.x;
        if (i * 16 < a.next_bytes) {
          const uint4 v = next[i];
          acc ^= v.x ^ v.y ^ v.z ^ v.w;
        }
      }
    }
    asm volatile("" : : "v"(acc));
  }
  __syncthreads();
  if (threadIdx.x == 0 &&
      __hip_atomic_fetch_add(&st->exited, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1) {
    for (unsigned& counter : st->taken) {
      FusedClear(&counter);
    }
    for (unsigned& counter : st->done) {
      FusedClear(&counter);
    }
    FusedClear(&st->exited);
  }
}

template<int kTokens, std::uint32_t kHidden, std::uint32_t kRank>
inline void LaunchHcMixQ4KFused(const HcFusedMix& mix, HcFusedState* state,
                                std::uint32_t n_tokens, hipStream_t stream) {
  if (n_tokens == kTokens) {
    hipLaunchKernelGGL((HcMixQ4KFusedKernel<kTokens, kHidden, kRank>),
                       dim3(kRank / kFusedWaves + kHidden / 32), dim3(kThreads),
                       0, stream, mix, state);
  } else if constexpr (kTokens < static_cast<int>(kFusedMaxTokens)) {
    LaunchHcMixQ4KFused<kTokens + 1, kHidden, kRank>(mix, state, n_tokens,
                                                     stream);
  }
}

}  // namespace hc_fused_detail

/// Device bytes of HcMixQ8Fused's counters and intermediates. Allocate them
/// zeroed once; every launch leaves its counters zero again, so captured
/// graphs replay it. Launches sharing one state must be stream-ordered.
inline std::size_t HcMixQ8FusedStateBytes() {
  return sizeof(hc_fused_detail::HcFusedState);
}

/// A decode batch's (1..8 tokens) HcCombineQ8_1, down projection, SiLU
/// scale, up projection and HcMixEpilogue in one launch, byte for byte their
/// outputs (the up projection's gate rows are not stored). Only geometry G's
/// four streams of G.hidden at rank G.hc_rank; false, with nothing launched,
/// otherwise.
template<Geometry G>
bool HcMixQ8Fused(void* state, const HcFusedMix& mix, std::uint32_t n_tokens,
                  hipStream_t stream) {
  using namespace hc_fused_detail;
  if (state == nullptr || n_tokens == 0 || n_tokens > kFusedMaxTokens ||
      mix.hidden != G.hidden || mix.rank != G.hc_rank ||
      mix.streams != kFusedStreams || mix.gamma == nullptr ||
      mix.lo_q8_cols < mix.rank || mix.lo_q8_cols % 32 != 0 ||
      (mix.inject_w != nullptr && mix.inject_out == nullptr) ||
      (mix.moe_out != nullptr &&
       (mix.moe_k > kFusedMoeSlots || mix.moe_block_out != mix.block_out))) {
    return false;
  }
  if (mix.q4k_weights) {
    if constexpr (G.hc_rank == 256 && (kFusedStreams * G.hidden) % 256 == 0) {
      LaunchHcMixQ4KFused<1, G.hidden, G.hc_rank>(
          mix, static_cast<HcFusedState*>(state), n_tokens, stream);
      return true;
    }
    return false;
  }
  LaunchHcMixQ8Fused<1, G.hidden, G.hc_rank>(
      mix, static_cast<HcFusedState*>(state), n_tokens, stream);
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_KERNELS_HC_MIX_FUSED_HIP_HPP_
