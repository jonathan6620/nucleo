// C03 candidate: FP32 triangle projection + gate/mask/channel-major layout.
// The pinned upstream code and previous cycle candidates remain unchanged.
#pragma once
#include "pairtrack.cuh"
#include <stdexcept>

namespace c03triangle {
inline constexpr int kChannels = 128;
inline constexpr int kWeightColumns = 2 * kChannels;
inline constexpr int kThreads = 256;
inline constexpr int kTileRows = 32;
inline constexpr int kTileChannels = 32;
inline constexpr int kTileDepth = 16;
inline constexpr int kRowsPerThread = 4;
inline constexpr int kChannelTiles = kChannels / kTileChannels;
static_assert(kThreads / kTileChannels * kRowsPerThread == kTileRows);
static_assert(kChannels % kTileDepth == 0 && kChannels % kTileChannels == 0);

// normalized[n*n,128] is retained for the later output gating linear.
// Both weights are [128,256], with columns [a0,b0,a1,b1,...]. Their incoming
// A/B interchange was already done by the pinned mapper; never swap it here.
// Outputs a,b are [128,np*np] channel-major, including explicitly zero padding.
// One CTA computes four FP32 projections for a 32-row x 32-channel tile, then
// applies the original p * mask * sigm(g) formula and transposes through shared
// memory. No global [n*n,512] projection/gate intermediate is materialized.
__global__ void __launch_bounds__(kThreads, 2)
projectionGateF32(const float* __restrict__ normalized,
                  const float* __restrict__ projection,
                  const float* __restrict__ gate,
                  const float* __restrict__ mask,
                  float* __restrict__ a, float* __restrict__ b, int n, int np) {
  __shared__ float xs[kTileRows][kTileDepth + 1];
  __shared__ float2 ps[kTileDepth][kTileChannels];
  __shared__ float2 gs[kTileDepth][kTileChannels];
  __shared__ float outA[kTileRows][kTileChannels + 1];
  __shared__ float outB[kTileRows][kTileChannels + 1];

  const int tid = (int)threadIdx.x;
  const int threadRow = tid / kTileChannels;
  const int channel = tid % kTileChannels;
  const size_t row0 = (size_t)(blockIdx.x / kChannelTiles) * kTileRows;
  const int channel0 = (int)(blockIdx.x % kChannelTiles) * kTileChannels;
  const size_t plane = (size_t)np * np;
  float pa[kRowsPerThread] = {}, pb[kRowsPerThread] = {};
  float ga[kRowsPerThread] = {}, gb[kRowsPerThread] = {};

  for (int k0 = 0; k0 < kChannels; k0 += kTileDepth) {
    for (int t = tid; t < kTileRows * kTileDepth; t += kThreads) {
      const int localRow = t / kTileDepth, k = t % kTileDepth;
      const unsigned int q = (unsigned int)(row0 + localRow);
      const unsigned int i = q / (unsigned int)np, j = q % (unsigned int)np;
      const bool live = i < (unsigned int)n && j < (unsigned int)n;
      xs[localRow][k] = live ? normalized[((size_t)i * n + j) * kChannels + k0 + k] : 0.f;
    }
    // float2 preserves the trained interleaved A/B columns and coalesces both
    // halves' loads. The native float32 weight base is at least 16-byte aligned.
    for (int t = tid; t < kTileDepth * kTileChannels; t += kThreads) {
      const int k = t / kTileChannels, c = t % kTileChannels;
      const size_t weight = (size_t)(k0 + k) * kWeightColumns;
      ps[k][c] = reinterpret_cast<const float2*>(projection + weight)[channel0 + c];
      gs[k][c] = reinterpret_cast<const float2*>(gate + weight)[channel0 + c];
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < kTileDepth; ++k) {
      const float2 pw = ps[k][channel], gw = gs[k][channel];
#pragma unroll
      for (int r = 0; r < kRowsPerThread; ++r) {
        const float value = xs[threadRow * kRowsPerThread + r][k];
        pa[r] = __fmaf_rn(value, pw.x, pa[r]);
        pb[r] = __fmaf_rn(value, pw.y, pb[r]);
        ga[r] = __fmaf_rn(value, gw.x, ga[r]);
        gb[r] = __fmaf_rn(value, gw.y, gb[r]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int r = 0; r < kRowsPerThread; ++r) {
    const int localRow = threadRow * kRowsPerThread + r;
    const unsigned int q = (unsigned int)(row0 + localRow);
    const unsigned int i = q / (unsigned int)np, j = q % (unsigned int)np;
    const bool live = i < (unsigned int)n && j < (unsigned int)n;
    const float m = live && mask ? mask[(size_t)i * n + j] : 1.f;
    outA[localRow][channel] = live ? pa[r] * m * sigm(ga[r]) : 0.f;
    outB[localRow][channel] = live ? pb[r] * m * sigm(gb[r]) : 0.f;
  }
  __syncthreads();

  // A warp writes consecutive padded pair positions for a fixed channel,
  // matching triGateK<float>'s channel-major contraction operands exactly.
  const int pairLane = tid % kTileRows, channelGroup = tid / kTileRows;
  const size_t q = row0 + pairLane;
  if (q < plane) {
#pragma unroll
    for (int c = channelGroup; c < kTileChannels; c += kThreads / kTileRows) {
      const size_t destination = (size_t)(channel0 + c) * plane + q;
      a[destination] = outA[pairLane][c];
      b[destination] = outB[pairLane][c];
    }
  }
}

inline void require_fp32(int n) {
  if (PAIR16 || F32_TF32)
    throw std::invalid_argument("C03 triangle requires FP32 pair storage and TF32 disabled");
  if (n <= 0 || n > 46340)
    throw std::invalid_argument("C03 triangle requires 1 <= n <= 46340");
}

// Direct front-end hook: normalized[n*n,128], projection/gate[128,256], optional
// mask[n*n], a/b[128,np*np], np=ceil(n/8)*8. Pointers must be distinct, contiguous
// CUDA FP32 arrays; weights must be 8-byte aligned. All work uses native STREAM.
// This function honors the passed mask directly; the full run() follows the
// baseline MASK_ALL_ONES policy before calling it. No allocation or host sync.
inline void launch_projection_gate(const float* normalized, const float* projection,
                                   const float* gate, const float* mask,
                                   float* a, float* b, int n) {
  require_fp32(n);
  if (!normalized || !projection || !gate || !a || !b ||
      ((reinterpret_cast<uintptr_t>(projection) | reinterpret_cast<uintptr_t>(gate)) & 7))
    throw std::invalid_argument("C03 front end requires valid pointers and aligned weights");
  const int np = (n + 7) / 8 * 8;
  const size_t plane = (size_t)np * np;
  const unsigned int grid = (unsigned int)(((plane + kTileRows - 1) / kTileRows) * kChannelTiles);
  projectionGateF32<<<grid, kThreads, 0, STREAM>>>(normalized, projection, gate, mask, a, b, n, np);
}

// The upstream triangle<float>() keeps this contraction in a local lambda.
// These two alternatives reproduce that lambda's calls, operand order, padding,
// alpha, accumulation type and algorithm; there is no replacement contraction.
inline void contract_fp32(const float* a, const float* b, float* product,
                          int n, int np, bool outgoing, bool divide_by_length) {
  const size_t plane = (size_t)np * np;
  const float alpha = divide_by_length ? 1.f / n : 1.f, zero = 0.f;
  if (outgoing)
    CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_T, CUBLAS_OP_N, np, np, np, &alpha,
       b, CUDA_R_32F, np, plane, a, CUDA_R_32F, np, plane, &zero,
       product, CUDA_R_32F, np, plane, kChannels, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  else
    CB(cublasGemmStridedBatchedEx(H, CUBLAS_OP_N, CUBLAS_OP_T, np, np, np, &alpha,
       a, CUDA_R_32F, np, plane, b, CUDA_R_32F, np, plane, &zero,
       product, CUDA_R_32F, np, plane, kChannels, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

// prefix is e.g. "blocks.000.triangleMultiplicationOutgoing" (or Incoming).
// Only the unblocked C=H=128 FP32 path is an eligible intervention. The baseline
// option delegates unchanged; the candidate rejects unsupported memory/sharding
// paths explicitly instead of taking them silently or reimplementing them.
inline void run(float* pair, const float* mask, int n, const std::string& prefix,
                bool outgoing, bool divide_by_length, bool fused) {
  require_fp32(n);
  if (!pair) throw std::invalid_argument("C03 triangle requires a pair buffer");
  if (!fused) {
    triangle<float>(pair, mask, n, kChannels, prefix, outgoing, divide_by_length);
    return;
  }
  const size_t pairs = (size_t)n * n;
  if (TIGHT_STACK || mg::splitting(pair) || shortPair(pairs, kChannels))
    throw std::invalid_argument("C03 candidate supports the unblocked, unsharded triangle path only");
  if (MASK_ALL_ONES) mask = nullptr;
  const std::string inputScale = prefix + ".leftNormInputScale";
  const std::string inputOffset = prefix + ".leftNormInputOffset";
  const std::string centerScale = prefix + ".centerNormScale";
  const std::string centerOffset = prefix + ".centerNormOffset";
  const std::string projection = prefix + ".projection";
  const std::string gate = prefix + ".gate";
  const std::string output = prefix + ".outputProjection";
  const std::string gating = prefix + ".gatingLinear";
  if (lenW(inputScale) != kChannels || lenW(inputOffset) != kChannels ||
      lenW(centerScale) != kChannels || lenW(centerOffset) != kChannels ||
      lenW(projection) != (size_t)kChannels * kWeightColumns ||
      lenW(gate) != (size_t)kChannels * kWeightColumns ||
      lenW(output) != (size_t)kChannels * kChannels ||
      lenW(gating) != (size_t)kChannels * kChannels)
    throw std::invalid_argument("C03 triangle needs c_z=hidden=128: " + prefix);

  const int np = (n + 7) / 8 * 8;
  const size_t plane = (size_t)np * np;
  float* a = scratch<float>("tri.a", plane * kChannels);
  float* b = scratch<float>("tri.b", plane * kChannels);
  float* product = scratch<float>("tri.prod", plane * kChannels);
  float* normalized = scratch<float>("tri.norm", pairs * kChannels);
  const size_t inputRowsPer = std::max<size_t>(1, CHUNK / (4 * kChannels));
  for (size_t r0 = 0; r0 < pairs; r0 += inputRowsPer) {
    const size_t rows = std::min(inputRowsPer, pairs - r0);
    lnPairRows<float>(pair, r0, normalized + r0 * kChannels, rows, kChannels, inputScale, inputOffset);
  }
  // Fills live operands and their padding; baseline's padding memsets are not
  // needed. normalized remains resident and unchanged for the output gate.
  launch_projection_gate(normalized, W(projection), W(gate), mask, a, b, n);
  contract_fp32(a, b, product, n, np, outgoing, divide_by_length);

  // The pinned FP32 whole-form output sequence, using its existing helpers and
  // scratch names: center norm, output projection, gate projection, gated add.
  const size_t rowsPer = std::max<size_t>(1, CHUNK / kChannels);
  float* centered = scratch<float>("tri.centred", std::min(rowsPer, pairs) * kChannels);
  float* t1 = scratch<float>("tri.t1", std::min(rowsPer, pairs) * kChannels);
  float* t2 = scratch<float>("tri.t2", std::min(rowsPer, pairs) * kChannels);
  for (size_t r0 = 0; r0 < pairs; r0 += rowsPer) {
    const size_t rows = std::min(rowsPer, pairs - r0);
    if (fitsSmem((size_t)kChannels * 33 * 4)) {
      launchCenterNorm<float>(product, centered, r0, rows, kChannels, plane,
                              W(centerScale), W(centerOffset), n, np);
    } else {
      centerNormStreamK<float><<<(unsigned)((rows + 31) / 32), dim3(32, 8), 0, STREAM>>>(
        product, centered, r0, rows, kChannels, plane, W(centerScale), W(centerOffset), n, np);
    }
    linear<float, float>(centered, t1, rows, kChannels, kChannels, output);
    linear<float, float>(normalized + r0 * kChannels, t2, rows, kChannels, kChannels, gating);
    gatedAddK<float, float><<<blocks(rows * kChannels), 256, 0, STREAM>>>(
      pairRow(into(pair), r0, kChannels), t1, t2, rows * kChannels);
  }
}
}  // namespace c03triangle
