// C02 candidate: strict-FP32 pair-transition widening with a SwiGLU epilogue.
// This file adds one isolated kernel; the pinned upstream headers are unchanged.
#pragma once
#include "pairtrack.cuh"
#include <limits>
#include <stdexcept>

namespace c02transition {
inline constexpr int kChannels = 128;
inline constexpr int kHidden = 512;
inline constexpr int kWeightStride = 2 * kHidden;
inline constexpr int kThreads = 256;
inline constexpr int kThreadColumns = 16;
inline constexpr int kRowsPerThread = 4;
inline constexpr int kColumnsPerThread = 4;
inline constexpr int kTileRows = (kThreads / kThreadColumns) * kRowsPerThread;
inline constexpr int kTileColumns = kThreadColumns * kColumnsPerThread;
inline constexpr int kTileDepth = 16;
inline constexpr int kColumnTiles = kHidden / kTileColumns;
static_assert(kChannels % kTileDepth == 0 && kHidden % kTileColumns == 0);

// X: [rows,128]; W: [128,1024], row-major [a512 | b512]; Y: [rows,512].
// Each CTA computes both projections for a 64-row, 64-hidden-channel tile.
// Every thread retains 16 a and 16 b accumulators in FP32, then writes only
// a * sigmoid(a) * b. There is no global [rows,1024] widening tensor.
// Shared X is padded to avoid aligned-row bank aliases; weight-column loads
// are contiguous across each 16-thread group and broadcast across its rows.
__global__ void __launch_bounds__(kThreads, 2)
upSwiGLUF32(const float* __restrict__ x, const float* __restrict__ w,
            float* __restrict__ gated, size_t rows) {
  __shared__ float xs[kTileRows][kTileDepth + 1];
  __shared__ float as[kTileDepth][kTileColumns];
  __shared__ float bs[kTileDepth][kTileColumns];

  const int tid = (int)threadIdx.x;
  const int threadRow = tid / kThreadColumns;
  const int threadColumn = tid % kThreadColumns;
  const size_t row0 = (size_t)(blockIdx.x / kColumnTiles) * kTileRows;
  const int column0 = (int)(blockIdx.x % kColumnTiles) * kTileColumns;
  float accumA[kRowsPerThread][kColumnsPerThread] = {};
  float accumB[kRowsPerThread][kColumnsPerThread] = {};

  for (int k0 = 0; k0 < kChannels; k0 += kTileDepth) {
    for (int t = tid; t < kTileRows * kTileDepth; t += kThreads) {
      const int localRow = t / kTileDepth, k = t % kTileDepth;
      const size_t row = row0 + localRow;
      xs[localRow][k] = row < rows ? x[row * kChannels + k0 + k] : 0.f;
    }
    for (int t = tid; t < kTileDepth * kTileColumns; t += kThreads) {
      const int k = t / kTileColumns, column = t % kTileColumns;
      const size_t weight = (size_t)(k0 + k) * kWeightStride + column0 + column;
      as[k][column] = w[weight];
      bs[k][column] = w[weight + kHidden];
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < kTileDepth; ++k) {
      float weightA[kColumnsPerThread], weightB[kColumnsPerThread];
#pragma unroll
      for (int j = 0; j < kColumnsPerThread; ++j) {
        const int column = threadColumn + j * kThreadColumns;
        weightA[j] = as[k][column];
        weightB[j] = bs[k][column];
      }
#pragma unroll
      for (int i = 0; i < kRowsPerThread; ++i) {
        const float value = xs[threadRow * kRowsPerThread + i][k];
#pragma unroll
        for (int j = 0; j < kColumnsPerThread; ++j) {
          // Explicit scalar FP32 FMA: no WMMA/MMA, TF32, FP16, or BF16.
          accumA[i][j] = __fmaf_rn(value, weightA[j], accumA[i][j]);
          accumB[i][j] = __fmaf_rn(value, weightB[j], accumB[i][j]);
        }
      }
    }
    // Every thread participates, including threads on a partial final row tile.
    // No tile may overwrite shared inputs until all consumers finish.
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < kRowsPerThread; ++i) {
    const size_t row = row0 + threadRow * kRowsPerThread + i;
    if (row < rows) {
#pragma unroll
      for (int j = 0; j < kColumnsPerThread; ++j) {
        const int column = column0 + threadColumn + j * kThreadColumns;
        const float a = accumA[i][j];
        // The pinned FP32 swigluK uses this same sigm() and multiply order.
        gated[row * kHidden + column] = a * sigm(a) * accumB[i][j];
      }
    }
  }
}

inline void require_fp32() {
  if (PAIR16 || F32_TF32)
    throw std::invalid_argument("C02 transition requires FP32 pair storage and TF32 disabled");
}

// Direct hook for isolated equivalence/timing against linear<float,float>()
// followed by swiglu<float>(). Inputs and output must be distinct, contiguous
// FP32 CUDA arrays on the current device, already ordered on the native STREAM.
// rows=0 is a no-op. This launcher does not allocate or synchronize.
inline void launch_up_swiglu(const float* normalized, const float* w1,
                             float* gated, size_t rows) {
  require_fp32();
  if (!rows) return;
  if (!normalized || !w1 || !gated || rows > (size_t)std::numeric_limits<int>::max())
    throw std::invalid_argument("C02 widening requires valid pointers and rows <= INT_MAX");
  const size_t rowTiles = (rows + kTileRows - 1) / kTileRows;
  const unsigned int grid = (unsigned int)(rowTiles * kColumnTiles);
  upSwiGLUF32<<<grid, kThreads, 0, STREAM>>>(normalized, w1, gated, rows);
}

// Pair transition only: prefix is e.g. "blocks.000.pairTransition". The
// baseline choice dispatches the unchanged upstream transition<float>(). The
// candidate preserves upstream LN, exact exported W1/W2, and the W2 GEMM's
// residual beta=1; only widening + SwiGLU changes. No parameter repacking.
inline void run(float* pair, size_t rows, const std::string& prefix, bool fused) {
  require_fp32();
  if (!rows) return;
  if (!pair || rows > (size_t)std::numeric_limits<int>::max())
    throw std::invalid_argument("C02 pair transition requires a valid pointer and rows <= INT_MAX");
  if (!fused) {
    transition<float>(pair, rows, kChannels, 4, prefix);
    return;
  }
  const std::string normScale = prefix + ".inputLayerNormScale";
  const std::string normOffset = prefix + ".inputLayerNormOffset";
  const std::string widening = prefix + ".transition1";
  const std::string output = prefix + ".transition2";
  if (lenW(normScale) != kChannels || lenW(normOffset) != kChannels ||
      lenW(widening) != (size_t)kChannels * kWeightStride ||
      lenW(output) != (size_t)kHidden * kChannels)
    throw std::invalid_argument("C02 transition needs c_z=128 and hidden width 512: " + prefix);

  // 65,536 rows: exactly the baseline chunk at the C02 N=128/256 shapes.
  // Larger row counts remain chunked here; no new whole-tensor memory policy.
  const size_t rowsPer = std::min(rows, std::max<size_t>(1, CHUNK / kWeightStride));
  // Share the baseline's scratch names, so both variants can warm in one DSO
  // without creating another pair of resident input/output activation buffers.
  float* normalized = scratch<float>("tr.x", rowsPer * kChannels);
  float* gated = scratch<float>("tr.gated", rowsPer * kHidden);
  const float* w1 = W(widening);
  for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
    const size_t count = std::min(rowsPer, rows - r0);
    lnPairRows<float>(pair, r0, normalized, count, kChannels, normScale, normOffset);
    launch_up_swiglu(normalized, w1, gated, count);
    linearIntoPairRows<float>(gated, into(pair), r0, count, kHidden, kChannels, output, "tr.x");
  }
}
}  // namespace c02transition
