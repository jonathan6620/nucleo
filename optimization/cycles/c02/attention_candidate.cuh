// Cycle c02: FP32, four-lane query cooperation for 32-channel grid attention.
// Derived from flashGridF32<32> in colabfold-cuda/af3/src/flash.cuh,
// revision 65305ff4581d8ce48e159741ff84da24a31ff04d. The pinned file is unchanged.
//
// "THE BEER-WARE LICENSE" (Revision 42):
// Sergey Ovchinnikov <https://github.com/sokrypton> wrote this. As long as you
// retain this notice you can do whatever you want with this stuff. If we meet
// some day, and you think this stuff is worth it, you can buy me a beer in
// return.

#pragma once

#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstddef>
#include <limits>

namespace c02_attention {

inline constexpr int kHeadDimension = 32;
inline constexpr int kLanesPerQuery = 4;
inline constexpr int kQueriesPerBlock = 32;
inline constexpr int kKeysPerTile = 32;
inline constexpr int kThreadsPerBlock = kQueriesPerBlock * kLanesPerQuery;
inline constexpr int kComponentsPerLane = kHeadDimension / kLanesPerQuery;
inline constexpr unsigned kWarpMask = 0xffffffffu;
inline constexpr std::size_t kSharedBytes =
    (2 * kKeysPerTile * (kHeadDimension + 1) + kKeysPerTile) * sizeof(float);

static_assert(kThreadsPerBlock == 128);
static_assert(kThreadsPerBlock % 32 == 0);
static_assert(kHeadDimension % kLanesPerQuery == 0);
static_assert(32 % kLanesPerQuery == 0);
static_assert(kSharedBytes == 8576);

namespace detail {

// Every lane participates in every block barrier and shuffle, including spare
// query groups in the last block. No early return is permitted before the last
// shuffle. Only the four-lane leader owns its query's scalar softmax state.
static __global__ void __launch_bounds__(kThreadsPerBlock)
attention_f32_32_kernel(const float* __restrict__ qkvg,
                        const float* __restrict__ bias, int bias_stride,
                        const float* __restrict__ mask, float* __restrict__ out,
                        int n, int heads, std::size_t r0, bool tr, float scale) {
  __shared__ float keys[kKeysPerTile][kHeadDimension + 1];
  __shared__ float values[kKeysPerTile][kHeadDimension + 1];
  __shared__ float key_masks[kKeysPerTile];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % kLanesPerQuery;
  const int query = static_cast<int>(blockIdx.x) * kQueriesPerBlock +
                    tid / kLanesPerQuery;
  const bool live = query < n;
  const int head = static_cast<int>(blockIdx.y % heads);
  const std::size_t local_row = blockIdx.y / heads;
  const std::size_t global_row = r0 + local_row;
  const int width = heads * kHeadDimension;
  const int record_width = 4 * width;
  const float* base = qkvg + local_row * n * record_width + head * kHeadDimension;
  const float* bias_row =
      bias + (static_cast<std::size_t>(head) * n + (live ? query : 0)) * bias_stride;

  float q[kComponentsPerLane];
  float output[kComponentsPerLane];
#pragma unroll
  for (int component = 0; component < kComponentsPerLane; ++component) {
    const int channel = lane + component * kLanesPerQuery;
    q[component] = live ? base[static_cast<std::size_t>(query) * record_width + channel] * scale
                        : 0.f;
    output[component] = 0.f;
  }
  float maximum = -INFINITY;
  float denominator = 0.f;

  for (int first_key = 0; first_key < n; first_key += kKeysPerTile) {
    // Finish every read of the previous tile before overwriting shared memory.
    __syncthreads();
    for (int index = tid; index < kKeysPerTile * kHeadDimension;
         index += kThreadsPerBlock) {
      const int key_in_tile = index / kHeadDimension;
      const int channel = index % kHeadDimension;
      const int key = first_key + key_in_tile;
      keys[key_in_tile][channel] =
          key < n ? base[static_cast<std::size_t>(key) * record_width + width + channel]
                  : 0.f;
      values[key_in_tile][channel] =
          key < n ? base[static_cast<std::size_t>(key) * record_width + 2 * width + channel]
                  : 0.f;
    }
    if (tid < kKeysPerTile) {
      const int key = first_key + tid;
      float penalty = -INFINITY;
      if (key < n) {
        const std::size_t mask_index =
            tr ? static_cast<std::size_t>(key) * n + global_row : global_row * n + key;
        penalty = (!mask || mask[mask_index] > 0.f) ? 0.f : -1e9f;
      }
      key_masks[tid] = penalty;
    }
    __syncthreads();

    const int keys_here = n - first_key < kKeysPerTile ? n - first_key : kKeysPerTile;
    for (int key_in_tile = 0; key_in_tile < keys_here; ++key_in_tile) {
      float dot = 0.f;
#pragma unroll
      for (int component = 0; component < kComponentsPerLane; ++component) {
        const int channel = lane + component * kLanesPerQuery;
        dot += q[component] * keys[key_in_tile][channel];
      }
      // width=4 confines communication to each query. The leader obtains
      // (partial0 + partial2) + (partial1 + partial3), all in FP32. This is the
      // one arithmetic reassociation relative to the pinned serial 32-term dot.
      dot += __shfl_down_sync(kWarpMask, dot, 2, kLanesPerQuery);
      dot += __shfl_down_sync(kWarpMask, dot, 1, kLanesPerQuery);

      float correction = 0.f;
      float probability = 0.f;
      if (lane == 0) {
        const float score = dot + bias_row[first_key + key_in_tile] + key_masks[key_in_tile];
        const float new_maximum = fmaxf(maximum, score);
        correction = expf(maximum - new_maximum);
        probability = expf(score - new_maximum);
        denominator = denominator * correction + probability;
        maximum = new_maximum;
      }
      correction = __shfl_sync(kWarpMask, correction, 0, kLanesPerQuery);
      probability = __shfl_sync(kWarpMask, probability, 0, kLanesPerQuery);
#pragma unroll
      for (int component = 0; component < kComponentsPerLane; ++component) {
        const int channel = lane + component * kLanesPerQuery;
        output[component] =
            output[component] * correction + probability * values[key_in_tile][channel];
      }
    }
  }

  // Keep spare query groups active for this last full-mask shuffle as well.
  denominator = __shfl_sync(kWarpMask, denominator, 0, kLanesPerQuery);
  if (live) {
    const float* gate = base + static_cast<std::size_t>(query) * record_width + 3 * width;
    float* destination =
        out + (local_row * n + query) * width + head * kHeadDimension;
#pragma unroll
    for (int component = 0; component < kComponentsPerLane; ++component) {
      const int channel = lane + component * kLanesPerQuery;
      destination[channel] =
          output[component] / denominator * (1.f / (1.f + expf(-gate[channel])));
    }
  }
}

}  // namespace detail

// Enqueue one 32-channel FP32 attention operation on the supplied CUDA stream.
// No allocation, attribute setup, synchronization, precision setting, or hidden
// fallback. The caller checks the returned launch status and completion errors.
// qkvg: [rows, n, 4 * heads * 32], roles Q/K/V/gate; out: [rows, n, heads * 32].
// bias: [heads, n, bias_stride], already laid out by upstream biasLayoutK with
// its existing tr && swapBias choice. Do not transpose it again in this kernel.
// mask: optional global [n,n], tested with >0 and the original finite -1e9
// penalty; tr selects mask[j, r0+row] instead of mask[r0+row, j]. An all-masked
// row intentionally retains the pinned kernel's finite-penalty behavior.
// Input/output regions must be disjoint, resident FP32 allocations of sufficient
// extent, on the current CUDA device; retain them through stream completion.
inline cudaError_t launch_f32_32(const float* qkvg, const float* bias, int bias_stride,
                                const float* mask, float* out, int n, int heads,
                                std::size_t r0, std::size_t rows, bool tr, float scale,
                                cudaStream_t stream) {
  if (n <= 0 || n > INT_MAX - kQueriesPerBlock || heads <= 0 ||
      heads > INT_MAX / (4 * kHeadDimension) || bias_stride < n ||
      r0 > static_cast<std::size_t>(n) || rows > static_cast<std::size_t>(n) - r0 ||
      !std::isfinite(scale)) {
    return cudaErrorInvalidValue;
  }
  if (rows == 0) return cudaSuccess;
  if (!qkvg || !bias || !out) return cudaErrorInvalidValue;
  // CUDA's portable y-grid bound; divide before multiplying to avoid overflow.
  if (rows > 65535u / static_cast<std::size_t>(heads)) {
    return cudaErrorInvalidConfiguration;
  }
  const std::size_t max_elements = std::numeric_limits<std::size_t>::max() / sizeof(float);
  const std::size_t record_width = static_cast<std::size_t>(heads) * 4 * kHeadDimension;
  const std::size_t count = static_cast<std::size_t>(n);
  if (count > max_elements / count || count > max_elements / record_width ||
      rows > max_elements / (count * record_width) ||
      static_cast<std::size_t>(heads) >
          max_elements / count / static_cast<std::size_t>(bias_stride)) {
    return cudaErrorInvalidValue;
  }
  const dim3 grid(static_cast<unsigned>((n + kQueriesPerBlock - 1) / kQueriesPerBlock),
                  static_cast<unsigned>(rows * heads));
  detail::attention_f32_32_kernel<<<grid, kThreadsPerBlock, 0, stream>>>(
      qkvg, bias, bias_stride, mask, out, n, heads, r0, tr, scale);
  return cudaPeekAtLastError();
}

}  // namespace c02_attention
