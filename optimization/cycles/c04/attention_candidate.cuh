// Cycle c04: bounded-workspace, strict-FP32 SGEMM grid attention.
// Layout, mask and gate contract derived from flashGridF32<32> in
// colabfold-cuda/af3/src/flash.cuh, revision
// 65305ff4581d8ce48e159741ff84da24a31ff04d. Pinned sources are unchanged.
//
// "THE BEER-WARE LICENSE" (Revision 42):
// Sergey Ovchinnikov <https://github.com/sokrypton> wrote this. As long as you
// retain this notice you can do whatever you want with this stuff. If we meet
// some day, and you think this stuff is worth it, you can buy me a beer in
// return.

#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace c04_attention {

inline constexpr int kHeadDimension = 32;
inline constexpr int kThreads = 256;
inline constexpr unsigned kWarpMask = 0xffffffffu;
inline constexpr std::size_t kScoreBytes = 64u * 1024u * 1024u;
inline constexpr std::size_t kWorkspaceBytes = 128u * 1024u * 1024u;
inline constexpr std::size_t kRecommendedBlasWorkspaceBytes = 4u * 1024u * 1024u;
// One complete n*n score matrix must fit. This bounds this candidate's scope,
// rather than silently allocating a larger slab or changing the algorithm.
inline constexpr int kMaxTokens = 4096;

static_assert(kThreads == 256 && kThreads % 32 == 0);
static_assert(sizeof(float) == 4);

namespace detail {

inline bool valid_dimensions(int n, int heads, std::size_t rows) {
  return n > 0 && n <= kMaxTokens && heads > 0 &&
         heads <= INT_MAX / (4 * kHeadDimension) &&
         rows <= static_cast<std::size_t>(n) &&
         rows <= static_cast<std::size_t>(INT_MAX) / static_cast<std::size_t>(heads);
}

inline std::size_t batch_capacity(int n, int heads, std::size_t rows) {
  const std::size_t total = rows * static_cast<std::size_t>(heads);
  const std::size_t count = static_cast<std::size_t>(n);
  const std::size_t score_limit = kScoreBytes / sizeof(float) / (count * count);
  const std::size_t workspace_limit = kWorkspaceBytes / sizeof(float) /
                                      (count * (count + 4 * kHeadDimension + 1));
  const std::size_t limit = score_limit < workspace_limit ? score_limit : workspace_limit;
  return total < limit ? total : limit;
}

inline cudaError_t blas_error(cublasStatus_t status, cublasStatus_t* reported) {
  if (reported) *reported = status;
  switch (status) {
    case CUBLAS_STATUS_SUCCESS: return cudaSuccess;
    case CUBLAS_STATUS_NOT_INITIALIZED: return cudaErrorInitializationError;
    case CUBLAS_STATUS_ALLOC_FAILED: return cudaErrorMemoryAllocation;
    case CUBLAS_STATUS_INVALID_VALUE: return cudaErrorInvalidValue;
    case CUBLAS_STATUS_ARCH_MISMATCH:
    case CUBLAS_STATUS_NOT_SUPPORTED: return cudaErrorNotSupported;
    case CUBLAS_STATUS_EXECUTION_FAILED: return cudaErrorLaunchFailure;
    default: return cudaErrorUnknown;
  }
}

// Pack [outer row, head, position, channel] batches. Scaling Q here preserves
// the baseline's FP32 multiplication BEFORE the dot product (GEMM alpha=1).
static __global__ void pack_qkv_kernel(const float* __restrict__ qkvg,
                                       float* __restrict__ q, float* __restrict__ k,
                                       float* __restrict__ v, int n, int heads,
                                       std::size_t first_batch, std::size_t elements,
                                       float scale) {
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) return;
  const std::size_t position_channel = index % (static_cast<std::size_t>(n) * kHeadDimension);
  const std::size_t batch = first_batch + index / (static_cast<std::size_t>(n) * kHeadDimension);
  const std::size_t row = batch / heads;
  const int head = static_cast<int>(batch % heads);
  const std::size_t position = position_channel / kHeadDimension;
  const int channel = static_cast<int>(position_channel % kHeadDimension);
  const std::size_t width = static_cast<std::size_t>(heads) * kHeadDimension;
  const std::size_t source = (row * n + position) * (4 * width) + head * kHeadDimension + channel;
  q[index] = qkvg[source] * scale;
  k[index] = qkvg[source + width];
  v[index] = qkvg[source + 2 * width];
}

// Each complete warp owns one query, including lanes beyond n. XOR all-reduce
// leaves the same maximum/sum in all lanes without shared-memory barriers.
template <bool Maximum>
__device__ __forceinline__ float warp_reduce(float value) {
#pragma unroll
  for (int offset = 16; offset; offset >>= 1) {
    const float other = __shfl_xor_sync(kWarpMask, value, offset);
    if constexpr (Maximum) value = fmaxf(value, other);
    else value += other;
  }
  return value;
}

// Eight independent query warps per block. Replace scores with exp(score-row_max),
// save the FP32 denominator, and normalize after P*V, as in the baseline.
// The global maximum / tree sum replace the baseline's serial online recurrence.
static __global__ void softmax_kernel(float* __restrict__ scores,
                                      float* __restrict__ denominators,
                                      const float* __restrict__ bias, int bias_stride,
                                      const float* __restrict__ mask, int n, int heads,
                                      std::size_t first_batch, std::size_t query_rows,
                                      std::size_t r0, bool tr) {
  const int lane = threadIdx.x & 31;
  const std::size_t query_row = static_cast<std::size_t>(blockIdx.x) * (kThreads / 32) +
                                (threadIdx.x >> 5);
  // Entire spare warps return together, before any full-mask shuffle.
  if (query_row >= query_rows) return;
  const int query = static_cast<int>(query_row % n);
  const std::size_t batch = first_batch + query_row / n;
  const std::size_t global_row = r0 + batch / heads;
  const int head = static_cast<int>(batch % heads);
  float* row = scores + query_row * n;
  const float* bias_row = bias + (static_cast<std::size_t>(head) * n + query) * bias_stride;
  float maximum = -INFINITY;
  for (int key = lane; key < n; key += 32) {
    const std::size_t mi = tr ? static_cast<std::size_t>(key) * n + global_row
                              : global_row * n + key;
    const float penalty = (!mask || mask[mi] > 0.f) ? 0.f : -1e9f;
    const float score = row[key] + bias_row[key] + penalty;
    row[key] = score;
    maximum = fmaxf(maximum, score);
  }
  maximum = warp_reduce<true>(maximum);
  float sum = 0.f;
  for (int key = lane; key < n; key += 32) {
    const float probability = expf(row[key] - maximum);
    row[key] = probability;
    sum += probability;
  }
  // Each lane rereads only its own score writes; no inter-lane memory dependency.
  sum = warp_reduce<false>(sum);
  if (lane == 0) denominators[query_row] = sum;
}

static __global__ void gate_scatter_kernel(const float* __restrict__ qkvg,
                                           const float* __restrict__ product,
                                           const float* __restrict__ denominators,
                                           float* __restrict__ out, int n, int heads,
                                           std::size_t first_batch, std::size_t elements) {
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) return;
  const std::size_t position_channel = index % (static_cast<std::size_t>(n) * kHeadDimension);
  const std::size_t batch = first_batch + index / (static_cast<std::size_t>(n) * kHeadDimension);
  const std::size_t row = batch / heads;
  const int head = static_cast<int>(batch % heads);
  const std::size_t position = position_channel / kHeadDimension;
  const int channel = static_cast<int>(position_channel % kHeadDimension);
  const std::size_t width = static_cast<std::size_t>(heads) * kHeadDimension;
  const std::size_t base = (row * n + position) * (4 * width) + head * kHeadDimension + channel;
  const float gate = 1.f / (1.f + expf(-qkvg[base + 3 * width]));
  out[(row * n + position) * width + head * kHeadDimension + channel] =
      product[index] / denominators[index / kHeadDimension] * gate;
}

}  // namespace detail

// Pure host sizing; returns zero for invalid dimensions or zero rows. Work is
// partitioned into row/head batches, including partial groups at chunk edges.
// Layout: scores, packed Q/K/V, packed product, per-query denominators.
inline std::size_t workspace_floats(int n, int heads, std::size_t rows) {
  if (!detail::valid_dimensions(n, heads, rows) || rows == 0) return 0;
  const std::size_t count = static_cast<std::size_t>(n);
  return detail::batch_capacity(n, heads, rows) * count *
         (count + 4 * kHeadDimension + 1);
}

// SETUP ONLY: the caller creates/destroys this dedicated handle and allocates
// its library workspace outside warmup/capture/timing. A non-null, 256-byte
// aligned library workspace is required. Call again after every stream change:
// cublasSetStream resets the workspace, so cublasSetWorkspace must follow it.
// Do not share this handle with baseline operations, another thread or stream.
inline cublasStatus_t configure_handle(cublasHandle_t handle, cudaStream_t stream,
                                       void* library_workspace, std::size_t bytes) {
  if (!handle || !library_workspace || bytes == 0 ||
      reinterpret_cast<std::uintptr_t>(library_workspace) % 256 != 0) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  cublasStatus_t status = cublasSetStream(handle, stream);
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  status = cublasSetWorkspace(handle, library_workspace, bytes);
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  status = cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST);
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  status = cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH);
  if (status != CUBLAS_STATUS_SUCCESS) return status;
  return cublasSetAtomicsMode(handle, CUBLAS_ATOMICS_NOT_ALLOWED);
}

// Asynchronous submission after caller-owned resources and ALL full/tail batch
// shapes are warmed. This wrapper issues no allocation, fallback or handle mutation;
// the caller still audits the actual library/runtime's residency behavior.
// Input layout and mask/bias semantics are identical to c02's interface; append
// the configured dedicated handle and stable attention workspace. out must not
// alias qkvg/bias/mask/workspace, and the two workspaces must be disjoint.
// The optional status preserves a cuBLAS failure alongside the CUDA return code.
inline cudaError_t launch_f32_32(const float* qkvg, const float* bias, int bias_stride,
                                const float* mask, float* out, int n, int heads,
                                std::size_t r0, std::size_t rows, bool tr, float scale,
                                cudaStream_t stream, cublasHandle_t handle,
                                float* workspace, std::size_t supplied_floats,
                                cublasStatus_t* blas_status = nullptr) {
  if (blas_status) *blas_status = CUBLAS_STATUS_SUCCESS;
  if (!detail::valid_dimensions(n, heads, rows) || bias_stride < n ||
      r0 > static_cast<std::size_t>(n) || rows > static_cast<std::size_t>(n) - r0 ||
      !std::isfinite(scale)) return cudaErrorInvalidValue;
  if (rows == 0) return cudaSuccess;
  const std::size_t required = workspace_floats(n, heads, rows);
  if (!qkvg || !bias || !out || !handle || !workspace || supplied_floats < required ||
      reinterpret_cast<std::uintptr_t>(workspace) % alignof(float) != 0) return cudaErrorInvalidValue;
  const std::size_t count = static_cast<std::size_t>(n);
  const std::size_t max_elements = std::numeric_limits<std::size_t>::max() / sizeof(float);
  const std::size_t width = static_cast<std::size_t>(heads) * kHeadDimension;
  if (rows > max_elements / count / (4 * width) ||
      static_cast<std::size_t>(heads) > max_elements / count / static_cast<std::size_t>(bias_stride)) {
    return cudaErrorInvalidValue;
  }
  cudaStream_t bound_stream = nullptr;
  cublasPointerMode_t pointer_mode;
  cublasMath_t math_mode;
  cublasStatus_t status = cublasGetStream(handle, &bound_stream);
  if (status != CUBLAS_STATUS_SUCCESS) return detail::blas_error(status, blas_status);
  status = cublasGetPointerMode(handle, &pointer_mode);
  if (status != CUBLAS_STATUS_SUCCESS) return detail::blas_error(status, blas_status);
  status = cublasGetMathMode(handle, &math_mode);
  if (status != CUBLAS_STATUS_SUCCESS) return detail::blas_error(status, blas_status);
  if (bound_stream != stream || pointer_mode != CUBLAS_POINTER_MODE_HOST || math_mode != CUBLAS_PEDANTIC_MATH) {
    return cudaErrorInvalidResourceHandle;
  }

  const std::size_t capacity = detail::batch_capacity(n, heads, rows);
  const std::size_t plane = count * count;
  const std::size_t vector = count * kHeadDimension;
  float* scores = workspace;
  float* q = scores + capacity * plane;
  float* k = q + capacity * vector;
  float* v = k + capacity * vector;
  float* product = v + capacity * vector;
  float* denominators = product + capacity * vector;
  const std::size_t batches = rows * static_cast<std::size_t>(heads);
  const float one = 1.f, zero = 0.f;
  for (std::size_t first = 0; first < batches; first += capacity) {
    const std::size_t here = batches - first < capacity ? batches - first : capacity;
    const std::size_t elements = here * vector;
    const unsigned blocks = static_cast<unsigned>((elements + kThreads - 1) / kThreads);
    detail::pack_qkv_kernel<<<blocks, kThreads, 0, stream>>>(qkvg, q, k, v, n, heads, first, elements, scale);
    cudaError_t error = cudaPeekAtLastError();
    if (error != cudaSuccess) return error;
    // Column-major C = K^T * Q is the row-major score[query,key] buffer.
    status = cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, n, n, kHeadDimension, &one,
        k, CUDA_R_32F, kHeadDimension, static_cast<long long>(vector),
        q, CUDA_R_32F, kHeadDimension, static_cast<long long>(vector), &zero,
        scores, CUDA_R_32F, n, static_cast<long long>(plane), static_cast<int>(here),
        CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT);
    if (status != CUBLAS_STATUS_SUCCESS) return detail::blas_error(status, blas_status);
    const std::size_t query_rows = here * count;
    const unsigned softmax_blocks = static_cast<unsigned>((query_rows + kThreads / 32 - 1) / (kThreads / 32));
    detail::softmax_kernel<<<softmax_blocks, kThreads, 0, stream>>>(
        scores, denominators, bias, bias_stride, mask, n, heads, first, query_rows, r0, tr);
    error = cudaPeekAtLastError();
    if (error != cudaSuccess) return error;
    // Column-major O = V * P is row-major product[query,channel]. All operands,
    // accumulators, outputs and coefficients are FP32; no FAST_* compute mode.
    status = cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, kHeadDimension, n, n, &one,
        v, CUDA_R_32F, kHeadDimension, static_cast<long long>(vector),
        scores, CUDA_R_32F, n, static_cast<long long>(plane), &zero,
        product, CUDA_R_32F, kHeadDimension, static_cast<long long>(vector), static_cast<int>(here),
        CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT);
    if (status != CUBLAS_STATUS_SUCCESS) return detail::blas_error(status, blas_status);
    detail::gate_scatter_kernel<<<blocks, kThreads, 0, stream>>>(
        qkvg, product, denominators, out, n, heads, first, elements);
    error = cudaPeekAtLastError();
    if (error != cudaSuccess) return error;
  }
  return cudaSuccess;
}

}  // namespace c04_attention
