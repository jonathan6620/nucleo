// Included immediately after common.cuh in the isolated flash.cuh overlay.
// All preparation is explicit and outside warmup/timing/capture. The process
// owns one native stack; its DSO retains this handle and named scratch until
// process teardown. No destructor or cleanup runs inside the measured path.
#pragma once

#include "attention_candidate.cuh"
#include <stdexcept>

namespace c04_adapter {

inline bool enabled = false;
inline bool ready = false;
inline cublasHandle_t handle = nullptr;
inline cudaStream_t prepared_stream = nullptr;
inline float* library_workspace = nullptr;
inline float* data_workspace = nullptr;
inline size_t data_floats = 0;
// These names belong to no upstream scratch family. scratchNamed is mandatory:
// the buffers stay live across upstream triangle/grid/transition families.
inline const std::string library_name = "c04_attention.library";
inline const std::string data_name = "c04_attention.data";
inline constexpr size_t library_bytes = c04_attention::kRecommendedBlasWorkspaceBytes;

inline bool resources_present() {
  const auto library = SCRATCH.find(library_name);
  const auto data = SCRATCH.find(data_name);
  return ready && handle && library != SCRATCH.end() && data != SCRATCH.end() &&
         library->second.first == library_workspace && library->second.second >= library_bytes &&
         data->second.first == data_workspace && data->second.second >= data_floats * sizeof(float);
}

// The C ABI checks device, capture state and the legacy stream before calling.
inline cudaError_t prepare(int n, int heads, size_t rows, cudaStream_t stream,
                           cublasStatus_t* blas_status) {
  if (blas_status) *blas_status = CUBLAS_STATUS_SUCCESS;
  const size_t requested = c04_attention::workspace_floats(n, heads, rows);
  if (!requested || stream != cudaStreamLegacy || STREAM != stream) return cudaErrorInvalidValue;
  ready = false;
  enabled = false;
  const size_t capacity = std::max({
      requested,
      c04_attention::workspace_floats(128, 4, 128),
      c04_attention::workspace_floats(256, 4, 256),
      c04_attention::workspace_floats(257, 3, 96)});
  library_workspace = scratchNamed<float>(library_name, library_bytes / sizeof(float), false);
  if (!library_workspace) return cudaErrorMemoryAllocation;
  data_workspace = scratchNamed<float>(data_name, capacity, false);
  if (!data_workspace) return cudaErrorMemoryAllocation;
  data_floats = capacity;
  if (!handle) {
    const cublasStatus_t status = cublasCreate(&handle);
    if (status != CUBLAS_STATUS_SUCCESS) {
      if (blas_status) *blas_status = status;
      return cudaErrorUnknown;
    }
  }
  const cublasStatus_t status = c04_attention::configure_handle(
      handle, stream, library_workspace, library_bytes);
  if (status != CUBLAS_STATUS_SUCCESS) {
    if (blas_status) *blas_status = status;
    return cudaErrorUnknown;
  }
  prepared_stream = stream;
  ready = true;
  return cudaSuccess;
}

// No scratch allocation/lookup through scratchNamed, handle mutation, or cleanup
// occurs here. map::find validates retained storage without inserting an entry.
inline cudaError_t launch(const float* qkvg, const float* bias, int stride,
                          const float* mask, float* out, int n, int heads,
                          size_t r0, size_t rows, bool tr, float scale,
                          cudaStream_t stream, cublasStatus_t* blas_status = nullptr) {
  if (blas_status) *blas_status = CUBLAS_STATUS_SUCCESS;
  if (stream != cudaStreamLegacy || stream != prepared_stream || !resources_present()) {
    return cudaErrorInvalidResourceHandle;
  }
  return c04_attention::launch_f32_32(qkvg, bias, stride, mask, out, n, heads,
      r0, rows, tr, scale, stream, handle, data_workspace, data_floats, blas_status);
}

inline void run(const float* qkvg, const float* bias, int stride, const float* mask,
                float* out, int n, int heads, size_t r0, size_t rows, bool tr,
                float scale, cudaStream_t stream) {
  cublasStatus_t blas_status = CUBLAS_STATUS_SUCCESS;
  const cudaError_t status = launch(qkvg, bias, stride, mask, out, n, heads,
                                    r0, rows, tr, scale, stream, &blas_status);
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("C04 attention: ") + cudaGetErrorString(status) +
                             "; cuBLAS status " + std::to_string(static_cast<int>(blas_status)));
  }
}

}  // namespace c04_adapter
