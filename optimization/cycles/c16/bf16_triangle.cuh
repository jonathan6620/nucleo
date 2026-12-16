// C16 prototype. Included only after the immutable C01 + C05 translation unit.
// No upstream header, half kernel, global BLAS handle, or baseline ABI is changed.
#pragma once

#include <array>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

namespace c16_triangle {

constexpr int kChannels = 128;
constexpr int kMinTokens = 101;  // CuEq's <=100 eager fallback is a different path.
constexpr int kMaxTokens = 257;
constexpr int kMaxChunkRows = 4096;
constexpr size_t kLibraryBytes = 4u << 20;
constexpr size_t kStatsCount = 16;
using Bf16 = __nv_bfloat16;

inline void cudaCheck(cudaError_t status, const char* operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("C16 ") + operation + ": " + cudaGetErrorString(status));
}
inline void blasCheck(cublasStatus_t status, const char* operation) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string("C16 ") + operation + ": cuBLAS " +
                             std::to_string(static_cast<int>(status)));
}

struct Weights {
  const float* input_scale = nullptr;
  const float* input_bias = nullptr;
  const float* output_scale = nullptr;
  const float* output_bias = nullptr;
  const Bf16* projection = nullptr;
  const Bf16* gate = nullptr;
  const Bf16* output_projection = nullptr;
  const Bf16* output_gate = nullptr;
  std::array<bool, kMaxTokens + 1> seen{};
};
struct Resource {
  std::string name;
  void* pointer = nullptr;
  size_t bytes = 0;
};
struct State {
  bool ready = false;
  bool forget_hook = false;
  int max_n = 0;
  int chunk_rows = 0;
  int device = -1;
  cudaStream_t stream = nullptr;
  cublasHandle_t handle = nullptr;
  std::vector<Weights> weights;  // [2 * block + incoming]
  std::array<Resource, 8> resources{{
      {"c16_triangle.input"}, {"c16_triangle.a"}, {"c16_triangle.b"},
      {"c16_triangle.product"}, {"c16_triangle.chunk_norm"},
      {"c16_triangle.projection"}, {"c16_triangle.gate"}, {"c16_triangle.library"}}};
  uint64_t prepare_calls = 0;
  uint64_t mirror_allocations = 0;
  uint64_t mirror_generation_delta = 0;
  uint64_t mirror_bytes = 0;
  uint64_t run_calls = 0;
  uint64_t unique_shape_runs = 0;
  uint64_t invalidations = 0;
  uint64_t releases_at_prepare = 0;
};
inline State state;

inline bool resourcesPresent() {
  if (!state.ready || !state.handle || state.weights.size() != stackBlocks.size() * 2 ||
      SCRATCH_RELEASES != state.releases_at_prepare) return false;
  for (const Resource& resource : state.resources) {
    const auto found = SCRATCH.find(resource.name);
    if (!resource.pointer || found == SCRATCH.end() ||
        found->second.first != resource.pointer || found->second.second < resource.bytes) return false;
  }
  return true;
}
inline size_t scratchBytes() {
  size_t bytes = 0;
  for (const Resource& resource : state.resources) bytes += resource.bytes;
  return bytes;
}
inline uint64_t pointerToken() {
  uint64_t token = 14695981039346656037ull;
  const auto add = [&token](const void* pointer) {
    token ^= static_cast<uint64_t>(reinterpret_cast<uintptr_t>(pointer));
    token *= 1099511628211ull;
  };
  for (const Resource& resource : state.resources) add(resource.pointer);
  for (const Weights& w : state.weights) {
    add(w.input_scale); add(w.input_bias); add(w.output_scale); add(w.output_bias);
    add(w.projection); add(w.gate); add(w.output_projection); add(w.output_gate);
  }
  return token;
}

template <class T>
inline T* reserve(size_t slot, size_t elements) {
  Resource& resource = state.resources.at(slot);
  T* pointer = scratchNamed<T>(resource.name, elements, false);
  if (!pointer) throw std::runtime_error("C16 scratch allocation failed: " + resource.name);
  resource.pointer = pointer;
  resource.bytes = elements * sizeof(T);
  return pointer;
}

// This is called only during explicit preparation. W(k) is a resident view of
// an original model entry, so Wbf's MEM_GEN delta is exactly 0 (cached) or 1
// (one BF16 pool allocation). No concatenated or derived FP32 keys are accepted.
inline const Bf16* bindMirror(const std::string& key, size_t elements) {
  if (!M.has(key) || lenW(key) != elements || CONCAT.count(key))
    throw std::runtime_error("C16 expected an original, complete matrix: " + key);
  (void)W(key);
  const uint64_t before = MEM_GEN;
  const Bf16* pointer = Wbf(key);
  const uint64_t delta = MEM_GEN - before;
  state.mirror_generation_delta += delta;
  if (delta > 1) throw std::runtime_error("C16 unexpected allocation path during Wbf binding");
  state.mirror_allocations += delta;
  state.mirror_bytes += elements * sizeof(Bf16);
  return pointer;
}
inline const float* bindAffine(const std::string& key) {
  if (!M.has(key) || lenW(key) != kChannels)
    throw std::runtime_error("C16 invalid FP32 affine: " + key);
  return W(key);
}
inline Weights bindWeights(const std::string& prefix) {
  Weights w;
  w.input_scale = bindAffine(prefix + ".leftNormInputScale");
  w.input_bias = bindAffine(prefix + ".leftNormInputOffset");
  w.output_scale = bindAffine(prefix + ".centerNormScale");
  w.output_bias = bindAffine(prefix + ".centerNormOffset");
  w.projection = bindMirror(prefix + ".projection", 2 * kChannels * kChannels);
  w.gate = bindMirror(prefix + ".gate", 2 * kChannels * kChannels);
  w.output_projection = bindMirror(prefix + ".outputProjection", kChannels * kChannels);
  w.output_gate = bindMirror(prefix + ".gatingLinear", kChannels * kChannels);
  return w;
}

inline void prepare(int max_n, int chunk_rows, cudaStream_t stream) {
  // Called under stackMutex after device/shape/stream/capture validation.
  state.ready = false;
  cudaCheck(cudaStreamSynchronize(stream), "preparation stream synchronization");
  state.device = stackDevice;
  state.stream = stream;
  state.max_n = max_n;
  state.chunk_rows = chunk_rows;
  const size_t plane = static_cast<size_t>(max_n) * max_n * kChannels;
  for (size_t slot = 0; slot < 4; ++slot) reserve<Bf16>(slot, plane);
  reserve<Bf16>(4, static_cast<size_t>(chunk_rows) * kChannels);
  reserve<float>(5, static_cast<size_t>(chunk_rows) * 2 * kChannels);
  reserve<float>(6, static_cast<size_t>(chunk_rows) * 2 * kChannels);
  void* workspace = reserve<unsigned char>(7, kLibraryBytes);
  if (!state.handle) blasCheck(cublasCreate(&state.handle), "create handle");
  // cublasSetStream resets the user workspace; set the workspace last.
  blasCheck(cublasSetStream(state.handle, stream), "set stream");
  blasCheck(cublasSetPointerMode(state.handle, CUBLAS_POINTER_MODE_HOST), "set pointer mode");
  blasCheck(cublasSetAtomicsMode(state.handle, CUBLAS_ATOMICS_NOT_ALLOWED), "disable atomics");
  blasCheck(cublasSetMathMode(state.handle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION),
            "require FP32 reductions");
  blasCheck(cublasSetWorkspace(state.handle, workspace, kLibraryBytes), "set workspace");
  state.weights.clear();
  state.weights.reserve(stackBlocks.size() * 2);
  state.mirror_bytes = 0;
  state.unique_shape_runs = 0;
  for (const BlockNames& b : stackBlocks) {
    state.weights.push_back(bindWeights(b.outgoing));
    state.weights.push_back(bindWeights(b.incoming));
  }
  if (!state.forget_hook) {
    FORGET_HOOKS.push_back([] {
      state.ready = false;
      ++state.invalidations;
      state.weights.clear();
    });
    state.forget_hook = true;
  }
  cudaCheck(cudaStreamSynchronize(stream), "finish BF16 mirrors");
  state.releases_at_prepare = SCRATCH_RELEASES;
  ++state.prepare_calls;
  state.ready = true;
}

__device__ __forceinline__ float warpSum(float value) {
#pragma unroll
  for (int offset = 16; offset; offset >>= 1)
    value = __fadd_rn(value, __shfl_xor_sync(0xffffffffu, value, offset));
  return value;
}

// CuEq: two centered-variance passes, FP32 affine, BF16 output. Pair 64-wide
// partials before reducing. Compiler/Triton reduction equivalence is a test
// dependency; this does not reuse the upstream E[x*x]-E[x]^2 normalization.
template <bool ChannelMajor>
__global__ void norm128(const Bf16* __restrict__ input, Bf16* __restrict__ output,
                        size_t total_rows, size_t row_first, size_t rows,
                        const float* __restrict__ scale, const float* __restrict__ bias) {
  const size_t row = static_cast<size_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;
  float x[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const size_t channel = lane + i * 32;
    const size_t index = ChannelMajor ? channel * total_rows + row_first + row
                                     : (row_first + row) * kChannels + channel;
    x[i] = __bfloat162float(input[index]);
  }
  const float sum = warpSum(__fadd_rn(__fadd_rn(x[0], x[2]), __fadd_rn(x[1], x[3])));
  const float mean = __fmul_rn(sum, 1.0f / kChannels);
  float d[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) d[i] = __fsub_rn(x[i], mean);
  const float v0 = __fmaf_rn(d[2], d[2], __fmul_rn(d[0], d[0]));
  const float v1 = __fmaf_rn(d[3], d[3], __fmul_rn(d[1], d[1]));
  const float variance = __fmul_rn(warpSum(__fadd_rn(v0, v1)), 1.0f / kChannels);
  const float inv = rsqrtf(__fadd_rn(variance, 1e-5f));
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int channel = lane + i * 32;
    const float normalized = __fmul_rn(d[i], inv);
    const float affine = __fmaf_rn(normalized, scale[channel], bias[channel]);
    output[row * kChannels + channel] = __float2bfloat16_rn(affine);
  }
}

__device__ __forceinline__ float sigmoid(float value) {
  // Preserve the exp-based expression; never substitute native sigmH/tanh.
  // CUDA __expf/division and Triton tl.exp/division still require parity checks.
  return 1.0f / __fadd_rn(1.0f, __expf(-value));
}

__global__ void gatedInput(const float* __restrict__ projection, const float* __restrict__ gate,
                           const float* __restrict__ mask, Bf16* __restrict__ a,
                           Bf16* __restrict__ b, size_t total_rows, size_t row_first,
                           size_t rows, bool incoming) {
  const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= rows * kChannels) return;
  const size_t row = index / kChannels;
  const size_t channel = index % kChannels;
  const size_t first = row * 2 * kChannels + channel * 2;
  // Undo C01 mapper's incoming swap. The stored A/B planes always use the
  // ORIGINAL CuEq names, so incoming below must contract A^T B, never B^T A.
  const size_t ai = first + (incoming ? 1 : 0), bi = first + (incoming ? 0 : 1);
  const float m = mask[row_first + row];
  const float av = __fmul_rn(__fmul_rn(sigmoid(gate[ai]), projection[ai]), m);
  const float bv = __fmul_rn(__fmul_rn(sigmoid(gate[bi]), projection[bi]), m);
  const size_t dst = channel * total_rows + row_first + row;
  a[dst] = __float2bfloat16_rn(av);
  b[dst] = __float2bfloat16_rn(bv);
}

__global__ void gatedResidual(const float* __restrict__ projection, const float* __restrict__ gate,
                              Bf16* __restrict__ z, size_t row_first, size_t rows) {
  const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= rows * kChannels) return;
  const Bf16 update = __float2bfloat16_rn(__fmul_rn(sigmoid(gate[index]), projection[index]));
  const size_t dst = row_first * kChannels + index;
  z[dst] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(z[dst]), __bfloat162float(update)));
}

inline void project(const Bf16* input, const Bf16* weight, float* output, int rows, int columns) {
  const float one = 1.0f, zero = 0.0f;
  // Row-major output[rows,columns] = input[rows,128] * weight[128,columns].
  blasCheck(cublasGemmEx(state.handle, CUBLAS_OP_N, CUBLAS_OP_N, columns, rows, kChannels,
      &one, weight, CUDA_R_16BF, columns, input, CUDA_R_16BF, kChannels, &zero,
      output, CUDA_R_32F, columns, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "projection");
}

inline void contract(const Bf16* a, const Bf16* b, Bf16* product, int n, bool incoming) {
  const float one = 1.0f, zero = 0.0f;
  const long long stride = static_cast<long long>(n) * n;
  // All planes are row-major. Column-major cuBLAS computes the transpose:
  // out: T^T = B * A^T; in: T^T = B^T * A. Always pass b before a here.
  blasCheck(cublasGemmStridedBatchedEx(state.handle,
      incoming ? CUBLAS_OP_N : CUBLAS_OP_T, incoming ? CUBLAS_OP_T : CUBLAS_OP_N,
      n, n, n, &one, b, CUDA_R_16BF, n, stride, a, CUDA_R_16BF, n, stride, &zero,
      product, CUDA_R_16BF, n, stride, kChannels, CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP), "contraction");
}

inline void run(Bf16* z, const float* mask, int n, int block_index, bool incoming) {
  // Validated by the C ABI. No Wbf lookup, scratch allocation, handle change,
  // synchronization, default-stream kernel launch, or cleanup occurs here.
  Weights& w = state.weights[static_cast<size_t>(block_index) * 2 + incoming];
  auto* x = static_cast<Bf16*>(state.resources[0].pointer);
  auto* a = static_cast<Bf16*>(state.resources[1].pointer);
  auto* b = static_cast<Bf16*>(state.resources[2].pointer);
  auto* t = static_cast<Bf16*>(state.resources[3].pointer);
  auto* y = static_cast<Bf16*>(state.resources[4].pointer);
  auto* p = static_cast<float*>(state.resources[5].pointer);
  auto* g = static_cast<float*>(state.resources[6].pointer);
  const size_t rows = static_cast<size_t>(n) * n;
  norm128<false><<<static_cast<unsigned>((rows + 7) / 8), 256, 0, state.stream>>>(
      z, x, rows, 0, rows, w.input_scale, w.input_bias);
  cudaCheck(cudaPeekAtLastError(), "input normalization launch");
  for (size_t first = 0; first < rows; first += state.chunk_rows) {
    const int count = static_cast<int>(std::min(rows - first, static_cast<size_t>(state.chunk_rows)));
    project(x + first * kChannels, w.projection, p, count, 2 * kChannels);
    project(x + first * kChannels, w.gate, g, count, 2 * kChannels);
    gatedInput<<<static_cast<unsigned>((static_cast<size_t>(count) * kChannels + 255) / 256),
                 256, 0, state.stream>>>(p, g, mask, a, b, rows, first, count, incoming);
    cudaCheck(cudaPeekAtLastError(), "input gate launch");
  }
  contract(a, b, t, n, incoming);
  for (size_t first = 0; first < rows; first += state.chunk_rows) {
    const int count = static_cast<int>(std::min(rows - first, static_cast<size_t>(state.chunk_rows)));
    norm128<true><<<static_cast<unsigned>((count + 7) / 8), 256, 0, state.stream>>>(
        t, y, rows, first, count, w.output_scale, w.output_bias);
    cudaCheck(cudaPeekAtLastError(), "output normalization launch");
    project(y, w.output_projection, p, count, kChannels);
    project(x + first * kChannels, w.output_gate, g, count, kChannels);
    gatedResidual<<<static_cast<unsigned>((static_cast<size_t>(count) * kChannels + 255) / 256),
                    256, 0, state.stream>>>(p, g, z, first, count);
    cudaCheck(cudaPeekAtLastError(), "output gate/residual launch");
  }
  if (!w.seen[n]) { w.seen[n] = true; ++state.unique_shape_runs; }
  ++state.run_calls;
}

}  // namespace c16_triangle
