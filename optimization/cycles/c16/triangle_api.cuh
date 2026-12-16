// Additional C16 exports only. C01 and C05 are concatenated byte-for-byte first.
#pragma once
#include "bf16_triangle.cuh"

namespace c16_triangle {
inline int checkDeviceAndStream(cudaStream_t requested) {
  if (!stackReady) return fail(-3, "Initialize the unchanged native stack before C16");
  if (requested != cudaStreamLegacy || STREAM != requested)
    return fail(-1, "C16 requires the initialized legacy stream handle 1");
  int device = -1;
  const cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) return fail(-4, cudaGetErrorString(status));
  if (device != stackDevice) return fail(-3, "C16 current device differs from stack initialization");
  return 0;
}
inline bool validDirection(int incoming) { return incoming == 0 || incoming == 1; }
inline bool validBlock(int block_index) {
  return block_index >= 0 && static_cast<size_t>(block_index) < stackBlocks.size();
}
}  // namespace c16_triangle

// Prepare all loaded blocks, both directions. All CUDA allocations, derived
// BF16 casts, BLAS handle configuration and synchronization happen here, outside
// warmup/timing/capture. Repreparation invalidates prior metadata/graph tokens.
// max_n: 101..257; chunk_rows: 1..4096. Warm each actual n/block/direction after
// preparation; this function prepares storage/weights, not GEMM algorithm caches.
STACK_API int native_stack_triangle_bf16_prepare(int max_n, int chunk_rows, void* stream) {
  try {
    std::lock_guard<std::mutex> lock(stackMutex);
    stackError.clear();
    const auto requested = static_cast<cudaStream_t>(stream);
    const int status = c16_triangle::checkDeviceAndStream(requested);
    if (status) return status;
    if (max_n < c16_triangle::kMinTokens || max_n > c16_triangle::kMaxTokens ||
        chunk_rows <= 0 || chunk_rows > c16_triangle::kMaxChunkRows)
      return fail(-1, "C16 preparation requires 101<=max_n<=257 and 1<=chunk_rows<=4096");
    cudaStreamCaptureStatus capturing;
    const cudaError_t ce = cudaStreamIsCapturing(requested, &capturing);
    if (ce != cudaSuccess) return fail(-4, cudaGetErrorString(ce));
    if (capturing != cudaStreamCaptureStatusNone)
      return fail(-3, "C16 preparation must occur outside CUDA graph capture");
    if (SCRATCH_DIRECT || !pages::BUFS.empty() || !pages::IDLE.empty() || !pages::KEPT.empty())
      return fail(-3, "C16 requires inactive native VMM paging");
    c16_triangle::prepare(max_n, chunk_rows, requested);
    return 0;
  } catch (const std::exception& error) { return fail(-5, error.what()); }
  catch (...) { return fail(-5, "Unknown C16 preparation error"); }
}

// z[n,n,128] BF16 is updated in place; mask[n,n] is FP32. No single-track input
// is used. All pointers must refer to CUDA-contiguous, non-overlapping storage
// on stackDevice. incoming=0 outgoing, 1 incoming; no implicit earlier stages.
// Shape/capacity/device/stream changes and lost scratch require preparation.
STACK_API int native_stack_triangle_bf16_run(void* z, const void* mask, int n,
                                            int block_index, int incoming, void* stream) {
  try {
    std::lock_guard<std::mutex> lock(stackMutex);
    stackError.clear();
    const auto requested = static_cast<cudaStream_t>(stream);
    const int status = c16_triangle::checkDeviceAndStream(requested);
    if (status) return status;
    if (!z || !mask || n < c16_triangle::kMinTokens || n > c16_triangle::kMaxTokens ||
        !c16_triangle::validBlock(block_index) || !c16_triangle::validDirection(incoming) ||
        reinterpret_cast<uintptr_t>(z) % alignof(c16_triangle::Bf16) ||
        reinterpret_cast<uintptr_t>(mask) % alignof(float))
      return fail(-1, "C16 invalid pair/mask, shape, block index or direction");
    const auto& state = c16_triangle::state;
    if (!c16_triangle::resourcesPresent() || state.device != stackDevice ||
        state.stream != requested || n > state.max_n)
      return fail(-3, "C16 resources unavailable or capacity/device/stream changed; prepare outside timing");
    if (SCRATCH_DIRECT || !pages::BUFS.empty() || !pages::IDLE.empty() || !pages::KEPT.empty())
      return fail(-3, "C16 refuses active native VMM paging");
    c16_triangle::run(static_cast<c16_triangle::Bf16*>(z), static_cast<const float*>(mask),
                      n, block_index, incoming != 0);
    return 0;
  } catch (const std::exception& error) { return fail(-5, error.what()); }
  catch (...) { return fail(-5, "Unknown C16 triangle dispatch error"); }
}

// Pure host metadata. Exactly 16 uint64_t slots, schema version 1:
//  0 schema, 1 resources_ready, 2 max_n, 3 chunk_rows, 4 block_count,
//  5 successful_prepare_calls, 6 BF16_matrix_bindings, 7 BF16_matrix_bytes,
//  8 new_Wbf_allocations, 9 Wbf_MEM_GEN_delta, 10 C16_scratch_requested_bytes,
// 11 successful_enqueue_calls, 12 unique_(n,block,direction)_enqueues_since_prepare,
// 13 weight_invalidations, 14 SCRATCH_RELEASES_at_prepare, 15 pointer_token.
// 8/9 accumulate across prepares; 7 is current logical storage, not peak memory.
// 11/12 are enqueue counters, not proof of completed GPU work. Use stream sync.
// Existing native_stack_* counters still audit the entire native allocation pool.
STACK_API int native_stack_triangle_bf16_stats(uint64_t* values, size_t count) {
  try {
    std::lock_guard<std::mutex> lock(stackMutex);
    stackError.clear();
    if (!values || count != c16_triangle::kStatsCount)
      return fail(-1, "C16 stats require exactly 16 host uint64_t slots");
    const auto& state = c16_triangle::state;
    const uint64_t data[c16_triangle::kStatsCount] = {
      1, static_cast<uint64_t>(c16_triangle::resourcesPresent()),
      static_cast<uint64_t>(state.max_n), static_cast<uint64_t>(state.chunk_rows),
      static_cast<uint64_t>(stackBlocks.size()), state.prepare_calls,
      static_cast<uint64_t>(state.weights.size() * 4), state.mirror_bytes,
      state.mirror_allocations, state.mirror_generation_delta,
      static_cast<uint64_t>(c16_triangle::scratchBytes()), state.run_calls,
      state.unique_shape_runs, state.invalidations, state.releases_at_prepare,
      c16_triangle::pointerToken()};
    std::copy(data, data + c16_triangle::kStatsCount, values);
    return 0;
  } catch (const std::exception& error) { return fail(-5, error.what()); }
  catch (...) { return fail(-5, "Unknown C16 metadata error"); }
}

// Read-only host descriptors; no allocation, CUDA call, synchronization or copy.
// Exactly 32 uint64_t slots: 8 records of [CUDA_address, rows, cols, dtype].
// dtype 1=BF16, 2=FP32. Records: projection, gate, output_projection,
// output_gate, input_scale, input_bias, output_scale, output_bias.
// First two matrices retain C01's interleaved [a0,b0,...] columns, including the
// incoming a/b swap. The harness must map those columns back to original names.
// Addresses are read-only and valid only while this prepared DSO retains them.
STACK_API int native_stack_triangle_bf16_operands(int block_index, int incoming,
                                                 uint64_t* descriptors, size_t count) {
  try {
    std::lock_guard<std::mutex> lock(stackMutex);
    stackError.clear();
    if (!descriptors || count != 32 || !c16_triangle::validBlock(block_index) ||
        !c16_triangle::validDirection(incoming))
      return fail(-1, "C16 operands require a valid block/direction and 32 host uint64_t slots");
    if (!c16_triangle::resourcesPresent()) return fail(-3, "Prepare C16 before reading operand addresses");
    const auto& w = c16_triangle::state.weights[static_cast<size_t>(block_index) * 2 + incoming];
    const void* pointers[8] = {w.projection, w.gate, w.output_projection, w.output_gate,
      w.input_scale, w.input_bias, w.output_scale, w.output_bias};
    for (size_t i = 0; i < 8; ++i) {
      descriptors[4 * i] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(pointers[i]));
      descriptors[4 * i + 1] = i < 4 ? c16_triangle::kChannels : 1;
      descriptors[4 * i + 2] = i < 2 ? 2 * c16_triangle::kChannels : c16_triangle::kChannels;
      descriptors[4 * i + 3] = i < 4 ? 1 : 2;
    }
    return 0;
  } catch (const std::exception& error) { return fail(-5, error.what()); }
  catch (...) { return fail(-5, "Unknown C16 operand metadata error"); }
}
