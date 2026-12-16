// C05 diagnostics only. Append to the byte-preserved C01 stack translation
// unit (the same native stages as C03 candidate=0). No arithmetic intervention.
// Initialization, dynamic checkpoint prefixes and allocation diagnostics remain
// the existing native_stack_* APIs. C04 attention is not included.

namespace {
constexpr int kDiagnosticStageCount = 6;

template <class T>
void runDiagnosticStages(float* z, float* s, const float* mask, const float* seq,
                         int n, const BlockNames& b, int first, int count) {
  // The full-block diagnostic uses the original helper itself. The build also
  // checks that each partial-stage statement below exactly matches runBlock.
  if (first == 0 && count == kDiagnosticStageCount) {
    runBlock<T>(z, s, mask, seq, n, b);
    return;
  }
  for (int stage = first; stage < first + count; ++stage) {
    switch (stage) {
      case 0:
        triangle<T>(z, mask, n, kPairChannels, b.outgoing, true, false);
        break;
      case 1:
        triangle<T>(z, mask, n, kPairChannels, b.incoming, false, false);
        break;
      case 2:
        gridAttention<T>(z, mask, n, kPairChannels, 4, 32, b.attention1, false, false);
        break;
      case 3:
        gridAttention<T>(z, mask, n, kPairChannels, 4, 32, b.attention2, true, true);
        break;
      case 4:
        transition<T>(z, (size_t)n * n, kPairChannels, 4, b.transition);
        break;
      case 5:
        singleTrack<T>(s, z, seq, n, kPairChannels, kSingleChannels, b.prefix);
        break;
    }
  }
}
}  // namespace

// Preserve the selector entry point used by the production runner, but expose
// only the unchanged native baseline. This is valid before native_stack_init.
STACK_API int native_stack_set_candidate(int flags) {
  std::lock_guard<std::mutex> lock(stackMutex);
  stackError.clear();
  if (flags != 0) return fail(-1, "C05 diagnostics accept only baseline candidate=0");
  return 0;
}

// Run one contiguous stage range of ONE dynamically loaded block, in place:
//   0 outgoing, 1 incoming, 2 attention1, 3 attention2, 4 pairtransition,
//   5 singletrack (single attention residual AND single transition residual).
// Cumulative prefix: reset the caller's clean block input, then first=0 and
// count=1..6. This API neither resets buffers nor implicitly executes earlier
// stages. A nonzero first requires the corresponding already-prepared state.
//
// z[n,n,128]: FP32 for fast=0; BF16 for fast=1. s[n,384]: ALWAYS FP32.
// pair_mask[n,n] and seq_mask[n]: FP32. All pointers: contiguous CUDA storage.
// C ABI order: 4 pointers, n/block_index/stage_first/stage_count/fast/tf32,
// then explicit CUDA stream. Return/status semantics match native_stack_run.
// Original Nucleo fused LN stays on legacy default; its matched caller uses
// stream handle 1 here. As in native_stack_run, nullptr is otherwise valid.
// Caller owns input resets, warmup, synchronization and scratch/graph lifetime.
STACK_API int native_stack_run_stages(void* z, void* s, const void* pair_mask,
                                      const void* seq_mask, int n, int block_index,
                                      int stage_first, int stage_count, int fast,
                                      int tf32, void* stream) {
  try {
    std::lock_guard<std::mutex> lock(stackMutex);
    stackError.clear();
    if (!stackReady) return fail(-3, "native_stack_init has not completed");
    if (!z || !s || !pair_mask || !seq_mask || n <= 0 || n > 46340 ||
        block_index < 0 || block_index >= (int)stackBlocks.size() ||
        stage_first < 0 || stage_first >= kDiagnosticStageCount || stage_count <= 0 ||
        stage_count > kDiagnosticStageCount - stage_first ||
        (fast != 0 && fast != 1) || (tf32 != 0 && tf32 != 1))
      return fail(-1, "Invalid buffers, shape, block, stage range, or precision flags");
    int device = -1;
    cudaError_t ce = cudaGetDevice(&device);
    if (ce != cudaSuccess) return fail(-4, cudaGetErrorString(ce));
    if (device != stackDevice) return fail(-3, "Current CUDA device differs from the initialized stack device");
    cudaStream_t requested = static_cast<cudaStream_t>(stream);
    if (requested != STREAM) {
      cublasStatus_t cb = cublasSetStream(H, requested);
      if (cb != CUBLAS_STATUS_SUCCESS) return fail(-4, "cublasSetStream failed");
      STREAM = requested;
    }
    F32_TF32 = tf32 != 0;
    PAIR16 = fast != 0;
    if (fast) runDiagnosticStages<half>(static_cast<float*>(z), static_cast<float*>(s),
        static_cast<const float*>(pair_mask), static_cast<const float*>(seq_mask), n,
        stackBlocks[block_index], stage_first, stage_count);
    else runDiagnosticStages<float>(static_cast<float*>(z), static_cast<float*>(s),
        static_cast<const float*>(pair_mask), static_cast<const float*>(seq_mask), n,
        stackBlocks[block_index], stage_first, stage_count);
    ce = cudaPeekAtLastError();
    return ce == cudaSuccess ? 0 : fail(-4, cudaGetErrorString(ce));
  } catch (const std::exception& e) { return fail(-5, e.what()); }
  catch (...) { return fail(-5, "Unknown stage dispatch error"); }
}
