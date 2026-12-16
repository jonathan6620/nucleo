// Appended only to the isolated C04 translation unit. C01 is immutable.
STACK_API int native_attention_prepare(int n, int heads, size_t rows, void* stream) {
  try {
    std::lock_guard<std::mutex> lock(stackMutex);
    stackError.clear();
    if (!stackReady) return fail(-3, "Initialize the native stack before C04 preparation");
    const auto requested = static_cast<cudaStream_t>(stream);
    if (requested != cudaStreamLegacy || STREAM != requested)
      return fail(-1, "C04 preparation requires the initialized legacy stream 1");
    if (!c04_attention::workspace_floats(n, heads, rows))
      return fail(-1, "Invalid C04 preparation dimensions");
    int device = -1;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) return fail(-4, cudaGetErrorString(status));
    if (device != stackDevice) return fail(-3, "C04 preparation device differs from stack initialization");
    cudaStreamCaptureStatus capturing;
    status = cudaStreamIsCapturing(requested, &capturing);
    if (status != cudaSuccess) return fail(-4, cudaGetErrorString(status));
    if (capturing != cudaStreamCaptureStatusNone)
      return fail(-3, "C04 preparation must run outside stream capture");
    cublasStatus_t blas_status = CUBLAS_STATUS_SUCCESS;
    status = c04_adapter::prepare(n, heads, rows, requested, &blas_status);
    if (status != cudaSuccess)
      return fail(-4, std::string(cudaGetErrorString(status)) + "; cuBLAS status " +
                       std::to_string(static_cast<int>(blas_status)));
    return 0;
  } catch (const std::exception& error) { return fail(-5, error.what()); }
  catch (...) { return fail(-5, "Unknown C04 preparation error"); }
}

STACK_API int native_stack_set_candidate(int flags) {
  std::lock_guard<std::mutex> lock(stackMutex);
  stackError.clear();
  if (flags != 0 && flags != 1) return fail(-1, "C04 accepts only baseline=0 or attention=1");
  if (flags && !c04_adapter::resources_present())
    return fail(-3, "Prepare C04 resources before enabling attention");
  c04_adapter::enabled = flags != 0;
  return 0;
}

STACK_API int native_attention_probe(const void* qkvg, const void* bias, const void* mask,
                                    void* out, int n, int heads, int bias_stride, size_t r0, size_t rows,
                                    int transposed, float scale, int candidate, void* stream) {
  try {
    std::lock_guard<std::mutex> lock(stackMutex);
    stackError.clear();
    if (!stackReady) return fail(-3, "Initialize the native stack before attention probes");
    if (!qkvg || !bias || !out || n < 1 || n > c04_attention::kMaxTokens || heads < 1 ||
        heads > INT_MAX / (4 * 32) || rows < 1 || r0 > static_cast<size_t>(n) ||
        rows > static_cast<size_t>(n) - r0 || bias_stride < n ||
        (transposed != 0 && transposed != 1) || (candidate != 0 && candidate != 1) ||
        !std::isfinite(scale)) return fail(-1, "Invalid attention probe buffers or shape");
    const auto requested = static_cast<cudaStream_t>(stream);
    if (requested != cudaStreamLegacy) return fail(-1, "C04 probes require legacy stream 1");
    int device = -1;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) return fail(-4, cudaGetErrorString(status));
    if (device != stackDevice) return fail(-3, "Attention probe device differs from initialization");
    cublasStatus_t blas_status = CUBLAS_STATUS_SUCCESS;
    if (candidate) {
      status = c04_adapter::launch(static_cast<const float*>(qkvg), static_cast<const float*>(bias),
          bias_stride, static_cast<const float*>(mask), static_cast<float*>(out), n, heads,
          r0, rows, transposed != 0, scale, requested, &blas_status);
    } else {
      if (rows > 65535u / static_cast<size_t>(heads))
        return fail(-1, "Baseline attention probe exceeds the portable y-grid limit");
      const dim3 grid((n + 63) / 64, static_cast<unsigned>(rows * heads));
      flashGridF32<32><<<grid, 64, 0, requested>>>(static_cast<const float*>(qkvg),
          static_cast<const float*>(bias), bias_stride, static_cast<const float*>(mask),
          static_cast<float*>(out), n, heads, r0, transposed != 0, scale);
      status = cudaPeekAtLastError();
    }
    return status == cudaSuccess ? 0 : fail(-4, std::string(cudaGetErrorString(status)) +
        "; cuBLAS status " + std::to_string(static_cast<int>(blas_status)));
  } catch (const std::exception& error) { return fail(-5, error.what()); }
  catch (...) { return fail(-5, "Unknown C04 attention probe error"); }
}
