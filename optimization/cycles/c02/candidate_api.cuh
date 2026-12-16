// Appended to the C01 ABI in an isolated source overlay, never to the baseline.
STACK_API int native_stack_set_candidate(int flags) {
  std::lock_guard<std::mutex> lock(stackMutex);
  if (flags < 0 || flags > 3) return fail(-1, "Invalid C02 candidate flags");
  c02_attention_enabled = (flags & 1) != 0;
  c02_transition_enabled = (flags & 2) != 0;
  return 0;
}

STACK_API int native_attention_probe(const void* qkvg, const void* bias, const void* mask,
                                    void* out, int n, int heads, int bias_stride, size_t r0, size_t rows,
                                    int transposed, float scale, int candidate, void* stream) {
  if (!qkvg || !bias || !out || n < 1 || heads < 1 || rows < 1 || r0 + rows > (size_t)n)
    return fail(-1, "Invalid attention probe buffers or shape");
  const auto st = static_cast<cudaStream_t>(stream);
  cudaError_t code;
  if (candidate) {
    code = c02_attention::launch_f32_32(static_cast<const float*>(qkvg),
        static_cast<const float*>(bias), bias_stride, static_cast<const float*>(mask),
        static_cast<float*>(out), n, heads, r0, rows, transposed != 0, scale, st);
  } else {
    dim3 grid((n + 63) / 64, rows * heads);
    flashGridF32<32><<<grid, 64, 0, st>>>(static_cast<const float*>(qkvg),
        static_cast<const float*>(bias), bias_stride, static_cast<const float*>(mask),
        static_cast<float*>(out), n, heads, r0, transposed != 0, scale);
    code = cudaPeekAtLastError();
  }
  return code == cudaSuccess ? 0 : fail(-4, cudaGetErrorString(code));
}
