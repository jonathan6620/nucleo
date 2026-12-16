// Study harness around the unmodified, pinned colabfold-cuda execution path.
// Upstream headers retain their original license notices.
#define LN_VEC_MIN_K 2
#include "trunk.cuh"

extern "C" void native_init(const char* directory, void* stream) {
  STREAM = static_cast<cudaStream_t>(stream);
  CB(cublasCreate(&H));
  CB(cublasSetStream(H, STREAM));
  processSettingsHeld().noFp8 = true;
  M.load(directory);
  M.upload(0);
  M.waitUploads();
}

template <class T> void prefix(float* z, float* s, const float* mask,
                              const float* seq, int n, int stop) {
  const std::string p = "block";
  triangle<T>(z, mask, n, 128, p + ".triangleMultiplicationOutgoing", true, false);
  if (stop == 1) return;
  triangle<T>(z, mask, n, 128, p + ".triangleMultiplicationIncoming", false, false);
  if (stop == 2) return;
  gridAttention<T>(z, mask, n, 128, 4, 32, p + ".pairAttention1", false, false);
  if (stop == 3) return;
  gridAttention<T>(z, mask, n, 128, 4, 32, p + ".pairAttention2", true, true);
  if (stop == 4) return;
  transition<T>(z, (size_t)n*n, 128, 4, p + ".pairTransition");
  if (stop == 5) return;
  singleTrack<T>(s, z, seq, n, 128, 384, p);
}

extern "C" void native_run(void* z, void* s, const void* mask, const void* seq,
                           int n, int stop, int fast, int tf32, void* stream) {
  STREAM = static_cast<cudaStream_t>(stream);
  CB(cublasSetStream(H, STREAM));
  F32_TF32 = tf32;
  PAIR16 = fast;
  if (fast) prefix<half>((float*)z, (float*)s, (const float*)mask, (const float*)seq, n, stop);
  else prefix<float>((float*)z, (float*)s, (const float*)mask, (const float*)seq, n, stop);
}

extern "C" size_t native_scratch_bytes() {
  size_t result = 0;
  for (const auto& entry : SCRATCH) result += entry.second.second;
  return result;
}

extern "C" int native_short_pair(int n) { return shortPair((size_t)n*n, 128); }
