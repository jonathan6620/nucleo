// Single-process, diagnostic-only hooks for the N128 FP32 ABI. No kernel
// changes. Capture before any optional substitution. Never use for timing.
namespace probe37 {
using Values = std::vector<float>;
static std::map<std::string, Values> recorded, controls;
static bool active = false;
static bool within_bound(size_t count) { return count && count <= (1u << 24); }

inline void mark(const std::string& key, float* device, size_t count) {
  if (!active) return;
  if (!within_bound(count) || !device) throw std::runtime_error("Invalid observation");
  Values& host = recorded[key];
  host.resize(count);
  CK(cudaMemcpyAsync(host.data(), device, count*sizeof(float), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  auto input = controls.find(key);
  if (input != controls.end()) {
    if (input->second.size() != count) throw std::runtime_error("Bad comparison boundary shape");
    CK(cudaMemcpyAsync(device, input->second.data(), count*sizeof(float), cudaMemcpyHostToDevice, STREAM));
    CK(cudaStreamSynchronize(STREAM));
  }
}
}
#define PROBE37 extern "C" __attribute__((visibility("default")))
PROBE37 void nucleo_denoiser_trace_reset(int enabled, int tf32) {
  probe37::active = enabled != 0;
  F32_TF32 = tf32 != 0;
  probe37::recorded.clear();
  probe37::controls.clear();
}
PROBE37 size_t nucleo_denoiser_trace_read(const char* key, float* dst, size_t size) {
  const auto it = probe37::recorded.find(key);
  if (it == probe37::recorded.end()) return 0;
  if (dst && size == it->second.size()) std::copy(it->second.begin(), it->second.end(), dst);
  return it->second.size();
}
PROBE37 int nucleo_denoiser_trace_control(const char* key, const float* src, size_t size) {
  if (!probe37::active || !src || !probe37::within_bound(size)) return -1;
  try {
    probe37::controls[key].assign(src, src+size);
    return 0;
  } catch (...) { return -1; }
}
#undef PROBE37
