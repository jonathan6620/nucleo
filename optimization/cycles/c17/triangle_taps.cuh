// C17 diagnostic snapshots. The original C16 header/API remain byte-identical.
#pragma once
#include "triangle_api.cuh"

namespace c17_triangle {
using Bf16 = c16_triangle::Bf16;
constexpr size_t kCount = 6;
struct State {
  std::array<Bf16*, kCount> output{};
  int n = 0;
  bool bound = false;
  uint64_t bindings = 0, runs = 0, copies = 0, bytes = 0;
  uint64_t owner_token = 0, pointer_token = 0;
};
inline State state;
inline bool overlap(const void* a, size_t an, const void* b, size_t bn) {
  const uintptr_t x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
  return x < y + bn && y < x + an;
}
inline void copy(size_t slot, const Bf16* source, size_t first, size_t count) {
  c16_triangle::cudaCheck(cudaMemcpyAsync(state.output.at(slot) + first, source,
      count * sizeof(Bf16), cudaMemcpyDeviceToDevice, c16_triangle::state.stream), "C17 snapshot");
  ++state.copies; state.bytes += count * sizeof(Bf16);
}
}  // namespace c17_triangle

// Generated from exact C16 source: unchanged kernel math, six copy sites,
// and one extra store of the already-computed BF16 residual update.
namespace c16_triangle {
#include "tap_functions.inc"
}  // namespace c16_triangle

// Six [pointer,elements] host records, all caller-owned CUDA BF16 planes of
// exactly n*n*128 elements. Order: input LN, A, B, contraction, output LN, update.
// A/B/contraction are [128,n,n]; the others are [n,n,128]. No allocation occurs.
STACK_API int native_stack_triangle_bf16_tap_bind(const uint64_t* descriptors,
                                                 size_t count, int n, void* stream) {
  try {
    std::lock_guard<std::mutex> lock(stackMutex); stackError.clear();
    const auto requested = static_cast<cudaStream_t>(stream);
    const int status = c16_triangle::checkDeviceAndStream(requested);
    if (status) return status;
    if (!descriptors || count != 12 || n != 128 || !c16_triangle::resourcesPresent())
      return fail(-1, "C17 requires prepared C16, N128 and six two-word descriptors");
    cudaStreamCaptureStatus capture;
    c16_triangle::cudaCheck(cudaStreamIsCapturing(requested, &capture), "C17 capture query");
    if (capture != cudaStreamCaptureStatusNone) return fail(-3, "C17 forbids graph capture");
    const size_t elements = static_cast<size_t>(n) * n * c16_triangle::kChannels;
    const size_t bytes = elements * sizeof(c16_triangle::Bf16);
    std::array<c16_triangle::Bf16*, c17_triangle::kCount> pointers{};
    uint64_t token = 14695981039346656037ull;
    for (size_t i = 0; i < pointers.size(); ++i) {
      pointers[i] = reinterpret_cast<c16_triangle::Bf16*>(descriptors[2 * i]);
      if (!pointers[i] || descriptors[2 * i + 1] != elements ||
          descriptors[2 * i] % alignof(c16_triangle::Bf16))
        return fail(-1, "C17 snapshot pointer/size/alignment mismatch");
      cudaPointerAttributes attributes{};
      c16_triangle::cudaCheck(cudaPointerGetAttributes(&attributes, pointers[i]), "C17 pointer query");
      if (attributes.type != cudaMemoryTypeDevice || attributes.device != stackDevice)
        return fail(-1, "C17 snapshots must reside on the initialized CUDA device");
      for (size_t j = 0; j < i; ++j)
        if (c17_triangle::overlap(pointers[i], bytes, pointers[j], bytes))
          return fail(-1, "C17 snapshots overlap each other");
      for (const auto& resource : c16_triangle::state.resources)
        if (c17_triangle::overlap(pointers[i], bytes, resource.pointer, resource.bytes))
          return fail(-1, "C17 snapshots overlap C16 scratch");
      token = (token ^ descriptors[2 * i]) * 1099511628211ull;
    }
    c17_triangle::state.output = pointers; c17_triangle::state.n = n;
    c17_triangle::state.owner_token = c16_triangle::pointerToken();
    c17_triangle::state.pointer_token = token; c17_triangle::state.bound = true;
    ++c17_triangle::state.bindings;
    return 0;
  } catch (const std::exception& e) { return fail(-5, e.what()); }
}
STACK_API int native_stack_triangle_bf16_tap_run(void* z, const void* mask, int n,
                                               int block, int incoming, void* stream) {
  try {
    std::lock_guard<std::mutex> lock(stackMutex); stackError.clear();
    const auto requested = static_cast<cudaStream_t>(stream);
    const int status = c16_triangle::checkDeviceAndStream(requested);
    if (status) return status;
    const auto& taps = c17_triangle::state;
    cudaStreamCaptureStatus capture;
    c16_triangle::cudaCheck(cudaStreamIsCapturing(requested, &capture), "C17 capture query");
    if (capture != cudaStreamCaptureStatusNone) return fail(-3, "C17 forbids graph capture");
    if (!z || !mask || !taps.bound || n != taps.n || !c16_triangle::validBlock(block) ||
        !c16_triangle::validDirection(incoming) || !c16_triangle::resourcesPresent() ||
        taps.owner_token != c16_triangle::pointerToken())
      return fail(-3, "C17 resources, shape, block, direction or binding changed");
    if (SCRATCH_DIRECT || !pages::BUFS.empty() || !pages::IDLE.empty() || !pages::KEPT.empty())
      return fail(-3, "C17 requires inactive VMM");
    const size_t pair_bytes = static_cast<size_t>(n) * n * 128 * sizeof(c16_triangle::Bf16);
    for (const auto* output : taps.output)
      if (c17_triangle::overlap(z, pair_bytes, output, pair_bytes) ||
          c17_triangle::overlap(mask, static_cast<size_t>(n) * n * sizeof(float), output, pair_bytes))
        return fail(-1, "C17 snapshots overlap pair or mask");
    c16_triangle::runTapped(static_cast<c16_triangle::Bf16*>(z), static_cast<const float*>(mask),
                           n, block, incoming != 0);
    ++c17_triangle::state.runs;
    return 0;
  } catch (const std::exception& e) { return fail(-5, e.what()); }
}
// Host metadata: schema,bound,n,bindings,pointer-token,owner-token,runs,copies,bytes.
// Last three are diagnostic counters; first six must remain stable after binding.
STACK_API int native_stack_triangle_bf16_tap_stats(uint64_t* out, size_t count) {
  try {
    std::lock_guard<std::mutex> lock(stackMutex); stackError.clear();
    if (!out || count != 9) return fail(-1, "C17 stats require nine host uint64 slots");
    const auto& s = c17_triangle::state;
    const uint64_t values[9] = {1, s.bound, static_cast<uint64_t>(s.n), s.bindings,
      s.pointer_token, s.owner_token, s.runs, s.copies, s.bytes};
    std::copy(values, values + 9, out); return 0;
  } catch (const std::exception& e) { return fail(-5, e.what()); }
}
