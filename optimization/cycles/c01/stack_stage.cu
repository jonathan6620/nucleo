// Cycle 01: ordered resident blocks around the pinned, unmodified native stages.
// Build as a separate DSO with hidden non-API symbols; do not link native_stage.cu.
// Upstream headers retain their original license notices.
#define LN_VEC_MIN_K 2
#include "trunk.cuh"
#include <cstdint>
#include <limits>
#include <stdexcept>

#define STACK_API extern "C" __attribute__((visibility("default")))

namespace {
constexpr int kPairChannels = 128;
constexpr int kSingleChannels = 384;
constexpr size_t kBlockParameters = 3070848;

struct BlockNames {
  std::string prefix, outgoing, incoming, attention1, attention2, transition;
  explicit BlockNames(const std::string& p)
      : prefix(p), outgoing(p + ".triangleMultiplicationOutgoing"),
        incoming(p + ".triangleMultiplicationIncoming"),
        attention1(p + ".pairAttention1"), attention2(p + ".pairAttention2"),
        transition(p + ".pairTransition") {}
};

std::mutex stackMutex;
std::vector<BlockNames> stackBlocks;
bool stackReady = false;
int stackDevice = -1;
thread_local std::string stackError;

int fail(int code, const std::string& message) {
  stackError = message;
  return code;
}

bool validPrefix(const std::string& p) {
  auto alpha = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; };
  if (p.empty() || !alpha(p.front())) return false;
  bool dot = false;
  for (char c : p) {
    if (c == '.') {
      if (dot) return false;
      dot = true;
    } else {
      if (!alpha(c) && !(c >= '0' && c <= '9')) return false;
      dot = false;
    }
  }
  return !dot;
}

// The binary index has no tensor ranks. Check its complete fixed-width schema
// before calling the upstream loader, which intentionally exits on bad input.
struct ExpectedEntry { char kind; size_t length; int value; };
std::map<std::string, ExpectedEntry> expectedIndex(const std::vector<BlockNames>& blocks) {
  std::map<std::string, ExpectedEntry> expected;
  auto tensor = [&](const std::string& key, size_t length) { expected.emplace(key, ExpectedEntry{'t', length, 0}); };
  auto norm = [&](const std::string& key, size_t width) {
    tensor(key + "Scale", width); tensor(key + "Offset", width);
  };
  auto meta = [&](const std::string& key, int value) { expected.emplace(key, ExpectedEntry{'m', 0, value}); };
  for (const BlockNames& b : blocks) {
    for (const std::string& p : {b.outgoing, b.incoming}) {
      norm(p + ".leftNormInput", 128); norm(p + ".centerNorm", 128);
      tensor(p + ".projection", 128 * 256); tensor(p + ".gate", 128 * 256);
      tensor(p + ".outputProjection", 128 * 128); tensor(p + ".gatingLinear", 128 * 128);
    }
    for (const std::string& p : {b.attention1, b.attention2}) {
      meta(p + ".heads", 4); meta(p + ".dimension", 32);
      norm(p + ".actNorm", 128); tensor(p + ".pairBiasProjection", 128 * 4);
      for (const char* leaf : {"qProjection", "kProjection", "vProjection", "gatingQuery", "outputProjection"})
        tensor(p + "." + leaf, 128 * 128);
    }
    for (const auto& item : {std::make_pair(b.transition, 128), std::make_pair(b.prefix + ".singleTransition", 384)}) {
      const std::string& p = item.first; size_t width = (size_t)item.second;
      norm(p + ".inputLayerNorm", width);
      tensor(p + ".transition1", width * width * 8); tensor(p + ".transition2", width * width * 4);
    }
    norm(b.prefix + ".singlePairLogitsNorm", 128);
    tensor(b.prefix + ".singlePairLogitsProjection", 128 * 16);
    const std::string p = b.prefix + ".singleAttention";
    meta(p + ".heads", 16); meta(p + ".dimension", 24);
    norm(p + ".layerNorm", 384); tensor(p + ".qBias", 384);
    for (const char* leaf : {"qProjection", "kProjection", "vProjection", "gatingQuery", "outputProjection"})
      tensor(p + "." + leaf, 384 * 384);
  }
  return expected;
}

void validateFiles(const std::string& directory, const std::vector<BlockNames>& blocks) {
  auto expected = expectedIndex(blocks);
  std::ifstream index(directory + "/model.idx");
  if (!index) throw std::runtime_error("Cannot read model.idx");
  const auto bytes = std::filesystem::file_size(directory + "/model.bin");
  if (blocks.size() > std::numeric_limits<size_t>::max() / (kBlockParameters * 4) ||
      bytes != blocks.size() * kBlockParameters * 4)
    throw std::runtime_error("model.bin byte count differs from the complete block schema");
  std::string line;
  size_t cursor = 0;
  while (std::getline(index, line)) {
    std::istringstream row(line);
    std::string kind, name, extra;
    if (!(row >> kind >> name)) throw std::runtime_error("Malformed model.idx line");
    auto found = expected.find(name);
    if (found == expected.end() || kind.size() != 1 || kind[0] != found->second.kind)
      throw std::runtime_error("Duplicate, unexpected, or wrong-kind index entry: " + name);
    if (kind == "m") {
      int value = 0;
      if (!(row >> value) || value != found->second.value)
        throw std::runtime_error("Incorrect block metadata: " + name);
    } else {
      size_t offset = 0, length = 0;
      if (!(row >> offset >> length) || offset != cursor || length != found->second.length)
        throw std::runtime_error("Incorrect tensor length or non-contiguous offset: " + name);
      cursor += length;
    }
    if (row >> extra) throw std::runtime_error("Trailing fields in model.idx: " + name);
    expected.erase(found);
  }
  if (!index.eof()) throw std::runtime_error("Error reading model.idx");
  if (!expected.empty() || cursor * 4 != bytes)
    throw std::runtime_error("Incomplete block index");
}

template <class T>
void runBlock(float* z, float* s, const float* mask, const float* seq, int n, const BlockNames& b) {
  // Exactly the established six-stage order, including the incoming mapping and
  // the ending-node attention transpose convention. No broader trunk dispatch.
  triangle<T>(z, mask, n, kPairChannels, b.outgoing, true, false);
  triangle<T>(z, mask, n, kPairChannels, b.incoming, false, false);
  gridAttention<T>(z, mask, n, kPairChannels, 4, 32, b.attention1, false, false);
  gridAttention<T>(z, mask, n, kPairChannels, 4, 32, b.attention2, true, true);
  transition<T>(z, (size_t)n * n, kPairChannels, 4, b.transition);
  singleTrack<T>(s, z, seq, n, kPairChannels, kSingleChannels, b.prefix);
}
}  // namespace

STACK_API int native_stack_abi_version() { return 1; }
STACK_API const char* native_stack_last_error() { return stackError.c_str(); }

// Optional, BEFORE init only. The defaults support arbitrary masks and use the
// established worker memory policy (SHORT_PAIR_TIMES=18). all_ones is a promise
// by the caller, not a host read or a check of the device mask.
STACK_API int native_stack_configure(int mask_all_ones, double short_pair_times) {
  try {
    std::lock_guard<std::mutex> lock(stackMutex);
    stackError.clear();
    if (stackReady) return fail(-3, "Configuration is frozen after native_stack_init");
    if ((mask_all_ones != 0 && mask_all_ones != 1) || !std::isfinite(short_pair_times) || short_pair_times < 0)
      return fail(-1, "Invalid mask flag or short_pair_times");
    MASK_ALL_ONES = mask_all_ones != 0;
    SHORT_PAIR_TIMES = short_pair_times;
    return 0;
  } catch (const std::exception& e) { return fail(-5, e.what()); }
  catch (...) { return fail(-5, "Unknown configuration error"); }
}

STACK_API int native_stack_init(const char* directory, const char* const* prefixes,
                                int block_count, void* stream) {
  try {
    std::lock_guard<std::mutex> lock(stackMutex);
    stackError.clear();
    if (stackReady || !M.index.empty()) return fail(-3, "This DSO has already loaded a stack; use a fresh process for another export");
    if (!directory || !*directory || !prefixes || block_count <= 0)
      return fail(-1, "A directory and a nonempty ordered prefix array are required");
    std::set<std::string> unique;
    std::vector<BlockNames> names;
    names.reserve((size_t)block_count);
    for (int i = 0; i < block_count; ++i) {
      if (!prefixes[i] || !validPrefix(prefixes[i]) || !unique.insert(prefixes[i]).second)
        return fail(-1, "Each block needs a unique dot-separated ASCII prefix");
      names.emplace_back(prefixes[i]);
    }
    try { validateFiles(directory, names); }
    catch (const std::exception& e) { return fail(-2, e.what()); }
    cudaError_t ce = cudaGetDevice(&stackDevice);
    if (ce != cudaSuccess) return fail(-4, cudaGetErrorString(ce));
    STREAM = static_cast<cudaStream_t>(stream); // nullptr is a valid CUDA stream.
    cublasStatus_t cb = cublasCreate(&H);
    if (cb != CUBLAS_STATUS_SUCCESS) return fail(-4, "cublasCreate failed");
    cb = cublasSetStream(H, STREAM);
    if (cb != CUBLAS_STATUS_SUCCESS) { cublasDestroy(H); H = nullptr; return fail(-4, "cublasSetStream failed"); }
    processSettingsHeld().noFp8 = true;
    F32_TF32 = false;
    PAIR16 = false;
    // Preserve an explicit pre-init configuration, including a chosen zero.
    // SHORT_PAIR_TIMES' default is set below by the DSO's static initializer.
    M.load(directory);
    M.upload(0);
    M.waitUploads();
    stackBlocks = std::move(names);
    stackReady = true;
    return 0;
  } catch (const std::exception& e) { return fail(-5, e.what()); }
  catch (...) { return fail(-5, "Unknown initialization error"); }
}

// In-place buffers: z[n,n,128] float32 (fast=0) or bfloat16 (fast=1),
// s[n,384] float32, pair_mask[n,n] float32, seq_mask[n] float32, CUDA-contiguous.
// Dispatch [first, first+count) without host synchronization. FP32 control:
// fast=0, tf32=0. Established mixed mode: fast=1, tf32=1. FP8 always disabled.
// Warm EVERY requested prefix/shape/mode before capture or timing. The caller
// serializes native scratch use, including graph replays and stream switches.
STACK_API int native_stack_run(void* z, void* s, const void* pair_mask, const void* seq_mask,
                               int n, int first, int count, int fast, int tf32, void* stream) {
  try {
    std::lock_guard<std::mutex> lock(stackMutex);
    stackError.clear();
    if (!stackReady) return fail(-3, "native_stack_init has not completed");
    if (!z || !s || !pair_mask || !seq_mask || n <= 0 || n > 46340 || first < 0 ||
        count <= 0 || first >= (int)stackBlocks.size() || count > (int)stackBlocks.size() - first ||
        (fast != 0 && fast != 1) || (tf32 != 0 && tf32 != 1))
      return fail(-1, "Invalid buffers, shape, range, or precision flags");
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
    for (int i = first; i < first + count; ++i) {
      if (fast) runBlock<half>(static_cast<float*>(z), static_cast<float*>(s),
                              static_cast<const float*>(pair_mask), static_cast<const float*>(seq_mask), n, stackBlocks[i]);
      else runBlock<float>(static_cast<float*>(z), static_cast<float*>(s),
                           static_cast<const float*>(pair_mask), static_cast<const float*>(seq_mask), n, stackBlocks[i]);
    }
    ce = cudaPeekAtLastError();
    return ce == cudaSuccess ? 0 : fail(-4, cudaGetErrorString(ce));
  } catch (const std::exception& e) { return fail(-5, e.what()); }
  catch (...) { return fail(-5, "Unknown dispatch error"); }
}

STACK_API int native_stack_block_count() {
  std::lock_guard<std::mutex> lock(stackMutex);
  return stackReady ? (int)stackBlocks.size() : 0;
}

STACK_API size_t native_stack_scratch_bytes() {
  std::lock_guard<std::mutex> lock(stackMutex);
  size_t result = 0;
  for (const auto& entry : SCRATCH) result += entry.second.second;
  return result;
}

// Read-only host diagnostics for the residency audit. They report the pinned
// allocator's state without allocating, synchronizing, or querying the device.
STACK_API uint64_t native_stack_memory_generation() {
  std::lock_guard<std::mutex> lock(stackMutex);
  return MEM_GEN;
}

STACK_API uint64_t native_stack_scratch_releases() {
  std::lock_guard<std::mutex> lock(stackMutex);
  return SCRATCH_RELEASES;
}

STACK_API int native_stack_vmm_inactive() {
  std::lock_guard<std::mutex> lock(stackMutex);
  return !SCRATCH_DIRECT && pages::BUFS.empty() && pages::IDLE.empty() && pages::KEPT.empty();
}

STACK_API int native_stack_short_pair(int n) {
  std::lock_guard<std::mutex> lock(stackMutex);
  if (!stackReady || n <= 0 || n > 46340) return fail(-1, "Initialize the stack and provide a positive supported token count");
  return shortPair((size_t)n * n, kPairChannels) ? 1 : 0;
}

namespace {
struct StackDefaults { StackDefaults() { SHORT_PAIR_TIMES = 18; } } stackDefaults;
}  // namespace
