// Isolated Nucleo FP32 crop denoiser. Original sampler and canonical weights are external.
#include <cstdint>
#include <cstddef>
#include <stdexcept>
bool NUCLEO_DENOISER_FROZEN = false;
#define LN_VEC_MIN_K 2
#include "trunk.cuh"
#include "diffusion.cuh"
#include <limits>
#include <memory>
#include "denoiser_schema.inc"
#define NUCLEO_API extern "C" __attribute__((visibility("default")))

struct NucleoDenoiser {
  int device = -1;
  bool bound = false, warmed = false;
  uint64_t generation = 0, binds = 0, warms = 0, steps = 0, preparations = 0;
  uint64_t frozenMem = 0, frozenReleases = 0, frozenFingerprint = 0;
  size_t frozenWF = 0, frozenWLEN = 0;
  NucleoDenoiserConfig config{};
  NucleoDenoiserFeatures features{};
  std::map<std::string, std::vector<int>> hostInt;
  std::map<std::string, std::vector<float>> hostFloat;
  std::vector<std::string> aliases;
};
namespace {
std::mutex apiMutex;
thread_local std::string apiError;
NucleoDenoiser* active = nullptr;
bool used = false;
int fail(int code, const std::string& message) { apiError = message; return code; }
void require(bool okay, const char* message) { if (!okay) throw std::runtime_error(message); }
void meta(const std::string& name, double value) { M.index[name] = Entry{'m', 0, 0, value, -1}; }
void metadata() {
  for (auto item : {std::make_pair("diffusion.seqChannels", 384),
                   {"diffusion.perTokenChannels", 768}, {"atomReference.channels", 128}})
    meta(item.first, item.second);
  const std::string p = "diffusion.conditioning";
  for (auto item : {std::make_pair("pairChannels", 128), {"seqChannels", 384},
                   {"trunkPairChannels", 128}, {"trunkSingleChannels", 384},
                   {"targetFeatWidth", 449}, {"relativeWidth", 139}})
    meta(p + "." + item.first, item.second);
  const std::string t = "diffusion.transformer";
  for (auto item : {std::make_pair("channels", 768), {"heads", 16}, {"dimension", 48},
                   {"blocksPerSuperBlock", 4}, {"transitionFactor", 2},
                   {"condChannels", 384}, {"pairChannels", 128}, {"pairNormPerBlock", 1},
                   {"noResidual", 0}, {"chaiAdaLn", 0}})
    meta(t + "." + item.first, item.second);
  for (const std::string e : {"diffusion.encoder", "diffusion.decoder"}) {
    for (auto item : {std::make_pair("channels", 128), {"pairChannels", 16}, {"heads", 4},
                     {"dimension", 32}, {"perTokenChannels", 768}, {"pairNormPerBlock", 1}})
      meta(e + "." + item.first, item.second);
    for (int block = 0; block < 3; ++block) {
      const std::string b = e + ".blocks." + std::to_string(block) + ".";
      for (const char* flag : {"chainedAtomLayerNorm", "keyMaskedAtomAttention", "maskAtomActPerBlock"})
        meta(b + flag, 1);
      for (const char* flag : {"diffusionNoResidual", "chaiAtomStack"}) meta(b + flag, 0);
    }
  }
  meta("diffusion.encoder.trunkSingleChannels", 384);
  meta("diffusion.encoder.trunkPairChannels", 128);
  for (const char* flag : {"padSingleCondUnknownDna", "chaiDiffusionConditioning", "chaiAtomStack",
                           "preTrunkQuery", "rawRefCharge", "maskPaddedKeys"})
    meta(std::string("trunk.dialect.") + flag, 0);
  meta("trunk.dialect.keysUidFromQueriesLayout", 1);
}
void loadCanonical(const char* path, const NucleoDenoiserWeight* records, size_t count) {
  require(path && *path && records && count == kExpectedCount, "Invalid canonical weight index");
  struct stat st{};
  require(stat(path, &st) == 0 && (uint64_t)st.st_size == kCanonicalBytes,
          "Canonical weights.bin size mismatch");
  for (size_t i = 0; i < count; ++i) {
    require(records[i].name && records[i].name == std::string(kExpected[i].name),
            "Canonical weight name/order mismatch");
    require(records[i].offset_bytes == kExpected[i].offset &&
            records[i].length_bytes == kExpected[i].length, "Canonical weight extent mismatch");
  }
  int fd = open(path, O_RDONLY);
  require(fd >= 0, "Cannot open canonical weights.bin");
  Segment sg{nullptr, (size_t)kCanonicalBytes, nullptr}; sg.fd = fd;
  size_t cursor = 0;
  for (size_t i = 0; i < count; ++i) {
    const size_t offset = records[i].offset_bytes / 4, length = records[i].length_bytes / 4;
    cursor = (cursor + 3) / 4 * 4;
    M.index.emplace(records[i].name, Entry{'t', offset, length, 0, 0, cursor});
    sg.runs.push_back({offset * 4, cursor * 4, length * 4});
    cursor += length;
  }
  sg.deviceBytes = cursor * 4;
  M.segs.push_back(sg);
  M.upload(0); M.waitUploads();
}
float* derived(const std::string& name, size_t length) {
  float* pointer = poolAlloc(length);
  CONCAT_POOL.insert(pointer); deviceWeight(name, pointer, length);
  return pointer;
}
void deriveWeights() {
  // Reassemble the original [mask, element, 4*name] projection exactly, without arithmetic.
  float* ref = derived("nucleo.reference.features", 385 * 128);
  CK(cudaMemcpyAsync(ref, W("atomReference.embedRefMask"), 128 * 4, cudaMemcpyDeviceToDevice, STREAM));
  CK(cudaMemcpyAsync(ref + 128, W("atomReference.embedRefElement"), 128 * 128 * 4,
                     cudaMemcpyDeviceToDevice, STREAM));
  CK(cudaMemcpyAsync(ref + 129 * 128, W("atomReference.embedRefAtomName"), 256 * 128 * 4,
                     cudaMemcpyDeviceToDevice, STREAM));
  float* scale = derived("diffusion.transformer.pairInputLayerNormScale", 128);
  fillOnesK<<<1, 128, 0, STREAM>>>(scale, 128);
  // Explicit FP32 arithmetic copies; canonical per-block scales/projections remain resident.
  for (int sb = 0; sb < 6; ++sb) {
    std::string group = "diffusion.transformer.superBlocks." + std::to_string(sb);
    float* packed = derived(group + ".pairLogitsProjection", 128 * 64);
    for (int inner = 0; inner < 4; ++inner) {
      std::string block = group + ".blocks." + std::to_string(inner);
      nucleo_bridge::foldPairProjectionK<<<8, 256, 0, STREAM>>>(
          W(block + ".pairInputLayerNormScale"), W(block + ".pairLogitsProjection"), packed, inner);
    }
  }
}
void aliasFloat(NucleoDenoiser& context, const std::string& name, const float* pointer, size_t length) {
  M.index[name] = Entry{'t', 0, length, 0, -1};
  deviceWeight(name, const_cast<float*>(pointer), length);
  context.aliases.push_back(name);
}
void uploadInt(NucleoDenoiser& context, const std::string& name, std::vector<int> values) {
  auto& host = context.hostInt[name]; host = std::move(values);
  int* pointer = scratchNamed<int>("nucleo.bind." + name, host.size());
  CK(cudaMemcpyAsync(pointer, host.data(), host.size() * sizeof(int), cudaMemcpyHostToDevice, STREAM));
  M.index[name] = Entry{'i', 0, host.size(), 0, -1}; IDEV[name] = pointer;
  context.aliases.push_back(name);
}
void uploadFloat(NucleoDenoiser& context, const std::string& name, std::vector<float> values) {
  auto& host = context.hostFloat[name]; host = std::move(values);
  float* pointer = scratchNamed<float>("nucleo.bind." + name, host.size());
  CK(cudaMemcpyAsync(pointer, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
  aliasFloat(context, name, pointer, host.size());
}
void clearAliases(NucleoDenoiser& context) {
  for (const auto& name : context.aliases) {
    WF.erase(name); WLEN.erase(name); IDEV.erase(name); M.index.erase(name);
  }
  context.aliases.clear(); context.hostInt.clear(); context.hostFloat.clear();
}
void checkTensor(const NucleoDenoiserTensor& tensor, uint64_t elements, int device) {
  require(tensor.data && tensor.elements == elements && ((uintptr_t)tensor.data % 4) == 0,
          "Input shape, pointer or FP32 alignment mismatch");
  cudaPointerAttributes attributes{};
  CK(cudaPointerGetAttributes(&attributes, tensor.data));
  require(attributes.type == cudaMemoryTypeDevice && attributes.device == device,
          "Every input must be resident on the initialized CUDA device");
}
void requireContext(NucleoDenoiser* context, void* stream) {
  require(context && active == context, "No matching active denoiser context");
  require(static_cast<cudaStream_t>(stream) == STREAM, "CUDA stream changed; create a new process/context");
  int device = -1; CK(cudaGetDevice(&device));
  require(device == context->device, "Current CUDA device changed");
}
void validateFeatures(const NucleoDenoiserFeatures& f, int device) {
  require(f.abi_version == 1 && f.reserved == 0 && f.generation != 0,
          "Invalid feature schema/generation");
  require((f.tokens == 128 || f.tokens == 256) && f.atoms > 0 && f.atoms <= f.tokens * 24,
          "First adapter admits only N128/N256, 1..24*N original flat atoms");
  require(f.host_atom_to_token && f.host_atom_to_slot, "Exact original host atom maps are required");
  size_t n = (size_t)f.tokens, a = (size_t)f.atoms, pair = ((a + 31) / 32) * 32 * 128;
  for (auto item : {std::make_pair(&f.s_inputs, n * 449), {&f.s_trunk, n * 384},
                   {&f.z_trunk, n * n * 128}, {&f.relp, n * n * 139},
                   {&f.ref_pos, a * 3}, {&f.ref_charge, a}, {&f.ref_mask, a},
                   {&f.ref_element, a * 128}, {&f.ref_name, a * 256},
                   {&f.d_lm, pair * 3}, {&f.v_lm, pair}, {&f.pad_mask, pair}})
    checkTensor(*item.first, item.second, device);
  std::vector<bool> seen(n * 24, false);
  for (size_t i = 0; i < a; ++i) {
    int token = f.host_atom_to_token[i], slot = f.host_atom_to_slot[i];
    require(token >= 0 && token < f.tokens && slot >= 0 && slot < 24, "Atom map exceeds dense24 bounds");
    size_t index = (size_t)token * 24 + slot;
    require(!seen[index], "Atom map is not injective"); seen[index] = true;
  }
}
void bindMaps(NucleoDenoiser& context) {
  const auto& f = context.features;
  size_t atoms = (size_t)f.atoms, dense = (size_t)f.tokens * 24;
  size_t subsets = (atoms + 31) / 32, qrows = subsets * 32, krows = subsets * 128;
  std::vector<int> flat(atoms), q(qrows, 0), k(krows, 0), back(dense, 0), tq(qrows, 0), tk(krows, 0);
  std::vector<float> qm(qrows, 0), km(krows, 0), dm(dense, 0);
  for (size_t a = 0; a < atoms; ++a) {
    int d = f.host_atom_to_token[a] * 24 + f.host_atom_to_slot[a];
    flat[a] = d; q[a] = d; back[d] = (int)a; tq[a] = f.host_atom_to_token[a];
    qm[a] = dm[d] = 1.f;
  }
  for (size_t b = 0; b < subsets; ++b) for (int j = 0; j < 128; ++j) {
    int a = (int)(32 * b) + j - 48; size_t at = b * 128 + j;
    if (a >= 0 && a < f.atoms) { k[at] = a; km[at] = 1.f; tk[at] = f.host_atom_to_token[a]; }
  }
  uploadInt(context, "nucleo.flatToDense", std::move(flat));
  uploadInt(context, "batch.tokenAtomsToQueries.indices", std::move(q));
  uploadFloat(context, "batch.tokenAtomsToQueries.mask", qm);
  uploadInt(context, "batch.queriesToKeys.indices", std::move(k));
  uploadFloat(context, "batch.queriesToKeys.mask", km);
  uploadInt(context, "batch.queriesToTokenAtoms.indices", std::move(back));
  uploadFloat(context, "batch.queriesToTokenAtoms.mask", dm);
  uploadInt(context, "batch.tokensToQueries.indices", std::move(tq));
  uploadFloat(context, "batch.tokensToQueries.mask", std::move(qm));
  uploadInt(context, "batch.tokensToKeys.indices", std::move(tk));
  uploadFloat(context, "batch.tokensToKeys.mask", std::move(km));
  uploadFloat(context, "nucleo.physicalPresence", std::move(dm));
  aliasFloat(context, "batch.predDenseAtomMask", Fdev("nucleo.physicalPresence"), dense);
  uploadFloat(context, "nucleo.sequenceMask", std::vector<float>(f.tokens, 1.f));
  for (auto item : {std::make_pair("tokens", f.tokens), {"dense", 24},
                   {"subsets", (int)subsets}, {"queries", 32}, {"keys", 128}})
    meta(std::string("batch.shape.") + item.first, item.second);
  meta("batch.tokens", f.tokens); meta("batch.dense", 24);
  nucleo_bridge::flatToDense = Idev("nucleo.flatToDense");
}
uint64_t fingerprint() {
  uint64_t hash = 1469598103934665603ull;
  auto mix = [&](uint64_t x) { hash = (hash ^ x) * 1099511628211ull; };
  for (const auto& slot : SCRATCH) { mix((uintptr_t)slot.second.first); mix(slot.second.second); }
  for (const auto& weight : WF) mix((uintptr_t)weight.second);
  for (const auto& integer : IDEV) mix((uintptr_t)integer.second);
  return hash;
}
void frozen(const NucleoDenoiser& context) {
  require(MEM_GEN == context.frozenMem && SCRATCH_RELEASES == context.frozenReleases &&
          WF.size() == context.frozenWF && WLEN.size() == context.frozenWLEN &&
          fingerprint() == context.frozenFingerprint && WH.empty() && !SCRATCH_DIRECT &&
          pages::BUFS.empty() && pages::IDLE.empty() && pages::KEPT.empty(),
          "Native allocation, derived weight, precision or pointer token changed");
}
void execute(NucleoDenoiser& context, const float* x, const float* sigma, float* out) {
  require(x && sigma && out && x != out, "Distinct FP32 input/output plus device sigma are required");
  const auto& f = context.features;
  float* dense = scratchNamed<float>("nucleo.positions", (size_t)f.tokens * 24 * 3);
  CK(cudaMemsetAsync(dense, 0, (size_t)f.tokens * 24 * 3 * sizeof(float), STREAM));
  nucleo_bridge::gatherDenseK<<<blocks((size_t)f.atoms * 3), 256, 0, STREAM>>>(
      x, dense, nucleo_bridge::flatToDense, f.atoms);
  // Uncached original mode: all target-conditioned preparation executes on EVERY call.
  DiffusionFold fold = prepareDiffusion(f.s_trunk.data, f.z_trunk.data, f.s_inputs.data,
                                        Fdev("nucleo.sequenceMask"), f.tokens, false);
  ++context.preparations;
  require(!fold.usePre && fold.preWanted.empty() && !fold.graph, "Unexpected optional native cache/graph");
  const float* result = denoiseStep(fold, dense, SIGMA_DATA, sigma);
  nucleo_bridge::scatterFlatK<<<blocks((size_t)f.atoms * 3), 256, 0, STREAM>>>(
      result, out, nucleo_bridge::flatToDense, f.atoms);
  CK(cudaGetLastError());
}
}  // namespace

NUCLEO_API int nucleo_denoiser_abi_version() { return 1; }
NUCLEO_API const char* nucleo_denoiser_last_error() { return apiError.c_str(); }
NUCLEO_API const char* nucleo_denoiser_expected_weights_sha256() { return kCanonicalSHA256; }
NUCLEO_API int nucleo_denoiser_abi_layout(uint64_t* out, size_t count) {
  static_assert(sizeof(NucleoDenoiserStats) == 22 * sizeof(uint64_t), "Stats ABI changed");
  if (!out || count != 10) return fail(-1, "Ten-word ABI layout output required");
  const uint64_t values[] = {sizeof(NucleoDenoiserConfig), sizeof(NucleoDenoiserFeatures),
      sizeof(NucleoDenoiserTensor), sizeof(NucleoDenoiserWeight), sizeof(NucleoDenoiserStats),
      offsetof(NucleoDenoiserFeatures, generation), offsetof(NucleoDenoiserFeatures, host_atom_to_token),
      offsetof(NucleoDenoiserFeatures, s_inputs), offsetof(NucleoDenoiserFeatures, pad_mask), 22};
  std::copy(std::begin(values), std::end(values), out);
  return 0;
}

// Caller must hash the actual weights.bin and verify its immutable export receipt.
// `verified_sha256` is that computed value; this C ABI validates schema/size, not SHA itself.
// Upstream CUDA error macros can terminate the process. Use an isolated comparison worker.
NUCLEO_API int nucleo_denoiser_create(const char* binary, const char* verified_sha256,
    const NucleoDenoiserWeight* records, size_t count, const NucleoDenoiserConfig* config,
    void* stream, NucleoDenoiser** out) {
  std::lock_guard<std::mutex> guard(apiMutex); apiError.clear();
  try {
    require(!used && !active && M.index.empty(), "One model/context per fresh process is admitted");
    require(out && config && config->abi_version == 1 && config->tf32 <= 1 && config->samples == 1 &&
            config->use_conditioning == 1 && config->shared_cache == 0 && config->atom_template_both == 0 &&
            config->inference_dropout == 0 && config->fp32 == 1, "Unsupported denoiser mode/configuration");
    require(verified_sha256 && verified_sha256 == std::string(kCanonicalSHA256),
            "Caller must verify the pinned canonical payload SHA256");
    *out = nullptr;
    auto context = std::make_unique<NucleoDenoiser>(); context->config = *config;
    CK(cudaGetDevice(&context->device)); STREAM = static_cast<cudaStream_t>(stream);
    CB(cublasCreate(&H)); CB(cublasSetStream(H, STREAM));
    used = true; processSettingsHeld().noFp8 = true; F32_TF32 = config->tf32 != 0;
    PAIR16 = false; DIFF_PAIR16 = false; TRUNK_PAIR16 = false; ATOM_HALF = false; DIFF_HALF = false;
    GRAPHS = false; NS = 1; setAdaMode(false); SHORT_PAIR_TIMES = 18; SCRATCH_DIRECT = false;
    loadCanonical(binary, records, count); metadata(); deriveWeights();
    noiseParams = dalloc(4); nucleo_bridge::setPreparationNoise(noiseParams);
    CK(cudaStreamSynchronize(STREAM));
    active = context.release(); *out = active;
    return 0;
  } catch (const std::exception& error) { return fail(-1, error.what()); }
  catch (...) { return fail(-1, "Unknown denoiser creation failure"); }
}
NUCLEO_API int nucleo_denoiser_bind(NucleoDenoiser* context, const NucleoDenoiserFeatures* features, void* stream) {
  std::lock_guard<std::mutex> guard(apiMutex); apiError.clear();
  try {
    requireContext(context, stream); require(features, "Feature view required");
    validateFeatures(*features, context->device);
    require(features->generation > context->generation, "Bind requires a new increasing feature generation");
    CK(cudaStreamSynchronize(STREAM)); NUCLEO_DENOISER_FROZEN = false;
    context->bound = context->warmed = false; clearAliases(*context);
    context->features = *features; context->generation = features->generation;
    nucleo_bridge::inputs = *features; bindMaps(*context);
    DCACHE.ready = false; TCACHE.ready = false;
    CK(cudaStreamSynchronize(STREAM));
    context->bound = true; ++context->binds;
    return 0;
  } catch (const std::exception& error) { return fail(-1, error.what()); }
  catch (...) { return fail(-1, "Unknown denoiser binding failure"); }
}
// Two full eager calls reserve exact-shape allocations. Synchronization occurs here,
// outside timings. `step` refuses execution before this succeeds and freezes growth.
NUCLEO_API int nucleo_denoiser_warm(NucleoDenoiser* context, const float* x, const float* sigma,
                                   float* out, void* stream) {
  std::lock_guard<std::mutex> guard(apiMutex); apiError.clear();
  try {
    requireContext(context, stream); require(context->bound, "Bind original inputs before warmup");
    checkTensor({x, (uint64_t)context->features.atoms * 3}, (uint64_t)context->features.atoms * 3, context->device);
    checkTensor({sigma, 1}, 1, context->device);
    checkTensor({out, (uint64_t)context->features.atoms * 3}, (uint64_t)context->features.atoms * 3, context->device);
    NUCLEO_DENOISER_FROZEN = false; context->warmed = false;
    execute(*context, x, sigma, out); execute(*context, x, sigma, out);
    CK(cudaStreamSynchronize(STREAM));
    require(WH.empty() && !SCRATCH_DIRECT && pages::BUFS.empty() && pages::IDLE.empty() &&
            pages::KEPT.empty() && !shortPair((size_t)context->features.tokens * context->features.tokens, 128),
            "Low-precision mirrors, paging or short-pair policy entered the crop path");
    context->frozenMem = MEM_GEN; context->frozenReleases = SCRATCH_RELEASES;
    context->frozenWF = WF.size(); context->frozenWLEN = WLEN.size(); context->frozenFingerprint = fingerprint();
    NUCLEO_DENOISER_FROZEN = true; context->warmed = true; ++context->warms;
    return 0;
  } catch (const std::exception& error) { NUCLEO_DENOISER_FROZEN = true; return fail(-1, error.what()); }
  catch (...) { NUCLEO_DENOISER_FROZEN = true; return fail(-1, "Unknown denoiser warmup failure"); }
}
NUCLEO_API int nucleo_denoiser_step(NucleoDenoiser* context, const float* x, const float* sigma,
                                   float* out, void* stream) {
  std::lock_guard<std::mutex> guard(apiMutex); apiError.clear();
  try {
    requireContext(context, stream); require(context->warmed, "Exact-shape warmup is required");
    frozen(*context); execute(*context, x, sigma, out); frozen(*context); ++context->steps;
    return 0;
  } catch (const std::exception& error) { if (context && context == active) context->warmed = false; return fail(-1, error.what()); }
  catch (...) { if (context && context == active) context->warmed = false; return fail(-1, "Unknown denoiser step failure"); }
}
// Explicit owner-drain boundary; never include it inside kernel-only timing.
NUCLEO_API int nucleo_denoiser_synchronize(NucleoDenoiser* context, void* stream) {
  std::lock_guard<std::mutex> guard(apiMutex); apiError.clear();
  try {
    requireContext(context, stream);
    CK(cudaStreamSynchronize(STREAM));
    return 0;
  } catch (const std::exception& error) { return fail(-1, error.what()); }
}
NUCLEO_API int nucleo_denoiser_stats(NucleoDenoiser* context, NucleoDenoiserStats* out) {
  std::lock_guard<std::mutex> guard(apiMutex); apiError.clear();
  try {
    require(context && context == active && out, "Active context and output stats required");
    uint64_t scratchBytes = 0, derivedBytes = 0;
    for (const auto& slot : SCRATCH) scratchBytes += slot.second.second;
    for (const auto& length : WLEN) if (!M.has(length.first)) derivedBytes += length.second * 4;
    *out = {1, 1, context->bound, context->warmed, context->generation,
            (uint64_t)context->features.tokens, (uint64_t)context->features.atoms,
            context->binds, context->warms, context->steps, context->preparations,
            MEM_GEN, SCRATCH_RELEASES, scratchBytes, SCRATCH.size(), kCanonicalBytes,
            M.segs.empty() ? 0 : M.segs[0].deviceBytes, derivedBytes,
            WF.size(), WH.size(), WLEN.size(), fingerprint()};
    return 0;
  } catch (const std::exception& error) { return fail(-1, error.what()); }
}
// Read-only audit descriptor [device address, element count, dtype, generation].
// dtype 1 = float32, 2 = int32. No allocation, synchronization or tensor read.
// Canonical names are weights.json names. Gather names are documented in bindMaps.
// Caller copies D2D on the bound stream outside timing, retaining this context.
NUCLEO_API int nucleo_denoiser_view(NucleoDenoiser* context, const char* name,
                                   uint64_t* descriptor, size_t count) {
  std::lock_guard<std::mutex> guard(apiMutex); apiError.clear();
  try {
    require(context && context == active && name && descriptor && count == 4,
            "Active context, tensor name and four-word descriptor required");
    const std::string key(name);
    auto integer = IDEV.find(key);
    if (integer != IDEV.end()) {
      descriptor[0] = (uintptr_t)integer->second; descriptor[1] = M.len(key); descriptor[2] = 2;
    } else {
      auto weight = WF.find(key);
      if (weight != WF.end()) {
        descriptor[0] = (uintptr_t)weight->second; descriptor[1] = lenW(key); descriptor[2] = 1;
      } else {
        auto entry = M.index.find(key);
        require(entry != M.index.end() && entry->second.kind == 't' && entry->second.seg == 0 &&
                !M.segs.empty() && M.segs[0].device, "No retained tensor with that name");
        descriptor[0] = (uintptr_t)(M.segs[0].device + entry->second.devOffset);
        descriptor[1] = entry->second.length; descriptor[2] = 1;
      }
    }
    descriptor[3] = context->generation;
    return 0;
  } catch (const std::exception& error) { return fail(-1, error.what()); }
}
NUCLEO_API int nucleo_denoiser_destroy(NucleoDenoiser* context) {
  std::lock_guard<std::mutex> guard(apiMutex); apiError.clear();
  try {
    requireContext(context, static_cast<void*>(STREAM));
    CK(cudaStreamSynchronize(STREAM)); NUCLEO_DENOISER_FROZEN = false;
    clearAliases(*context); forgetDerivedWeights(); releaseScratch();
    if (noiseParams) { CK(lfFree(noiseParams)); noiseParams = nullptr; }
    if (!M.segs.empty()) M.unload(0);
    WF.clear(); WLEN.clear(); IDEV.clear(); M.index.clear();
    CB(cublasDestroy(H)); H = nullptr;
    active = nullptr; delete context;
    // Native static helper buffers/pools belong to this DSO/process. Reinitialization is refused.
    return 0;
  } catch (const std::exception& error) { return fail(-1, error.what()); }
}
