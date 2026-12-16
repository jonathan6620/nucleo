// Nucleo FP32 single-sample bridge. Included only by the isolated staged atom.cuh.
// Canonical sources and exported weights remain unchanged on disk.
#pragma once
#include <cstdint>
#include <stdexcept>

// C-compatible views: contiguous float32 device arrays; host maps are int32.
// The caller verifies the immutable weights/feature receipts before these calls.
// Only unpadded real-token N128/N256 crops are admitted. Native token attention
// uses an all-one sequence mask; arbitrary token padding/masks are unsupported.
// Every changed x/sigma/out passed to step must be independently checked by the
// caller for CUDA device, FP32 dtype, shape, contiguity and retained ownership.
// No host pointer-attribute query or input conversion occurs inside timed step.
// Keep pending x/sigma/out owners until nucleo_denoiser_synchronize(ctx,stream)
// or destroy succeeds; synchronize is an explicit boundary outside timed work.
// ABI layout export (ten uint64): sizeof(Config,Features,Tensor,Weight,Stats),
// offsetof(Features: generation,host_atom_to_token,s_inputs,pad_mask), stats count=22.
// Read-only view(name) returns [address,elements,dtype,generation], dtype 1=f32/2=i32.
// Gather audit names:
// flat_to_dense: nucleo.flatToDense
// dense_to_flat: batch.queriesToTokenAtoms.indices
// q_to_dense: batch.tokenAtomsToQueries.indices
// k_to_query: batch.queriesToKeys.indices
// q/k_to_token: batch.tokensToQueries.indices / batch.tokensToKeys.indices
// q/k_presence: batch.tokenAtomsToQueries.mask / batch.queriesToKeys.mask
// dense_presence: nucleo.physicalPresence (also batch.predDenseAtomMask)
// Shapes/counts follow B=ceil(A/32): A,24*N,32*B,128*B respectively.
struct NucleoDenoiserConfig {
  uint32_t abi_version, tf32, samples, use_conditioning;
  uint32_t shared_cache, atom_template_both, inference_dropout, fp32;
};
struct NucleoDenoiserTensor { const float* data; uint64_t elements; };
struct NucleoDenoiserFeatures {
  uint32_t abi_version; int32_t tokens, atoms; uint32_t reserved;
  uint64_t generation;
  const int32_t *host_atom_to_token, *host_atom_to_slot;
  NucleoDenoiserTensor s_inputs, s_trunk, z_trunk, relp;
  NucleoDenoiserTensor ref_pos, ref_charge, ref_mask, ref_element, ref_name;
  NucleoDenoiserTensor d_lm, v_lm, pad_mask;
};
struct NucleoDenoiserWeight {
  const char* name;
  uint64_t offset_bytes, length_bytes;
};
struct NucleoDenoiserStats {
  uint64_t abi_version, ready, bound, warmed, generation, tokens, atoms;
  uint64_t bind_calls, warm_calls, step_calls, preparation_calls;
  uint64_t mem_generation, scratch_releases, scratch_bytes, scratch_count;
  uint64_t canonical_payload_bytes, device_weight_bytes, derived_weight_bytes;
  uint64_t wf_count, wh_count, wlen_count, pointer_fingerprint;
};

namespace nucleo_bridge {
inline NucleoDenoiserFeatures inputs{};
inline const int* flatToDense = nullptr;

__global__ void scalarK(float* out, float value) { if (threadIdx.x == 0) out[0] = value; }
inline void setPreparationNoise(float* out) {
  if (!out) throw std::runtime_error("Noise storage must be allocated before preparation");
  scalarK<<<1, 1, 0, STREAM>>>(out, 16.f);
}
inline void relativeRows(float* out, int trunkWidth, size_t first, size_t rows) {
  if (trunkWidth != 0 || !inputs.relp.data)
    throw std::runtime_error("Nucleo requires original projected relative features");
  CK(cudaMemcpyAsync(out, inputs.relp.data + first * 139, rows * 139 * sizeof(float),
                     cudaMemcpyDeviceToDevice, STREAM));
}

__global__ void referenceFeaturesK(const float* mask, const float* element, const float* name,
                                  const float* charge, float* features, float* chargeAsinh, size_t rows) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows) chargeAsinh[t] = asinhf(charge[t]);
  if (t >= rows * 385) return;
  size_t row = t / 385, col = t % 385;
  features[t] = col == 0 ? mask[row] : col <= 128 ? element[row * 128 + col - 1]
                                                        : name[row * 256 + col - 129];
}
__global__ void addK(float* dst, const float* src, size_t count) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) dst[i] = __fadd_rn(dst[i], src[i]);
}
__global__ void referenceFinishK(float* dst, const float* extra, const float* mask,
                                float* dense, const int* toDense, size_t rows) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * 128) return;
  size_t row = i / 128, col = i % 128;
  float value = __fmul_rn(__fadd_rn(dst[i], extra[i]), mask[row]);
  dst[i] = value;
  dense[(size_t)toDense[row] * 128 + col] = value;
}
inline float* referenceEmbedding(const std::string& prefix, int denseRows) {
  if (prefix != "atomReference" || denseRows != inputs.tokens * 24)
    throw std::runtime_error("Only Nucleo diffusion reference embedding is admitted");
  const size_t rows = (size_t)inputs.atoms;
  float* features = scratchNamed<float>("nucleo.ref.features", rows * 385);
  float* charge = scratchNamed<float>("nucleo.ref.charge", rows);
  float* flat = scratchNamed<float>("nucleo.ref.flat", rows * 128);
  float* term = scratchNamed<float>("nucleo.ref.term", rows * 128);
  float* dense = scratchNamed<float>("nucleo.ref.dense", (size_t)denseRows * 128);
  CK(cudaMemsetAsync(dense, 0, (size_t)denseRows * 128 * sizeof(float), STREAM));
  referenceFeaturesK<<<blocks(rows * 385), 256, 0, STREAM>>>(inputs.ref_mask.data,
      inputs.ref_element.data, inputs.ref_name.data, inputs.ref_charge.data, features, charge, rows);
  linear<float, float>(inputs.ref_pos.data, flat, rows, 3, 128, "atomReference.embedRefPos");
  linear<float, float>(charge, term, rows, 1, 128, "atomReference.embedRefCharge");
  addK<<<blocks(rows * 128), 256, 0, STREAM>>>(flat, term, rows * 128);
  linear<float, float>(features, term, rows, 385, 128, "nucleo.reference.features");
  referenceFinishK<<<blocks(rows * 128), 256, 0, STREAM>>>(flat, term, inputs.ref_mask.data,
                                                        dense, flatToDense, rows);
  return dense;
}

__global__ void offsetMaskK(float* pair, const float* valid, const float* pad, size_t rows) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows * 16) pair[i] = __fmul_rn(__fmul_rn(pair[i], valid[i / 16]), pad[i / 16]);
}
__global__ void inverseDistanceK(const float* offsets, float* out, size_t rows) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows) return;
  float x = offsets[3 * i], y = offsets[3 * i + 1], z = offsets[3 * i + 2];
  float norm = __fadd_rn(__fadd_rn(__fmul_rn(x, x), __fmul_rn(y, y)), __fmul_rn(z, z));
  out[i] = __fdiv_rn(1.f, __fadd_rn(1.f, norm));
}
__global__ void validAddK(float* dst, const float* term, const float* valid, size_t rows) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows * 16) dst[i] = __fadd_rn(dst[i], __fmul_rn(term[i], valid[i / 16]));
}
__global__ void trunkPairAddK(float* pair, const float* trunk, const int* tokenQ,
                             const int* tokenK, size_t rows, int tokens) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * 16) return;
  size_t p = i / 16, col = i % 16, qr = p / 128, kr = qr / 32 * 128 + p % 128;
  // Original broadcast_token_to_local_atom_pair pads token indices with zero
  // and gathers that token even in padded cells (compute_mask=False).
  size_t index = ((size_t)tokenQ[qr] * tokens + tokenK[kr]) * 16 + col;
  pair[i] = __fadd_rn(pair[i], trunk[index]);
}
__global__ void rowColAddK(float* pair, const float* row, const float* col, size_t rows, bool column) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * 16) return;
  size_t p = i / 16, c = i % 16, qr = p / 128, kr = qr / 32 * 128 + p % 128;
  pair[i] = __fadd_rn(pair[i], column ? col[kr * 16 + c] : row[qr * 16 + c]);
}
inline float* originalAtomPair(const std::string& prefix, const float* row, const float* col,
                               const float* trunk, size_t rows, int tokens) {
  if (prefix != "diffusion.encoder" || !trunk || tokens != inputs.tokens ||
      inputs.v_lm.elements != rows || inputs.d_lm.elements != rows * 3)
    throw std::runtime_error("Original atom-pair views do not match the active target");
  float* out = scratch<float>(prefix + ".pair", rows * 16);
  float* term = scratchNamed<float>("nucleo.atomPair.term", rows * 16);
  float* inv = scratchNamed<float>("nucleo.atomPair.inverse", rows);
  linear<float, float>(inputs.d_lm.data, out, rows, 3, 16, prefix + ".embedPairOffsets");
  offsetMaskK<<<blocks(rows * 16), 256, 0, STREAM>>>(out, inputs.v_lm.data, inputs.pad_mask.data, rows);
  inverseDistanceK<<<blocks(rows), 256, 0, STREAM>>>(inputs.d_lm.data, inv, rows);
  linear<float, float>(inv, term, rows, 1, 16, prefix + ".embedPairDistances");
  validAddK<<<blocks(rows * 16), 256, 0, STREAM>>>(out, term, inputs.v_lm.data, rows);
  linear<float, float>(inputs.v_lm.data, term, rows, 1, 16, prefix + ".embedPairOffsetsValid");
  addK<<<blocks(rows * 16), 256, 0, STREAM>>>(out, term, rows * 16);
  trunkPairAddK<<<blocks(rows * 16), 256, 0, STREAM>>>(out, trunk,
      Idev("batch.tokensToQueries.indices"), Idev("batch.tokensToKeys.indices"), rows, tokens);
  rowColAddK<<<blocks(rows * 16), 256, 0, STREAM>>>(out, row, col, rows, false);
  rowColAddK<<<blocks(rows * 16), 256, 0, STREAM>>>(out, row, col, rows, true);
  return out;
}
__device__ inline float paddingBias(float queryPresent, float keyPresent) {
  return queryPresent != 0.f && keyPresent != 0.f ? 0.f : -1e10f;
}
__global__ void gatherDenseK(const float* flat, float* dense, const int* toDense, size_t rows) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows * 3) dense[(size_t)toDense[i / 3] * 3 + i % 3] = flat[i];
}
__global__ void scatterFlatK(const float* dense, float* flat, const int* toDense, size_t rows) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows * 3) flat[i] = dense[(size_t)toDense[i / 3] * 3 + i % 3];
}
__global__ void foldPairProjectionK(const float* scale, const float* projection,
                                    float* packed, int inner) {
  int i = (int)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 128 * 16) packed[(i / 16) * 64 + inner * 16 + i % 16] =
      __fmul_rn(scale[i / 16], projection[i]);
}
}  // namespace nucleo_bridge
