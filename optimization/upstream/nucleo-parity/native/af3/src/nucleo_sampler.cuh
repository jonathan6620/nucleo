// Nucleo 1.0, standard RNA. The release uses independent CPU, NumPy and
// CUDA generators. Every generator is local to one seed of one job.
#pragma once
#include "nucleo_draw.cuh"

namespace nucleo {
struct Inputs {
  RandomState random{0};
  Rows rows{0};
  Stream gpu{0, 1};
  bool active = false;
  int chunk = 5;

  bool start(uint64_t seed) {
    active = false;
    if (seed > UINT32_MAX || !M.has("batch.numMsa") || !M.has("batch.isRna")) return false;
    int n = (int)M.meta("batch.tokens"), dense = (int)M.meta("batch.dense");
    for (int t = 0; t < n; ++t)
      if (!M.i("batch.isRna")[t] || (M.has("batch.isModified") && M.i("batch.isModified")[t])) return false;
    random = RandomState((uint32_t)seed);
    std::vector<float> pos;
    const float* real = M.f("batch.predDenseAtomMask");
    if (!reference(random, n, dense, M.i("batch.aatype"), M.i("batch.refAtomNameChars"),
                   M.f("batch.refMask"), real, pos)) return false;
    // predict_rna.update_inference_configs serializes large targets.
    chunk = n > 2560 || std::count(real, real + (size_t)n * dense, 1.f) > 20000 ? 1 : 5;
    // Only the job's device copy changes. The input file and weight cache are read-only.
    CK(cudaMemcpyAsync(const_cast<float*>(Fdev("batch.refPos")), pos.data(), pos.size() * sizeof(float),
                       cudaMemcpyHostToDevice, STREAM));
    int device, sms, threads;
    CK(cudaGetDevice(&device));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    CK(cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor, device));
    rows = Rows((uint32_t)seed);
    gpu = Stream((uint32_t)seed, sms * (threads / 256));
    active = true;
    return true;
  }
};

// Keep the four independent accumulators and the reduction order of the
// strided mean over the compact atom axis. Padding never enters the sum.
__global__ void centerK(const float* x, const int* slots, int count, size_t dense, float* center) {
  __shared__ float partial[512];
  int i = threadIdx.x, c = blockIdx.x % 3;
  x += blockIdx.x / 3 * dense * 3;
  float v[4] = {};
  for (int a = i, j = 0; a < count; a += blockDim.x, ++j)
    v[j % 4] += x[slots[a] * 3 + c];
  partial[i] = ((v[0] + v[1]) + v[2]) + v[3];
  for (int d = blockDim.x / 2; d; d >>= 1) {
    __syncthreads();
    if (i < d) partial[i] += partial[i + d];
  }
  if (!i) center[blockIdx.x] = partial[0] * __fdiv_rn(1.f, (float)count);
}

// Elementwise operations round separately in the release. Keep these
// boundaries even in an AF3 build compiled with --use_fast_math.
__global__ void augmentK(const float* x, const float* center, const float* rot,
                         const float* shift, const int* slots, int count, size_t dense,
                         float* noisy, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  size_t sample = i / count, at = (sample * dense + slots[i % count]) * 3;
  float a = x[at] - center[sample * 3];
  float b = x[at + 1] - center[sample * 3 + 1];
  float c = x[at + 2] - center[sample * 3 + 2];
  #pragma unroll
  for (int j = 0; j < 3; ++j) {
    const float* r = rot + sample * 9 + 3 * j;
    float v = __fmul_rn(r[0], a) + __fmul_rn(r[1], b) + __fmul_rn(r[2], c);
    noisy[at + j] = (v + shift[sample * 3 + j]) + noisy[at + j];
  }
}

__global__ void updateK(float* x, const float* noisy, const float* den, float hat, float dt, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = noisy[i] + __fmul_rn(dt, __fdiv_rn(noisy[i] - den[i], hat));
}

inline void schedule(std::vector<double>& levels, double sigmaMin, double sigmaMax, double rho) {
  int steps = (int)levels.size() - 1;
  float* device = scratch<float>("sample.nucleo.levels", steps);
  karras(STREAM, device, steps, sigmaMin, sigmaMax, rho);
  auto values = download(device, steps);
  std::copy(values.begin(), values.end(), levels.begin());
  levels[steps] = 0;
}

struct Sampler {
  int ns = 0, count = 0, height = 0;
  size_t dense = 0;
  int* slots = nullptr;
  float *rot = nullptr, *shift = nullptr;
  Stream gpu{0, 1};

  void normal(float* out, float scale, bool atoms) {
    Draw d = gpu.reserve((size_t)ns * (atoms ? count : 1) * 3);
    normals(STREAM, gpu.seed, d, atoms ? slots : nullptr, count, dense, scale, out);
  }

  void begin(Inputs& in, const std::vector<float>& mask, int samples, int steps, float scale, float* x) {
    ns = samples;
    dense = mask.size();
    gpu = in.gpu;
    RandomState& rng = in.random;
    std::vector<int> real;
    for (size_t i = 0; i < dense; ++i) if (mask[i]) real.push_back((int)i);
    count = (int)real.size();
    int width = 1;
    while (width < 32 && 2 * width <= 3 * samples) width *= 2;
    height = 1;
    while (2 * height <= count && 2 * height * width <= 512) height *= 2;
    slots = scratch<int>("sample.nucleo.slots", count);
    CK(cudaMemcpyAsync(slots, real.data(), count * sizeof(int), cudaMemcpyHostToDevice, STREAM));
    std::vector<float> matrices((size_t)steps * samples * 9);
    for (size_t i = 0; i < matrices.size(); i += 9) {
      auto r = rng.rotation();
      std::copy(r.begin(), r.end(), matrices.begin() + i);
    }
    rot = scratch<float>("sample.nucleo.rot", matrices.size());
    CK(cudaMemcpyAsync(rot, matrices.data(), matrices.size() * sizeof(float), cudaMemcpyHostToDevice, STREAM));
    shift = scratch<float>("sample.nucleo.shift", (size_t)samples * 3);
    CK(cudaMemsetAsync(x, 0, ns * dense * 3 * sizeof(float), STREAM));
    normal(x, scale, true);
  }

  void augment(int step, float previous, float hat, float scale, const float* x, float* noisy, float* center) {
    float amplitude = scale * std::sqrt(std::max(0.f, hat * hat - previous * previous));
    centerK<<<3 * ns, height, 0, STREAM>>>(x, slots, count, dense, center);
    normal(shift, 1.f, false);
    // A zero amplitude still consumes its draw.
    normal(noisy, amplitude, true);
    size_t items = (size_t)count * ns;
    augmentK<<<blocks(items), 256, 0, STREAM>>>(x, center, rot + (size_t)step * ns * 9,
                                                shift, slots, count, dense, noisy, items);
  }
};
}  // namespace nucleo
