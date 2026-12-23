// Standalone translation unit. Compile with ordinary CUDA math for the
// Box-Muller transform and the Karras power, independently of AF3's fast path.
#include "nucleo_draw.cuh"
#include <curand_kernel.h>

namespace nucleo {
// Fill a tensor laid out as [sample, real atom, xyz], then scatter to
// the model's padded layout. The translations have no padding.
__global__ void normalK(uint32_t seed, Draw d, const int* slots, size_t count,
                        size_t dense, float scale, float* out) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= d.size) return;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  curandStatePhilox4_32_10_t state;
  curand_init(seed, i, d.offset, &state);
  for (; i < d.size; i += 4 * stride) {
    float4 v = curand_normal4(&state);
    float f[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      size_t k = i + j * stride;
      if (k >= d.size) break;
      size_t atom = k / 3;
      size_t dst = slots ? (atom / count * dense + slots[atom % count]) * 3 + k % 3 : k;
      out[dst] = __fmul_rn(scale, f[j]);
    }
  }
}

void normals(cudaStream_t stream, uint32_t seed, Draw d, const int* slots, size_t count,
             size_t dense, float scale, float* out) {
  normalK<<<d.grid, 256, 0, stream>>>(seed, d, slots, count, dense, scale, out);
}

__global__ void scheduleK(float* levels, int steps, float stride, float high, float delta, float rho) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= steps) return;
  float t = __fmul_rn((float)k, stride);
  float u = high + __fmul_rn(t, delta);
  levels[k] = 16.f * powf(u, rho);
}

void karras(cudaStream_t stream, float* levels, int steps, double sigmaMin, double sigmaMax, double rho) {
  double hi = std::pow(sigmaMax, 1. / rho), lo = std::pow(sigmaMin, 1. / rho);
  scheduleK<<<(steps + 255) / 256, 256, 0, stream>>>(levels, steps, 1.f / steps, (float)hi,
                                                  (float)(lo - hi), (float)rho);
}
}  // namespace nucleo
