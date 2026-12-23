#pragma once
#include <cuda_runtime.h>
#include "nucleo_rng.h"

namespace nucleo {
void normals(cudaStream_t stream, uint32_t seed, Draw d, const int* slots, size_t count,
             size_t dense, float scale, float* out);
void karras(cudaStream_t stream, float* levels, int steps, double sigmaMin, double sigmaMax, double rho);
}  // namespace nucleo
