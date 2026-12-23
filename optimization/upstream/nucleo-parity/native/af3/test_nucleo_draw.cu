// nvcc -std=c++17 -arch=native af3/test_nucleo_draw.cu af3/src/nucleo_draw.cu -o test_draw
// Reference words captured independently on sm_89, CUDA 12.9. Compile without --use_fast_math.
#include "src/nucleo_draw.cuh"
#include <cstdio>
#include <cstdlib>

#define CUDA_OK(call) do { cudaError_t rc = (call); if (rc != cudaSuccess) { \
  std::fprintf(stderr, "line %d: %s\n", __LINE__, cudaGetErrorString(rc)); std::exit(1); \
} } while (0)

static void check(size_t n, int i, uint32_t actual, uint32_t expected) {
  if (actual == expected) return;
  std::fprintf(stderr, "size %zu, index %d: got %08x, expected %08x\n", n, i, actual, expected);
  std::exit(1);
}

int main() {
  constexpr int sizes[] = {3,15,36,8191,40000,128000};
  constexpr uint32_t ref[][5] = {
    {0xbeae7c08,0xc0097755,0x3fb4fb71,0xc0097755,0x3fb4fb71},
    {0x3ea2f546,0x3f0995f6,0xbf39ae7f,0xbf531ca1,0x3f138b83},
    {0x3ef6fd05,0x3fd73342,0xbe07db3d,0xbf26e8b2,0x3f839274},
    {0xbe305ccd,0xc002d9d9,0xbf158334,0xbe9c1018,0xbe983714},
    {0x401643ae,0xbfc99012,0xbf2ccce7,0x3fa81bee,0x3fe70f47},
    {0xbfa9ea93,0x40242b8a,0x3ebe3f15,0xbf40307a,0xbf769686},
  };
  float* out;
  int* slots;
  CUDA_OK(cudaMalloc(&out, 128000*sizeof(float)));
  CUDA_OK(cudaMalloc(&slots, 2*sizeof(int)));
  nucleo::Stream gpu(404, 120);
  gpu.next = 80; // ten randperm(2) calls
  std::vector<uint32_t> words(128000);
  for (int j = 0; j < 6; ++j) {
    int n = sizes[j], idx[] = {0,1,2,n/2,n-1};
    nucleo::normals(nullptr, gpu.seed, gpu.reserve(n), nullptr, 0, 0, 1.f, out);
    CUDA_OK(cudaMemcpy(words.data(), out, n*sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 5; ++i) check(n, idx[i], words[idx[i]], ref[j][i]);
  }
  check(0, 0, (uint32_t)gpu.next, 108);

  // Two samples of two atoms. Dense slot 1 must neither consume a draw nor be written.
  int real[] = {0, 2};
  auto draw = gpu.reserve(12);
  CUDA_OK(cudaMemcpy(slots, real, sizeof(real), cudaMemcpyHostToDevice));
  nucleo::normals(nullptr, gpu.seed, draw, nullptr, 0, 0, 1.f, out);
  uint32_t compact[12];
  CUDA_OK(cudaMemcpy(compact, out, sizeof(compact), cudaMemcpyDeviceToHost));
  CUDA_OK(cudaMemset(out, 0, 18*sizeof(float)));
  nucleo::normals(nullptr, gpu.seed, draw, slots, 2, 3, 1.f, out);
  CUDA_OK(cudaMemcpy(words.data(), out, 18*sizeof(float), cudaMemcpyDeviceToHost));
  for (int i = 0; i < 18; ++i) {
    int within = i % 9;
    check(18, i, words[i], within / 3 == 1 ? 0 : compact[i / 9 * 6 + within % 3 + (within >= 6 ? 3 : 0)]);
  }

  int idx[] = {0,1,2,51,99,117,198,199};
  uint32_t levels[] = {0x45200000,0x451b5899,0x4516cefd,0x43ebf010,0x426b89a5,0x41b1f390,0x3c16a911,0x3bfbf840};
  nucleo::karras(nullptr, out, 200, .0004, 160, 7);
  CUDA_OK(cudaMemcpy(words.data(), out, 200*sizeof(float), cudaMemcpyDeviceToHost));
  for (int i = 0; i < 8; ++i) check(200, idx[i], words[idx[i]], levels[i]);
  CUDA_OK(cudaFree(slots));
  CUDA_OK(cudaFree(out));
  std::puts("Nucleo Gaussian words, stream offsets, dense scatter and Karras levels passed");
}
