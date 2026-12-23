// c++ -O2 -std=c++17 -ffp-contract=off af3/test_nucleo_rng.cpp -o test_rng && ./test_rng
// CPU-only release stream checks. No CUDA, checkpoint or Python required.
#include "src/nucleo_rng.h"
#include <cstdio>
#include <cstdlib>

#define REQUIRE(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::exit(1); } } while (0)

static void conformers() {
  // Compact [P, C1'] from each base, in a three-slot dense batch with a gap.
  // The reference is NumPy RandomState(404) and SciPy Rotation.random, four
  // iterations of float32 centring, uniform translation, then rotation.
  const float ref[][6] = {
    {3.16618752f, 0.29781452f, 0.25688872f, -2.66641188f, -0.76189411f, 1.42239463f},
    {-0.52308351f, -1.80501306f, 0.23060182f, 0.26441935f, 4.19128418f, -0.17016368f},
    {-0.15855834f, 2.00922823f, 1.48043370f, 1.17317402f, -2.29934454f, -2.00520897f},
    {-2.42972708f, -1.74651968f, -0.45208666f, 0.37679768f, 3.12180924f, 0.56828910f},
  };
  int types[] = {22,23,24,25}, names[48] = {};
  float mask[12] = {};
  for (int t = 0; t < 4; ++t) {
    mask[3*t] = mask[3*t+2] = 1;
    names[12*t] = 'P'-32;
    names[12*t+8] = 'C'-32;
    names[12*t+9] = '1'-32;
    names[12*t+10] = 7; // apostrophe
  }
  std::vector<float> pos;
  nucleo::RandomState state(404);
  REQUIRE(nucleo::reference(state, 4, 3, types, names, mask, mask, pos));
  for (int t = 0; t < 4; ++t) for (int k = 0; k < 3; ++k) {
    REQUIRE(std::abs(pos[9*t+k] - ref[t][k]) < 5e-7);
    REQUIRE(pos[9*t+3+k] == 0.f);
    REQUIRE(std::abs(pos[9*t+6+k] - ref[t][3+k]) < 5e-7);
  }
  auto next = state.rotation();
  REQUIRE(std::abs(next[0]+0.4197790836254243) < 1e-12);
  REQUIRE(std::abs(next[8]-0.8279694067435597) < 1e-12);
  types[0] = 26;
  REQUIRE(!nucleo::reference(state, 4, 3, types, names, mask, mask, pos));
  types[0] = 22;
  names[12] = 'Z'-32; // unknown atom, including a full base table
  REQUIRE(!nucleo::reference(state, 4, 3, types, names, mask, mask, pos));
}

static void rows(uint32_t seed, uint64_t expected) {
  // Independent original implementation. One int64 loader draw, then on
  // each pass randint(1,n+1) on CPU, randperm(n) on the GPU. The digest
  // includes every selected index, the count, and the full CUDA offset.
  nucleo::Rows source(seed);
  nucleo::Stream gpu(seed, 120); // 20 SM, 1536 resident threads per SM
  uint64_t digest = 14695981039346656037ull;
  auto add = [&](uint64_t x) { digest = (digest ^ x) * 1099511628211ull; };
  for (int n : {2,2,2,2,2,2,2,2,2,2,1,4,5,13,32,64,129,255,1024,4096,16384,30100,31000,80000}) {
    auto chosen = source.select(gpu, n, 512);
    add(gpu.next);
    add(chosen.size());
    for (int i : chosen) add(i);
  }
  REQUIRE(digest == expected);
}

int main() {
  conformers();
  rows(0, 0xa115088758ba4a94ull);
  rows(1, 0xa3865f708496f169ull);
  rows(17, 0xed3c8e81a5641f5full);
  rows(404, 0x91fa92a85852b946ull);
  rows(919, 0x8e59b4c916dafdc6ull);
  rows(UINT32_MAX, 0x5f65f9137168200full);
  std::puts("Nucleo conformers, rotations and 144 MSA draws passed");
}
