// Published Nucleo inputs use NumPy's legacy random stream. The same stream
// continues in the sampler after every reference conformer has been drawn.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace nucleo {
struct RandomState {
  std::mt19937 mt;
  explicit RandomState(uint32_t seed) : mt(seed) {}

  double uniform() {
    uint32_t hi = mt() >> 5, lo = mt() >> 6;
    return (hi * 67108864. + lo) * 0x1p-53;
  }

  // A quaternion always consumes two full pairs of normal variates.
  void pair(double& first, double& second) {
    double x, y, s;
    do {
      x = 2 * uniform() - 1;
      y = 2 * uniform() - 1;
      s = x * x + y * y;
    } while (s >= 1 || !s);
    double f = std::sqrt(-2 * std::log(s) / s);
    first = y * f;
    second = x * f;
  }

  std::array<double, 9> rotation() {
    double x, y, z, w;
    pair(x, y);
    pair(z, w);
    double n = std::sqrt(x*x + y*y + z*z + w*w);
    x /= n; y /= n; z /= n; w /= n;
    return {x*x-y*y-z*z+w*w, 2*(x*y-z*w), 2*(x*z+y*w),
            2*(x*y+z*w), y*y-x*x-z*z+w*w, 2*(y*z-x*w),
            2*(x*z-y*w), 2*(y*z+x*w), z*z-x*x-y*y+w*w};
  }
};

struct Atom { const char* name; float xyz[3]; };
inline const Atom bases[4][24] = {
#include "nucleo_rna.inc"
};

// The release centres in float32, translates in double, then rotates.
// Accept canonical nucleotides only. Match by name so a missing 5' OP3 or
// a different dense layout cannot shift the subsequent noise draws.
inline bool reference(RandomState& rng, int tokens, int dense, const int* types, const int* names,
                      const float* mask, const float* real, std::vector<float>& pos) {
  pos.assign((size_t)tokens * dense * 3, 0.f);
  for (int t = 0; t < tokens; ++t) {
    int id = types[t] - 22;
    if (id < 0 || id > 3) return false;
    float center[3] = {};
    int count = 0;
    for (int slot = t * dense; slot < (t + 1) * dense; ++slot) {
      if (mask[slot] != real[slot]) return false;
      if (!mask[slot]) continue;
      std::string name;
      for (int i = 0; i < 4; ++i) {
        int c = names[slot * 4 + i];
        if (c > 0 && c < 64) name += (char)(32 + c);
      }
      const Atom* a = nullptr;
      for (const Atom& candidate : bases[id]) {
        if (candidate.name && name == candidate.name) { a = &candidate; break; }
      }
      if (!a) return false;
      for (int j = 0; j < 3; ++j) {
        pos[slot * 3 + j] = a->xyz[j];
        center[j] += a->xyz[j];
      }
      ++count;
    }
    if (count == 0) return false;
    for (float& x : center) x /= count;
    double shift[3] = {2 * rng.uniform() - 1, 2 * rng.uniform() - 1, 2 * rng.uniform() - 1};
    auto r = rng.rotation();
    for (int slot = t * dense; slot < (t + 1) * dense; ++slot) {
      if (!mask[slot]) continue;
      float* row = pos.data() + slot * 3;
      double p[3];
      for (int j = 0; j < 3; ++j) p[j] = (row[j] - center[j]) + shift[j];
      for (int j = 0; j < 3; ++j) row[j] = (float)(r[j*3]*p[0] + r[j*3+1]*p[1] + r[j*3+2]*p[2]);
    }
  }
  return true;
}

// Counter positions in units of uint32 words. One CUDA thread emits a
// four-vector at a time, with successive components a grid stride apart.
struct Draw {
  uint64_t offset;
  size_t size;
  int grid;
};
struct Stream {
  uint32_t seed;
  int maxBlocks;
  uint64_t next = 0;
  Stream(uint32_t seed, int maxBlocks) : seed(seed), maxBlocks(maxBlocks) {}
  Draw reserve(size_t n, int unroll = 4) {
    if (n == 0) return {next, 0, 0};
    int grid = (int)std::min<size_t>(maxBlocks, (n + 255) / 256);
    Draw draw{next, n, grid};
    next += ((n - 1) / ((size_t)grid * 256 * unroll) + 1) * 4;
    return draw;
  }
};

// Philox4x32-10. Used only for the small host-side sort that selects MSA
// rows. The much larger diffusion draws use CUDA's curand_normal4 directly.
inline std::array<uint32_t, 4> words(uint32_t seed, uint64_t lane, uint64_t offset) {
  uint32_t x = (uint32_t)(offset >> 2), y = (uint32_t)(offset >> 34);
  uint32_t z = (uint32_t)lane, w = (uint32_t)(lane >> 32), a = seed, b = 0;
  for (int j = 0; j < 10; ++j) {
    uint64_t p = 0xd2511f53ull * x, q = 0xcd9e8d57ull * z;
    x = (uint32_t)(q >> 32) ^ y ^ a;
    y = (uint32_t)q;
    z = (uint32_t)(p >> 32) ^ w ^ b;
    w = (uint32_t)p;
    a += 0x9e3779b9u;
    b += 0xbb67ae85u;
  }
  return {x, y, z, w};
}

struct Rows {
  std::mt19937 cpu;
  explicit Rows(uint32_t seed) : cpu(seed) {
    cpu.discard(2);  // DataLoader iterator seed
  }

  std::vector<int> select(Stream& gpu, int n, int limit) {
    if (n <= 0 || limit <= 0) return {};
    int count = std::min(limit, (int)(cpu() % n) + 1);
    // Random integer keys, radix sorted on just enough bits to keep
    // collisions infrequent. Resolve equal keys with a local shuffle.
    int bits = (int)std::ceil(std::log2(n - (6. * n * n + 1) / (12 * std::log(.9))));
    uint64_t mask = bits >= 64 ? UINT64_MAX : (1ull << bits) - 1;
    // Both 32- and 64-bit keys span a wide enough range to draw two
    // 64-bit integers per thread, packed as (x,y) and (z,w).
    Draw d = gpu.reserve(n, 2);
    size_t stride = d.grid * 256;
    std::vector<uint64_t> key(n);
    std::vector<int> order(n);
    for (int i = 0; i < n; ++i) {
      auto w = words(gpu.seed, i % stride, d.offset + 4 * (i / stride / 2));
      int j = 2 * ((i / stride) % 2);
      uint64_t raw = ((uint64_t)w[j] << 32) | w[j + 1];
      uint64_t v = bits <= 32 ? raw % UINT32_MAX + (1u << 31) : raw % UINT64_MAX + (1ull << 63);
      // CUB treats the high bit of a full signed key as the sign.
      if (bits == 32) v ^= 1u << 31;
      if (bits >= 64) v ^= 1ull << 63;
      key[i] = v & mask;
      order[i] = i;
    }
    std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return key[i] < key[j]; });
    for (int i = 0, j; i < n; i = j) {
      j = i + 1;
      while (j < n && key[order[j]] == key[order[i]]) ++j;
      for (int k = j - 1; k > i; --k) {
        int at = j - 1 - k;
        uint32_t v = words(gpu.seed, i, gpu.next + 4 * (at / 4))[at % 4];
        std::swap(order[k], order[i + v % (k - i + 1)]);
      }
    }
    gpu.next += (n + 3ull) & ~3ull;
    order.resize(count);
    return order;
  }
};
}  // namespace nucleo
