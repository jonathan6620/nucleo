// Host-only probe. Compile against the same checkout as cf-af3.
#include <iostream>
#include "nucleo_rng.h"

int main(int argc, char** argv) {
  if (argc != 4) return 2;
  int seed = std::stoi(argv[1]), n = std::stoi(argv[2]), limit = std::stoi(argv[3]);
  if (seed < 0 || n < 1 || n > 5000 || limit < 1 || limit > n) return 2;
  // All pools here fit in the first grid on the Dell (at most 20 blocks).
  nucleo::Stream stream(seed, 20);
  nucleo::Rows rows(seed);
  for (int pass = 0; pass < 4; ++pass) {
    for (int i : rows.select(stream, n, limit)) std::cout << i << ' ';
    std::cout << '\n';
  }
}
