// Read converter record names and dimensions from stdin. No tensor data is needed.
#include "af3_weights.h"
#include <iostream>
#include <sstream>

int main() {
  lf::weights::Shapes input;
  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream stream(line);
    std::string key;
    if (!(stream >> key) || input.has(key)) {
      std::cerr << "Missing or duplicate record name in " << line << '\n';
      return 2;
    }
    auto& shape = input.shape[key];
    long long dim;
    while (stream >> dim) {
      if (dim <= 0) return 2;
      shape.push_back(dim);
    }
    if (!stream.eof()) return 2;
  }
  if (input.shape.size() != 361) {
    std::cerr << "Expected 361 Nucleo records, found " << input.shape.size() << '\n';
    return 2;
  }
  try {
    for (const auto& row : lf::weights::af3WeightLines("nucleo1", input)) std::cout << row << '\n';
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
