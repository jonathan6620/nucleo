"""Replay the driver's seed decision on the CPU in a trusted ColabFold checkout.

This local diagnostic compiles the host expressions from the named checkout,
including the actual JSON fallback. Use the upstream test_sample_args.py with
weights for an end-to-end test. Stop on unrecognised driver layouts.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from pathlib import Path


def between(text: str, start: str, stop: str) -> str:
    if text.count(start) != 1 or stop not in text.split(start)[1]:
        raise ValueError(f"Review changed driver around {start}")
    return text[text.index(start) :].split(stop, 1)[0]


def translation_unit(driver: str) -> str:
    server = between(
        driver, "const std::string msaDraw0 = MSA_DRAW;", "serveJobs(serveDir,"
    )
    snapshot = server.split(";", 1)[1]
    job = between(
        driver,
        "if (jobSeed && !jobSeeds) seedsArg.clear();",
        "if (!affinityChain.empty() && family",
    )
    # Current main checks for duplicate seeds immediately after building
    # the list. This test extracts only the seed selection code.
    duplicate = "if (uint64_t dup = 0; findDuplicateSeed(seedList, dup))"
    resolve = between(
        driver,
        'seed = !seedGiven && M.has("job.seed")',
        duplicate if duplicate in driver else "if (embeddingsOnly && seedList.size()",
    )
    return (
        r"""
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using Seeds = std::vector<uint64_t>;
struct Metadata {
  Seeds json;
  bool has(const std::string& key) const {
    return !json.empty() && (key == "job.seed" || key == "job.seeds.count");
  }
  uint64_t meta(const std::string& key) const {
    if (key == "job.seed") return json.at(0);
    if (key == "job.seeds.count") return json.size();
    return json.at(std::stoul(key.substr(std::string("job.seeds.").size())));
  }
};

int main() {
  int failures = 0, checks = 0;
  for (unsigned mode = 0; mode < 3; ++mode) {
    bool seedGiven = mode == 1;
    const uint64_t seedArg = seedGiven ? 0 : 42;
    uint64_t seedNow = seedArg, seed = seedArg;
    const Seeds initial = mode == 2 ? Seeds{11,12} : Seeds{};
    Seeds seedList;
"""
        + snapshot
        + r"""
    auto run = [&](Seeds json, bool jobSeed, Seeds specific, Seeds expected) {
      Metadata M{json};
      const bool jobSeeds = !specific.empty();
      Seeds seedsArg = jobSeeds ? specific : initial;
      seed = jobSeed ? 7 : seedArg;
"""
        + job
        + resolve
        + r"""
      ++checks;
      if (seedList != expected) {
        ++failures;
        std::fprintf(stderr, "case %d expected first seed %llu, observed %llu\n",
         checks, (unsigned long long)expected.at(0), (unsigned long long)seedList.at(0));
      }
    };
    Seeds inherited = mode == 1 ? Seeds{0} : mode == 2 ? initial : Seeds{404,405};
    run({404,405},false,{},inherited);
    run({404,405},true,{},{7});
    run({404,405},false,{},inherited);
    run({404,405},false,{8,9},{8,9});
    run({404,405},true,{8,9},{8,9});
    run({},false,{},initial.empty() ? Seeds{seedArg} : initial);
  }
  std::printf("%d/%d seed checks passed\n",checks-failures,checks);
  return failures ? 1 : 0;
}
"""
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    source = translation_unit((args.checkout / "af3/src/af3.cu").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "check"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pedantic",
                "-x",
                "c++",
                "-",
                "-o",
                str(binary),
            ],
            input=source,
            text=True,
            check=True,
        )
        return subprocess.run([str(binary)]).returncode


if __name__ == "__main__":
    raise SystemExit(main())
