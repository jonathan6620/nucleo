#!/usr/bin/env bash
# Run from the isolated Dell benchmark root. The harness checks every live pause
# file, GPU headroom and the exclusive lock for each foreground batch.
set -euo pipefail
if [ "$#" -ne 4 ]; then
  echo "usage: bash check_prefixes.sh REFERENCE BUILD NEW_PREFIX SAMPLE_COUNT" >&2
  exit 2
fi
: "${STUDY:?set STUDY to the Dell study directory}"
: "${VALIDATION:?set VALIDATION to the Dell validation directory}"
: "${CUDA_HOME:?set CUDA_HOME to the selected toolkit}"
case "$4" in 1|5) ;; *) exit 2 ;; esac
ref=$1
variant=$2
tag=$3
samples=$4
test "$ref" != "$variant"
for ((lo=16;lo<=193;lo+=16)); do
  hi=$((lo+15))
  if ((hi>193)); then hi=193; fi
  jobs=$(seq -s, -f 'p%03g' "$lo" "$hi")
  id="$tag-$samples-$lo"
  for build in "$ref" "$variant"; do
    /usr/bin/python3 -I tools/bench.py --lock "$STUDY/dell_xps/gpu_cycle.lock" \
      --pause "$STUDY/PAUSED" --pause "$VALIDATION/PAUSED" --pause "$VALIDATION/impl135/PAUSED" \
      "$id-$build" "$build" "$jobs" --samples "$samples" --steps 8 --recycles 0
  done
  /usr/bin/python3 -I - "results/$id-$ref" "results/$id-$variant" "$lo" "$hi" "$samples" <<'PY'
import json, pathlib, sys
a,b = [json.loads((pathlib.Path(d)/"receipt.json").read_bytes()) for d in sys.argv[1:3]]
lo,hi,samples = map(int,sys.argv[3:])
if a["binary"] == b["binary"] or a["jobs"] != b["jobs"] or [j[0] for j in a["jobs"]] != [f"p{i:03d}" for i in range(lo,hi+1)]:
    raise SystemExit("Mismatched builds or inputs")
expected = (hi-lo+1)*{1:3,5:19}[samples]
if a["outputs"]!=b["outputs"] or len(a["outputs"])!=expected:
    delta=[p for p in set(a["outputs"]) | set(b["outputs"]) if a["outputs"].get(p)!=b["outputs"].get(p)]
    raise SystemExit(f"Different files at {lo}-{hi}, samples={samples}: {sorted(delta)[:10]}")
print(f"PASS {lo}-{hi} samples={samples}, {expected} files",flush=True)
PY
done
