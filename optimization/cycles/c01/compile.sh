#!/usr/bin/env bash
# Compile the cycle01 native stack; do not import it or launch any GPU work.
set -euo pipefail
cycle_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$cycle_dir/toolchain/env.sh"
export CUDA_VISIBLE_DEVICES=''
python3 - "$cycle_dir" <<'PY'
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

cycle = Path(sys.argv[1]).resolve()
attempt = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
receipt_dir = cycle / 'build_receipts' / attempt
receipt_dir.mkdir(parents=True, exist_ok=False)
shutil.copyfile(cycle / 'compile.sh', receipt_dir / 'compile.sh')
source = cycle / 'stack_stage.cu'
fp8 = cycle / 'native_source/af3/src/fp8pair.cu'
exports = receipt_dir / 'exports.map'
exports.write_text('{\n  global: native_stack_*;\n  local: *;\n};\n')
output = receipt_dir / 'stack_stage.so'
log = receipt_dir / 'compile.log'

def digest(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()

inputs = [{'path': str(path), 'sha256': digest(path)} for path in (source, fp8, exports)]
command = [
    str(Path(os.environ['CUDA_HOME']) / 'bin/nvcc'),
    '-ccbin', os.environ['CXX'], '-O1', '-std=c++17',
    '-gencode=arch=compute_89,code=sm_89', '--default-stream', 'per-thread',
    '-Xcompiler=-fPIC,-fvisibility=hidden,-fvisibility-inlines-hidden',
    '--shared', '-I' + str(cycle / 'native_source/af3/src'),
    str(source), str(fp8),
    '-Xlinker=--no-undefined', '-Xlinker=--version-script=' + str(exports),
    '-L' + str(Path(os.environ['CUDA_HOME']) / 'lib64'),
    '-Xlinker=-rpath', '-Xlinker=' + str(Path(os.environ['CUDA_HOME']) / 'lib64'),
    '-lcublas', '-lcublasLt', '-ldl', '-o', str(output),
]
receipt = {
    'schema_version': 1, 'started_utc': attempt, 'status': 'compiling',
    'argv': command, 'cwd': str(cycle), 'log': str(log), 'timeout_seconds': 600,
    'gpu_execution': False, 'library_imported': False, 'inputs': inputs,
    'source_archives': json.loads((cycle / 'source_archives/c01-source_archives.json').read_text()),
    'environment': {key: os.environ[key] for key in (
        'CC', 'CXX', 'CUDAHOSTCXX', 'CUDA_HOME', 'TORCH_CUDA_ARCH_LIST', 'MAX_JOBS',
        'CUDA_VISIBLE_DEVICES')},
}

def save() -> None:
    content = json.dumps(receipt, indent=2) + '\n'
    (receipt_dir / 'build.json').write_text(content)
    (cycle / 'build.json').write_text(content)

save()
print(json.dumps({'status': 'compiling', 'receipt_dir': str(receipt_dir)}), flush=True)
started = time.monotonic()
try:
    with log.open('w') as handle:
        result = subprocess.run(command, cwd=cycle, stdout=handle,
                                stderr=subprocess.STDOUT, timeout=600, check=False)
    receipt['returncode'] = result.returncode
    if result.returncode:
        raise RuntimeError(f'nvcc exited {result.returncode}: {log.read_text()[-6000:]}')
    if any(digest(Path(item['path'])) != item['sha256'] for item in inputs):
        raise RuntimeError('Build inputs changed during compilation; output not published')
    checks = [
        ['nm', '-D', '--defined-only', str(output)],
        ['ldd', str(output)],
        [str(Path(os.environ['CUDA_HOME']) / 'bin/cuobjdump'), '--list-elf', str(output)],
    ]
    receipt['checks'] = []
    for index, check in enumerate(checks):
        completed = subprocess.run(check, text=True, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, check=True, timeout=30)
        check_log = receipt_dir / f'check_{index + 1}.log'
        check_log.write_text(completed.stdout)
        receipt['checks'].append({'argv': check, 'log': str(check_log), 'returncode': 0})
        if index == 0:
            symbols = [line.split()[-1] for line in completed.stdout.splitlines() if line.strip()]
            if not symbols or any(not name.startswith('native_stack_') for name in symbols):
                raise RuntimeError(f'Unexpected exported host symbols: {symbols}')
            receipt['exported_symbols'] = symbols
        if index == 1 and 'not found' in completed.stdout:
            raise RuntimeError('A linked runtime library was not resolved')
        if index == 2 and '.sm_89.' not in completed.stdout:
            raise RuntimeError('No sm_89 cubin found')
    target = cycle / 'stack_stage.so'
    if target.exists():
        shutil.copy2(target, receipt_dir / 'previous_stack_stage.so')
    staged = cycle / f'.stack_stage.{attempt}.so'
    shutil.copy2(output, staged)
    staged.replace(target)
    receipt['output'] = {'path': str(target), 'receipt_copy': str(output),
                         'bytes': output.stat().st_size, 'sha256': digest(output)}
    receipt['status'] = 'compile_link_verified_no_gpu_execution'
except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
    receipt['status'] = 'blocked'
    receipt['error'] = str(exc)
finally:
    receipt['elapsed_seconds'] = round(time.monotonic() - started, 3)
    receipt['completed_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    save()
    print(json.dumps({key: receipt.get(key) for key in (
        'status', 'elapsed_seconds', 'output', 'error')}), flush=True)
raise SystemExit(0 if receipt['status'] == 'compile_link_verified_no_gpu_execution' else 1)
PY
