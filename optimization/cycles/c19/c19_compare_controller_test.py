"""CPU-only C19 comparison supervision controls; no CUDA or remote work."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

DRIVER = Path('/private/tmp/compare_driver.py')
HELPER = Path('/Users/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/cycles/c19/controller_cleanup_test.py')


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def controller(root: Path, scenario: str) -> None:
    helper = load(HELPER, 'cleanup_helpers')
    driver = load(DRIVER, 'compare_driver')
    driver.ROOT = root / 'cycle'
    driver.ROOT.mkdir()
    calls: list[str] = []

    def record(name: str) -> None:
        assert not (root / 'child.json').exists(), 'NVML touched while child was active'
        calls.append(name)

    def memory(_handle: int) -> Any:
        record('memory')
        if scenario == 'nvml_exception':
            raise RuntimeError('Injected prelaunch NVML failure')
        return SimpleNamespace(free=6 << 30)

    def count() -> int:
        record('count')
        return 1

    def handle(index: int) -> int:
        record('handle')
        return index

    def processes(_handle: int) -> list[Any]:
        record('processes')
        return []

    sys.modules['pynvml'] = SimpleNamespace(
        nvmlInit=lambda: record('init'),
        nvmlShutdown=lambda: record('shutdown'),
        nvmlDeviceGetCount=count,
        nvmlDeviceGetHandleByIndex=handle,
        nvmlDeviceGetComputeRunningProcesses=processes,
        nvmlDeviceGetMemoryInfo=memory,
    )
    signal.signal(signal.SIGTERM, driver.interrupted)
    signal.signal(signal.SIGINT, driver.interrupted)
    result: dict[str, Any] = {'scenario': scenario}
    with (root / 'child.log').open('w') as log:
        try:
            code, guard = driver.bounded_worker(
                [sys.executable, '-B', str(HELPER), '--role', 'child', '--root', str(root)],
                log,
                0.5 if scenario == 'timeout' else 20,
            )
            result.update(returncode=code, guard=guard)
        except Exception as exc:
            result.update(exception=type(exc).__name__, message=str(exc))
    if scenario != 'nvml_exception':
        child = helper.wait_for(root / 'child.json')
        try:
            os.waitpid(child['pid'], os.WNOHANG)
            result['child_reaped'] = False
        except ChildProcessError:
            result['child_reaped'] = True
    result.update(nvml_calls=calls, torch_imported='torch' in sys.modules)
    helper.save(root / 'result.json', result)


def classification(driver: Any) -> list[dict[str, Any]]:
    proof = {
        'all_bitwise_equal': True,
        'canonical_count': 737,
        'canonical_records': [{'bitwise_equal': True} for _ in range(737)],
        'gathers': [{'bitwise_equal': True} for _ in range(11)],
        'derived_copies_and_pair_folds': [{'bitwise_equal': True} for _ in range(8)],
    }
    data: dict[str, Any] = {
        'schema': 'nucleo_denoiser_compare_v1', 'helper_sha256': driver.HELPER_SHA,
        'arguments': {'tokens': 128}, 'limits': {'relative_rms': 1e-4, 'scaled_max': 1e-3},
        'entry_provenance': {'receipt_sha256': driver.ENTRY_SHA},
        'native_build': {'receipt_sha256': driver.BUILD_SHA},
        'device_guard': {'failure': None, 'other_compute_pids': [], 'required_free_bytes': 1 << 30,
                         'minimum_observed_free_bytes': 2 << 30, 'samples': 5},
        'construction_and_operand_proof': proof, 'post_warm_operand_proof': copy.deepcopy(proof),
        'boundaries': {'count': 36, 'observed_vs_plain_bitwise_equal': True},
        'native_final': {'wh_count': 0, 'warmed': 1, 'preparation_calls': 14, 'warm_calls': 1, 'step_calls': 12},
        'panels': [], 'status': 'numerical_failure', 'equivalent': False, 'timings': [],
    }
    for panel in ('original', 'changed_coordinates', 'changed_sigma', 'original_reset'):
        suffix = '_reset_bitwise' if panel == 'original_reset' else '_changed_differs'
        row = {'panel': panel, 'controls': {arm + suffix: True for arm in driver.ARMS}}
        row.update({metric: {'passed': False} for metric in driver.METRICS})
        data['panels'].append(row)
    cases: list[tuple[str, Any, int, str]] = [('strict_failure', data, 1, 'numerical_failure')]
    for label, modify in (
        ('failure_with_timing', lambda d: d.update(timings=[{}])),
        ('failure_with_trace', lambda d: d.update(trace={'passed': True})),
        ('missing_panel', lambda d: d['panels'].pop()),
        ('failed_reset', lambda d: d['panels'][-1]['controls'].update(native_uncached_reset_bitwise=False)),
        ('failed_guard', lambda d: d['device_guard'].update(failure='floor')),
        ('bad_operand', lambda d: d['post_warm_operand_proof']['canonical_records'][0].update(bitwise_equal=False)),
    ):
        bad = copy.deepcopy(data)
        modify(bad)
        cases.append((label, bad, 1, 'failed'))
    good = copy.deepcopy(data)
    good.update(status='completed', equivalent=True, trace={'passed': True, 'ranges': [{}, {}]})
    for row in good['panels']:
        for metric in driver.METRICS:
            row[metric]['passed'] = True
    frozen = {'allocator': {'num_alloc_retries': 0, 'num_ooms': 0}, 'native': {'warmed': 1}}
    good['frozen_resources'] = frozen
    checks = ['before_trace', 'after_trace']
    for index in range(6):
        arms = ['original_uncached', 'native_uncached']
        if index % 2:
            arms.reverse()
        good['timings'].append({'round': index, 'order': arms, 'gpu_ms': {arm: 2.0 for arm in arms},
                                'wall_ms': {arm: 3.0 for arm in arms}})
        for arm in arms:
            checks.extend(['before_timing_' + arm, 'after_timing_' + arm])
    good['resource_checks'] = [dict(label=label, **copy.deepcopy(frozen)) for label in checks]
    cases.append(('complete_equivalent', good, 0, 'equivalent'))
    for label, modify in (
        ('missing_resource_check', lambda d: d['resource_checks'].pop()),
        ('changed_allocator', lambda d: d['resource_checks'][-1]['allocator'].update(num_ooms=1)),
        ('nonfinite_timing', lambda d: d['timings'][0]['gpu_ms'].update(native_uncached=float('inf'))),
        ('wrong_order', lambda d: d['timings'][1].update(order=['original_uncached', 'native_uncached'])),
    ):
        bad = copy.deepcopy(good)
        modify(bad)
        cases.append((label, bad, 0, 'failed'))
    for value in (None, [], {}, {'schema': []}, {'schema': 'nucleo_denoiser_compare_v1'}):
        cases.append(('malformed_' + str(len(cases)), value, 0, 'failed'))
    result = []
    for name, value, code, expected in cases:
        actual = driver.classify(value, code)
        assert actual == expected, (name, actual, expected)
        result.append({'case': name, 'outcome': actual, 'passed': True})
    return result


def run() -> None:
    helper = load(HELPER, 'cleanup_helpers')
    driver = load(DRIVER, 'compare_driver')
    records = []
    canary = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)
    try:
        with tempfile.TemporaryDirectory(prefix='c19-compare-check-') as temp:
            for scenario in ('timeout', 'pause', 'outer_sigterm', 'nvml_exception'):
                root = Path(temp) / scenario
                root.mkdir()
                process = subprocess.Popen([sys.executable, '-B', __file__, '--root', str(root),
                                            '--scenario', scenario], start_new_session=True)
                try:
                    if scenario != 'nvml_exception':
                        child = helper.wait_for(root / 'child.json')
                        grandchild = helper.wait_for(root / 'grandchild.json')
                        if scenario == 'pause':
                            (root / 'cycle/PAUSED').touch()
                        elif scenario == 'outer_sigterm':
                            os.kill(process.pid, signal.SIGTERM)
                    assert process.wait(timeout=12) == 0
                    record = helper.wait_for(root / 'result.json')
                    assert record['nvml_calls'] == ['init', 'count', 'handle', 'processes', 'memory', 'shutdown']
                    assert not record['torch_imported']
                    assert canary.poll() is None and helper.alive(canary.pid)
                    if scenario == 'nvml_exception':
                        assert record['exception'] == 'RuntimeError' and not (root / 'child.json').exists()
                    else:
                        assert record['child_reaped'] and not helper.alive(child['pid']) and not helper.alive(grandchild['pid'])
                        assert helper.wait_for(root / 'grandchild_reaped.json')['returncode'] == -signal.SIGTERM
                        if scenario == 'outer_sigterm':
                            assert record['exception'] == 'InterruptedError'
                        else:
                            assert record['returncode'] == 124
                            assert record['guard']['outer_nvml_samples_during_worker'] == 0
                    record.update(passed=True, unrelated_canary_alive=True)
                    records.append(record)
                finally:
                    helper.stop_owned(process)
                    if (root / 'child.json').exists():
                        try:
                            os.killpg(json.loads((root / 'child.json').read_text())['pid'], signal.SIGKILL)
                        except ProcessLookupError:
                            pass
    finally:
        helper.stop_owned(canary)
    helper.save(Path('/private/tmp/c19_compare_controller_receipt.json'), {
        'passed': True, 'driver_sha256': driver.sha(DRIVER), 'source': __file__,
        'gpu_or_dell_work': False, 'real_nvml_used': False,
        'cleanup': records, 'classification': classification(driver),
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path)
    parser.add_argument('--scenario')
    args = parser.parse_args()
    if args.root is None:
        run()
    else:
        controller(args.root, args.scenario)
