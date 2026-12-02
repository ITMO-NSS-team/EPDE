"""Compare full frequency fits and test a training-only fixed-grid proposal."""
import argparse
import contextlib
import csv
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns, thread_time_ns
from types import ModuleType
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[3]
sys.path.insert(0, str(ROOT.parent / 'complementary_windows_2026-11-24'))
from cpu_limit import cap_worker
cap_worker()

sys.path[:0] = [str(REPO), str(ROOT.parent / 'fitted_frequencies_2026-11-23')]
import numpy as np
from scipy.signal import detrend
import check_support
from frequency_study import blind, live
from epde.interface.token_frequencies import field_spectral_peaks, ranked_frequencies
from epde.operators.common import frequency_fit
from epde.preprocessing.weak_form import Fields
from epde.structure.weak_rows import WeakRows


def baseline():
    path = 'epde/operators/common/frequency_fit.py'
    source = subprocess.check_output(['git', '-c', f'safe.directory={REPO.as_posix()}', 'show',
                                      f'511e1c5:{path}'], cwd=REPO)
    module = ModuleType('frequency_baseline')
    exec(compile(source, path, 'exec'), module.__dict__)
    return module


def thread_clock():
    if os.name != 'nt':
        return 'thread_ns', thread_time_ns
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentThread.restype = ctypes.c_void_p
    kernel.QueryThreadCycleTime.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong)]
    thread = kernel.GetCurrentThread()
    cycles = ctypes.c_ulonglong()

    def read():
        if not kernel.QueryThreadCycleTime(thread, ctypes.byref(cycles)):
            raise ctypes.WinError(ctypes.get_last_error())
        return cycles.value

    return 'thread_cycles', read


def proposals(raw, axes, registered, noise, seed, name):
    for axis, truth in registered:
        spacing = float(np.median(np.diff(axes[axis])))
        for arm in ('native', 'detrended'):
            peaks = []
            for field in raw.values():
                values = detrend(field, axis=axis) if arm == 'detrended' else field
                peaks.extend(field_spectral_peaks(values, axis, spacing) or [])
            grid = ranked_frequencies(peaks, 'angular')[:2]
            error = min((abs(w/truth - 1) for w in grid), default=None)
            yield dict(system=name, noise=noise, seed=seed, axis=axis, truth=truth,
                       arm=arm, grid=json.dumps(list(grid)), relative_error=error,
                       hit=int(error is not None and error <= .01))


def compare_fits(problem, axes, target, features, noise, engines):
    with (ROOT / 'fit_inputs.json').open(encoding='utf-8') as stream:
        inputs = json.load(stream)[problem.name][str(noise)]
    seed = inputs['seed']
    raw = problem.noisy(noise, seed)
    assert inputs['train_hashes'] == {k: live.R.digest(v) for k, v in raw.items()}
    with patch.object(check_support, 'fit_support', side_effect=lambda eq, *args: eq):
        eq, template = check_support.fit_terms(problem, raw, inputs['plan'], target, features)
    keep = list(range(1, len(eq.structure)))
    intercept = any(not label for label in features)
    unit, read_clock = thread_clock()
    reference = None
    for rep in range(-1, 6):
        for arm in (('old', 'new') if rep % 2 == 0 else ('new', 'old')):
            rows = WeakRows({0: Fields(raw, axes)}, template.plans, [0])
            rows.fit_frequencies = True
            start = perf_counter_ns()
            before = read_clock()
            fitted = engines[arm].fit_support(eq, keep, intercept, rows)
            work = read_clock() - before
            elapsed_ms = (perf_counter_ns() - start) / 1e6
            result = None if fitted is None else [float(f.param('freq'))
                for t in fitted.structure for f in frequency_fit.fitted_factors(t)]
            current = (result, rows.frequency_solves)
            if reference is None:
                reference = current
            assert reference == current, (problem.name, noise, arm, reference, current)
            if rep >= 0:
                yield dict(system=problem.name, noise=noise, seed=seed, rep=rep, arm=arm,
                           elapsed_ms=elapsed_ms, work=work, work_unit=unit,
                           frequencies=json.dumps(result), solves=rows.frequency_solves)


def save(rows, path):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(output_dir=ROOT):
    engines = {'old': baseline(), 'new': frequency_fit}
    fits, fixed = [], []
    for name in ('duffing', 'ode', 'kdv_cossin'):
        problem = blind(live.load_data(name))
        axes = live.R.axes_of(problem)
        target, features, _ = live.R.parse(problem.truth[0])
        registered = sorted({(int(dict(params)['dim']), dict(params)['freq'])
                             for term in features for _, params in term if 'freq' in dict(params)})
        assert registered
        for noise, seeds in ((0, [923701]), (5, range(28110001, 28110013))):
            for seed in seeds:
                fixed.extend(proposals(problem.noisy(noise, seed), axes, registered, noise, seed, name))
            with open(os.devnull, 'w') as quiet, contextlib.redirect_stdout(quiet):
                fits.extend(compare_fits(problem, axes, target, features, noise, engines))
            print(name, noise, 'paired fits verified', flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    save(fits, output_dir / 'fits.csv')
    save(fixed, output_dir / 'proposals.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT)
    main(parser.parse_args().output_dir)
