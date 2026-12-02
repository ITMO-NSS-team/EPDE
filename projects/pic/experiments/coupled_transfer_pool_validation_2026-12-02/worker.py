"""Observe one ordinary release-package search on the sealed full-record protocol."""

import argparse
from collections import OrderedDict
from contextlib import ExitStack
from dataclasses import replace
import gzip
from hashlib import sha256
from io import TextIOWrapper
import json
import os
from pathlib import Path
import sys
from time import perf_counter, process_time
from unittest.mock import patch
from weakref import ref

from scan_trace import ScanTrace


HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent


def json_hash(payload):
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return sha256(encoded).hexdigest()


def write_trace(path, payload):
    pending = path.with_suffix('.pending')
    with pending.open('wb') as file:
        with gzip.GzipFile(filename='', mode='wb', fileobj=file, mtime=0, compresslevel=3) as stream:
            with TextIOWrapper(stream, encoding='utf8') as text:
                json.dump(payload, text, separators=(',', ':'), allow_nan=False)
    pending.replace(path)


class LogicalFitCache(OrderedDict):
    """Mirror skipped scorer notifications while preserving the native fitted value cache."""

    def __init__(self, fit_order, replay_point):
        super().__init__()
        self.order = fit_order
        self.replay_point = replay_point
        self.notifications = {}

    def __contains__(self, key):
        if super().__contains__(key):
            for point_id in self.notifications[key]:
                self.replay_point(point_id)
            return True
        self.start = len(self.order)
        return False

    def __setitem__(self, key, value):
        self.notifications[key] = tuple(self.order[self.start:])
        super().__setitem__(key, value)

    def popitem(self, last=True):
        key, value = super().popitem(last)
        del self.notifications[key]
        return key, value


def search(checkout, destination, dataset, seed, noise, blind, budget, package_hash, treatment):
    experiment_root = checkout / 'projects/pic/experiments'
    sys.path[:0] = [str(checkout), str(checkout / 'projects/pic'),
                    str(experiment_root / 'epoch_full_record_2026-11-23'),
                    str(EXPERIMENTS / 'live_confirmation_2026-12-01'),
                    str(EXPERIMENTS / 'exact_fit_reuse_2026-12-02')]

    import epde
    from epde import _loop_stats
    from epde.operators.common.objectives import LOSS_NAN_VAL
    from epde.optimizers.nsga import per_variable
    from epde.optimizers.nsga.operators import AppendUpdater, NSGASelection
    from epde.optimizers.nsga.optimizer import NSGAOptimizer, _fitted_identity
    from epoch_settings import OPTIONS, live, trial, whole_record
    from counters import measure

    if Path(epde.__file__).resolve().parent != checkout / 'epde':
        raise RuntimeError(f'Unexpected release package at {epde.__file__}')
    if blind and dataset != 'kdv_cossin':
        raise ValueError('Only forced KdV has a registered hidden-column comparison')
    observer = None
    epoch = 0
    profile_active = False
    passive_front = None
    checkpoints, attempts, fit_order, fit_elapsed, fit_origin, settings = [], [], [], [], [], {}
    first_handovers = {}
    witnessed = {}
    initial = {}
    started = perf_counter()
    cpu_started = process_time()
    scanned = ScanTrace(lambda: (epoch, observer.calls, observer.system_events))

    class OriginObserver:
        def __init__(self, context):
            self.context = context
            self.active = None

        def get(self, *args):
            return self.context.get(*args)

        def set(self, value):
            token = self.context.set(value)
            if value is not None:
                if self.active is not None:
                    raise RuntimeError('Unexpected nested cross-slot proposal')
                self.active = dict(
                    index=len(attempts) + 1, mechanism='cross_slot_reorientation', after_epoch=epoch,
                    start_call=observer.calls, start_elapsed_seconds=perf_counter() - started,
                    start_system_events=observer.system_events,
                    provenance=value, scored_points=[], handovers=[], fitted_handovers=[], placement=[],
                    profile_solves=0,
                )
                attempts.append(self.active)
            return token

        def reset(self, token):
            if self.active is not None:
                self.active['end_call'] = observer.calls
                self.active['end_elapsed_seconds'] = perf_counter() - started
                self.active = None
            self.context.reset(token)

    bridge = OriginObserver(per_variable.reorientation_origin)

    class Recorder(trial.Trial):
        def record_point(self, point_id):
            fit_order.append(point_id)
            fit_elapsed.append(perf_counter() - started)
            origin = 'historical_profile' if profile_active else bridge.active['index'] if bridge.active else 'native'
            fit_origin.append(origin)
            if bridge.active is not None and not profile_active:
                bridge.active['scored_points'].append((point_id, self.calls))

        def evaluated(self, equation):
            super().evaluated(equation)
            self.record_point(self.point_ids[self.key(equation)])

        def replay_point(self, point_id):
            self.calls += 1
            self.full_cost.append(self.cost)
            self.record_point(point_id)

        def profile(self, *args):
            nonlocal profile_active
            profile_active = True
            try:
                return super().profile(*args)
            finally:
                profile_active = False

        def hand_over(self, system):
            combo = super().hand_over(system)
            if combo is None:
                return None
            event = self.system_events - 1
            attempt = bridge.active if not profile_active else None
            origin = 'historical_profile' if profile_active else attempt['index'] if attempt else 'native'
            if combo not in first_handovers:
                first_handovers[combo] = (combo, event, self.calls, epoch, perf_counter() - started, origin)
            if attempt is not None:
                attempt['handovers'].append((combo, event))
                provenance = attempt['provenance']
                destination_slot = provenance['destination_slot']
                fitted = {row[0]: row[1:] for row in _fitted_identity(system)}
                target, rhs, _ = fitted[destination_slot]
                attempt['fitted_handovers'].append(dict(
                    event=event, exact_orientation=(target == provenance['target']
                        and sorted(term for term, _ in rhs) == sorted(provenance['rhs'])),
                    other_slots_preserved=all(fitted[row[0]] == row[1:] for row in provenance['recipient_system']
                                              if row[0] != destination_slot),
                ))
                witnessed[id(system)] = ref(system), combo, attempt
            return combo

        def run(self, arm, seed_key, part, *, experiment):
            with patch.object(live.plain_fit, '_versions', self.fit):
                experiment()
            if self.extra != sum(row['fits'] for row in self.profiles):
                raise RuntimeError('Incorrect historical profile work log')
            return dict(
                arm=arm, profiles=self.profiles, checkpoint=self.started_at, work=self.work,
                frequency_seconds=self.seconds, extra_fits=self.extra, gain_columns=0, hashes={},
                full_cost=self.full_cost, system_cost=[self.system_cost[c] for c in sorted(self.systems)],
                fit_elapsed=fit_elapsed, fit_origin=fit_origin,
            )

    def observe(variables):
        nonlocal observer
        observer = Recorder(variables, enabled=True)
        return observer

    def combo_of(system):
        points = []
        for variable in observer.variables:
            equation = system.vals[variable]
            if (not live.plain_fit._fitted(equation)
                    or max(equation.fitness_value, equation.coefficients_stability) >= LOSS_NAN_VAL):
                return None
            points.append(observer.point_ids.get(observer.key(equation)))
        return tuple(points) if None not in points else None

    def traceable(system):
        item = witnessed.get(id(system))
        if item is not None and item[0]() is system and combo_of(system) == item[1]:
            return item
        return None

    original_append = AppendUpdater.apply
    original_select = NSGASelection.apply
    original_truncate = NSGAOptimizer._truncate
    original_optimize = NSGAOptimizer.optimize
    original_init = live.U.EpdeSearch.__init__
    original_fit = live.U.EpdeSearch.fit
    original_start_fit = live.plain_fit.start_fit
    original_load = live.load_data
    pending_placement = {}

    def initialize(search_instance, /, *args, **kwargs):
        return original_init(search_instance, *args, **kwargs, cross_slot_reorientation=treatment == 'on')

    def select(selection, objective, arguments):
        if not initial:
            initial.update(calls=observer.calls, system_events=observer.system_events,
                           population=[combo_of(member) for member in objective.population])
        return original_select(selection, objective, arguments)

    def append(updater, objective, arguments):
        system, _ = objective
        outcome = original_append(updater, objective, arguments)
        match = traceable(system)
        if match is not None:
            _, combo, attempt = match
            record = dict(system=combo, status='admitted', survived_batch=False)
            attempt['placement'].append(record)
            pending_placement[id(system)] = record
        return outcome

    def truncate(optimizer):
        outcome = original_truncate(optimizer)
        if pending_placement:
            for member in optimizer.pareto_levels.population:
                placement = pending_placement.get(id(member))
                if placement is not None:
                    placement['survived_batch'] = True
            pending_placement.clear()
        return outcome

    def optimize(optimizer, epochs, early_stopping_callback=None, *, start_epoch=0, epoch_observer=None):
        if early_stopping_callback is not None:
            raise RuntimeError('Passive observer would disable the production exact-fit cache')

        def boundary(index, stopped):
            nonlocal epoch
            if stopped or index != epoch + 1:
                raise RuntimeError(f'Unexpected release epoch boundary {index}')
            if passive_front(optimizer._pareto_history[-1], index - 1):
                raise RuntimeError('Passive front observer unexpectedly requested stopping')
            if epoch_observer is not None:
                epoch_observer(index, stopped)
            epoch = index
            population = optimizer.pareto_levels.population
            checkpoints.append(dict(
                epoch=epoch, calls=observer.calls, elapsed_seconds=perf_counter() - started,
                system_events=observer.system_events, population=[combo_of(system) for system in population],
            ))
            stale = [identifier for identifier, item in witnessed.items() if item[0]() is None]
            for identifier in stale:
                del witnessed[identifier]

        return original_optimize(optimizer, epochs, None, start_epoch=start_epoch, epoch_observer=boundary)

    def fit(engine, *args, **kwargs):
        nonlocal passive_front
        passive_front = engine.optimizer_exec_params.pop('early_stopping_callback')
        effective = engine._config.evolution.cross_slot_reorientation
        if effective != (treatment == 'on'):
            raise RuntimeError(f'Release configuration disagrees with registered treatment {treatment}')
        settings['cross_slot_reorientation'] = effective
        wall, cpu = perf_counter(), process_time()
        try:
            return original_fit(engine, *args, **kwargs)
        finally:
            settings.update(fit_elapsed_seconds=perf_counter() - wall, fit_cpu_seconds=process_time() - cpu)
            engine.optimizer_exec_params['early_stopping_callback'] = passive_front

    def start_fit(seed=None, *, cache_fits=False):
        settings['exact_fit_cache_active'] = cache_fits
        original_start_fit(seed, cache_fits=cache_fits)
        if cache_fits:
            live.plain_fit.global_var.samples_manager.plain_fits = LogicalFitCache(fit_order, observer.replay_point)

    def load(name, **options):
        problem = original_load(name, **options)
        return replace(problem, extra_tokens=None, extra_arrays={}) if blind else problem

    destination.mkdir(parents=True, exist_ok=True)
    _loop_stats.reset()
    with measure() as counts, ExitStack() as stack:
        probe = per_variable.observe_reorientation.set(True)
        stack.callback(per_variable.observe_reorientation.reset, probe)
        scan_probe = per_variable.reorientation_scan_observer.set(scanned.record)
        stack.callback(per_variable.reorientation_scan_observer.reset, scan_probe)
        for target, name, override in (
            (live, 'split', whole_record), (live, 'load_data', load), (per_variable, 'reorientation_origin', bridge),
            (AppendUpdater, 'apply', append), (NSGASelection, 'apply', select), (NSGAOptimizer, '_truncate', truncate),
            (NSGAOptimizer, 'optimize', optimize), (live.U.EpdeSearch, 'fit', fit),
            (live.U.EpdeSearch, '__init__', initialize),
            (live.plain_fit, 'start_fit', start_fit),
        ):
            stack.enter_context(patch.object(target, name, override))
        live.run(dataset, seed, 'release', observer_factory=observe,
                 operator_run=lambda *args, **kwargs: observer.run(*args, **kwargs),
                 trig_factory=lambda *args: observer.family(*args),
                 destination=destination, noise_level=noise, epoch_budget=budget, loader_options=OPTIONS.get(dataset))

    if len(checkpoints) != budget or len(fit_order) != observer.calls or set(first_handovers) != observer.systems:
        raise RuntimeError('Incomplete release fit, handover, or epoch trace')
    placement_counts = {
        name: value['entries'] for name, value in _loop_stats._stats.items()
        if starts_transfer_counter(name)
    }
    trace = dict(
        dataset=dataset, seed=seed, noise_percent=noise, arm='release', checkpoints=checkpoints,
        protocol=dict(
            proposals_label_blind=True, blind=blind, scope='full_trajectory', supplied_column_removed=blind,
            baseline='fixed_grid_with_common_call_2400_profile', release_package_sha256=package_hash,
            worker_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        ),
        first_handovers=list(first_handovers.values()), attempts=attempts, initial=initial,
        clocked_reorientation_scans=scanned.snapshot(),
        prefix_sha256=json_hash(checkpoints[0]['population']),
        work=dict(
            **settings, **counts, actual_cross_slot_counters=placement_counts,
            elapsed_seconds=perf_counter() - started, process_cpu_seconds=process_time() - cpu_started,
        ),
    )
    write_trace(destination / 'handovers.json.gz', trace)


def starts_transfer_counter(name):
    lowered = name.lower()
    return 'reorient' in lowered or 'pervariable.plan.' in lowered or 'pervariable.first_fit.' in lowered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('dataset')
    parser.add_argument('seed', type=int)
    parser.add_argument('noise', type=int, choices=(0, 5))
    parser.add_argument('budget', type=int)
    parser.add_argument('package_hash')
    parser.add_argument('--blind', action='store_true')
    parser.add_argument('--treatment', choices=('on', 'off'), required=True)
    args = parser.parse_args()
    if os.environ.get('PYTHONHASHSEED') != '0':
        raise ValueError('Start the worker with PYTHONHASHSEED=0')
    sys.path[:0] = [str(EXPERIMENTS / directory)
                    for directory in ('frequency_grammar_2026-11-30', 'complementary_windows_2026-11-24')]
    from cpu_slot import cpu_slot
    from cpu_limit import cap_worker
    with cpu_slot():
        cap_worker()
        search(args.checkout.resolve(), args.destination.resolve(), args.dataset, args.seed, args.noise, args.blind,
               args.budget, args.package_hash, args.treatment)


if __name__ == '__main__':
    main()
