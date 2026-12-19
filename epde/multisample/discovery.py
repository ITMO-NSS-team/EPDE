"""Opt-in native discovery of shared supports on EPDE's actual measurement rows."""
from dataclasses import dataclass
from copy import deepcopy
import json
from typing import Callable, Mapping, Optional

import numpy as np

from .fit import CoefficientIntersector, RecordEvaluator, exact_fraction
from .structure import StructuralIntersector
from .coupled import coupled_test


@dataclass(frozen=True)
class MultisampleIntersection:
    """Options for search.discover(data, intersection=...).

    radii maps trajectory IDs to independently justified residual L2 bounds
    in the unscaled native row metric. Alternatively, calibration receives
    (trajectory, variable, target, features, X, y, row_weights) and returns
    keyword arguments for RecordEvaluator. Do not estimate a radius from the
    residual of the very candidate being tested.

    share(variable, term) selects complete factor lists to share in the
    optional partial tier. groups binds shared columns within groups only.
    The universal tier always requires one vector across all trajectories.

    system_measurements(trajectory, equations) supplies one affine map for
    each complete native system. Return (residual, jacobian, sensor_radius)
    or None. Use a simultaneous bound in the original sensor space because
    discovery has already seen these observations. This separate diagnostic
    does not replace per-equation fits or filter the native population.
    """
    radii: Optional[Mapping] = None
    share: Optional[Callable] = None
    groups: Optional[Mapping] = None
    calibration: Optional[Callable] = None
    probe_deletions: bool = False
    include_size: bool = True
    system_measurements: Optional[Callable] = None

    def __post_init__(self):
        if self.system_measurements is not None and not callable(self.system_measurements):
            raise TypeError("system_measurements must supply a system map")
        if not isinstance(self.include_size, bool):
            raise TypeError("include_size must be boolean")
        if self.radii is not None and self.calibration is not None:
            raise ValueError("Choose radii or a calibration callback")
        if self.share is not None and not callable(self.share):
            raise TypeError("share must select whole terms by variable and factor list")


def _identity(term):
    return json.dumps(term, sort_keys=True, allow_nan=False, separators=(',', ':'))


def _portable(fit, keys):
    # JSON object keys would silently conflate e.g. integer 1 and string "1".
    records = []
    for key in keys:
        row = dict(trajectory=key, coefficients=fit["coefficients"][key],
                   residual=fit["residuals"][key], ratio=fit["ratios"][key])
        if 'exact_coefficients' in fit:
            row['exact_coefficients'] = fit['exact_coefficients'][key]
        if fit.get('certificate'):
            row['dual_weight'] = fit['certificate'].get(key, '0')
        if 'record_tests' in fit:
            row['measurement_test'] = fit['record_tests'][key]
        records.append(row)
    result = dict(status=fit['status'], rank=fit['rank'], parameters=fit['parameters'], records=records)
    if 'reason' in fit:
        result['reason'] = fit['reason']
    return result


class _Analysis:
    """Transient collector scoped to one candidate history."""

    def __init__(self, options, keys):
        from epde.interface.multisample_rows import EquationRows
        self.options = options
        self.keys = tuple(keys)
        self.rows = EquationRows()
        self.charts = {}
        self.system_tests = []
        if options.radii is not None and not set(options.radii) <= set(self.keys):
            raise ValueError("Unknown trajectory in radii")
        if options.groups is not None and set(options.groups) != set(self.keys):
            raise ValueError("Supply a group for every trajectory")

    def _add(self, design, source, system_id=None):
        key = (design.variable, _identity(design.target))
        terms, supports = self.charts.setdefault(key, ({}, {}))
        ids = tuple(terms.setdefault(_identity(feature), len(terms)) for feature in design.features)
        if len(set(ids)) != len(ids):
            raise ValueError("Repeated feature in native equation")
        h = frozenset(ids)
        entry = supports.setdefault(h, dict(design=design, columns=ids, sources=[], system_ids=[]))
        if source not in entry['sources']:
            entry['sources'].append(source)
        if system_id is not None:
            entry['system_ids'].append(system_id)

    def offer(self, equation, terms, columns, samples):
        from epde.interface.results import _term
        features = [_term(terms[i]) for i in columns]
        design = self.rows.offer(equation.main_var_to_explain, _term(equation.target), features,
                                 [(key, X[:, columns], y, w) for key, X, y, w in samples])
        self._add(design, "offered")

    def record(self, system_id, system):
        self.rows.record(system_id, system)
        designs = self.rows.equations(system_id)
        for design in designs:
            self._add(design, "fitted", system_id)
        if self.options.system_measurements is not None:
            self._test_system(system_id, designs, system)

    def _test_system(self, system_id, designs, system):
        from epde.interface.results import _equation
        by_key = {key: [] for key in self.keys}
        for design, fitted in zip(designs, system.vals, strict=True):
            coefficients = [t['coefficient'] for t in _equation(fitted)['terms']]
            if len(design.features) > len(coefficients):
                coefficients.append(float(fitted.weights_final[-1]))
            if len(coefficients) != len(design.features):
                raise ValueError("Coefficient and design column counts disagree")
            for key, X, y, weights in design.samples:
                if all(np.isfinite(v).all() for v in (X, y, weights, coefficients)):
                    by_key[key].append(dict(variable=design.variable, target=deepcopy(design.target),
                                            features=deepcopy(design.features), X=X, y=y,
                                            weights=weights, coefficients=tuple(coefficients)))
        records = []
        for key, rows in by_key.items():
            if len(rows) != len(designs):
                test = dict(status='unresolved', reason='missing_rows')
            else:
                chart = self.options.system_measurements(key, tuple(rows))
                if chart is None:
                    test = dict(status='unresolved', reason='missing_system_map')
                else:
                    residual, jacobian, radius = chart
                    test = coupled_test(residual, jacobian, radius=radius)
            records.append(dict(trajectory=key, test=test))
        self.system_tests.append(dict(system_id=system_id, records=records))

    def _inspect(self, design, columns, children):
        policy, records = self.options, {}
        for key, X, y, weights in design.samples:
            if not (np.isfinite(X).all() and np.isfinite(y).all()):
                continue
            if policy.calibration is None:
                kwargs = dict(weights=weights, radius=(policy.radii or {}).get(key))
            else:
                kwargs = policy.calibration(key, design.variable, design.target,
                                            design.features, X.copy(), y.copy(), weights.copy())
            records[key] = RecordEvaluator(X, y, **kwargs)
        tiers = {'structure': dict(shared=())}
        if policy.share is not None or policy.groups is not None:
            cols = tuple(i for i, t in enumerate(design.features)
                         if policy.share is None or policy.share(design.variable, t))
            tiers['partial'] = dict(shared=cols, groups=policy.groups)
        tiers['universal'] = dict(shared=None)
        if set(records) != set(self.keys):
            return {name: dict(status='unresolved', reason='missing_rows', records=[])
                    for name in tiers}
        result = {}
        for name, binding in tiers.items():
            def starts():
                # A child witness is only a proposal. Re-evaluate the exact
                # zero-extension with the parent's own metric and calibration.
                for child in children:
                    old = child['fits'][name]
                    if old['status'] != 'witness':
                        continue
                    candidate = {}
                    for row in old['records']:
                        values = dict(zip(child['columns'], map(exact_fraction, row['exact_coefficients'])))
                        candidate[row['trajectory']] = [values.get(j, 0) for j in columns]
                    yield candidate
            fit = CoefficientIntersector.fit(records, starts=starts(), **binding)
            result[name] = _portable(fit, self.keys)
            if name == 'partial':
                result[name]['shared_columns'] = list(binding['shared'])
        return result

    def _deletions(self, design):
        samples = design.samples
        for dropped in range(len(design.features)):
            keep = [i for i in range(len(design.features)) if i != dropped]
            yield self.rows.offer(design.variable, design.target,
                                  [design.features[i] for i in keep],
                                  [(k, X[:, keep], y, w) for k, X, y, w in samples])

    def report(self):
        from epde.interface.results import _json_value
        charts = []
        for (variable, target), (terms, supports) in self.charts.items():
            queue = list(supports)
            ids = {h: i for i, h in enumerate(queue)}
            tiers = {}
            for h in queue:
                entry = supports[h]
                design = entry['design']
                if self.options.probe_deletions and h:
                    for child in self._deletions(design):
                        support = frozenset(terms[_identity(t)] for t in child.features)
                        if support not in ids:
                            self._add(child, "deletion")
                            ids[support] = len(queue)
                            queue.append(support)
            rows = [None] * len(queue)
            for h in sorted(queue, key=len):
                entry = supports[h]
                index = ids[h]
                children = [rows[ids[h - {j}]] for j in entry['columns'] if h - {j} in ids]
                fits = self._inspect(entry['design'], entry['columns'], children)
                rows[index] = dict(id=index, columns=list(entry['columns']), sources=entry['sources'],
                                   system_ids=entry['system_ids'], fits=fits)
                for name, fit in fits.items():
                    state = fit["status"]
                    scores = ()
                    if state == 'witness':
                        scores = tuple(r['ratio'] for r in fit['records'])
                    tiers.setdefault(name, {})[h] = dict(status=state, objectives=scores)
            summary = {}
            for name, states in tiers.items():
                # Already joint feasibility verdicts. Preserve every individual
                # residual coordinate, including ties, in trajectory order.
                result = StructuralIntersector.intersect({'panel': states},
                                                        include_size=self.options.include_size)
                view = {tag: [ids[h] for h in result[tag]]
                        for tag in ('minimal', 'provisional', 'front', 'full_front')}
                view['nesting_conflicts'] = [[ids[g], ids[h]] for g,h in result['nesting_conflicts']]
                for h, obj in result['objectives'].items():
                    rows[ids[h]]['fits'][name]['objectives'] = list(obj)
                summary[name] = view
            charts.append(dict(variable=variable, target=json.loads(target),
                               terms=[json.loads(t) for t in terms], supports=rows, tiers=summary))
        return _json_value(dict(trajectories=list(self.keys), charts=charts,
                                system_tests=self.system_tests, include_size=self.options.include_size,
                                groups=([self.options.groups[k] for k in self.keys]
                                        if self.options.groups is not None else None)))
