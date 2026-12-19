"""Portable discovery output. No member retains a cache, optimizer, or training tensor."""
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np

from epde.optimizers.pareto import nondominated_mask


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, dict):
        return {k: _json_value(v) for k, v in value.items()}
    return value


def _encode_number(value):
    if isinstance(value, float) and not math.isfinite(value):
        return {'$float': str(value)}
    return value


def _map_numbers(value, decode=False):
    if isinstance(value, dict):
        if decode and value.keys() == {'$float'}:
            return float(value['$float'])
        return {k: _map_numbers(v, decode) for k, v in value.items()}
    if isinstance(value, list):
        return [_map_numbers(v, decode) for v in value]
    return value if decode else _encode_number(value)


def _term(term):
    return [dict(label=f.label, family=f.ftype, derivative=_json_value(f.deriv_code),
                 parameters={spec['name']: _json_value(f.params[i])
                             for i, spec in f.params_description.items()})
            for f in term.structure]


def _equation(eq):
    fitted = eq.weights_final_evald
    target = eq.target_idx if fitted else None
    terms = [dict(factors=_term(term), coefficient=(
        float(eq.weights_final[eq.weight_index(i, target)]) if fitted else None))
             for i, term in enumerate(eq.structure) if i != target]
    return dict(variable=eq.main_var_to_explain, text=eq.text_form, target_index=target,
                target=_term(eq.target) if fitted else None, terms=terms,
                intercept=float(eq.intercept) if fitted else None)


def _system(system):
    result = dict(equations=[_equation(eq) for eq in system.vals],
                  objectives=np.atleast_1d(system.obj_fun).astype(float).tolist())
    labels = getattr(system, 'objective_labels', None)
    if labels is not None:
        if len(labels) != len(result['objectives']):
            raise ValueError('Objective label count differs from the number of objective values.')
        result['objective_labels'] = _json_value(labels)
    return result


def _front_positions(systems):
    if not systems:
        return []
    values = np.asarray([system['objectives'] for system in systems], dtype=float)
    eligible = np.flatnonzero(np.isfinite(values).all(axis=1))
    return eligible[nondominated_mask(values[eligible])].tolist()


@dataclass
class DiscoveryResult:
    """Detached equations and measurements from one search.

    For built-in objective layouts, each fitted record has an objective_labels
    list aligned with its objectives. Each label names the metric and variable,
    and per-record labels also identify the trajectory. Older result files and
    custom readers without a label schema can omit objective_labels.

    With native history capture, ``candidate_history['systems']`` contains the
    portable fitted states, including dominated systems. An ID indexes the
    corresponding list. Distinct states retain separate IDs even when all
    objective values tie. Repeated observations of an identical state share
    its ID. A family's ID follows the search's structural equality.

    In ``events``, epoch zero is initialization. A proposal ID leads to its
    ordered pre-fit equations in ``supports[proposals[id]['support_id']]``.
    A fit ID is the index of the fit event that observed that state for the
    proposal. An offer rejected before a complete fit has no fit ID.
    ``active_ids`` identify final survivors. ``terminal_ids`` follow the
    reported levels or ranking, which can include NSGA-II archive members.
    Both lists retain multiplicity and have corresponding front-ID lists.
    Only complete, finite, unstamped fits enter the cumulative front.

    Results from older files, custom optimizers/directors, or searches with
    ``record_candidate_history=False`` have ``candidate_history=None``.
    """
    mode: str
    levels: list
    ranked: list
    variable_fronts: dict
    measurements: list
    candidate_history: Optional[dict] = None

    @classmethod
    def from_search(cls, search):
        population = search._resulting_population
        levels, ranked, fronts = [], [], {}
        if search.multiobjective_mode:
            from epde.optimizers.nsga.per_variable import variable_front_report
            levels = [[_system(system) for system in level] for level in population]
            systems = (search.optimizer.reported_front() if hasattr(search.optimizer, 'reported_front')
                       else [s for level in population for s in level])
            projected, labels = variable_front_report(systems)
            for key, items in projected.items():
                fronts[key] = []
                for eq, values in items:
                    row = dict(equation=_equation(eq), objectives=list(values))
                    if key in labels:
                        row['objective_labels'] = _json_value(labels[key])
                    fronts[key].append(row)
        else:
            ranked = [_system(system) for system in population]
        measurements = [dict(trajectory=_json_value(key), variable=variable, **_json_value(info))
                        for (key, variable), info in search.measurement_summary.items()]
        recorder = getattr(search, '_candidate_history', None)
        history = None
        if recorder is not None:
            if search.multiobjective_mode:
                terminal = [s for level in population for s in level]
                records = [s for level in levels for s in level]
                active = search.optimizer.pareto_levels.population
            else:
                terminal, records, active = population, ranked, population
            history = recorder.export(terminal, records, active)
        return cls('multiobjective' if search.multiobjective_mode else 'single', levels, ranked,
                   fronts, measurements, history)

    @property
    def front(self):
        """All finite, numerically nondominated systems across the exported levels.

        Compare every stored objective by exact minimization. Keep all ties in
        level traversal order. Single-objective results return the first ranked system.
        """
        if self.mode == 'single':
            return self.ranked[:1]
        systems = [system for level in self.levels for system in level]
        return [systems[i] for i in _front_positions(systems)]

    @property
    def cumulative_front(self):
        """Members of the front over recorded fits, or None when history is unavailable."""
        if self.candidate_history is None:
            return None
        systems = self.candidate_history['systems']
        return [systems[i] for i in self.candidate_history['cumulative_front_ids']]

    @property
    def intersection(self):
        """Per-target structures and sharing tiers, or None without an opt-in comparison."""
        return (self.candidate_history or {}).get('intersection')

    def as_dict(self):
        return dict(schema_version=2, **_map_numbers({k: getattr(self, k) for k in self.__dataclass_fields__}))

    @classmethod
    def from_dict(cls, record):
        if record.get('schema_version') not in (1, 2):
            raise ValueError('Unsupported EPDE result schema')
        return cls(**{k: _map_numbers(record[k], decode=True) for k in cls.__dataclass_fields__ if k in record})

    def save(self, path):
        Path(path).write_text(json.dumps(self.as_dict(), allow_nan=False), encoding='utf-8')

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding='utf-8')))
