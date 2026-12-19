"""Capture physical rows of plain equations while the search owns its caches."""
from copy import deepcopy
import json

import numpy as np

from epde.interface.results import _term
from epde.structure.evaluation_rows import resolve_context, slot_of, term_columns


def _snapshot(columns, key, values):
    """Terms in a fixed measurement slot have one column per trajectory."""
    if key not in columns:
        columns[key] = np.array(values, dtype=np.float64, copy=True).reshape(-1)
    elif not np.array_equal(columns[key], values, equal_nan=True):
        raise ValueError('A column changed within the same trajectory and measurement slot.')
    return columns[key]


class EquationDesign:
    """One support, in the same column order as its portable equation.

    Each sample is (trajectory ID, feature matrix, target, raw row weights).
    The caller chooses how to weight trajectories when pooling the rows.
    """

    def __init__(self, variable, target, features, samples, *, _columns=None):
        self.variable = variable
        self.target = deepcopy(target)
        self.features = deepcopy(tuple(features))
        columns = {} if _columns is None else _columns
        # Include the exact parameters and product order, as in native history.
        terms = [json.dumps(term, sort_keys=True) for term in (self.target, *self.features)]
        self._blocks = {}
        for record, X, y, weights in samples:
            if record in self._blocks:
                raise ValueError(f'Duplicate trajectory ID {record!r}.')
            X = np.asarray(X, dtype=np.float64)
            y = np.asarray(y, dtype=np.float64).reshape(-1)
            weights = np.asarray(weights, dtype=np.float64).reshape(-1)
            if X.shape != (y.size, len(self.features)) or not y.size or y.size != weights.size:
                raise ValueError('Expected matching rows and one column per feature.')
            vectors = tuple(_snapshot(columns, (variable, record, term), values)
                            for term, values in zip(terms, (y, *X.T)))
            w = _snapshot(columns, (variable, record, None), weights)
            self._blocks[record] = (vectors, w)
        if not self._blocks:
            raise ValueError('An equation design needs at least one trajectory.')

    @property
    def samples(self):
        """Assemble fresh matrices without exposing the shared column storage."""
        result = []
        for record, (vectors, weights) in self._blocks.items():
            y, *features = vectors
            X = np.column_stack(features) if features else np.empty((y.size, 0), dtype=np.float64)
            result.append((record, X, y.copy(), weights.copy()))
        return tuple(result)


class EquationRows:
    """Store each distinct column once per measurement slot for one discovery.

    Capture during plain fitting or native history registration. Reading the
    designs needs no live equation, tensor cache or active search. Keep this
    in the recorder, outside the portable discovery output.
    """

    def __init__(self):
        self._columns = {}
        self._systems = {}

    def offer(self, variable, target, features, samples):
        """Capture a support before the native coefficient or rank checks."""
        return EquationDesign(variable, target, features, samples, _columns=self._columns)

    def record(self, system_id, system):
        """Snapshot a complete fit in the active search runtime."""
        context = resolve_context()
        self._systems[system_id] = tuple(self._capture(eq, context) for eq in system.vals)

    def _capture(self, equation, context):
        slot = slot_of(equation, context)
        weights = context.row_weights(slot, 'dm')
        terms = list(equation.structure)
        target = terms.pop(equation.target_idx)
        targets = term_columns(target, slot, context)
        features = [_term(term) for term in terms]
        columns = [term_columns(term, slot, context) for term in terms]
        # Equation.intercept can alias the explicit unit token already in terms.
        # Only the trailing layout slot can add a separate implicit intercept.
        if equation.weights_final[-1] != 0:
            features.append([dict(label='1', family='intercept', derivative=None, parameters={})])
            columns.append({key: np.ones_like(y) for key, y in targets.items()})
        samples = []
        for key in context.manager.trajecatoryIDs:
            y = targets[key]
            X = (np.column_stack([col[key] for col in columns]) if columns
                 else np.empty((y.size, 0), dtype=np.float64))
            samples.append((key, X, y, weights[key]))
        return self.offer(equation.main_var_to_explain, _term(target), features, samples)

    def equations(self, system_id):
        """Return the fitted designs in native equation order."""
        return self._systems[system_id]
