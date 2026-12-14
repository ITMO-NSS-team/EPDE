"""A system whose equations restate one relation: an equation that follows from the others.

The lv fronts filled with systems whose two equations are one relation twice -- the sum identity
u' + v' = 20 (u - v) beside its own time derivative: each equation a valid identity of the data, the
system the dynamics of u + v alone. Such a system is refused (its following equation is re-rolled); a
system of identities that together still pin down every law is kept.

Equation i follows from the others when its residual ``target - sum_j c_j term_j - c_0`` is a
combination of the other equations' residuals, each multiplied by 1, a field, or a factor of equation i,
and of their first derivatives along every axis -- the identity scorer's test. Every field, every
derivative of a field (mixed ones included) and every coordinate is an independent random value; the
coordinates are drawn over the data's axis ranges, so a factor like cos(7e-5 x), 1 to nine digits on the
data, is not taken for 1. Columns are unit-normalised. The fitted coefficients are inexact, so "is a
combination" is a relative residual below ``search_config.REDUNDANCY_RTOL``: a restated relation leaves the
coefficients' error (about 1e-3 on the lv fronts), an independent law leaves one of order 1.

Fields, their derivatives, grids, harmonics and stored factors with a declared jet symbol are
differentiated here. An active factor of unknown meaning leaves the test off: that, and data with no registered axis ranges,
are warned of once per fit (:func:`reset` re-arms the warning).
"""
import warnings
from typing import List, Optional

import numpy as np

import epde.globals as global_var
from epde.structure.evaluation_rows import accepts_context, resolve_context

#: Random points: at least this many, and four per basis column.
_MIN_POINTS = 64
#: The draws are the module's own, so the test leaves the search's random stream untouched.
_SEED = 20261022

_REPORTED = set()  # Standalone procedural calls without a search context.

_NO_RANGES = 'the data have no registered axis ranges.'
_NOT_DIFFERENTIATED = ('a token of the system is of a kind the test does not differentiate (it differentiates '
                       'fields, their derivatives, grid tokens and sin / cos).')


def reset(*, context=None) -> None:
    """Forget the reasons already reported, so that the next fit reports them again."""
    context = resolve_context(context)
    (_REPORTED if context is None else context.redundancy_warnings).clear()


def _off(reason: str, context) -> list:
    """[], the test's result when it cannot run; the reason is warned of once until :func:`reset`."""
    reported = _REPORTED if context is None else context.redundancy_warnings
    if reason not in reported:
        reported.add(reason)
        warnings.warn('The test for an equation that follows from the other equations of its system is off: '
                      + reason, global_var.EPDEUsageWarning, stacklevel=3)
    return []


def _param(factor, name, default):
    for idx, description in factor.params_description.items():
        if description['name'] == name:
            return float(factor.params[idx])
    return default


class _Jet(object):
    """Independent random values, at ``n`` points, of every field and derivative (keyed by the
    variable and its per-axis derivative orders) and of every coordinate (over its data range)."""

    def __init__(self, n: int, ranges: list, rng):
        self.n, self.ranges, self._rng, self._values = n, ranges, rng, {}

    def field(self, variable, orders: tuple) -> np.ndarray:
        key = ('field', variable, orders)
        if key not in self._values:
            self._values[key] = self._rng.standard_normal(self.n)
        return self._values[key]

    def coordinate(self, axis: int) -> np.ndarray:
        key = ('coordinate', axis)
        if key not in self._values:
            lo, hi = self.ranges[axis]
            self._values[key] = self._rng.uniform(lo, hi, self.n) if hi > lo else np.full(self.n, float(lo))
        return self._values[key]


def validated_jet_symbols(labels, symbols, ndim=None):
    """Validate declarations, including axis bounds when the grid is known."""
    if not isinstance(symbols, dict) or not set(symbols).issubset(labels):
        raise ValueError('jet_symbols must map declared token labels to symbols')

    def axis(label, value):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f'Invalid jet axis {value!r} for stored token {label!r}')
        if ndim is not None and value >= ndim:
            raise ValueError(f'Invalid jet axis {value!r} for stored token {label!r} on a {ndim}-dimensional grid')
        return int(value)

    result = {}
    for label, symbol in symbols.items():
        if not isinstance(symbol, (list, tuple)) or not symbol:
            raise ValueError(f'Invalid jet symbol for {label}: {symbol!r}')
        kind = symbol[0]
        if kind == 'field' and len(symbol) == 3 and isinstance(symbol[1], str) and symbol[1]:
            if not isinstance(symbol[2], (list, tuple)):
                raise ValueError('Field derivative axes must be a sequence')
            result[label] = (kind, symbol[1], tuple(axis(label, a) for a in symbol[2]))
        elif kind in ('coordinate', 'reciprocal') and len(symbol) == 2:
            result[label] = (kind, axis(label, symbol[1]))
        elif kind in ('sin', 'cos') and len(symbol) == 3 and np.isfinite(float(symbol[2])):
            result[label] = (kind, axis(label, symbol[1]), float(symbol[2]))
        else:
            raise ValueError(f'Invalid jet symbol for {label}: {symbol!r}')
    return result


def _factor(factor, jet: _Jet, ndim: int):
    """``(value, [d value / d x_a for every axis a])`` of ``factor`` on the jet, or None for a kind of
    token this test does not differentiate."""
    power = _param(factor, 'power', 1.0)
    zero = np.zeros(jet.n)
    if getattr(factor, 'status', {}).get('standalone_only', False):
        return np.ones(jet.n), [zero] * ndim
    symbol = getattr(factor, 'status', {}).get('jet_symbols', {}).get(getattr(factor, 'label', None))
    if symbol is None:
        if factor.deriv_code is not None:
            symbol = ('field', factor.variable, tuple(a for a in factor.deriv_code if a is not None))
        elif factor.ftype == 'grids':
            symbol = ('coordinate', int(_param(factor, 'dim', 0)))
        elif factor.ftype == 'trigonometric' and factor.label in ('sin', 'cos'):
            symbol = (factor.label, int(_param(factor, 'dim', 0)), _param(factor, 'freq', 1.0))
        else:
            return None
    if symbol[0] == 'field':
        variable, axes = symbol[1:]
        orders = tuple(axes.count(a) for a in range(ndim))
        base = jet.field(variable, orders)
        grads = [jet.field(variable, tuple(order + (k == a) for k, order in enumerate(orders)))
                 for a in range(ndim)]
    else:
        kind, axis = symbol[:2]
        x = jet.coordinate(axis)
        if kind == 'coordinate':
            base, slope = x, np.ones(jet.n)
        elif kind == 'reciprocal':
            base = np.divide(1.0, x, out=np.zeros_like(x), where=np.abs(x) > 1e-12)
            slope = -base ** 2
        else:
            freq = symbol[2]
            arg = freq * x
            base, slope = (np.sin(arg), freq * np.cos(arg)) if kind == 'sin' else (
                np.cos(arg), -freq * np.sin(arg))
        grads = [slope if a == axis else zero for a in range(ndim)]
    value = base ** power
    return value, [power * base ** (power - 1) * grad for grad in grads]


def _term(term, jet: _Jet, ndim: int):
    parts = [_factor(factor, jet, ndim) for factor in term.structure]
    if any(part is None for part in parts):
        return None
    value = np.prod([v for v, _ in parts], axis=0)
    grads = []
    for a in range(ndim):
        grad = np.zeros(jet.n)
        for k, (_, part_grads) in enumerate(parts):
            others = [v for l, (v, _) in enumerate(parts) if l != k]
            grad = grad + part_grads[a] * (np.prod(others, axis=0) if others else 1.0)
        grads.append(grad)
    return value, grads


def _residual(equation, jet: _Jet, ndim: int):
    """``(residual, [its derivative along every axis])`` of a fitted equation on the jet, or None."""
    tgt = equation.target_idx
    weights = np.asarray(equation.weights_final, dtype=float)
    target = _term(equation.structure[tgt], jet, ndim)
    if target is None:
        return None
    value, grads = target[0].copy(), [g.copy() for g in target[1]]
    for idx, term in enumerate(equation.structure):
        if idx == tgt:
            continue
        coef = weights[equation.weight_index(idx, tgt)]
        if coef == 0:
            continue
        evaluated = _term(term, jet, ndim)
        if evaluated is None:
            return None
        value -= coef * evaluated[0]
        grads = [g - coef * eg for g, eg in zip(grads, evaluated[1])]
    return value - weights[-1], grads


def _axis_ranges(context=None) -> Optional[list]:
    """(min, max) of every axis over the registered trajectories' inner grids: the samples
    manager's memoised ``TrajectoriesManager.axis_ranges``."""
    manager = context.manager if context is not None else getattr(global_var, 'samples_manager', None)
    return manager.axis_ranges() if hasattr(manager, 'axis_ranges') else None


@accepts_context
def redundant_equations(equations: list, ranges: list = None, order: list = None, *, context=None) -> List[int]:
    """Positions of the fitted ``equations`` (one system) that follow from the others, tested in order:
    an equation found to follow is left out of the others for the ones after it, so a relation stated
    twice loses one statement. [] for one equation, or (with a warning, see the module docstring) when the
    data have no axis ranges or a token cannot be differentiated here.
    ``ranges`` -- (min, max) per axis -- default to the registered data's.

    ``order`` (a permutation of the positions) tests in that order instead. The random points are the
    same for every order: they are drawn by the test in the equations' own order, which runs first, and
    the permuted test reuses them; its positions come back sorted, and the own order's result when the
    two agree."""
    from epde.interface import search_config
    if len(equations) < 2:
        return []
    context = resolve_context(context)
    ranges = ranges if ranges is not None else _axis_ranges(context)
    if not ranges:
        return _off(_NO_RANGES, context)
    ndim = len(ranges)
    fields = sorted({eq.main_var_to_explain for eq in equations})
    rng = np.random.default_rng(_SEED)
    # Columns per test: (1 + fields + factors of the equation) multiples of every other equation plus
    # its derivatives; the largest equation bounds the factor count.
    widest = max(sum(len(term.structure) for term in eq.structure) for eq in equations)
    n = max(_MIN_POINTS, 4 * (len(equations) - 1) * (1 + len(fields) + widest + ndim))
    jet = _Jet(n, ranges, rng)
    residuals = [_residual(eq, jet, ndim) for eq in equations]
    if any(r is None for r in residuals):
        return _off(_NOT_DIFFERENTIATED, context)

    def tested(sequence) -> list:
        redundant = []
        for i in sequence:
            eq = equations[i]
            value = residuals[i][0]
            scale = np.linalg.norm(value)
            if not np.isfinite(scale) or scale == 0:
                continue
            multipliers = [np.ones(n)] + [jet.field(var, (0,) * ndim) for var in fields]
            for term in eq.structure:
                for factor in term.structure:
                    evaluated = _factor(factor, jet, ndim)
                    # A zero-weight term is left out of the residual, so it may hold a token this test
                    # does not differentiate; such a factor is no multiplier.
                    if evaluated is not None:
                        multipliers.append(evaluated[0])
            columns = []
            for j, (other, grads) in enumerate(residuals):
                if j == i or j in redundant:
                    continue
                columns.extend(m * other for m in multipliers)
                columns.extend(grads)
            if not columns:
                continue
            basis = np.stack(columns, axis=1)
            norms = np.linalg.norm(basis, axis=0)
            keep = np.isfinite(norms) & (norms > 0)
            if not keep.any():
                continue
            basis = basis[:, keep] / norms[keep]
            coef, *_ = np.linalg.lstsq(basis, value / scale, rcond=None)
            if np.linalg.norm(value / scale - basis @ coef) < search_config.REDUNDANCY_RTOL:
                redundant.append(i)
        return redundant

    own = tested(range(len(equations)))
    if order is None or list(order) == list(range(len(equations))):
        return own
    permuted = sorted(tested(order))
    return permuted if permuted != sorted(own) else own
