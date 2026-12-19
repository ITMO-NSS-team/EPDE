"""Intersection of explicit linear residual sets in physical coordinates.

A record supplies a fixed row transform and a calibrated L2 radius in that
metric. No Gaussian assumption or noise estimate is implicit. Feasibility
decisions use exact arithmetic on the supplied binary64 rows and metric.
"""
from collections.abc import Mapping
from fractions import Fraction
import math
from numbers import Integral
from weakref import WeakKeyDictionary

import numpy as np


def _scalar(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError("Expected finite real measurements")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Nonfinite measurement")
    if isinstance(value, Integral) and int(number) != int(value):
        raise ValueError("Integer measurement is not exactly representable in binary64")
    if isinstance(value, np.floating) and value.dtype.itemsize > np.dtype(float).itemsize and value != number:
        raise ValueError("Measurement loses precision in binary64")
    return number


def _array(values):
    # Inspect Python sequences before dtype inference can round a mixed integer list.
    if type(values) is np.ndarray and values.dtype.kind == 'f' and values.dtype.itemsize <= 8:
        out = np.asarray(values, dtype=float)
    else:
        raw = np.asarray(values, dtype=object)
        out = np.fromiter((_scalar(v) for v in raw.flat), dtype=float, count=raw.size).reshape(raw.shape)
    if not np.all(np.isfinite(out)):
        raise ValueError("Nonfinite measurement")
    return out


def _frozen(values):
    return np.frombuffer(values.tobytes(), dtype=float).reshape(values.shape)


def _root(q):
    """Take a rational square root after removing an even power of two."""
    if not q:
        return 0.
    exponent = (q.numerator.bit_length() - q.denominator.bit_length()) // 2
    unit = Fraction(2) ** exponent
    try:
        return math.ldexp(math.sqrt(float(q / (unit * unit))), exponent)
    except OverflowError:
        return math.inf


# The only writable storage is private to this module. An uninitialized object
# constructed via object.__new__ has no registration. Views cannot mutate bytes.
_BUFFERS = WeakKeyDictionary()


def _payload(record):
    if type(record) is not RecordEvaluator or record not in _BUFFERS:
        raise TypeError("Expected a constructed RecordEvaluator")
    return _BUFFERS[record]


class RecordEvaluator:
    """One explicit target y = X c, in identical units across records.

    Pass a row precision vector (weights) or a matrix left-multiplying both
    X and y (whitener), e.g. inverse Cholesky for correlated residuals.
    Radius bounds the L2 norm *after* that transform. No radius means the
    record provides an estimate only. A radius of zero asserts exact rows.

    For correlated errors in both the predictors and the target, supply
    error_map[i, j, k] = change of [X, y][i, j] per unit of error k.
    The same error vector acts in every row of a record. In this case radius
    bounds its norm. A linearized map describes only the linearized model.
    """
    __slots__ = ('__weakref__',)

    def __init_subclass__(cls, **kwargs):
        raise TypeError("RecordEvaluator cannot be subclassed")

    def __new__(cls, X, y, *, weights=None, whitener=None, radius=None, error_map=None):
        if cls is not RecordEvaluator:
            raise TypeError("Expected RecordEvaluator")
        X, y = _array(X), _array(y)
        if X.ndim != 2 or not len(X) or y.shape != (len(X),):
            raise ValueError("Expected X of shape (rows, terms) and y of shape (rows,)")
        if radius is not None:
            radius = _scalar(radius)
            if radius < 0:
                raise ValueError("Residual radius must be nonnegative")
        if sum(v is not None for v in (weights, whitener, error_map)) > 1:
            raise ValueError("Choose only one row metric or measurement error map")
        block = np.column_stack((X, -y))
        metric = None
        if weights is not None:
            w = _array(weights)
            if w.shape != y.shape or np.any(w < 0) or not w.any():
                raise ValueError("Expected nonnegative row weights with positive mass")
            metric = _frozen(w)
        if whitener is not None:
            W = _array(whitener)
            if W.ndim != 2 or W.shape[1] != len(X) or not W.any():
                raise ValueError("Expected a nonzero row transform with one column per observation")
            metric = _frozen(W)
        if error_map is not None:
            J = _array(error_map)
            if J.ndim != 3 or J.shape[:2] != block.shape or not J.shape[2]:
                raise ValueError("Expected (rows, features plus target, error coordinates)")
            metric = _frozen(J)
        obj = super().__new__(cls)
        _BUFFERS[obj] = (_frozen(block), radius, metric)
        return obj

    @property
    def radius(self):
        return _payload(self)[1]

    def evaluate(self, coefficients):
        """Replay a concrete coefficient vector, without a residual cutoff."""
        block, radius, metric = _payload(self)
        c = tuple(x if type(x) is Fraction else Fraction(_scalar(x)) for x in coefficients)
        if len(c) != block.shape[1] - 1:
            raise ValueError("Coefficient count must match X")
        if metric is not None and metric.ndim == 3:
            from .errors import _profile
            return _profile(block, metric, radius, c)
        q = _quadratic(_gram(self), c)
        return _assessment(q, radius)


def _assessment(q, radius):
    status = "unresolved"
    ratio = None
    if radius is not None:
        squared = Fraction(radius) ** 2
        status = "witness" if q <= squared else "excluded"
        ratio = _root(q / squared) if squared else (math.inf if q else 0.)
    return dict(status=status, residual=_root(q), ratio=ratio)


def _integer_column(col):
    parts = [float(v).as_integer_ratio() for v in col]
    denom = max(d for _, d in parts)
    return [n * (denom // d) for n, d in parts], denom


def _gram(record):
    """Exact dyadic Gram. Use integer dot products with column-specific units."""
    block, _, metric = _payload(record)
    return _block_gram(block, metric)


def _block_gram(block, metric=None):
    cols = [_integer_column(col) for col in block.T]
    left = cols
    if metric is not None and metric.ndim == 1:
        weights, scale = _integer_column(metric)
        left = [([w*v for w,v in zip(weights, x)], scale*d) for x,d in cols]
    elif metric is not None:
        rows = [_integer_column(row) for row in metric]
        scale = max(d for _,d in rows)
        cols = [([sum(a*b for a,b in zip(row, x))*(scale//s) for row,s in rows], scale*d)
                for x,d in cols]
        left = cols
    return tuple(tuple(Fraction(sum(a*b for a, b in zip(x, y)), dx*dy)
                       for y, dy in cols) for x, dx in left)


def _quadratic(gram, c):
    z = (*c, 1)
    return sum(a * sum(b * v for b, v in zip(z, row)) for a, row in zip(z, gram))


def _layout(records, width, shared, groups):
    shared = tuple(range(width)) if shared is None else tuple(shared)
    if (len(set(shared)) != len(shared) or
            any(isinstance(i, bool) or not isinstance(i, Integral) or i not in range(width)
                for i in shared)):
        raise ValueError("Shared columns must be distinct valid indices")
    if groups is not None and set(groups) != set(records):
        raise ValueError("Supply a group for every record")
    if groups is not None and any(g != g for g in groups.values()):
        raise ValueError("Invalid group identifier")
    # Eliminate local columns first, leaving only shared Schur complements.
    params = {}
    locations = {k: [None] * width for k in records}
    for common in (False, True):
        for key in records:
            group = groups[key] if groups is not None else None
            for i in range(width):
                if (i in shared) == common:
                    label = (i, group if common else key)
                    locations[key][i] = params.setdefault(label, len(params))
    return locations, len(params)


def _minimum(grams, indices, size, multipliers):
    """Exact lower bound from any nonnegative combination of quadratics.

    The normal equations are consistent even for singular designs. Null
    coordinates can be set to zero after elimination. No rank cutoff is used.
    """
    a = [dict() for _ in range(size)]
    for key, w in multipliers.items():
        if not w:
            continue
        ix = indices[key]
        for i, row in zip(ix, grams[key]):
            for j, v in zip([*ix, size], row):
                a[i][j] = a[i].get(j, 0) + w*v
    pivots = []
    for i, row in enumerate(a):
        if not row.get(i):
            continue
        pivots.append(i)
        for j in range(i+1, size):
            if a[j].get(i):
                scale = a[j].pop(i) / row[i]
                for k, v in row.items():
                    if k > i and v:
                        a[j][k] = a[j].get(k, 0) - scale*v
    x = [Fraction()] * size
    for i in reversed(pivots):
        x[i] = -sum(v * (1 if j == size else x[j])
                    for j, v in a[i].items() if j > i) / a[i][i]
    return x, len(pivots)


def _estimate(blocks, indices, size):
    """Least squares only. No compatibility decision depends on numerical rank."""
    matrices, targets = [], []
    for key, block in blocks.items():
        X = np.zeros((len(block), size))
        X[:, indices[key]] = block[:, :-1]
        matrices.append(X)
        targets.append(-block[:, -1])
    A, b = np.vstack(matrices), np.concatenate(targets)
    scale = np.max(np.abs(A), axis=0)
    scale[scale == 0] = 1.
    x, _, rank, _ = np.linalg.lstsq(A / scale, b, rcond=None)
    return x / scale, int(rank)


def _as_float(x):
    try:
        return float(x)
    except OverflowError:
        return math.copysign(math.inf, 1 if x > 0 else -1)


def _wire(q):
    try:
        return str(q)
    except ValueError:
        # A long dyadic denominator can exceed Python's decimal string limit.
        return hex(q.numerator) + '/' + hex(q.denominator)


def exact_fraction(text):
    """Decode one coefficient or dual weight without reducing its precision."""
    if '0x' in text:
        n, d = text.split('/')
        return Fraction(int(n, 16), int(d, 16))
    return Fraction(text)


def _proposals(starts, ix, size):
    """Reject conflicting coordinates before a start can act as a witness."""
    for start in starts:
        if set(start) != set(ix):
            raise ValueError("One coefficient vector is required per record")
        x = [None] * size
        valid = True
        for key, values in start.items():
            if len(values) != len(ix[key]):
                raise ValueError("Start width must match X")
            for j, v in zip(ix[key], values):
                v = v if type(v) is Fraction else Fraction(_scalar(v))
                if x[j] is not None and x[j] != v:
                    valid = False
                x[j] = v
        if valid:
            yield x


class CoefficientIntersector:
    """Test local, grouped, partial, or fully shared linear coefficients.

    A feasible point proves compatibility. A strictly positive lower bound
    on a nonnegative sum of squared residual excesses proves exclusion.
    Numerical optimization can suggest multipliers but cannot decide a test.
    """

    @staticmethod
    def fit(records, shared=None, *, groups=None, starts=()):
        """Map record IDs to RecordEvaluator objects. Shared columns use indices.

        shared=() fits independent vectors. shared=None binds every column.
        Optional groups bind those columns only within a physical group.
        Each start maps every record ID to its physical coefficient vector.
        """
        if not isinstance(records, Mapping):
            raise TypeError("Supply a mapping from unique trajectory IDs to evaluators")
        records = dict(records)
        if any(k != k for k in records):
            raise ValueError("Invalid trajectory identifier")
        if not records:
            raise ValueError("Provide at least one record")
        blocks = {k: _payload(v)[0] for k, v in records.items()}
        width = next(iter(blocks.values())).shape[1] - 1
        if any(b.shape[1] != width+1 for b in blocks.values()):
            raise ValueError("Match the column identities and order across records")
        ix, size = _layout(records, width, shared, groups)
        radii = {k: v.radius for k, v in records.items()}
        mapped = [k for k in records if _payload(records[k])[2] is not None
                  and _payload(records[k])[2].ndim == 3]
        if mapped:
            if len(mapped) != len(records):
                raise ValueError("Use the same measurement model across records")
            from .errors import _fit_profiles
            return _fit_profiles(records, blocks, ix, size, starts)
        if None in radii.values():
            if any(_payload(v)[2] is not None and _payload(v)[2].ndim == 2 for v in records.values()):
                grams = {k: _gram(v) for k, v in records.items()}
                x, rank = _minimum(grams, ix, size, dict.fromkeys(records, Fraction(1)))
                coef = {k: tuple(x[j] for j in indices) for k, indices in ix.items()}
                return dict(status='unresolved', reason='missing_calibration', rank=rank,
                            parameters=size, coefficients={k: list(map(_as_float,c)) for k,c in coef.items()},
                            exact_coefficients={k: list(map(_wire,c)) for k,c in coef.items()},
                            residuals={k: _root(_quadratic(grams[k], c)) for k,c in coef.items()},
                            ratios={k: None for k in records})
            for key, record in records.items():
                metric = _payload(record)[2]
                if metric is not None:
                    blocks[key] = (metric @ blocks[key] if metric.ndim == 2 else
                                   np.sqrt(metric)[:, None] * blocks[key])
            beta, rank = _estimate(blocks, ix, size)
            coefficients = {k: beta[cols].tolist() for k, cols in ix.items()}
            residuals = {k: math.hypot(*(b[:, :-1] @ coefficients[k] + b[:, -1]))
                         for k, b in blocks.items()}
            return dict(status="unresolved", reason="missing_calibration", rank=rank,
                        parameters=size, coefficients=coefficients, residuals=residuals,
                        ratios={k: None for k in records})
        grams = {k: _gram(r) for k, r in records.items()}
        limits = {k: Fraction(r)**2 for k, r in radii.items()}
        unit = dict.fromkeys(records, Fraction(1))
        pooled, rank = _minimum(grams, ix, size, unit)

        def replay(x, dual=None):
            coeff = {k: tuple(x[i] for i in cols) for k, cols in ix.items()}
            q = {k: _quadratic(grams[k], c) for k, c in coeff.items()}
            state = "unresolved"
            if all(q[k] <= limits[k] for k in records):
                state = "witness"
            elif dual is not None and sum(w*(q[k]-limits[k]) for k, w in dual.items()) > 0:
                state = "excluded"
            info = {k: _assessment(v, radii[k]) for k, v in q.items()}
            return dict(status=state, rank=rank, parameters=size,
                        coefficients={k: list(map(_as_float, c)) for k, c in coeff.items()},
                        exact_coefficients={k: list(map(_wire, c)) for k, c in coeff.items()},
                        residuals={k: v['residual'] for k, v in info.items()},
                        ratios={k: v['ratio'] for k, v in info.items()},
                        certificate=({k: _wire(v) for k, v in dual.items()} if state == 'excluded' else None))

        answer = replay(pooled, unit)
        if answer['status'] != "unresolved":
            return answer
        for x in _proposals(starts, ix, size):
            trial = replay(x)
            if trial['status'] == 'witness':
                return trial

        # A local contradiction suffices, even if other records have slack.
        for key in records:
            if answer['ratios'][key] < 1:
                continue
            dual = {key: Fraction(1)}
            local, _ = _minimum(grams, ix, size, dual)
            trial = replay(local, dual)
            if trial['status'] != "unresolved":
                return trial
        weights = {k: 1 / (limits[k] or Fraction(1)) for k in records}
        x, _ = _minimum(grams, ix, size, weights)
        test = replay(x, weights)
        if test['status'] != 'unresolved':
            return test

        # Maximize the concave dual over a simplex. Every proposed point is
        # replayed exactly, including the point returned on non-convergence.
        from scipy.optimize import minimize
        keys = tuple(records)
        def trial(v):
            dual = {k: weights[k] * Fraction(float(w)) for k, w in zip(keys, v) if w > 0}
            if not dual:
                return None
            x, _ = _minimum(grams, ix, size, dual)
            return x, dual

        def value(v):
            pair = trial(v)
            if pair is None:
                return math.inf, np.zeros(len(keys))
            x, dual = pair
            gaps = {k: _quadratic(grams[k], tuple(x[j] for j in ix[k])) - limits[k] for k in keys}
            loss = -_as_float(sum(w*gaps[k] for k, w in dual.items()))
            return loss, np.array([-_as_float(weights[k]*gaps[k]) for k in keys])

        start = np.full(len(keys), 1 / len(keys))
        try:
            opt = minimize(value, start, jac=True, method="SLSQP",
                           bounds=[(0., 1.)] * len(keys),
                           constraints={'type': 'eq', 'fun': lambda v: v.sum()-1,
                                        'jac': lambda v: np.ones_like(v)})
            if np.isfinite(opt.x).all():
                pair = trial(opt.x)
                if pair:
                    result = replay(*pair)
                    if result['status'] != 'unresolved':
                        return result
        except (ArithmeticError, ValueError, np.linalg.LinAlgError):
            pass
        answer["reason"] = "no_certificate"
        return answer
