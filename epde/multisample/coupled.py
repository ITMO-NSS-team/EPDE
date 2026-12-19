"""One sensor displacement for all residuals of a fixed physical system.

All equations and overlapping plans use the SAME columns of J. On the null,
r = J e for an isotropic Gaussian e of variance sigma^2. The minimum
squared displacement divided by sigma^2 has chi-square law with rank(J)
degrees of freedom. An independent variance estimate with d degrees of
freedom gives a studentized F(rank(J), d) pivot. A nonlinear tangent is
only a local model. No conclusion about a nonlinear reachable set follows.
"""
from dataclasses import dataclass
from fractions import Fraction
import math
from numbers import Integral

import numpy as np
from scipy.stats import f

from .fit import _array, _as_float, _scalar, _wire


def _probability(p):
    p = _scalar(p)
    if not 0 < p < 1:
        raise ValueError("A pre-specified family risk must be between zero and one")
    return p


@dataclass(frozen=True)
class NoiseScale:
    """Independent scale estimate for an isotropic Gaussian observation chart.

    The scale describes the *average* when estimated from two independent
    readouts with equal covariance. Whiten both readings using the same fixed
    sensor model before passing correlated data. Do not fit this model to the
    tested residuals.
    """
    variance: float
    df: int

    def __post_init__(self):
        if _scalar(self.variance) <= 0:
            raise ValueError("No positive noise estimate. Use a separate deterministic error model.")
        if isinstance(self.df, bool) or not isinstance(self.df, Integral) or self.df < 1:
            raise ValueError("Expected the positive integer rank of independent calibration contrasts")

    @classmethod
    def from_pairs(cls, first, second):
        """Use all independent whitened coordinates of the half-difference.

        The unknown signal cancels. For independent Gaussian errors of the
        same covariance the half-difference and the mean are independent.
        """
        a, b = _array(first), _array(second)
        if a.shape != b.shape or not a.size:
            raise ValueError("Expected equal nonempty paired readouts")
        # Work in dyadic units to avoid overflow and cancellation of contrasts.
        total = sum((Fraction(x) - Fraction(y)) ** 2 for x, y in zip(a.flat, b.flat))
        return cls(_as_float(total / (4 * a.size)), int(a.size))

    def radius(self, dimension, *, risk):
        """L2 radius in the specified sensor space for an independent estimate.

        For adaptive searches use the full sensor dimension, with one ball
        shared by every tested support. The projected rank applies only to
        a fixed independent hypothesis.
        """
        if isinstance(dimension, bool) or not isinstance(dimension, Integral) or dimension < 1:
            raise ValueError("Expected a positive sensor dimension")
        critical = f.isf(_probability(risk), dimension, self.df)
        radius = math.sqrt(float(self.variance)) * math.sqrt(int(dimension)) * math.sqrt(critical)
        if not math.isfinite(radius) or radius <= 0:
            raise ArithmeticError("Unrepresentable studentized radius")
        return radius


def _integer_rows(residual, jacobian):
    # Independent row rescaling preserves the minimum-norm correction.
    # Convert only the nonzero observations to exact dyadic integers.
    rows, rhs = [], []
    for value, row in zip(residual, jacobian):
        entries = [(int(i), row[i].as_integer_ratio()) for i in np.flatnonzero(row)]
        v, d = value.as_integer_ratio()
        common = max([d] + [den for _, (_, den) in entries])
        rows.append({j: n * (common // den) for j, (n, den) in entries})
        rhs.append(-v * (common // d))
    return rows, rhs


def _projection(residual, jacobian, *, witness=True):
    """Fraction-free elimination on the dyadic row Gram and RHS.

    A zero diagonal of a positive semidefinite Schur complement implies
    a zero row. A nonzero transformed RHS then proves an off-range residual.
    The energy is the sum of squared innovations over conditional pivots.
    """
    rows, rhs = _integer_rows(residual, jacobian)
    original_rhs = rhs.copy()
    n = len(rows)
    gram = [[0] * n for _ in rows]
    for i, row in enumerate(rows):
        for j in range(i, n):
            a, b = row, rows[j]
            if len(a) > len(b):
                a, b = b, a
            gram[i][j] = sum(x * b.get(k, 0) for k, x in a.items())
    scale, rank = 1, 0
    energy = Fraction()
    consistent = True
    for i, current in enumerate(gram):
        pivot = current[i]
        if pivot == 0:
            consistent &= rhs[i] == 0
            continue
        if pivot < 0:
            raise ArithmeticError("Invalid exact Gram pivot")
        rank += 1
        energy += Fraction(rhs[i]**2, pivot * scale)
        for j in range(i+1, n):
            u = current[j]
            rhs[j] = (pivot*rhs[j] - u*rhs[i]) // scale
            for k in range(j, n):
                gram[j][k] = (pivot*gram[j][k] - u*current[k]) // scale
        scale = pivot
    if not consistent:
        return rank, None, None
    if not witness:
        return rank, energy, None
    # Back substitution obtains e=J.T lambda. Retain the primal witness
    # even when the dual is nonunique.
    error = {}
    for i in reversed(range(n)):
        if not gram[i][i]:
            continue
        multiplier = Fraction(rhs[i] - sum(gram[i][k] * error.get(k, 0)
                                          for k in range(i+1, n)), gram[i][i])
        error[i] = multiplier
    correction = {}
    for i, multiplier in error.items():
        for j, x in rows[i].items():
            correction[j] = correction.get(j, 0) + multiplier*x
    if (sum(v*v for v in correction.values()) != energy or
            any(sum(v*correction.get(j, 0) for j, v in row.items()) != value
                for row, value in zip(rows, original_rhs))):
        raise ArithmeticError("The exact correction failed replay")
    return rank, energy, correction


def coupled_test(residual, jacobian, *, variance=None, df=None, risk=None,
                 radius=None, return_correction=False):
    """Test a pre-specified stack of equations in one observational chart.

    Stack residuals in any fixed row order. Stack their Jacobians in exactly
    that order, using the same physical latent coordinate for each repeated
    readout. J factors the noise shape before variance scaling. The returned
    correction solves J e = -r. Status refers to this affine chart only.
    Provide independent Gaussian variance and df together, or neither.
    Missing risk returns diagnostic scores without a decision.
    Alternatively supply a simultaneous sensor radius for an adaptive
    search. Then the result tests the entire ball with no fitted-law p-value.
    """
    r, J = _array(residual), _array(jacobian)
    if J.ndim != 2 or not all(J.shape) or r.shape != (len(J),):
        raise ValueError("Use a nonempty vector and one sensor map row per residual")
    if (variance is None) != (df is None):
        raise ValueError("An estimated scale requires its independent degrees of freedom")
    if radius is not None:
        radius = _scalar(radius)
        if radius < 0 or variance is not None or risk is not None:
            raise ValueError("Use a nonnegative sensor radius alone")
    elif risk is not None and variance is None:
        raise ValueError("A risk level requires an independent scale estimate")
    scale = None if variance is None else NoiseScale(variance, df)
    risk = None if risk is None else _probability(risk)
    rank, energy, correction = _projection(r, J, witness=return_correction)
    report = dict(rank=rank, rows=len(J), status="unresolved", statistic=None, reduced=None,
                  pvalue=None, in_range=energy is not None, exact_energy=None)
    if energy is None:
        return dict(report, reason="outside_affine_range")
    report['exact_energy'] = _wire(energy)
    if return_correction:
        report["exact_correction"] = [_wire(correction.get(k, 0)) for k in range(J.shape[1])]
    if not rank:
        return dict(report, reason="no_informative_direction")
    if radius is not None:
        inside = energy <= Fraction(radius)**2
        return dict(report, radius=radius, status='compatible' if inside else 'rejected')
    if scale is None:
        return dict(report, reason="missing_calibration")
    statistic = energy / Fraction(float(scale.variance))
    reduced = _as_float(statistic / rank)
    if not math.isfinite(reduced) or (energy and reduced == 0):
        return dict(report, reason="unrepresentable_statistic")
    p = float(f.sf(reduced, rank, int(df)))
    if not math.isfinite(p):
        return dict(report, reason="unrepresentable_probability")
    if not math.isfinite(_as_float(statistic)):
        return dict(report, reason="unrepresentable_statistic")
    report.update(statistic=_as_float(statistic), reduced=reduced, pvalue=p)
    if risk is None:
        return dict(report, reason="diagnostic_only")
    return dict(report, status='compatible' if p > risk else 'rejected')


def holm_decisions(pvalues, *, risk):
    """Keep the original family size, including unresolved hypotheses."""
    alpha = _probability(risk)
    ps = list(pvalues)
    good = [i for i, v in enumerate(ps) if v is not None]
    if any(not 0 <= _scalar(ps[i]) <= 1 for i in good):
        raise ValueError("Expected probabilities or None")
    result, high = [None] * len(ps), Fraction()
    for pos, i in enumerate(sorted(good, key=ps.__getitem__)):
        high = max(high, (len(ps)-pos)*Fraction(float(ps[i])))
        result[i] = dict(adjusted=min(1., float(high)), rejected=high <= Fraction(alpha))
    return result
