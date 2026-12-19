"""Shared measurement errors in a fixed, explicit physical equation.

For each record, let r=Xc-y and M(c)=J_X c-J_y. The record is compatible
at c if M(c)e=-r has a solution of norm at most the calibrated radius.
No ridge or spectral floor is introduced when error directions coincide.
"""
from fractions import Fraction
import math

import numpy as np

from .fit import (_as_float, _assessment, _block_gram, _minimum, _payload,
                  _proposals, _wire)


def _profile(block, metric, radius, coefficients):
    # Reuse the same latent readout in the predictors, target and all
    # overlapping windows. A null covariance direction is an equality.
    c = (*coefficients, Fraction(-1))
    M = [[sum(Fraction(x)*a for x, a in zip(column, c)) for column in row.T]
         for row in metric]
    r = [sum(Fraction(x)*a for x, a in zip(row, (*coefficients, 1))) for row in block]
    # The minimum norm correction has the form M.T lambda. Solve
    # M M.T lambda = -r. Exact residual replay detects inconsistent null rows.
    gram = [[sum(x*y for x,y in zip(u,v)) for v in M] + [b] for u,b in zip(M,r)]
    dual, rank = _minimum({0: gram}, {0: list(range(len(r)))}, len(r), {0: Fraction(1)})
    e = [sum(a*b for a,b in zip(column,dual)) for column in zip(*M)]
    if any(b + sum(a*v for a,v in zip(row,e)) for row,b in zip(M,r)):
        return dict(status='excluded', residual=math.inf, ratio=math.inf,
                    reason='outside_error_range', error_rank=rank)
    return dict(**_assessment(sum(x*x for x in e), radius), error_rank=rank,
                exact_correction=list(map(_wire, e)))


def _fit_profiles(records, blocks, ix, size, starts):
    """Propose and replay coefficients. No global exclusion from a local optimizer."""
    grams = {key: _block_gram(block) for key, block in blocks.items()}
    beta, rank = _minimum(grams, ix, size, dict.fromkeys(records, Fraction(1)))
    calibrated = all(record.radius is not None for record in records.values())

    def replay(x):
        coefficients = {k: tuple(x[j] for j in indices) for k,indices in ix.items()}
        tests = {k: record.evaluate(coefficients[k]) for k, record in records.items()}
        witness = all(item['status'] == 'witness' for item in tests.values())
        trial = dict(status='witness' if witness else 'unresolved', rank=rank, parameters=size,
                     coefficients={k: list(map(_as_float,c)) for k,c in coefficients.items()},
                     exact_coefficients={k: list(map(_wire,c)) for k,c in coefficients.items()},
                     residuals={k: row['residual'] for k,row in tests.items()},
                     ratios={k: row['ratio'] for k,row in tests.items()},
                     record_tests=tests)
        if not witness:
            trial['reason'] = 'no_certificate' if calibrated else 'missing_calibration'
        return trial

    initial = replay(beta)
    if initial['status'] == 'witness' or not calibrated:
        return initial
    if not size:
        # The empty support has exactly one coefficient vector.
        initial.update(status='excluded', reason='empty_support_incompatible')
        return initial
    for x in _proposals(starts, ix, size):
        trial = replay(x)
        if trial['status'] == 'witness':
            return trial

    # Float optimization supplies proposals only. Its numerical rank, status
    # and termination tolerances never decide feasibility. The exact replay
    # above also checks directions missed by a numerical pseudoinverse.
    from scipy.optimize import minimize

    def objective(x):
        losses = []
        for k, record in records.items():
            block, radius, metric = _payload(record)
            c = x[ix[k]]
            residual = block[:, :-1] @ c + block[:, -1]
            M = np.einsum('ijk,j->ik', metric, np.r_[c, -1.])
            delta = np.linalg.lstsq(M, -residual, rcond=None)[0]
            norm = math.hypot(*delta)
            losses.append(norm / radius if radius else norm)
        return max(losses)

    try:
        optimum = minimize(objective, np.asarray(beta, dtype=float), method='Powell')
        if np.all(np.isfinite(optimum.x)):
            trial = replay(tuple(map(Fraction, optimum.x)))
            if trial['status'] == 'witness':
                return trial
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        pass
    return initial
