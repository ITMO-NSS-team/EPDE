"""Target eligibility, support checks and declined-fit state shared by the fitting modes."""
import numpy as np

from epde.structure.evaluation_rows import accepts_context, slot_of, stamp_fit, term_columns


LOSS_NAN_VAL = 1e7

# Relative projection residual (on unit-normalized columns) below which an
# evaluated term column counts as EXACTLY linearly dependent on the columns
# before it. This is a machine-exactness test for rank deficiency ("infinite
# solutions" in the OLS/Gram solves), NOT a collinearity threshold: exact
# dependence projects to ~eps*conditioning, while even severely near-collinear
# physics (incl. valid analytical identities) sits many orders of magnitude
# above 1e-10.
_LIN_DEP_RTOL = 1e-10


def _term_divides(term, target_term) -> bool:
    """True iff ``term`` DIVIDES ``target_term``: every factor of ``term``
    appears in ``target_term`` (same ``structural_label_without_power``)
    with at least the same power (``cache_label[1][0]``, the
    ``simplify_equation`` power convention).

    Used by the ratio-fit scrub in ``simplify_equation``: a divisor
    feature spans an exact algebraic component of the target (``u_tt``
    inside the composite target ``u * u_tt``), which is what makes the
    ``Lambda * (true identity)`` FD-error soak representable. Measured on
    the wave pool: with the divisor excluded, the leftover padding dies
    under both the chi2 and vcoef keep-rules, leaving the reduced
    identity that common-factor cancellation collapses to the canonical
    form."""
    for f in term.structure:
        matched = False
        for g in target_term.structure:
            if (g.structural_label_without_power
                    == f.structural_label_without_power
                    and g.cache_label[1][0] >= f.cache_label[1][0]):
                matched = True
                break
        if not matched:
            return False
    return True


def _related_to_target(term, target_term) -> bool:
    """True iff ``term`` is a COMPONENT of ``target_term`` (divides it) or a
    MULTIPLE of it (is divided by it) -- exactly the terms the ratio-fit scrub
    in ``simplify_equation`` drops."""
    return _term_divides(term, target_term) or _term_divides(target_term, term)


def _ensure_own_derivative(equation, max_iter: int = 100) -> bool:
    """Give ``equation`` a term with a derivative of its own variable, the only
    admissible right parts, through the same ``restore_property`` step
    ``EqRightPartSelector`` uses. Bounded; False when it never appeared."""
    var = equation.main_var_to_explain
    attempts = 0
    while not any(term.contains_deriv(var) for term in equation.structure):
        attempts += 1
        if attempts > max_iter:
            return False
        equation.restore_property(mandatory_family=False, deriv=True)
    return True


def _factor_powers(term) -> list:
    """The integer power of every factor of ``term`` (None for a non-integral
    one), as ``simplify_equation``'s degree reduction reads them."""
    powers = []
    for factor in term.structure:
        for i in factor.params_description:
            if factor.params_description[i]["name"] == "power":
                p = factor.params[i]
                powers.append(int(p) if float(p) == int(p) and int(p) >= 1 else None)
    return powers


def _subset_reducible(target, feature_terms, cols, with_constant) -> bool:
    """True for a support ``simplify_equation`` would reduce rather than keep:
    every selected term shares a factor with the target (``u*u_t = c*u*u_xx`` is
    ``u_t = c*u_xx`` multiplied through), or a single selected term and the
    target are p-th powers of one equation (``c*u_xx^2 = u_tt^2``).

    The shared factor is looked for in the terms alone, as ``simplify_equation``
    does: a constant beside a law multiplied through is round-off on exact data
    (``u^2 u'' = a u^3 + 6e-17``), and counting it kept such a support. The
    price is a law whose constant is real, ``u_t = a u_xx + c/u``, which only
    its multiplied form expresses. A constant does block the p-th root, which
    it does not pass through: ``u'^2 = c - u^2`` is the energy identity."""
    if not cols:
        return False
    labels = [target.factors_labels_without_power] + \
             [feature_terms[j].factors_labels_without_power for j in cols]
    if frozenset.intersection(*labels):
        return True
    if len(cols) == 1 and not with_constant:
        powers = _factor_powers(target) + _factor_powers(feature_terms[cols[0]])
        if powers and None not in powers and int(np.gcd.reduce(np.array(powers))) >= 2:
            return True
    return False


def _subset_rank_deficient(unit_cols, unit_constant, cols, with_constant) -> bool:
    """True when the support's columns (and the constant) are EXACTLY linearly
    dependent -- the rank-deficient fits ``simplify_equation`` regenerates
    (``_flag_dependent_columns``, same machine-exactness tolerance)."""
    members = [unit_cols[:, j] for j in cols] + ([unit_constant] if with_constant else [])
    if not members:
        return False
    if len(members) > unit_cols.shape[0]:
        return True
    if len(members) == 1:
        return not np.any(members[0])
    r = np.linalg.qr(np.stack(members, axis=1), mode='r')
    return bool(np.min(np.abs(np.diag(r))) < _LIN_DEP_RTOL)


class SeparateFitRank:
    """Test a support on every recording whose fitted coefficients will be averaged."""

    def __init__(self, samples):
        self.designs = []
        for _, X, _, weights in samples:
            # Positive row scaling preserves exact rank. Zero-weight rows
            # contribute no information to the recording's coefficient fit.
            positive = weights > 0
            if not np.all(positive):
                X = X[positive]
            norms = np.linalg.norm(X, axis=0)
            unit_cols = X / np.where(norms > 0, norms, 1.0)
            unit_constant = np.full(X.shape[0], 1.0 / np.sqrt(max(X.shape[0], 1)))
            self.designs.append((unit_cols, unit_constant))

    def accepts(self, cols, with_constant):
        return all(not _subset_rank_deficient(unit_cols, unit_constant, cols, with_constant)
                   for unit_cols, unit_constant in self.designs)


def _support_shares(variant, *, context=None) -> np.ndarray:
    """The share of the target each non-target term of ``variant`` and its
    constant (last) carry: the amplification ratio's per-term measure
    ``|c_j| * ||col_j|| / ||target col||``, the constant's column the
    ones-vector, the largest over the trajectories whose evaluations are
    finite."""
    w = np.asarray(variant.weights_internal, dtype=float)
    features = [term for i, term in enumerate(variant.structure) if i != variant.target_idx]
    slot = slot_of(variant, context)
    cols = [term_columns(term, slot, context) for term in features]
    shares = np.zeros(len(features) + 1)
    for key, y in term_columns(variant.target, slot, context).items():
        y = np.asarray(y, dtype=float).reshape(-1)
        xs = [np.asarray(col[key], dtype=float).reshape(-1) for col in cols]
        norm = np.linalg.norm(y)
        if not (np.isfinite(norm) and norm > 0 and all(np.all(np.isfinite(x)) for x in xs)):
            continue
        sample = [abs(wj) * np.linalg.norm(x) for wj, x in zip(w[:-1], xs)] + [abs(w[-1]) * np.sqrt(y.size)]
        shares = np.maximum(shares, np.asarray(sample) / norm)
    return shares


@accepts_context
def _pruned_to_reducible(variant, *, context=None) -> bool:
    """True when the support the fit keeps is one the candidate rules refuse
    (:func:`_subset_reducible`), its round-off terms not counted. On exact data
    a term can get a coefficient of exactly 0 or one at round-off: on a pure
    sinusoid the finite-difference u'' is exactly proportional to u, so
    u^2 u'' = a u^3 + b u'' u' + c fits b and c at 0 or at round-off (1e-15),
    and what is left is u^2 u'' = a u^3, the law multiplied through by u^2. A term
    or the constant is round-off when its share of the target
    (:func:`_support_shares`) is below ``_LIN_DEP_RTOL`` on every trajectory --
    the machine-exactness tolerance of exact linear dependence; real terms sit
    many orders above it. The rules hold for the support that is kept."""
    shares = _support_shares(variant, context=context)
    features = [term for i, term in enumerate(variant.structure) if i != variant.target_idx]
    cols = [j for j in range(len(features)) if shares[j] >= _LIN_DEP_RTOL]
    return _subset_reducible(variant.target, features, cols, bool(shares[-1] >= _LIN_DEP_RTOL))


def _rps_declined(equation) -> bool:
    """True for an equation right-part selection DECLINED
    (``EqRightPartSelector._decline``, :func:`_mark_unassignable`): zero
    weights and the ``LOSS_NAN_VAL`` stamp the population operators redraw it
    by. Its target is a placeholder, so it takes no part in the system's
    cross-equation rules: it would only reroll a healthy equation's term, or
    have its own placeholder rerolled, ahead of the redraw it is waiting for.
    The raised ``fitness_calculated`` tells the stamp from a sweep score, which
    the host writes without raising the flag."""
    fitness = getattr(equation, 'fitness_value', None)
    return bool(getattr(equation, 'fitness_calculated', False)
                and fitness is not None and fitness >= LOSS_NAN_VAL)


def _mark_unassignable(equations, host, *, mode=None, context=None) -> None:
    """Leave ``equations`` fitted-but-degenerate: zero weights and every
    objective at ``LOSS_NAN_VAL``, the fitness host's own degeneracy stamp.
    The population operators then re-roll them (``regenerate_degenerate_
    equations``) or drop the system, exactly as for a declined fit."""
    for equation in equations:
        var = equation.main_var_to_explain
        equation.reset_state(True)
        candidates = [i for i, term in enumerate(equation.structure) if term.contains_deriv(var)]
        equation.target_idx = candidates[0] if candidates else 0
        equation.weights_internal = np.zeros(len(equation.structure))
        equation.weights_internal_evald = True
        equation.weights_final = np.zeros(len(equation.structure))
        equation.weights_final_evald = True
        for filler in host.objectives:
            setattr(equation, filler.value_attr, LOSS_NAN_VAL)
            setattr(equation, filler.flag_attr, True)
        equation.fitness_value = LOSS_NAN_VAL
        equation.fitness_calculated = True
        equation.aic = None
        equation.aic_calculated = True
        equation.right_part_selected = True
        stamp_fit(equation, mode=mode, context=context)
