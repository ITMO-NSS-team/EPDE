"""Count work in a single-process pilot against the frozen EPDE snapshot."""

from contextlib import contextmanager


@contextmanager
def measure():
    """Yield live counters from the optimizer process.

    Requests enter the ordered plain-fit cache and misses enter its native
    fitter, including requests that yield no variants. Hits are requests
    minus misses. A coefficient solve is one completed full-record
    `subset_table` solution for a nonempty design, including a minimum-norm
    fallback or a solution subsequently rejected by the fitter. The
    Cholesky guard and a retry are part of the same logical solve.

    `coefficient_refits` and `joint_coefficient_solves` report their own
    completed support solutions. `instability_solves` counts one solution
    per slab at the dyad dispatcher (including each member of a batch), plus
    direct survival Gram solves if used. Other instability estimators can
    have different work paths that this pilot does not measure.

    Counting uses the frozen functions' loop bounds after successful calls.
    It leaves the fit inputs, return values and RNG untouched. Run one
    measurement per process because the wrappers are installed on modules.
    """
    from epde.operators.common import multisample, plain_fit, subset_selection, survival

    counts = dict(requests=0, misses=0, coefficient_solves=0,
                  coefficient_refits=0, joint_coefficient_solves=0,
                  instability_solves=0)

    linear_versions = plain_fit._linear_versions
    fit_linear_versions = plain_fit._fit_linear_versions
    subset_table = subset_selection.subset_table
    subset_coefficients = subset_selection.subset_coefficients
    joint_subset_table = multisample.joint_subset_table
    solve_min_norm = survival._solve_min_norm
    solve_gram = survival._solve_gram

    def request(*args, **kwargs):
        counts['requests'] += 1
        return linear_versions(*args, **kwargs)

    def miss(*args, **kwargs):
        counts['misses'] += 1
        return fit_linear_versions(*args, **kwargs)

    def table(f, t, w, *, intercept='selectable', discrepancy=None,
              subsets=None, return_coefs=False):
        result = subset_table(f, t, w, intercept=intercept,
                              discrepancy=discrepancy, subsets=subsets,
                              return_coefs=return_coefs)
        if intercept == 'always':
            solved = len(result[0])
        elif subsets is None:
            solved = len(result[0]) - 1
        else:
            active_bits = (1 << result[2]) - 1
            solved = sum(bool(mask & active_bits) for mask in subsets)
        counts['coefficient_solves'] += solved
        return result

    def refit(f, t, w, support, *, intercept='selectable'):
        result = subset_coefficients(f, t, w, support, intercept=intercept)
        counts['coefficient_refits'] += int(
            intercept == 'always' or any(support[j] for j in range(len(result))))
        return result

    def joint(samples, *, discrepancy, subsets=None, weighting=None,
              penalty_coeff=0.2):
        result = joint_subset_table(samples, discrepancy=discrepancy,
                                    subsets=subsets, weighting=weighting,
                                    penalty_coeff=penalty_coeff)
        if subsets is None:
            counts['joint_coefficient_solves'] += len(result[0]) - 1
        else:
            counts['joint_coefficient_solves'] += sum(bool(mask) for mask in subsets)
        return result

    def dyad(G, Gy, design=None):
        result = solve_min_norm(G, Gy, design)
        counts['instability_solves'] += G.shape[0]
        return result

    def gram(G, Gy):
        result = solve_gram(G, Gy)
        counts['instability_solves'] += 1
        return result

    patches = (
        (plain_fit, '_linear_versions', linear_versions, request),
        (plain_fit, '_fit_linear_versions', fit_linear_versions, miss),
        (subset_selection, 'subset_table', subset_table, table),
        (subset_selection, 'subset_coefficients', subset_coefficients, refit),
        (multisample, 'joint_subset_table', joint_subset_table, joint),
        (survival, '_solve_min_norm', solve_min_norm, dyad),
        (survival, '_solve_gram', solve_gram, gram),
    )
    try:
        for module, name, _, wrapper in patches:
            setattr(module, name, wrapper)
        yield counts
    finally:
        for module, name, original, _ in patches:
            setattr(module, name, original)
