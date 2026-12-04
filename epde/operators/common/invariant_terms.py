"""Terms an exact algebraic invariant of the variables makes redundant: plain mode's
``system_rps_params['invariant_terms']='refuse'``.

Variables that satisfy a polynomial identity at every sample -- a spinning robot's heading vector (c, s) on
``c**2 + s**2 = 1`` -- carry exact identities into the term space. The invariant and its derivatives
(``c c' + s s' = 0``, ``c'**2 + c c'' + s'**2 + s s'' = 0``, ...) let an equation write its target through itself
(``dc/dt = c' s**2 - c s s'``) or one law in many forms (``dc/dt = -w s (c**2 + s**2)``). On derivatives estimated
from data such a form can fit better than the law, and it fills the fronts.

The rule, once per token pool:

1. The invariants are read off the data: every polynomial of degree at most :data:`DEGREE` in the system's
   variables that vanishes at every sample of every trajectory (``raw_fields``, the observed fields before any
   preprocessing), to the machine-exactness tolerance of the exact-dependence tests
   (``fit_rules._LIN_DEP_RTOL``) on unit-normalised monomial columns. They are put in reduced echelon
   form over the monomials (each led by its largest monomial), the coefficients rounded to fractions (denominator
   at most :data:`MAX_DENOMINATOR`) and checked again on the data; one that fails the check is dropped and warned.
2. Each invariant is differentiated along every grid axis, again and again, while every derivative the result
   names is a token of the pool.
3. The Groebner basis of these polynomials (sympy, grevlex; a higher derivative order ranks above a lower one, then
   a later variable above an earlier one, then the larger per-axis orders) gives leading monomials. A term whose
   monomial in the variables and their derivatives -- every other factor left out -- is divisible by one of them is
   REFUSED: the plain fit leaves its column out of the support and the fitted version drops it
   (``plain_fit._versions``).

The monomials left (the standard monomials) are linearly independent modulo the identities and span every
polynomial of the variables on the data: no identity can be written, and a polynomial law keeps exactly one form,
its normal form -- ``dc/dt = -w s`` is one; a law in ``s**2`` is written with ``1 - c**2``. Data without such an
invariant leave every term alone. The test reads only a term's structure, so it holds on weak rows too.

At the start of a plain fit, the default ``keep`` setting runs only the numerical
identity check on the supplied recordings. A detected identity is reported with
the ``refuse`` setting for a future search. Filtering and symbolic differentiation
are specific to ``refuse``.
"""
import warnings
import weakref
from fractions import Fraction
from itertools import combinations_with_replacement
from typing import List, Optional

import numpy as np

import epde.globals as global_var
from epde.operators.common.fit_rules import _LIN_DEP_RTOL
from epde.structure.evaluation_rows import accepts_context, call_with_context, resolve_context

#: The highest degree of an invariant looked for.
DEGREE = 2
#: The largest denominator an invariant's rounded coefficients may have.
MAX_DENOMINATOR = 1 << 20

def reset(*, context=None) -> None:
    """Release the owning fit's cached rules and warning history."""
    context = resolve_context(context)
    if context is not None:
        context.invariant_rules.clear()
        context.invariant_warnings.clear()


def _warn_once(message: str, reported) -> None:
    if reported is not None:
        if message in reported:
            return
        reported.add(message)
    warnings.warn(message, global_var.EPDEUsageWarning, stacklevel=3)


def _param(factor, name, default):
    for idx, description in factor.params_description.items():
        if description['name'] == name:
            return float(factor.params[idx])
    return default


def _orders(deriv_code, ndim: int) -> tuple:
    """Per-axis derivative orders of a ``deriv_code`` (``[None]`` is the field itself)."""
    orders = [0] * ndim
    for axis in deriv_code:
        if axis is not None:
            orders[axis] += 1
    return tuple(orders)


def _grevlex_key(exps: tuple):
    """Sort key of an exponent tuple (generators listed from the largest): graded reverse lexicographic."""
    return sum(exps), tuple(-e for e in reversed(exps))


def _monomials(n: int, degree: int) -> List[tuple]:
    out = [(0,) * n]
    for d in range(1, degree + 1):
        for combo in combinations_with_replacement(range(n), d):
            exps = [0] * n
            for i in combo:
                exps[i] += 1
            out.append(tuple(exps))
    return out


def detect(values: List[np.ndarray], degree: int = DEGREE, *, warn_unrepresentable=True, reported=None) -> List[dict]:
    """The exact polynomial invariants of the 1-D sample arrays ``values`` (one per variable, generators from
    the largest): reduced-echelon polynomials ``{exponent tuple: Fraction}`` of degree at most ``degree`` that
    vanish at every sample (module docstring, step 1). Rows with a non-finite value are left out."""
    V = np.stack([np.asarray(v, dtype=float).reshape(-1) for v in values], axis=1)
    V = V[np.all(np.isfinite(V), axis=1)]
    if V.shape[0] == 0:
        return []
    monos = sorted(_monomials(V.shape[1], degree), key=_grevlex_key, reverse=True)
    with np.errstate(over='ignore', invalid='ignore'):
        M = np.stack([np.prod(V ** np.array(e), axis=1) for e in monos], axis=1)
        norms = np.linalg.norm(M, axis=0)
    if np.any(norms == 0) or not np.isfinite(norms).all():
        return []
    _, sv, vt = np.linalg.svd(M / norms, full_matrices=False)
    null = vt[sv <= _LIN_DEP_RTOL * sv[0]]
    if null.shape[0] == 0:
        return []
    C = null / norms
    rows, col = [], 0
    for col in range(C.shape[1]):              # reduced echelon form, pivots in monomial order
        if len(rows) == C.shape[0]:
            break
        r = len(rows)
        pivot = r + int(np.argmax(np.abs(C[r:, col])))
        if abs(C[pivot, col]) <= _LIN_DEP_RTOL * np.max(np.abs(C[r:])):
            continue
        C[[r, pivot]] = C[[pivot, r]]
        C[r] = C[r] / C[r, col]
        for k in range(C.shape[0]):
            if k != r:
                C[k] = C[k] - C[k, col] * C[r]
        rows.append(r)
    out = []
    if reported is None:
        reported = set()
    for r in rows:
        coefs = {monos[j]: Fraction(float(C[r, j])).limit_denominator(MAX_DENOMINATOR)
                 for j in range(len(monos)) if C[r, j] != 0}
        coefs = {e: q for e, q in coefs.items() if q != 0}
        raw = np.array([float(coefs.get(e, 0)) for e in monos])
        scale = float(np.sum(np.abs(raw) * norms))
        if scale > 0 and np.linalg.norm(M @ raw) <= _LIN_DEP_RTOL * scale:
            out.append(coefs)
        elif warn_unrepresentable:
            _warn_once('invariant_terms: an exact invariant of the variables has coefficients that are no '
                       'fractions with a denominator up to {0}; it is left out.'.format(MAX_DENOMINATOR), reported)
    return out


class _Rule(object):
    """The leading monomials of one pool's invariants (module docstring)."""

    def __init__(self, variables, ndim, gens, lms, text):
        self.variables, self.ndim, self.lms, self.text = frozenset(variables), ndim, lms, text
        self.index = {key: i for i, key in enumerate(gens)}

    def reducible(self, term) -> bool:
        exps = [0] * len(self.index)
        for factor in term.structure:
            if factor.deriv_code is None or getattr(factor, 'variable', None) not in self.variables:
                continue
            pos = self.index.get((factor.variable, _orders(factor.deriv_code, self.ndim)))
            if pos is None:
                continue
            power = _param(factor, 'power', 1.0)
            if power < 0 or power != int(power):
                return False
            exps[pos] += int(power)
        return any(all(e >= l for e, l in zip(exps, lm)) for lm in self.lms)


def _pool_symbols(pool, variables, ndim) -> set:
    """(variable, per-axis orders) of every field and derivative token of ``variables`` in ``pool``."""
    keys = set()
    for family in pool.families:
        if not getattr(family, 'family_of_derivs', False) or family.variable not in variables:
            continue
        for code in getattr(family, 'derivs_ords', {}).values():
            keys.add((family.variable, _orders(code, ndim)))
    return keys


def _rules_out_identity(fields, variables):
    """Certify full column rank at the detector's tolerance using a small row submatrix.

    Bound each full column norm by sqrt(N) times a bound on its largest monomial.
    Scaling the sampled columns by these upper bounds can only decrease their
    smallest singular value relative to the full, unit-column matrix. The
    latter's largest singular value is at most sqrt(number of columns).
    """
    sizes = [row[variables[0]].size for row in fields]
    largest = int(np.argmax(sizes))
    sample_size = 128
    if sizes[largest] < 16 * sample_size:
        return False
    powers = _monomials(len(variables), DEGREE)
    if len(powers) > sample_size:
        return False
    indices = np.linspace(0, sizes[largest] - 1, sample_size, dtype=np.intp)
    sample = np.column_stack([fields[largest][v].flat[indices] for v in variables]).astype(float, copy=False)
    # Extrema across all recordings include rows outside the sampled block.
    limits = np.array([[np.min(row[v]), np.max(row[v])] for row in fields for v in variables],
                      dtype=float).reshape(len(fields), len(variables), 2)
    maxima = np.max(np.abs(limits), axis=(0, 2))
    if not np.all(np.isfinite(maxima)):
        return False
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        bounds = np.sqrt(sum(sizes)) * np.prod(maxima ** powers, axis=1)
        if not np.all(np.isfinite(bounds) & (bounds >= np.sqrt(np.finfo(float).tiny))):
            return False
        witness = np.column_stack([np.prod(sample ** p, axis=1) / bound for p, bound in zip(powers, bounds)])
    if not np.isfinite(witness).all():
        return False
    try:
        smallest = np.linalg.svd(witness, compute_uv=False)[-1]
    except np.linalg.LinAlgError:
        return False
    return smallest > 2 * _LIN_DEP_RTOL * np.sqrt(len(powers))


def _observed_identities(pool, manager, *, advisory=False, reported=None):
    fields = [manager.raw_fields(i) for i in manager.trajecatoryIDs]
    if not fields:
        return [], set(), []
    keys = _pool_symbols(pool, fields[0], manager.ndim)
    variables = [v for v in fields[0] if (v, (0,) * manager.ndim) in keys]
    if not variables or (advisory and _rules_out_identity(fields, variables)):
        return variables, keys, []
    stacked = [np.concatenate([np.asarray(row[v], dtype=float).reshape(-1) for row in fields])
               for v in reversed(variables)]
    return variables, keys, detect(stacked, warn_unrepresentable=not advisory, reported=reported)


def _identity_text(variables, found):
    equations = []
    for coefficients in found:
        terms = []
        for powers, coef in coefficients.items():
            factors = [name if power == 1 else f'{name}**{power}'
                       for name, power in zip(reversed(variables), powers) if power]
            if abs(coef) != 1 or not factors:
                factors.insert(0, str(abs(coef)))
            sign = (' - ' if terms else '-') if coef < 0 else (' + ' if terms else '')
            terms.append(sign + '*'.join(factors))
        equations.append(''.join(terms) + ' = 0')
    return '; '.join(equations)


def suggest_refuse(pool, manager):
    """Report observed identities once at the start of a plain keep search."""
    try:
        variables, _, found = _observed_identities(pool, manager, advisory=True)
    except np.linalg.LinAlgError:
        # An inconclusive diagnostic must not interrupt a keep-mode fit.
        return
    if found:
        context = getattr(manager, 'context', None)
        _warn_once(f"The observed data satisfy {_identity_text(variables, found)}. "
                   "This search keeps the terms. To exclude terms made redundant by these identities "
                   "in your next plain-mode search, set system_rps_params['invariant_terms'] = 'refuse'.",
                   context.invariant_warnings if context is not None else None)


def _build(pool, manager, *, reported=None) -> Optional[_Rule]:
    variables, keys, found = _observed_identities(pool, manager, reported=reported)
    if not variables:
        return None
    if not found:
        _warn_once("invariant_terms='refuse': the variables {0} satisfy no exact polynomial identity of degree "
                   "up to {1} on the data; every term is kept.".format(variables, DEGREE), reported)
        return None
    try:
        import sympy
    except ImportError as exc:      # pragma: no cover
        raise ImportError("system_rps_params['invariant_terms']='refuse' needs sympy (its Groebner bases).") from exc
    ndim = manager.ndim
    gens_keys = sorted(keys, key=lambda k: (sum(k[1]), variables.index(k[0]), k[1]), reverse=True)
    sym = {k: sympy.Symbol('g%d' % i) for i, k in enumerate(gens_keys)}
    base = variables[::-1]
    polys = []
    for coefs in found:
        expr = sympy.Integer(0)
        for exps, q in coefs.items():
            mono = sympy.Integer(1)
            for v, e in zip(base, exps):
                mono = mono * sym[(v, (0,) * ndim)] ** e
            expr = expr + sympy.Rational(q.numerator, q.denominator) * mono
        polys.append(sympy.expand(expr))

    def derivative(expr, axis):
        out = sympy.Integer(0)
        for s in expr.free_symbols:
            key = next(k for k, v in sym.items() if v == s)
            up = (key[0], tuple(o + (a == axis) for a, o in enumerate(key[1])))
            if up not in sym:
                return None
            out = out + sympy.diff(expr, s) * sym[up]
        return sympy.expand(out)

    closure, frontier = list(polys), list(polys)
    while frontier:
        nxt = []
        for expr in frontier:
            for axis in range(ndim):
                d = derivative(expr, axis)
                if d is not None and d != 0 and all(sympy.expand(d - c) != 0 for c in closure):
                    closure.append(d)
                    nxt.append(d)
        frontier = nxt
    gens = [sym[k] for k in gens_keys]
    basis = sympy.groebner(closure, *gens, order='grevlex')
    lms = [sympy.Poly(g, *gens).monoms(order='grevlex')[0] for g in basis.exprs]
    names = {v: k for k, v in sym.items()}

    def show(expr):
        return str(expr.subs({s: sympy.Symbol(_label(*names[s])) for s in expr.free_symbols}))

    text = _identity_text(variables, found)
    leading = ', '.join(show(sympy.Mul(*[g ** e for g, e in zip(gens, lm)])) for lm in lms)
    _warn_once(f"invariant_terms='refuse': the data satisfy {text} exactly. Terms divisible by {leading} are refused.",
               reported)
    return _Rule(variables, ndim, gens_keys, lms, text)


def _label(variable, orders) -> str:
    if not any(orders):
        return variable
    return 'd%s_%s' % (variable, ''.join('x%d' % a * o for a, o in enumerate(orders)))


@accepts_context
def rule(pool, *, context=None) -> Optional[_Rule]:
    """``pool``'s rule (built on first use), or None when the data have no exact invariant."""
    context = resolve_context(context)
    if context is None:
        return _build(pool, global_var.samples_manager)
    entry = context.invariant_rules.get(id(pool))
    if entry is not None and entry[0]() is pool:
        return entry[1]
    built = _build(pool, context.manager, reported=context.invariant_warnings)
    context.invariant_rules[id(pool)] = (weakref.ref(pool), built)
    return built


@accepts_context
def refused(equation, terms, *, context=None) -> List[bool]:
    """Per term of ``terms`` (terms of ``equation``): whether ``invariant_terms='refuse'`` refuses it. All False
    under ``'keep'`` (nothing is computed) and on data without an exact invariant."""
    from epde.operators.common.plain_fit import plain_params
    if plain_params()['invariant_terms'] != 'refuse':
        return [False] * len(terms)
    found = call_with_context(rule, context, equation.pool)
    if found is None:
        return [False] * len(terms)
    return [found.reducible(term) for term in terms]
