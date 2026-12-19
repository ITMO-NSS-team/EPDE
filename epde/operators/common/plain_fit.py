"""``search_space.system_rps_mode='plain'``: no subset search.

A candidate equation is fitted ONCE on exactly the terms it holds; the
evolution itself selects the support (``plain_moves``: add, drop and swap a
term, move the target). Nothing is screened, sparsified or enumerated.

* The target is a GENE (``Equation._plain_genes['target']``, a term
  signature) the candidate carries across generations. The fit re-finds that
  term -- by its signature, then by its factor functions alone (a term whose
  parameters were nudged or blended), and draws a new own-derivative term only
  when neither is there. No two equations share a target.
* ``'assignment'`` mode's target rules, as deterministic removals: a term
  equal to another equation's target, or related to the equation's own target
  by division, is dropped from the structure.
* The constant is not a gene: each equation is fitted as S (its terms) and as
  S+{1}. The version that dominates the other on (discrepancy, instability) is
  kept; when neither does, S is installed and S+{1} leaves as a SIBLING
  candidate, which the population operators place as well
  (:func:`take_siblings`).
* Each version goes through ``'assignment'`` mode's own build -- the same
  weighted least squares, candidate rules and fitness host -- so a support
  scores the same objectives in both modes.
* An equation that follows from the system's other equations (the same
  relation restated, ``system_redundancy``) is re-rolled.

Plain-mode settings (``search_space.system_rps_params``; the ``'auto'`` values
resolve by ``search_config.resolve_plain_params``: on under
``evolution.engine='nsga2'``, off otherwise):

* ``plain_target`` -- every target choice is restricted to a PLAIN
  own-derivative token: one factor, a derivative of the equation's own
  variable (any axis and order), power 1, no other parameter
  (:func:`is_plain_term`). Decorated terms (squares, products, trig-weighted
  derivatives) stay allowed on the right-hand side; a gene drifting onto one
  no longer lets a near relation of the data pose as a law.
* ``target_axes`` -- under ``plain_target``, the grid axes along which each
  variable's target derivative may be taken (``search_config.target_axes_of``;
  None: any axis). :func:`is_target_term` is the one test of a target.
* ``variable_order='random'`` -- the order in which the equations claim
  their targets (step 1) and are tested for redundancy (step 4) is a random
  permutation per fit, drawn from a generator of its own
  (:func:`start_variable_order`), so the global random stream moves only when
  the order changes an outcome. With the fixed order, the first equation
  always wins a contested target and always loses a restated relation.
* ``product_rule_decline`` -- a version solved for one member of a
  product-rule pair is declined (``product_rule``).
"""
import itertools
import weakref
from collections import OrderedDict
from contextvars import ContextVar
from copy import copy, deepcopy
from dataclasses import dataclass

import numpy as np

import epde.globals as global_var
from epde import _loop_stats
from epde.interface.search_config import active_config, plain_kept_terms_cap, target_axes_of
from epde.operators.common.fit_rules import (
    _ensure_own_derivative, _mark_unassignable, _pruned_to_reducible, _related_to_target,
    _subset_reducible, SeparateFitRank,
)
from epde.operators.common.system_redundancy import redundant_equations
from epde.optimizers import candidate_history
from epde.structure.evaluation_rows import (
    accepts_context, call_with_context, current_rows, fit_context_entry, fit_generation_changed,
    resolve_context, search_fit_identity, slot_of, stamp_fit, term_value_key as _term_key,
    validate_fit_identity,
)


evaluated_system_observer = ContextVar('epde_evaluated_system_observer', default=None)
# Entries contain only term positions, coefficients and scalar objectives.
_FIT_CACHE_SIZE = 4096


@fit_context_entry
def _hand_over(system, siblings, *, context=None) -> None:
    context = resolve_context(context)
    if candidate_history.active_history() is not None:
        reject_pending_siblings(system, 'plain_sibling_superseded', context=context)
        for sibling in siblings:
            candidate_history.link_variant(system, sibling)
            candidate_history.fitted(sibling, 'plain_sibling')
            candidate_history.outcome(sibling, 'handover', 'plain_sibling')
    observe = evaluated_system_observer.get()
    if observe is not None:
        for fitted in (system, *siblings):
            observe(fitted)
    if context is None and not siblings:
        return
    pending = context.plain_state.siblings
    for key in [key for key, (ref, _) in pending.items() if ref() is None]:
        del pending[key]
    if siblings:
        pending[id(system)] = (weakref.ref(system), list(siblings))
    else:
        pending.pop(id(system), None)


def take_siblings(system, *, context=None) -> list:
    """The sibling systems (S+{1} versions no other version dominates) that the
    last plain fit of ``system`` produced, removed from the hand-over; ``[]``
    for anything else."""
    context = resolve_context(context)
    if context is None:
        return []
    entry = context.plain_state.siblings.pop(id(system), None)
    if entry is None or entry[0]() is not system:
        return []
    return entry[1]


def pending_siblings(system, *, context=None) -> tuple:
    """Inspect siblings awaiting placement without consuming their handover."""
    context = resolve_context(context)
    if context is not None:
        entry = context.plain_state.siblings.get(id(system))
        if entry is not None and entry[0]() is system:
            return tuple(entry[1])
    return ()


def reject_pending_siblings(system, source, *, context=None) -> None:
    """Record the verdict on siblings discarded with a fit or initial slot."""
    for sibling in pending_siblings(system, context=context):
        candidate_history.outcome(sibling, 'rejected', source)


def record_rejected_variant(system, equations_by_key, source) -> None:
    """Snapshot an already scored combination declined before installation."""
    variant = copy(system)
    variant.vals = copy(system.vals)
    variant.vals.chromosome = system.vals.chromosome.copy()
    for key, equation in equations_by_key.items():
        variant.vals.chromosome[key] = copy(system.vals.chromosome[key])
        variant.vals.replace_gene(key, equation)
    candidate_history.link_variant(system, variant)
    candidate_history.fitted(variant, source)
    candidate_history.outcome(variant, 'rejected', source)


def target_gene(term) -> dict:
    """The gene naming ``term`` as an equation's target: its signature, and its
    factor functions alone for a term whose parameters moved."""
    return {'target': term.factors_labels,
            'names': tuple(sorted(factor.label for factor in term.structure))}


def gene_term(equation, taken=frozenset()):
    """The term of ``equation`` its target gene names, among the own-derivative
    terms whose signatures are not in ``taken``: the exact signature first,
    then the same factor functions, else None."""
    genes = getattr(equation, '_plain_genes', None)
    if not genes:
        return None
    options = own_derivative_terms(equation, taken)
    exact = next((term for term in options if term.factors_labels == genes['target']), None)
    if exact is not None:
        return exact
    names = genes.get('names')
    return next((term for term in options
                 if tuple(sorted(factor.label for factor in term.structure)) == names), None)


def own_derivative_terms(equation, taken=frozenset()) -> list:
    """The terms of ``equation`` that can be its target (:func:`is_target_term`
    under the active plain settings), minus the signatures in ``taken``."""
    var = equation.main_var_to_explain
    params = plain_params()
    plain = params['plain_target']
    axes = target_axes_of(params, var)
    # Without plain_target the first test is the whole predicate.
    return [term for term in equation.structure
            if term.contains_deriv(var) and term.factors_labels not in taken
            and (not plain or is_target_term(term, var, plain, axes))]


def is_target_term(term, var, plain: bool, axes=None) -> bool:
    """Whether ``term`` can be the target of an equation of ``var``: a term
    holding a derivative of ``var``; under ``plain_target`` (``plain``) a
    plain one (:func:`is_plain_term`) whose ``deriv_code`` axes all lie in
    ``axes`` (a frozenset of grid axes, None for any axis;
    ``system_rps_params['target_axes']``)."""
    if not plain:
        return term.contains_deriv(var)
    rows = current_rows()
    if getattr(rows, 'form', None) == 'forward':
        return rows.is_target(term, var)
    return is_plain_term(term, var) and (axes is None or frozenset(term.structure[0].deriv_code) <= axes)


def plain_params() -> dict:
    """The active plain-mode settings, ``'auto'`` resolved."""
    from epde.interface.search_config import resolve_plain_params
    return resolve_plain_params(active_config())


def is_plain_term(term, var) -> bool:
    """A plain own-derivative token of ``var``: a single factor that is a
    derivative of ``var`` (any axis, any order), with power 1 (read off the
    factor's parameter, never off a label) and no other parameter."""
    if len(term.structure) != 1 or not term.contains_deriv(var):
        return False
    factor = term.structure[0]
    names = {d['name']: float(factor.params[i]) for i, d in factor.params_description.items()}
    return set(names) <= {'power'} and names.get('power', 1.0) == 1.0


#: ``restore_property`` attempts before an equation without a plain target is given up (as
#: ``fit_rules._ensure_own_derivative``).
ENSURE_MAX_ITER = 100


def _check_plain_tokens(equation, axes=None, *, context=None) -> None:
    """Fail loud when the pool can draw no plain own-derivative token for the equation's variable along
    ``axes`` (the variable's allowed target axes, None for any axis): under ``plain_target`` such an equation
    could never have a target."""
    from epde.operators.common.fill_prune import factors_setting, library_terms
    var = equation.main_var_to_explain
    pool = equation.pool
    key = (id(pool), var, axes)
    context = resolve_context(context)
    tokens = context.plain_state.tokens if context is not None else {}
    entry = tokens.get(key)
    if entry is not None and entry[0]() is pool:
        found = entry[1]
    else:
        library = call_with_context(library_terms, context, pool, factors_setting(equation))
        found = any(is_target_term(term, var, True, axes) for term in library)
        tokens[key] = (weakref.ref(pool), found)
    if found:
        return
    if axes is not None:
        if any(is_plain_term(term, var) for term in call_with_context(
                library_terms, context, pool, factors_setting(equation))):
            raise ValueError(
                "system_rps_params['target_axes']: the token pool can draw no plain derivative of {0!r} along "
                "the allowed grid axes {1}, so no equation for it could have a target. Allow another axis in "
                "target_axes or add a derivative along these axes (max_deriv_order).".format(var, sorted(axes)))
    raise ValueError(
        "system_rps_params['plain_target']: the token pool can draw no plain derivative of {0!r} (a single "
        "derivative factor of power 1), so no equation for it could have a target. Add such a token or set "
        "plain_target=False.".format(var))


def _ensure_target(equation, plain: bool, *, context=None) -> bool:
    """Give ``equation`` a term that can be its target, through the same
    ``restore_property`` step ``fit_rules._ensure_own_derivative``
    uses. Under ``plain_target`` the term must be plain and along the
    variable's allowed axes (:func:`is_target_term`): an equation without one
    draws an own derivative up to :data:`ENSURE_MAX_ITER` times, its structure
    rolled back after every draw that brought none. False when none
    appeared."""
    rows = current_rows(context)
    if getattr(rows, 'form', None) == 'forward':
        rows.ensure_target(equation)
        return True
    if not plain:
        return _ensure_own_derivative(equation)
    var = equation.main_var_to_explain
    axes = target_axes_of(plain_params(), var)
    _check_plain_tokens(equation, axes, context=context)
    if any(is_target_term(term, var, True, axes) for term in equation.structure):
        return True
    snapshot = list(equation.structure)
    for _ in range(ENSURE_MAX_ITER):
        equation.restore_property(mandatory_family=False, deriv=True)
        if any(is_target_term(term, var, True, axes) for term in equation.structure):
            return True
        equation.structure = list(snapshot)
        equation._invalidate_label_cache()
    return False


# ------------------------------------------------------------------ the variable order
_ORDER_TAG = 0x5256


@fit_context_entry
def start_variable_order(seed=None, *, context=None) -> None:
    """A new generator for ``variable_order='random'``: from ``seed``, or, for
    None, from the global random state (read, not drawn from)."""
    if seed is None:
        entropy = [int(x) for x in np.random.get_state()[1]] + [_ORDER_TAG]
    else:
        entropy = [int(seed), _ORDER_TAG]
    resolve_context(context).plain_state.order_rng = np.random.default_rng(entropy)


@fit_context_entry
def release(*, context=None) -> None:
    """Drop what plain mode keeps between calls: the sibling hand-over, the plain-token verdicts, the variable
    order's generator, the fill-and-prune library and Gram stores, the
    system-redundancy test's reported reasons and the invariant rule of every pool."""
    from epde.operators.common import fill_prune, invariant_terms, system_redundancy
    context = resolve_context(context)
    if context is not None:
        context.plain_state.clear()
        context.plain_fits = None
    fill_prune.reset(context)
    invariant_terms.reset(context=context)
    system_redundancy.reset(context=context)


def checkpoint_state(context=None):
    # Rechecking a token verdict can enumerate the term library. Creating
    # those factors consumes search RNG even if the verdict itself is identical.
    context = resolve_context(context)
    plain = context.plain_state
    tokens = [(pool, var, axes, found)
              for (_, var, axes), (ref, found) in plain.tokens.items()
              if (pool := ref()) is not None]
    siblings = [(system, others) for ref, others in plain.siblings.values()
                if (system := ref()) is not None]
    return dict(order=plain.order_rng, tokens=tokens, siblings=siblings, fits=context.plain_fits)


def restore_checkpoint_state(state, context=None):
    context = resolve_context(context)
    plain = context.plain_state
    plain.clear()
    plain.order_rng = state['order']
    fits = context.plain_fits
    if fits is not None:
        fits.update(state.get('fits') or {})
    for pool, var, axes, found in state['tokens']:
        plain.tokens[id(pool), var, axes] = weakref.ref(pool), found
    for system, others in state['siblings']:
        plain.siblings[id(system)] = (weakref.ref(system), list(others))


@fit_context_entry
def start_fit(seed=None, *, cache_fits=False, context=None) -> None:
    """The per-fit state of plain mode, so that a fit does not depend on the fits before it in the process:
    every cache released, then a new variable-order generator (:func:`start_variable_order`)."""
    context = resolve_context(context)
    release(context=context)
    if cache_fits:
        context.plain_fits = OrderedDict()
    start_variable_order(seed, context=context)


def _claims(equations, fitted, order, params):
    """Step 1's deterministic claims under ``order``, read without changing
    anything: (kind per equation -- ('fit' | 'gene', signature) or ('ensure',
    None) for an equation holding no own derivative, or, when its variable
    has allowed target axes, no term :func:`is_target_term` accepts --, the
    signatures taken, the equations left to draw, the 'ensure' ones)."""
    taken, kinds = set(), {}
    fit = list(fitted)
    for i in order:
        eq = equations[i]
        if fit[i] and _keeps_target(eq, params):
            sig = eq.target.factors_labels
            if sig not in taken:
                kinds[i] = ('fit', sig)
                taken.add(sig)
                continue
        fit[i] = False
    for i in order:
        if i in kinds:
            continue
        eq = equations[i]
        var = eq.main_var_to_explain
        axes = target_axes_of(params, var)
        if axes is None:
            holds = any(term.contains_deriv(var) for term in eq.structure)
        else:
            holds = any(is_target_term(term, var, params['plain_target'], axes) for term in eq.structure)
        if not holds:
            kinds[i] = ('ensure', None)
            continue
        term = gene_term(eq, taken)
        if term is not None:
            kinds[i] = ('gene', term.factors_labels)
            taken.add(term.factors_labels)
    draw = [i for i in order if i not in kinds]
    ensure = [i for i in order if i in kinds and kinds[i][0] == 'ensure']
    return kinds, taken, draw, ensure


@fit_context_entry
def _variable_order(equations, fitted, params, *, context=None):
    """(order of step 1, order of step 4 or None) for one plain fit.

    Under ``variable_order='random'`` a permutation is drawn for every fit of
    two or more equations. Step 4 tests in that order. Step 1 uses it only
    where it can matter -- its deterministic claims differ from the fixed
    order's, or two equations left to draw could draw the same term and the
    permutation reorders them, or an equation without an own derivative needs
    the drawing repair -- and the fixed order otherwise: every outcome the
    permutation could give then has the same law, and the global random stream
    stays the fixed order's."""
    n = len(equations)
    ident = list(range(n))
    if n < 2 or params['variable_order'] != 'random':
        return ident, None
    context = resolve_context(context)
    plain = context.plain_state
    if plain.order_rng is None:
        start_variable_order(params['variable_order_seed'], context=context)
    kinds, taken, draw, ensure = _claims(equations, fitted, ident, params)
    overlap = False
    if len(draw) > 1:
        seen = {}
        for i in draw:
            for term in own_derivative_terms(equations[i], taken):
                seen.setdefault(term.factors_labels, set()).add(i)
        overlap = any(len(owners) > 1 for owners in seen.values())
    perm = [int(x) for x in plain.order_rng.permutation(n)]
    kinds_pi = _claims(equations, fitted, perm, params)[0] if perm != ident else kinds
    changed = any(kinds_pi.get(i) != kinds.get(i) for i in range(n))
    reorders = overlap and [i for i in perm if i in draw] != draw
    unmodelled = bool(ensure) and len(draw) + len(ensure) >= 2 and perm != ident
    return (perm if (changed or reorders or unmodelled) else ident), perm


def _keeps_target(equation, params) -> bool:
    """Whether a fitted ``equation`` may keep its target: always when its
    variable has no allowed target axes, else when :func:`is_target_term`
    accepts the target."""
    var = equation.main_var_to_explain
    axes = target_axes_of(params, var)
    return ((axes is None and active_config().domain.evaluation_form != 'forward')
            or is_target_term(equation.target, var, params['plain_target'], axes))


def _install_target(equation, term) -> None:
    equation.target_idx = next(i for i, t in enumerate(equation.structure) if t is term)
    equation._plain_genes = target_gene(term)


def _fitted(equation) -> bool:
    return bool(equation.right_part_selected and equation.target is not None
                and getattr(equation, 'weights_final_evald', False)
                and getattr(equation, 'fitness_calculated', False))


def _dominates(a, b, attrs) -> bool:
    va = [getattr(a, attr) for attr in attrs]
    vb = [getattr(b, attr) for attr in attrs]
    return all(x <= y for x, y in zip(va, vb)) and any(x < y for x, y in zip(va, vb))


def _read_only(result):
    """An ``Equation.evaluate`` memo entry ``(targets, features)`` with
    read-only views of its arrays."""
    def view(array):
        out = np.asarray(array).view()
        out.flags.writeable = False
        return out
    targets, features = result
    return ({key: view(value) for key, value in targets.items()},
            None if features is None else {key: view(value) for key, value in features.items()})


@fit_context_entry
def _versions(equation, cap, coeff_calc, coeff_args, host, host_args, *, context=None) -> list:
    _loop_stats.record('SoEqRPS.plain.candidates', 1, 1)
    context = resolve_context(context)
    rows = current_rows(context)
    if getattr(rows, 'fit_frequencies', False):
        from epde.operators.common.frequency_fit import fitted_factors, fit_support
        from epde.operators.common.invariant_terms import refused
        target_idx = equation.target_idx
        predictors = [j for j in range(len(equation.structure)) if j != target_idx]
        if any(fitted_factors(equation.structure[j]) for j in predictors):
            excluded = call_with_context(refused, context, equation,
                                         [equation.structure[j] for j in predictors])
            kept = [j for j, skip in zip(predictors, excluded) if not skip]
            if any(fitted_factors(equation.structure[j]) for j in kept):
                versions = []
                use_const_token = plain_params().get('constant_token', True)
                const_modes = [False] if use_const_token else ([False, True] if len(kept) < cap else [False])
                for constant in const_modes:
                    variant = call_with_context(fit_support, context, equation, kept, constant, rows)
                    if variant is not None:
                        versions.extend(call_with_context(_linear_versions, context, variant, cap,
                                                          coeff_calc, coeff_args, host, host_args, constant))
                return versions if len(versions) <= 1 else _pareto_versions(versions, host)
    return call_with_context(_linear_versions, context, equation, cap, coeff_calc, coeff_args,
                             host, host_args)


@dataclass(frozen=True)
class _CachedVersion:
    """A pruned native fit, independent of candidate objects and training arrays."""

    kept: tuple
    target: int
    weights: tuple
    scores: tuple
    record_wape: tuple = None
    record_instability: tuple = None

    @accepts_context
    def restore(self, equation, coeff_calc, coeff_args, host, *, context=None):
        context = resolve_context(context)
        variant = equation.clone_shell()
        variant.structure = [deepcopy(equation.structure[i]) for i in self.kept]
        variant.target_idx = self.target
        variant.weights_internal = np.array(self.weights)
        variant.weights_internal_evald = True
        call_with_context(coeff_calc.apply, context, variant, coeff_args)
        variant._record_wape = self.record_wape
        variant._record_instability = self.record_instability
        stamp_fit(variant, mode='plain', context=context)
        for filler, value in zip(host.objectives, self.scores):
            setattr(variant, filler.value_attr, value)
            setattr(variant, filler.flag_attr, True)
        variant.aic = None
        variant.aic_calculated = True
        variant.right_part_selected = True
        return variant


@fit_context_entry
def _linear_versions(equation, cap, coeff_calc, coeff_args, host, host_args,
                     intercept=None, *, context=None) -> list:
    """Reuse only ordered native fits on the current manager's data and fit settings."""
    _loop_stats.record('SoEqRPS.plain.fit_requests', 1, 1)
    context = resolve_context(context)
    cache = (context.plain_fits if context is not None else
             getattr(global_var.samples_manager, 'plain_fits', None))
    if cache is None:
        return call_with_context(_fit_linear_versions, context, equation, cap, coeff_calc, coeff_args,
                                 host, host_args, intercept)
    terms = tuple(map(_term_key, equation.structure))
    key = (equation.main_var_to_explain, equation.target_idx, terms, cap, intercept)
    if key in cache:
        cache.move_to_end(key)
        _loop_stats.record('SoEqRPS.plain.fit_reused', 1, 1)
        return [call_with_context(entry.restore, context, equation, coeff_calc, coeff_args, host)
                for entry in cache[key]]
    versions = call_with_context(_fit_linear_versions, context, equation, cap, coeff_calc, coeff_args,
                                 host, host_args, intercept)
    positions = {term: i for i, term in enumerate(terms)}
    entries = []
    for version in versions:
        kept = tuple(positions[_term_key(term)] for term in version.structure)
        scores = tuple(getattr(version, f.value_attr) for f in host.objectives)
        entries.append(_CachedVersion(kept, version.target_idx, tuple(version.weights_internal), scores,
                                      getattr(version, '_record_wape', None),
                                      getattr(version, '_record_instability', None)))
    cache[key] = tuple(entries)
    if len(cache) > _FIT_CACHE_SIZE:
        cache.popitem(last=False)
    return versions


@fit_context_entry
def _fit_linear_versions(equation, cap, coeff_calc, coeff_args, host, host_args,
                         intercept=None, *, context=None) -> list:
    """The fitted versions of ``equation`` -- S, and S+{1} when the cap leaves
    room for the constant -- that the fitness host accepts, minus one the other
    dominates. Each is a fitted, pruned and scored copy, built exactly as
    ``system_target_selection._equation_variants`` builds a support. S is every
    term but the target, less the terms ``invariant_terms='refuse'`` refuses
    (:mod:`epde.operators.common.invariant_terms`): left out of S, they drop
    with the version's zero terms."""
    from epde.operators.common.subset_selection import (
        store_fit, subset_table, support_scores, trajectory_gram)
    from epde.operators.common.objectives import LOSS_NAN_VAL
    from epde.operators.common.product_rule import declines
    from epde.operators.common import invariant_terms
    from epde.operators.common.multisample import joint_enabled, joint_subset_table

    cfg = active_config()
    decline = plain_params()['product_rule_decline']
    metric = cfg.objectives.instability_metric
    gram_mode = cfg.objectives.gram_mode
    discrepancy = cfg.objectives.discrepancy_metric
    amp_cap = cfg.search_space.rps_amplification_cap
    context = resolve_context(context)
    row_source = context if context is not None else global_var.samples_manager
    slot = slot_of(equation, context)
    gfuncs = row_source.row_weights(slot, 'dm')
    shapes = row_source.row_shapes(slot)

    target, features = call_with_context(equation.evaluate, context)
    if features is None:
        return []
    joint = joint_enabled(len(target))
    analysis = getattr(candidate_history.active_history(), 'analysis', None)
    observed = []
    finite = []
    for key in target.keys():
        X = np.asarray(features[key], dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        y = np.asarray(target[key], dtype=float).reshape(-1)
        sw = np.asarray(gfuncs[key], dtype=float).reshape(-1)
        if analysis is not None:
            observed.append((key, X, y, sw))
        if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
            if joint and analysis is None:
                return []
            continue
        finite.append((key, X, y, sw))
    if not finite and not observed:
        return []
    p = (observed or finite)[0][1].shape[1]
    feature_terms = [term for i, term in enumerate(equation.structure) if i != equation.target_idx]
    # system_rps_params['invariant_terms']='refuse': a term an exact invariant of the variables makes redundant
    # stays out of the support, so the fitted version drops it (invariant_terms; every column under 'keep').
    refused = call_with_context(invariant_terms.refused, context, equation, feature_terms)
    cols = [j for j in range(p) if not refused[j]]
    if not cols:
        return []
    if analysis is not None and not _subset_reducible(equation.target, feature_terms, cols, False):
        # A support can be valid on each trajectory even if opposing slopes
        # cancel in the baseline or the local designs have null directions.
        # A nonfinite predictor can disappear on deletion. Preserve other
        # columns for that trajectory until its exact support is known.
        analysis.offer(equation, feature_terms, cols, observed)
    if not finite or (joint and len(finite) != len(target)):
        return []
    every_feature = sum(1 << j for j in cols)
    use_const_token = plain_params().get('constant_token', True)
    if intercept is None and use_const_token:
        masks = [every_feature]
    else:
        masks = [every_feature] + ([every_feature | (1 << p)] if len(cols) + 1 <= cap else [])
        if intercept is not None:
            masks = [mask for mask in masks if bool(mask >> p) == intercept]

    shared_coefficients = full_rank = None
    if joint:
        disc, amp, _, shared_coefficients, full_rank = joint_subset_table(
            finite, discrepancy=discrepancy, subsets=masks,
            penalty_coeff=host.params['penalty_coeff'])
    samples = []
    for key, X, y, sw in finite:
        if joint:
            continue
        gram = trajectory_gram(None, X, y, sw, shapes[key], gram_mode,
                               equation.main_var_to_explain, key, context=context, equation=equation)
        # The table's own solve gives each version's coefficients (what
        # ``subset_coefficients`` would solve again, byte for byte).
        disc_tab, amp_tab, _, coef_tab = subset_table(X, y, sw, discrepancy=discrepancy, subsets=masks,
                                                      return_coefs=True)
        samples.append((key, X, y, sw, gram, disc_tab, amp_tab, coef_tab))
    if not joint:
        disc = np.mean([s[5] for s in samples], axis=0)
        amp = np.mean([s[6] for s in samples], axis=0)
        separate_rank = SeparateFitRank(finite)

    work_target = equation.target

    inst_attr = host.objectives[1].value_attr if len(host.objectives) > 1 else None
    versions = []
    for position, S in enumerate(masks):
        with_constant = bool((S >> p) & 1)
        if not np.isfinite(disc[position]) or (amp_cap is not None and amp[position] > amp_cap):
            continue
        identifiable = full_rank[position] if joint else separate_rank.accepts(cols, with_constant)
        if not identifiable or _subset_reducible(work_target, feature_terms, cols, with_constant):
            continue
        coefs, sw_weights, vc_scores = [], {}, {}
        for key, X, y, sw, gram, disc_tab, amp_tab, coef_tab in samples:
            full = coef_tab[position]
            coefs.append(full)
            vc_scores[key], sw_weights[key] = support_scores(gram, full != 0, metric)
        variant = deepcopy(equation)
        # The same structure and target: the parent's evaluate() memo serves
        # the variant until a prune wipes it -- read-only, as the variant may
        # only read it.
        variant._eval_cache = {
            generation: {target: _read_only(result) for target, result in memo.items()}
            for generation, memo in equation._eval_cache.items()
        }
        # Reuse the screened joint coefficients. Fitness scores the shared support on each grid.
        weights = (shared_coefficients[position].copy() if joint else
                   np.mean(np.stack(coefs, axis=1), axis=1))
        store_fit(variant, weights, sw_weights, vc_scores)
        call_with_context(coeff_calc.apply, context, variant, coeff_args)
        variant.remove_zero_terms()
        # A version the candidate rules refuse, or one solved for a member of a
        # product-rule pair (product_rule_decline), is not built.
        if call_with_context(_pruned_to_reducible, context, variant) or declines(variant, decline):
            continue
        call_with_context(host.apply, context, variant, host_args)
        _loop_stats.record('SoEqRPS.plain.fit', 1, 1)
        if variant.fitness_value is None or variant.fitness_value >= LOSS_NAN_VAL:
            continue
        # The aggregate cap can hide a finite trade-off on another recording.
        if inst_attr is not None:
            instability = getattr(variant, inst_attr)
            if not np.isfinite(instability) or (instability == np.finfo(float).max
                    and cfg.objectives.multisample_discrepancy != 'per_record'):
                continue
        stamp_fit(variant, mode='plain', context=context)
        variant.right_part_selected = True
        versions.append(variant)

    return _pareto_versions(versions, host)


def _pareto_versions(versions, host):
    if len(versions) == 2:
        if active_config().objectives.multisample_discrepancy == 'per_record':
            from epde.structure.record_objectives import record_objectives
            a, b = [np.asarray(record_objectives(v)) for v in versions]
            if np.all(a <= b) and np.any(a < b):
                return [versions[0]]
            if np.all(b <= a) and np.any(b < a):
                return [versions[1]]
            return versions
        attrs = [filler.value_attr for filler in host.objectives]
        if _dominates(versions[1], versions[0], attrs):
            versions = [versions[1]]
        elif _dominates(versions[0], versions[1], attrs):
            versions = [versions[0]]
    return versions


@fit_context_entry
def apply_plain(objective, eq_selector, eq_args, *, context=None) -> None:
    """Fit every equation of ``objective`` (a SoEq) that needs it, in place.

    1. Targets. An equation that is still fitted keeps its target and refits
       if its recorded data generation changed. The others re-find the term
       their gene names (:func:`gene_term`), then draw among
       their free own-derivative terms, restoring one when there is none. No
       two equations share a target. The equations claim in the order of
       :func:`_variable_order`.
    2. Every equation drops the terms equal to another equation's target and
       those related to its own target by division; a fitted equation that
       loses a term is refitted.
    3. Each equation to fit gets its versions (:func:`_versions`). With none,
       only that equation is marked degenerate, so the population operators
       re-roll it. Otherwise the first is installed, and the other
       combinations of the kept versions become siblings
       (:func:`take_siblings`) -- mutually non-dominated, since the equations
       they share are the same structures.
    4. An equation that follows from the system's others
       (``system_redundancy.redundant_equations``, tested in the order of
       :func:`_variable_order`) is marked degenerate, so it is re-rolled; a
       sibling holding one is not handed over.
    """
    equations = list(objective)
    validate_fit_identity(equations, search_fit_identity(mode='plain'))
    _, eq_subargs = eq_selector.parse_suboperator_args(arguments=eq_args)
    coeff_calc = eq_selector.suboperators['coeff_calc']
    host = eq_selector.suboperators['fitness_calculation']
    coeff_args = eq_subargs['coeff_calc']
    host_args = eq_subargs['fitness_calculation']
    space = active_config().search_space
    cap = plain_kept_terms_cap(space.equation_terms_max_number)

    keys = list(objective.vals.equation_keys)
    context = resolve_context(context)
    generation = context.generation if context is not None else None
    rows = current_rows(context)
    forward = getattr(rows, 'form', None) == 'forward'
    fitted = [_fitted(eq) for eq in equations]
    degenerate = [False] * len(equations)
    targets = [None] * len(equations)
    taken = set()
    params = plain_params()
    order, test_order = call_with_context(_variable_order, context, equations, fitted, params)

    # 1. Targets: fitted equations first, then the genes, then fresh draws.
    for i in order:
        eq = equations[i]
        if fitted[i] and _keeps_target(eq, params) and eq.target.factors_labels not in taken:
            targets[i] = eq.target
            taken.add(eq.target.factors_labels)
            if getattr(eq, '_plain_genes', None) is None:
                eq._plain_genes = target_gene(eq.target)
            fitted[i] = not fit_generation_changed(eq, generation)
        else:
            fitted[i] = False
    for i in order:
        eq = equations[i]
        if targets[i] is not None:
            continue
        if not _ensure_target(eq, params['plain_target'], context=context):
            degenerate[i] = True
            continue
        term = gene_term(eq, taken)
        if term is not None:
            targets[i] = term
            taken.add(term.factors_labels)
    for i in order:
        eq = equations[i]
        if targets[i] is not None or degenerate[i]:
            continue
        options = own_derivative_terms(eq, taken)
        if not options:
            degenerate[i] = True
            continue
        targets[i] = options[np.random.randint(len(options))]
        taken.add(targets[i].factors_labels)

    # 2. The target rules, as removals.
    signatures = [None if term is None else term.factors_labels for term in targets]
    for i, eq in enumerate(equations):
        if degenerate[i]:
            continue
        others = {sig for j, sig in enumerate(signatures) if j != i and sig is not None}
        kept = [term for term in eq.structure
                if term is targets[i]
                or (term.factors_labels not in others and not _related_to_target(term, targets[i])
                    and (not forward or rows.is_predictor(term)))]
        if len(kept) != len(eq.structure):
            eq.structure = kept
            eq._invalidate_label_cache()
            fitted[i] = False
        if len(kept) < 2:
            degenerate[i] = True
            continue
        if not fitted[i]:
            eq.reset_state(True)
            _install_target(eq, targets[i])

    # 3. Fit.
    per_equation = []
    for i, eq in enumerate(equations):
        if degenerate[i]:
            per_equation.append([])
        elif fitted[i]:
            per_equation.append([eq])
        else:
            per_equation.append(call_with_context(_versions, context, eq, cap, coeff_calc, coeff_args,
                                                  host, host_args))
    for i, versions in enumerate(per_equation):
        if not versions:
            _mark_unassignable([equations[i]], host, mode='plain', context=context)
            if targets[i] is not None:
                equations[i]._plain_genes = target_gene(targets[i])
    for key, eq, versions, was_fitted in zip(keys, equations, per_equation, fitted):
        if versions and not was_fitted:
            versions[0].metaparameters = eq.metaparameters
            objective.vals.replace_gene(gene_key=key, value=versions[0])
    complete = all(per_equation)
    if complete:
        candidate_history.fitted(objective, 'plain_primary')

    siblings = []
    if complete and any(len(versions) > 1 for versions in per_equation):
        for combo in itertools.product(*[range(len(versions)) for versions in per_equation]):
            if not any(combo):
                continue
            # The redundancy test first, on the equations the sibling would
            # hold in its order (``list(sibling)``): it reads their structures
            # and weights only, which the copies below keep, so a refused combo
            # is never copied.
            chosen = {key: versions[k] if k else objective.vals[key]
                      for key, versions, k in zip(keys, per_equation, combo)}
            if call_with_context(redundant_equations, context, [chosen[key] for key in objective.vars_to_describe]):
                if candidate_history.active_history() is not None:
                    record_rejected_variant(objective, chosen, 'plain_redundant_sibling')
                continue
            sibling = deepcopy(objective)
            for key, versions, k in zip(keys, per_equation, combo):
                if k:
                    variant = deepcopy(versions[k])
                    variant.metaparameters = sibling.vals[key].metaparameters
                    sibling.vals.replace_gene(gene_key=key, value=variant)
            siblings.append(sibling)
        _loop_stats.record('SoEqRPS.plain.siblings', len(siblings), len(siblings))
    # 4. An equation that follows from the others (system_redundancy) is re-rolled like one without a
    #    version; a sibling holding one was not kept above.
    if complete:
        redundant = call_with_context(redundant_equations, context, list(objective), order=test_order)
        if redundant:
            candidate_history.outcome(objective, 'rejected', 'plain_redundant_primary')
        else:
            candidate_history.outcome(objective, 'handover', 'plain_primary')
        for i in redundant:
            _loop_stats.record('SoEqRPS.plain.redundant', 1, 1)
            _mark_unassignable([objective.vals[keys[i]]], host, mode='plain', context=context)
    call_with_context(_hand_over, context, objective, siblings)
