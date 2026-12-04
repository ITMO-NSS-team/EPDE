"""Joint target assignment and cross-equation repair for a system."""

from collections import defaultdict
from copy import deepcopy
from functools import partial
import itertools
import warnings

import numpy as np

from epde import _loop_stats
import epde.globals as global_var
from epde.interface.search_config import (
    ASSIGNMENT_MAX_SUBSETS, active_config, assignment_subset_count, rps_param,
)
from epde.operators.common.equation_target_selection import _regen_or_drop_term
from epde.operators.common.fit_rules import (
    _ensure_own_derivative, _mark_unassignable, _pruned_to_reducible, _related_to_target,
    _rps_declined, _subset_reducible, SeparateFitRank,
)
from epde.operators.utils.template import CompoundOperator
from epde.optimizers import candidate_history
from epde.optimizers.pareto import nondominated_mask
from epde.structure.evaluation_rows import (
    call_with_context, fit_context_entry, fit_generation_changed, resolve_context, search_fit_identity,
    slot_of, stamp_fit, term_columns, validate_fit_identity,
)
from epde.structure.main_structures import Equation


def _equations_share_active_structure(eq_a: Equation, eq_b: Equation) -> bool:
    """True iff two equations of a system encode the same law rearranged:
    their ACTIVE structures (the target plus every nonzero-weight term, factor
    powers kept -- ``Equation.active_terms_labels``) are identical and
    non-empty.

    This is deliberately EXACT equality, not subset/superset: this predicate
    must NOT flag a system where one equation's active terms are a strict
    superset of another's (e.g. ``dv/dx0 = v + u + du/dx0`` alongside
    ``du/dx0 = u + v``). Such a superset does carry the other equation's
    target, so ``_carries_target_of`` repairs it. Which term each equation explains
    does not enter: the same term set under two different targets is one law
    solved for two quantities. The degenerate case this predicate targets is
    two equations collapsing into the SAME law (e.g. both Navier-Stokes
    velocity equations turning into the continuity law), which leaves the
    system with fewer independent equations than variables. A declined
    equation (:func:`_rps_declined`) states no law, so it shares none.
    """
    if _rps_declined(eq_a) or _rps_declined(eq_b):
        return False
    sig_a = eq_a.active_terms_labels
    return bool(sig_a) and sig_a == eq_b.active_terms_labels


def _reserved_target_signature(equation: Equation):
    """The factor signature of ``equation``'s target, or None when it reserves
    nothing: no target, a target without a derivative of the equation's own
    variable, or a declined equation (:func:`_rps_declined`). The second case
    is the placeholder :func:`_mark_unassignable` installs when no term holds
    such a derivative (``u*v``, say); reserving that ordinary feature would
    reroll it out of a healthy equation that holds it as a true term.
    """
    if _rps_declined(equation):
        return None
    target = equation.target
    if target is None or not target.contains_deriv(equation.main_var_to_explain):
        return None
    return target.factors_labels


def _carries_target_of(eq_with_target: Equation, eq_other: Equation) -> bool:
    """True iff ``eq_other`` carries ``eq_with_target``'s TARGET as a whole,
    standalone term of its ACTIVE structure (``Equation.active_terms_labels``:
    the target plus every nonzero-weight term, factor powers kept).

    Whole-term equality only. The target inside a product is coupling and is
    never flagged: continuity's ``v_y`` in the v-momentum convective term
    ``v*v_y``, the double pendulum's ``theta2''`` in ``cos(D)*theta2''``.
    Banning it as a factor would make both true systems unreachable. A
    different power is a different term too (``(dv/dx0)^2`` is not
    ``dv/dx0``).

    ``eq_other``'s own target counts: two equations explaining one composite
    target (``du/dx0 * dv/dx0``) are flagged. So does a strict superset of
    another equation's active set, which always holds that equation's target.
    The rule therefore subsumes the duplicate-equation guard, since equal
    active sets always hold each other's targets. Only a valid right part is
    reserved (``_reserved_target_signature``), and a declined ``eq_other``
    carries nothing (:func:`_rps_declined`).
    """
    sig = _reserved_target_signature(eq_with_target)
    return (sig is not None and not _rps_declined(eq_other)
            and sig in eq_other.active_terms_labels)


def _reroll_term(equation: Equation, term, banned_sigs, *, max_iter: int,
                 stats_name: str) -> None:
    """Redraw ``term`` in place until it leaves ``banned_sigs`` and duplicates
    no other term of ``equation``, then drop the equation's stale fit.

    The redraw keeps the Term object, so a rerolled TARGET stays the installed
    target (``reset_for_structure_change`` keeps it) and the caller's
    re-selection decides afresh which term explains the equation.

    On cap-hit a surviving duplicate is dropped via the ``_regen_or_drop_term``
    drop policy; a still-banned but unique term is tolerated, since the
    caller's convergence loop re-checks it.
    """
    attempts = 0
    for _ in range(max_iter):
        attempts += 1
        term.randomize()
        term.resetSavedState()
        signatures = {t.factors_labels for t in equation.structure}
        if (term.factors_labels not in banned_sigs
                and len(signatures) == len(equation.structure)):
            break
    _loop_stats.record(stats_name, attempts, max_iter)
    # Cap-hit may leave the rerolled term as a DUPLICATE -- a duplicate must
    # never ride out of RPS, so drop it (regenerate attempts already spent).
    _regen_or_drop_term(equation, term, max_iter=0,
                        stats_name=stats_name + '.drop')
    signatures = {t.factors_labels for t in equation.structure}
    if len(signatures) != len(equation.structure):
        # The drop was refused by the two-term floor. Uniqueness is the hard
        # invariant -- the next ``EqRightPartSelector.apply`` asserts on it --
        # while leaving ``banned_sigs`` is only what the loop above aimed for,
        # so redraw on uniqueness alone rather than hand a duplicate to the
        # caller.
        _regen_or_drop_term(equation, term, max_iter=100,
                            stats_name=stats_name + '.dedup')

    equation.reset_for_structure_change()


def _break_target_leak(equation: Equation, leak_sig, banned_sigs, *,
                       max_iter: int = 2000) -> bool:
    """Reroll the term of ``equation`` whose factor signature is ``leak_sig``,
    another equation's target (``_carries_target_of``).

    ``banned_sigs`` is every OTHER equation's target signature; a redraw onto
    any of them would only move the leak, so it is redrawn. The term may be
    ``equation``'s own target (one composite target explained twice); it is
    rerolled like any other term. Returns False, changing nothing, when no
    term carries ``leak_sig``; otherwise True, with the fit reset so the
    caller can re-run right-part selection.
    """
    term = next((t for t in equation.structure if t.factors_labels == leak_sig), None)
    if term is None:
        return False
    _reroll_term(equation, term, banned_sigs, max_iter=max_iter,
                 stats_name='break_target_leak')
    return True


def _break_equation_duplication(equation: Equation, shared_sigs, *,
                                preferred_sigs=(), max_iter: int = 2000) -> bool:
    """Break a system-level degeneracy -- ``equation`` encoding the same law
    as another equation of the system (``_equations_share_active_structure``)
    -- by rerolling ONE of its non-target terms whose factor signature belongs
    to ``shared_sigs``, the active term set the two equations share.

    The term matching ``preferred_sigs`` (the other equation's target
    signature, as ``SoEqRightPartSelector`` passes it) goes first, so the
    rerolled equation stops restating the other equation's explained quantity
    before a genuinely shared coupling term is touched. One rerolled term is
    enough to make the two structures differ; whether the re-selected fit
    stays different is for the caller's convergence loop to check. The target
    itself is never rerolled -- the caller re-selects the right part anyway.

    A redraw is accepted once it leaves ``shared_sigs`` and duplicates no
    other term of the equation (``_reroll_term``). Since the target-term rule
    landed this guard is a backstop: every duplicate pair also leaks a target
    (``_carries_target_of``), and ``SoEqRightPartSelector`` repairs that first.

    Returns False, changing nothing, when there is no candidate: the shared
    structure is carried by the target alone (the equation's active set is
    just its target), so no non-target term can be rerolled. The caller's
    postcondition reports such a pair. Otherwise returns True, with the cached
    fitness/weight state reset so the caller can re-run right-part selection.
    """
    candidates = [term for idx, term in enumerate(equation.structure)
                  if idx != getattr(equation, 'target_idx', None)
                  and term.factors_labels in shared_sigs]
    if not candidates:
        return False
    preferred = [t for t in candidates if t.factors_labels in preferred_sigs]
    term = preferred[0] if preferred else candidates[0]
    _reroll_term(equation, term, shared_sigs, max_iter=max_iter,
                 stats_name='break_equation_duplication')
    return True


# ---------------------------------------------------------------------------
# 'assignment' mode (search_space.system_rps_mode): a system's targets and
# supports are chosen together, by enumeration and dominance.
# ---------------------------------------------------------------------------

#: Upper bound on the system variants compared for one system. The product of
#: the per-equation fronts is small in practice (a few subsets per equation, a
#: few target assignments); the cap keeps a pathological library bounded.
MAX_SYSTEM_VARIANTS = 4096


def _sector_pick(variants, candidates, value_attrs, sector=None):
    """``variant_pick='sector'``: the candidate closest to the current mating
    sector's direction, by PBI in each equation's own plane (the population's
    normalizer, ideal at the origin, ``evolution.PBI_penalty``). Under
    per-equation niching the served equation decides and the worst of the
    others breaks ties; otherwise the worst equation decides (minimax: no
    values are added across equations). None when no sector is known yet
    (the initial population)."""
    if sector is None:
        return None
    weight, normalizer, focus = sector
    theta = active_config().evolution.PBI_penalty
    weight = np.asarray(weight, dtype=float)
    direction = weight / max(np.linalg.norm(weight), 1e-300)
    n_eq = len(variants[0])
    n_types = len(value_attrs)

    worst = getattr(normalizer, '_worst_vals', None)
    if normalizer is not None and worst is not None and np.size(worst) != n_eq * n_types:
        return None           # a normalizer of another objective layout: no usable sector

    def plane_pbis(variant):
        full = np.array([getattr(eq, attr) for attr in value_attrs for eq in variant], dtype=float)
        if normalizer is not None:
            full = normalizer(full)
        pbis = []
        for e in range(n_eq):
            point = full[[t * n_eq + e for t in range(n_types)]]
            d1 = float(point @ direction)
            pbis.append(d1 + theta * float(np.linalg.norm(point - d1 * direction)))
        return pbis

    def key(k):
        pbis = plane_pbis(variants[k])
        if focus is not None and focus < n_eq:
            others = [p for e, p in enumerate(pbis) if e != focus]
            return (pbis[focus], max(others) if others else 0.0, k)
        return (max(pbis), sorted(pbis), k)

    return min(candidates, key=key)


def _pareto_mask_2d(a, b) -> np.ndarray:
    """Non-dominated mask for minimisation of the pairs ``(a[i], b[i])``.

    Point i is dominated when some j has ``a[j] <= a[i]``, ``b[j] <= b[i]`` and
    one of them strictly: some ``a[j] < a[i]`` with ``b[j] <= b[i]``, or some
    ``a[j] == a[i]`` with ``b[j] < b[i]``. With every value finite that is read
    off one sort by ``a`` (the smallest ``b`` before i's run of equal ``a``, and
    the smallest ``b`` within it) -- comparisons only, so the mask is the
    pairwise definition's exactly. Anything non-finite takes the pairwise loop.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        keep = np.ones(a.size, dtype=bool)
        for i in range(a.size):
            dominated = (a <= a[i]) & (b <= b[i]) & ((a < a[i]) | (b < b[i]))
            keep[i] = not dominated.any()
        return keep
    keep = np.ones(a.size, dtype=bool)
    if a.size == 0:
        return keep
    order = np.argsort(a, kind='stable')
    a_s, b_s = a[order], b[order]
    starts = np.flatnonzero(np.concatenate([[True], a_s[1:] != a_s[:-1]]))
    run_min = np.minimum.reduceat(b_s, starts)
    # The smallest b of every run strictly before each run (inf for the first).
    before = np.concatenate([[np.inf], np.minimum.accumulate(run_min)[:-1]])
    run_of = np.repeat(np.arange(starts.size), np.diff(np.append(starts, a_s.size)))
    dominated = (before[run_of] <= b_s) | (run_min[run_of] < b_s)
    keep[order] = ~dominated
    return keep


def _admissible_front(eligible, a, b, admissible) -> list:
    """The positions of ``eligible`` that are admissible and non-dominated
    among the ADMISSIBLE ones on ``(a, b)``, in ``eligible`` order --
    ``admissible(i)`` asked only of positions that reach a front.

    Inadmissible front members are dropped and the front recomputed until every
    member is admissible. Dominance is a strict partial order, so a position
    dominated by a dropped one is dominated by a non-dominated one too, and the
    result is the front of the admissible positions exactly: a few checks
    instead of one per position (``_subset_rank_deficient`` is a QR over every
    row).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    verdict = {}
    while eligible:
        front = [i for i, keep in zip(eligible, _pareto_mask_2d(a[eligible], b[eligible])) if keep]
        for i in front:
            if i not in verdict:
                verdict[i] = bool(admissible(i))
        refused = {i for i in front if not verdict[i]}
        if not refused:
            return front
        eligible = [i for i in eligible if i not in refused]
    return []


#: Without ``'assignment'`` mode's ``selected_terms_max_number``, above this many
#: columns (features + constant) the exhaustive subset enumeration is refused:
#: 2^12 subsets, each with an instability estimate, per target and per
#: equation.
MAX_ASSIGNMENT_COLUMNS = 12
#: Under the cap: the most subsets of at most that many columns scored per
#: target and equation -- a bound on their number, not on memory (see
#: ``search_config.ASSIGNMENT_MAX_SUBSETS``).
MAX_ASSIGNMENT_SUBSETS = ASSIGNMENT_MAX_SUBSETS
#: Under ``instability_metric='dyad'``: score each subset once per
#: :func:`_apply_assignment` call, from the call's union slab Grams
#: (:meth:`_ScreenCallState.dyad_scores`), instead of once per key.
#: ``'coupled'`` (default) does so for systems of two or more equations, whose
#: target assignments ask for the same subsets again (41% of lorenz's
#: scorings repeat within a call, 1.8x on its calls); a single equation has
#: nothing to reuse. ``True`` / ``False`` force it on / off: the A/B switch of
#: the benchmark harness, not a user setting.
_DYAD_MEMO = 'coupled'


def _use_dyad_memo(n_equations: int) -> bool:
    """Whether an assignment call over ``n_equations`` equations scores its
    dyad subsets through the memo (``_DYAD_MEMO``)."""
    if active_config().objectives.instability_metric != 'dyad':
        return False
    if _DYAD_MEMO == 'coupled':
        return n_equations > 1
    return bool(_DYAD_MEMO)


def _capped_masks(n_cols: int, selected_max: int) -> list:
    """The bitmasks over ``n_cols`` columns with 1 .. ``selected_max`` bits
    set, ascending: with the cap at or above ``n_cols`` exactly
    ``range(1, 1 << n_cols)``, the uncapped search's subsets in its order."""
    top = min(int(selected_max), n_cols)
    return sorted(sum(1 << j for j in combo) for k in range(1, top + 1)
                  for combo in itertools.combinations(range(n_cols), k))


class _Candidate(object):
    """An equation offered to system assembly, with its scores and structure.

    A subset-table candidate builds its fit on first use. A candidate scored
    by the fitness host holds the pruned equation that produced its scores.
    """

    def __init__(self, values, terms_labels, build):
        for attr, value in values.items():
            setattr(self, attr, value)
        self.terms_labels = terms_labels
        self._build = build
        self._variant = None

    def materialize(self):
        if self._build is not None:
            self._variant = self._build()
            # The fitted equation can outlive the measured rows and their owner.
            self._build = None
        return self._variant

    @classmethod
    def from_fit(cls, fit, host, per_record, *, context=None):
        values = {filler.value_attr: getattr(fit, filler.value_attr) for filler in host.objectives}
        generation = getattr(context, 'generation', None)

        def claim_fit():
            if context is not None and context.generation != generation:
                raise ValueError('Assignment observations have changed since this support was scored.')
            return fit

        candidate = cls(values, fit.terms_labels, claim_fit)
        from epde.structure.record_objectives import record_objectives
        candidate.objective_vector = (record_objectives(fit)
                                      if per_record else tuple(values.values()))
        return candidate


class _ScreenCallState(object):
    """The exact screen's state for ONE :func:`_apply_assignment` call
    (``subset_search._ENGINE == 'exact'``).

    Within a call every equation's structure is fixed, so the screen works on
    one union per equation: the weighted Gram of ALL its terms' columns and
    the constant, per trajectory, built once (:meth:`_union`). A key's
    problem -- its target's cross moments, its feature columns -- is gathered
    from the union (``subset_search.assemble_from_union``) and is bitwise the
    sub-block of any superset's, so the lists of a removed set are derived
    from the deep lists (``2 * screen_size`` per size) of a searched superset
    (``subset_search.derive``) and searched only when that cannot be
    certified. The first search of a target is of its whole feature set (no
    term removed), the superset of every removed set.

    The masks are those of the canonical statistic
    (``subset_search.canonical_values``), not of :func:`screened_masks`'s
    BLAS-built Gram: the two keep different subsets only where RSS values tie
    to round-off at the cut. Columns are ordered by their terms' labels, the
    constant last, ties at the cut broken in that order -- the order
    :func:`_equation_variants` gives the legacy screen.
    """

    def __init__(self, equations, selected_max, screen_size, dyad_memo=False, *, context=None):
        self.context = resolve_context(context)
        self.generation = getattr(self.context, 'generation', None)
        self.equations = list(equations)
        self.M = None if selected_max is None else int(selected_max)
        self.B = None if screen_size is None else int(screen_size)
        self.D = None if screen_size is None else 2 * self.B
        self.dyad_memo = bool(dyad_memo)
        self._unions = {}
        self._raws = {}
        self._targets_checked = {}
        self._deep = defaultdict(list)
        self._dyad_blocks = {}
        self._dyad_scores = {}
        self.stats = dict(keys=0, searches=0, derived=0, fallbacks=0, legacy=0,
                          dyad_scored=0, dyad_reused=0, dyad_direct=0)

    def _union(self, i):
        """Equation ``i``'s terms (copies, so the population's are not
        touched), their label sort keys, and per trajectory the weighted Gram
        of ``[every term | 1]`` with each column's finiteness. A non-finite
        column is zeroed before the product, so it reaches no other entry."""
        if i in self._unions:
            return self._unions[i]
        terms = [deepcopy(term) for term in self.equations[i].structure]
        slot = slot_of(self.equations[i], self.context)
        values = [term_columns(term, slot, self.context) for term in terms]
        row_source = self.context if self.context is not None else global_var.samples_manager
        gfuncs = row_source.row_weights(slot, 'dm')
        per_key, columns = {}, {}
        for key in values[0].keys():
            cols = [np.asarray(value[key], dtype=float).reshape(-1) for value in values]
            X = np.column_stack(cols + [np.ones(len(cols[0]))])
            finite = np.all(np.isfinite(X), axis=0)
            sw = np.asarray(gfuncs[key], dtype=float).reshape(-1)
            if not np.all(np.isfinite(sw)) or np.any(sw < 0):
                raise ValueError('sample weights must be finite and non-negative.')
            Xw = X * np.sqrt(sw)[:, None]
            Xw[:, ~finite] = 0.0
            per_key[key] = (Xw.T @ Xw, finite)
            if self.dyad_memo:
                X[:, ~finite] = 0.0
                columns[key] = (X, sw)
        labels = [term.factors_labels for term in terms]
        union = dict(terms=terms, per_key=per_key, keys=list(per_key), columns=columns,
                     sort_keys=[tuple(sorted(repr(lab) for lab in term.factors_labels))
                                for term in terms],
                     duplicate_labels=len(set(labels)) < len(labels))
        self._unions[i] = union
        return union

    def _raw(self, i, traj):
        """The union Gram of equation ``i`` summed over the trajectories
        ``traj``, in their order (one sum per call, shared by every key)."""
        if (i, traj) not in self._raws:
            per_key = self._unions[i]['per_key']
            raw = per_key[traj[0]][0].copy()
            for key in traj[1:]:
                raw = raw + per_key[key][0]
            self._raws[(i, traj)] = raw
        return self._raws[(i, traj)]

    def _canonical(self, union, features):
        """The union columns of ``features`` (term indices) in canonical
        order, the constant last, and each one's bit in the key's masks
        (feature ``c`` of the key is bit ``c``, the constant bit
        ``len(features)``)."""
        order = sorted(range(len(features)),
                       key=lambda c: (union['sort_keys'][features[c]], features[c]))
        cols = [features[c] for c in order] + [len(union['terms'])]
        bits = order + [len(features)]
        return cols, dict(zip(cols, bits))

    def _target_is_its_column(self, i, t, finite):
        """The union's cross moments use the target term's own column; the
        key's target must be that column bit for bit (checked once per target
        and trajectory)."""
        for key, _X, y, _sw in finite:
            if (i, t, key) not in self._targets_checked:
                slot = slot_of(self.equations[i], self.context)
                column = term_columns(self._unions[i]['terms'][t], slot, self.context)[key]
                self._targets_checked[(i, t, key)] = np.array_equal(
                    y, np.asarray(column, dtype=float).reshape(-1))
            if not self._targets_checked[(i, t, key)]:
                return False
        return True

    def _search(self, i, t, traj, cols, store=True):
        """The deep lists of the union columns ``cols`` (canonical order) for
        target ``t`` on ``traj``, stored for derivation when ``store``."""
        from epde.operators.common.subset_search import ExactScreen, assemble_from_union
        raw = self._raw(i, traj)
        A, b, yy, kept = assemble_from_union(raw, raw[:, t], raw[t, t], cols)
        deep = ExactScreen(A, b, yy, self.M, self.D).levels()
        self.stats['searches'] += 1
        if store:
            self._deep[(i, t)].append((tuple(int(c) for c in kept), traj, deep))
            self._deep[(i, t)].sort(key=lambda entry: len(entry[0]))
        return deep

    def _derive(self, i, t, traj, kept):
        from epde.operators.common.subset_search import derive
        members = set(kept)
        index = {c: n for n, c in enumerate(kept)}
        for kept_s, traj_s, deep in self._deep[(i, t)]:
            if traj_s != traj or not members <= set(kept_s):
                continue
            lists = derive(deep, [index.get(c, -1) for c in kept_s], self.M, self.B)
            if lists is not None:
                return lists
        return None

    def masks(self, i, t, features, finite) -> set:
        """The screened bitmasks over the key's columns ``[X | 1]`` (feature
        ``c`` on bit ``c``, the constant on the top bit): the first
        ``screen_size`` supports of each size 1 .. ``selected_max`` by the
        canonical statistic. ``i`` is the equation's position, ``t`` the
        target's term index, ``features`` the key's feature term indices in
        its column order, ``finite`` the key's ``(key, X, y, sw)`` rows."""
        self.stats['keys'] += 1
        union = self._union(i)
        keys = {key for key, *_ in finite}
        traj = tuple(key for key in union['keys'] if key in keys)
        if (len(traj) != len(keys)
                or not all(union['per_key'][key][1][list(features) + [t]].all() for key in traj)
                or not self._target_is_its_column(i, t, finite)):
            # Not the union's problem -- which cannot happen while
            # Equation.evaluate reads its columns from Term.evaluate: the
            # legacy screen on the key's own data.
            self.stats['legacy'] += 1
            return self._legacy(union, features, finite)
        cols, bits = self._canonical(union, features)
        raw = self._raw(i, traj)
        kept = tuple(c for c in cols if raw[c, c] > 0)      # assemble_from_union's rule
        lists = None
        if not union['duplicate_labels']:
            if not self._deep[(i, t)]:
                whole = self._whole_features(union, t)
                if all(union['per_key'][key][1][whole].all() for key in traj):
                    self._search(i, t, traj, self._canonical(union, whole)[0])
            lists = self._derive(i, t, traj, kept)
            if lists is not None:
                self.stats['derived'] += 1
        if lists is None:
            # Searched on the key's own columns: no stored superset certifies
            # its lists, or two terms share labels (no derivation then).
            self.stats['fallbacks'] += 1
            deep = self._search(i, t, traj, cols, store=not union['duplicate_labels'])
            lists = {k: S[:self.B] for k, (_v, S, _whole) in deep.items()}
        return {sum(1 << bits[kept[c]] for c in support)
                for S in lists.values() for support in S.tolist()}

    def dyad_scores(self, i, t, features, key, subsets, grid_shape, y):
        """``survival.dyad_subset_scores`` of a key's subsets on trajectory
        ``key``, from the call's union slab Grams and memoised over the call
        (``_DYAD_MEMO``), or None when the key is not the union's problem.

        ``subsets`` index the key's ``[X | 1]`` (feature ``c`` -> column ``c``,
        the constant -> ``len(features)``). A subset's score depends on its
        terms, the target and the trajectory only -- the slab partitions are
        the search's (``survival.dyad_t_min_rows``) -- so the subsets of ONE
        union slab Gram per (equation, trajectory, partition, grid axis) are
        sub-blocks of it, bit-identical whichever key asks, and a subset
        scored for one removed set is reused for every other. Each axis is cut
        as storage axis 0 (``survival._axis_layouts``) and the per-term scores
        are combined over the axes as ``survival.dyad_scores`` does. The
        scores differ from the per-key computation only at round-off (the slab
        Grams are formed over the union's columns, the target as one of
        them)."""
        from epde.operators.common import survival
        union = self._union(i)
        if key not in union['columns'] or not self._target_is_its_column(
                i, t, [(key, None, y, None)]) or not union['per_key'][key][1][t]:
            return None
        n_terms = len(union['terms'])
        cols = [tuple(features[j] if j < len(features) else n_terms for j in S) for S in subsets]
        out = np.empty(len(subsets))
        missing = defaultdict(list)
        for n, c in enumerate(cols):
            score = self._dyad_scores.get((i, t, key, c))
            if score is None:
                missing[len(c)].append(n)
            else:
                out[n] = score
                self.stats['dyad_reused'] += 1
        for size, idxs in sorted(missing.items()):
            if size == 0:
                out[idxs] = np.inf
                continue
            min_rows = survival.dyad_t_min_rows(size)
            X, sw = union['columns'][key]
            layouts = survival._axis_layouts(X.shape[0], grid_shape)
            per_axis = []
            for axis, order, shape in layouts:
                if (i, key, min_rows, axis) not in self._dyad_blocks:
                    Xa = X if order is None else X[order]
                    swa = sw if order is None or sw is None else sw[order]
                    parts, G_all, _ = survival.dyad_t_blocks(Xa, np.zeros(Xa.shape[0]), swa, shape,
                                                             Xa.shape[0], min_rows, context=self.context)
                    # Under the design solves (survival._DESIGN_SOLVES) the slab designs too, the target one of their
                    # columns: factored per slab when a solve first reads it, and kept for every later target and
                    # subset.
                    R = (survival._SlabFactors(Xa, swa, parts)
                         if survival._DYAD_SOLVE in survival._DESIGN_SOLVES else None)
                    self._dyad_blocks[(i, key, min_rows, axis)] = (parts, G_all, R)
                parts, G_all, R = self._dyad_blocks[(i, key, min_rows, axis)]
                per_axis.append(survival.dyad_t_scores_from_blocks(parts, G_all, G_all[:, :, t],
                                                                   [list(cols[n]) for n in idxs],
                                                                   None if R is None else (R, t),
                                                                   per_term=len(layouts) > 1))
            if len(layouts) == 1:
                scores = per_axis[0]
            else:
                with np.errstate(over='ignore'):
                    scores = np.sum(np.nan_to_num(survival._combine_axes(np.stack(per_axis))), axis=1)
            for n, score in zip(idxs, scores):
                out[n] = score
                self._dyad_scores[(i, t, key, cols[n])] = float(score)
            self.stats['dyad_scored'] += len(idxs)
        return out

    def _whole_features(self, union, t):
        """Target ``t``'s features with no term removed: every other term
        not related to it (:func:`_related_to_target`), as in
        :func:`_equation_variants` with an empty removed set."""
        terms = union['terms']
        return [j for j, term in enumerate(terms)
                if j != t and not _related_to_target(term, terms[t])]

    def _legacy(self, union, features, finite):
        from epde.operators.common.subset_search import screened_masks
        order = sorted(range(len(features)), key=lambda c: (union['sort_keys'][features[c]], c))
        return screened_masks(np.vstack([X for _key, X, _y, _sw in finite]),
                              np.concatenate([y for _key, _X, y, _sw in finite]),
                              np.concatenate([sw for _key, _X, _y, sw in finite]),
                              self.M, self.B, order)


def _score_assignment_fit(work, weights, sw_weights, vc_scores, coeff_calc, coeff_args,
                          host, host_args, context):
    from epde.operators.common.objectives import LOSS_NAN_VAL
    from epde.operators.common.subset_selection import store_fit

    variant = deepcopy(work)
    store_fit(variant, weights, sw_weights, vc_scores)
    call_with_context(coeff_calc.apply, context, variant, coeff_args)
    variant.remove_zero_terms()
    if call_with_context(_pruned_to_reducible, context, variant):
        _loop_stats.record('SoEqRPS.assign.pruned_reducible', 1, 1)
        return None
    call_with_context(host.apply, context, variant, host_args)
    if variant.fitness_value is None or variant.fitness_value >= LOSS_NAN_VAL:
        return None
    variant.right_part_selected = True
    stamp_fit(variant, mode='assignment', context=context)
    return variant


def _multisample_assignment_candidates(work, finite, masks, shapes, coeff_calc, coeff_args,
                                       host, host_args, context, *, joint):
    """Build the numerical front of the fitted laws on their configured recording coordinates."""
    from epde.operators.common.multisample import fit_joint_subsets
    from epde.operators.common.subset_selection import subset_table, support_scores, trajectory_gram

    objectives = active_config().objectives
    terms = [term for i, term in enumerate(work.structure) if i != work.target_idx]
    p = len(terms)
    offered = range(1, 1 << (p + 1)) if masks is None else masks
    separate_rank = None if joint else SeparateFitRank(finite)
    eligible = []
    for mask in offered:
        cols = [j for j in range(p) if (mask >> j) & 1]
        intercept = bool(mask >> p)
        if (cols and not _subset_reducible(work.target, terms, cols, intercept)
                and (joint or separate_rank.accepts(cols, intercept))):
            eligible.append(mask)
    if not eligible:
        return []

    grams = {}
    if joint:
        _, _, coefficients, full_rank = fit_joint_subsets(finite, subsets=eligible)
        weights = coefficients[full_rank]
    else:
        tables = []
        for key, X, y, sw in finite:
            tables.append(subset_table(X, y, sw, subsets=eligible, return_coefs=True)[-1])
            grams[key] = trajectory_gram(None, X, y, sw, shapes[key], objectives.gram_mode,
                                         work.main_var_to_explain, key, equation=work, context=context)
        weights = np.mean(np.stack(tables, axis=-1), axis=-1)

    front = []
    per_record = objectives.multisample_discrepancy == 'per_record'
    # Release dominated native equation objects throughout a large subset sweep.
    # Strict dominance is transitive, so batching preserves every tie and trade-off.
    batch_size = 64
    for start in range(0, len(weights), batch_size):
        for full in weights[start:start + batch_size]:
            active = full != 0
            if not active[:-1].any():
                continue
            vc_scores, sw_weights = {}, {}
            for key, gram in grams.items():
                vc_scores[key], sw_weights[key] = support_scores(gram, active, objectives.instability_metric)
            fit = _score_assignment_fit(work, full.copy(), sw_weights, vc_scores, coeff_calc,
                                        coeff_args, host, host_args, context)
            if fit is not None:
                candidate = _Candidate.from_fit(fit, host, per_record, context=context)
                if np.all(np.isfinite(candidate.objective_vector)):
                    front.append(candidate)
        if front:
            keep = nondominated_mask([candidate.objective_vector for candidate in front])
            front = [candidate for candidate, retain in zip(front, keep) if retain]
    _loop_stats.record('SoEqRPS.assign.equation_front', len(front), len(offered) + 1)
    return front


@fit_context_entry
def _equation_variants(equation, target_term, removed_sigs, coeff_calc, coeff_args,
                       host, host_args, screen_state=None, equation_index=None, *, context=None) -> list:
    """The fitted, non-dominated variants of ONE equation for one target and
    one set of removed terms.

    A deep copy of ``equation`` loses every term whose signature is in
    ``removed_sigs`` (other equations' chosen targets), takes ``target_term``
    as its right part, and has EVERY subset of its remaining terms plus the
    constant fitted. With several separately fitted recordings, the fitness
    host scores the averaged coefficients before Pareto comparison. When
    per-record WAPE is requested it scores every admissible fitted support,
    including joint fits, using the error and instability of each recording.
    Subsets whose fit only reaches the target through amplification
    (``search_space.rps_amplification_cap``) are not candidates, as in
    ``EqRightPartSelector``. The subsets non-dominated on (discrepancy,
    instability) are each materialised as their own fitted, pruned and scored
    copy. No threshold is involved anywhere. Under
    the mode's ``selected_terms_max_number`` (``search_space.system_rps_params``)
    the subsets are those of at most that many columns (the constant counting
    as one) -- every one of them, scored the same way -- and under its ``screen_size``
    only the best of each size by weighted least squares on the trajectories
    pooled (``subset_search``): the one place a subset reaches the Pareto axes
    through another statistic first, and the subsets the rules below refuse
    keep their screen slots.

    ``simplify_equation``'s guards, as deterministic exclusions (nothing is
    rerolled, so the same structure always yields the same variants):
    features related to the target by DIVISION (``_related_to_target``: the
    wave ``u*u_tt`` soak family and its multiples) are removed like another
    equation's target; supports that share a factor with the target or are
    p-th powers of one equation (:func:`_subset_reducible`), and exactly
    rank-deficient supports (on each separate fit or on the joint design), are not
    candidates. The reducibility rule also holds for the support a variant
    keeps once the fit's exact zeros are pruned, its round-off terms not
    counted (:func:`_pruned_to_reducible`): such a variant is not built.

    ``screen_state`` (:class:`_ScreenCallState`, one per
    :func:`_apply_assignment` call) and ``equation_index`` (the equation's
    position in the system) route the screen to the exact engine; without
    them, or under ``subset_search._ENGINE = 'legacy'``, the key is screened
    by :func:`subset_search.screened_masks` on its own data.
    """
    from epde.operators.common.subset_selection import (
        instability_table, mask_of, subset_coefficients, subset_table,
        support_scores, trajectory_gram)
    from epde.operators.common import subset_search
    from epde.operators.common.subset_search import screened_masks
    from epde.operators.common.survival import dyad_subset_scores
    from epde.operators.common.multisample import (
        fit_row_weights, joint_enabled, joint_instability_table, joint_subset_table)

    context = resolve_context(context)
    generation = getattr(context, 'generation', None)
    if screen_state is not None and screen_state.generation != generation:
        raise ValueError('Assignment screen belongs to a different set of observations.')
    position = next(i for i, term in enumerate(equation.structure) if term is target_term)
    work = deepcopy(equation)
    work_target = work.structure[position]
    work.reset_state(True)
    # ``kept`` holds the surviving terms' indices in ``equation.structure``
    # (the exact screen's union columns are keyed by them).
    kept = [j for j, term in enumerate(work.structure)
            if term is work_target
            or (term.factors_labels not in removed_sigs
                and not _related_to_target(term, work_target))]
    work.structure = [work.structure[j] for j in kept]
    work._invalidate_label_cache()
    if len(work.structure) < 2:
        return []
    work.target_idx = next(i for i, term in enumerate(work.structure) if term is work_target)

    cfg = active_config()
    metric = cfg.objectives.instability_metric
    gram_mode = cfg.objectives.gram_mode
    discrepancy = cfg.objectives.discrepancy_metric
    amp_cap = cfg.search_space.rps_amplification_cap
    selected_max = rps_param(cfg.search_space, 'selected_terms_max_number')
    screen_size = rps_param(cfg.search_space, 'screen_size')
    row_source = context if context is not None else global_var.samples_manager
    slot = slot_of(work, context)
    gfuncs = row_source.row_weights(slot, 'dm')
    shapes = row_source.row_shapes(slot)

    target, features = call_with_context(work.evaluate, context)
    if features is None:
        return []
    joint = joint_enabled(len(target))
    finite = []
    for key in target.keys():
        X = np.asarray(features[key], dtype=float)
        if X.ndim == 1:
            X = X[:, None]
        y = np.asarray(target[key], dtype=float).reshape(-1)
        sw = np.asarray(gfuncs[key], dtype=float).reshape(-1)
        if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
            if joint:
                return []
            continue
        finite.append((key, X, y, sw))
    if not finite:
        return []
    n_cols = finite[0][1].shape[1] + 1
    # None: every subset, the tables indexed by bitmask. Under the cap, the
    # ascending bitmasks of at most ``selected_max`` columns -- every one, or
    # under the screen the best of each size by weighted least squares on the
    # trajectories pooled -- and the tables aligned with them: one list for
    # every trajectory, so their tables average position by position.
    if selected_max is None:
        if n_cols > MAX_ASSIGNMENT_COLUMNS:
            raise ValueError(
                "system_rps_mode='assignment' enumerates every subset of an equation's "
                f'terms; an equation with {n_cols - 1} non-target terms exceeds the '
                f'{MAX_ASSIGNMENT_COLUMNS}-column limit. Lower equation_terms_max_number.')
        masks = None
    elif screen_size is None:
        count = assignment_subset_count(n_cols, selected_max)
        if count > MAX_ASSIGNMENT_SUBSETS:
            raise ValueError(
                "system_rps_mode='assignment' scores every subset of at most "
                f"{selected_max} of an equation's {n_cols} columns: {count} "
                f'subsets, more than the {MAX_ASSIGNMENT_SUBSETS}-subset limit. Lower '
                "equation_terms_max_number or system_rps_params['selected_terms_max_number'], "
                "or set system_rps_params['screen_size'].")
        masks = _capped_masks(n_cols, selected_max)
    else:
        # Ties at the screen's cut are broken in the order of the terms'
        # labels, so the same structure screens the same subsets whatever the
        # order its terms are held in.
        terms = [term for i, term in enumerate(work.structure) if i != work.target_idx]
        if screen_state is not None and subset_search._ENGINE == 'exact' and not joint:
            # One ranking for the trajectories pooled, from the call's union
            # Gram, derived from a searched superset where it can be certified.
            masks = sorted(screen_state.masks(equation_index, position,
                                              [j for j in kept if j != position], finite))
        else:
            order = sorted(range(n_cols - 1),
                           key=lambda j: tuple(sorted(repr(lab) for lab in terms[j].factors_labels)))
            # One ranking for the trajectories pooled, so the screen keeps
            # ``screen_size`` of each size however many trajectories there are.
            masks = sorted(screened_masks(np.vstack([X for _key, X, _y, _sw in finite]),
                                          np.concatenate([y for _key, _X, y, _sw in finite]),
                                          np.concatenate([fit_row_weights(sw) if joint else sw
                                                          for _key, _X, _y, sw in finite]),
                                          selected_max, screen_size, order))
        if len(masks) > MAX_ASSIGNMENT_SUBSETS:
            raise ValueError(
                "system_rps_mode='assignment' screens {0} subsets of at most {1} of an "
                "equation's {2} columns, more than the {3}-subset limit. Lower "
                "system_rps_params['screen_size'].".format(len(masks), selected_max, n_cols,
                                               MAX_ASSIGNMENT_SUBSETS))
    if cfg.objectives.multisample_discrepancy == 'per_record' or (not joint and len(target) > 1):
        return _multisample_assignment_candidates(work, finite, masks, shapes, coeff_calc, coeff_args,
                                                  host, host_args, context, joint=joint)
    shared_coefficients = full_rank = None
    if joint:
        # Score the shared support on each trajectory's grid.
        disc, amp, n_cols, shared_coefficients, full_rank = joint_subset_table(
            finite, discrepancy=discrepancy, subsets=masks,
            penalty_coeff=host.params['penalty_coeff'])
        inst = joint_instability_table(finite, shared_coefficients, shapes,
                                       main_var=work.main_var_to_explain,
                                       penalty_coeff=host.params['penalty_coeff'], equation=work,
                                       context=context)
    samples = []
    for key, X, y, sw in finite:
        if joint:
            samples.append((key, X, y, sw, None))
            continue
        gram = trajectory_gram(None, X, y, sw, shapes[key], gram_mode,
                               work.main_var_to_explain, key, equation=work, context=context)
        disc_tab, amp_tab, n_cols = subset_table(X, y, sw, discrepancy=discrepancy,
                                                 subsets=masks)
        if metric == 'dyad':
            # The same per-subset statistic as instability_table's, from slab
            # Grams built once for all the columns (survival.dyad_subset_scores),
            # or under _DYAD_MEMO from the call's union slab Grams, each subset
            # scored once per call (_ScreenCallState.dyad_scores).
            Xa = np.hstack([X, np.ones((X.shape[0], 1))])
            if masks is None:
                subsets = [[j for j in range(n_cols) if (S >> j) & 1]
                           for S in range(1, 1 << n_cols)]
            else:
                subsets = [[j for j in range(n_cols) if (S >> j) & 1] for S in masks]
            scores = None
            if screen_state is not None and screen_state.dyad_memo:
                scores = screen_state.dyad_scores(equation_index, position,
                                                  [j for j in kept if j != position],
                                                  key, subsets, shapes[key], y)
            if scores is None:
                if screen_state is not None and screen_state.dyad_memo:
                    screen_state.stats['dyad_direct'] += 1
                scores = dyad_subset_scores(Xa, y, sw, shapes[key], subsets, context=context)
            inst_tab = np.concatenate([[np.inf], scores]) if masks is None else scores
        else:
            inst_tab = instability_table(metric, X, y, sw, shapes[key], n_cols,
                                         gram_setup=gram, subsets=masks)
        samples.append((key, X, y, sw, gram, disc_tab, amp_tab, inst_tab))
    if not samples:
        return []
    n_cols = samples[0][1].shape[1] + 1
    if not joint:
        disc = np.mean([s[5] for s in samples], axis=0)
        amp = np.mean([s[6] for s in samples], axis=0)
        inst = np.mean([s[7] for s in samples], axis=0)
        separate_rank = SeparateFitRank(finite)
    p = n_cols - 1
    feature_terms = [term for i, term in enumerate(work.structure) if i != work.target_idx]
    shared_positions = ({mask: position for position, mask in
                         enumerate(range(1 << n_cols) if masks is None else masks)}
                        if joint else {})

    def admissible(S):
        cols = [j for j in range(p) if (S >> j) & 1]
        with_constant = bool((S >> p) & 1)
        if joint:
            position = shared_positions[S]
            if not full_rank[position] or not np.any(shared_coefficients[position][:-1] != 0):
                return False
        elif not separate_rank.accepts(cols, with_constant):
            return False
        return not _subset_reducible(work_target, feature_terms, cols, with_constant)

    # Position i of the tables holds the subset with bitmask ``mask_at(i)``.
    if masks is None:
        positions, mask_at = range(1, 1 << n_cols), (lambda i: i)
    else:
        positions, mask_at = range(len(masks)), masks.__getitem__
    eligible = [i for i in positions
                if np.isfinite(disc[i]) and np.isfinite(inst[i])
                and (amp_cap is None or amp[i] <= amp_cap)]
    front = _admissible_front(eligible, disc, inst, lambda i: admissible(mask_at(i)))
    if not front:
        return []
    # The denominator counts the empty subset either way, as the dense table does.
    _loop_stats.record('SoEqRPS.assign.equation_front', len(front),
                       1 << n_cols if masks is None else len(masks) + 1)

    @fit_context_entry
    def build(S, *, context=None):
        """The fitted, pruned and scored variant of support ``S``; None when the
        fitness host declines it (LOSS_NAN_VAL), or when the support it keeps,
        its exact zeros pruned and its round-off terms not counted, is one
        :func:`admissible` refuses (:func:`_pruned_to_reducible`)."""
        if context is not None and context.generation != generation:
            raise ValueError('Assignment observations have changed since this support was scored.')
        support = mask_of(S, n_cols)
        coefs, sw_weights, vc_scores = [], {}, {}
        for key, X, y, sw, gram, *_ in samples:
            if joint:
                continue
            full = subset_coefficients(X, y, sw, support)
            coefs.append(full)
            vc_scores[key], sw_weights[key] = support_scores(gram, full != 0, metric)
        weights = (shared_coefficients[shared_positions[S]].copy() if joint else
                   np.mean(np.stack(coefs, axis=1), axis=1))
        return _score_assignment_fit(work, weights, sw_weights, vc_scores, coeff_calc, coeff_args,
                                     host, host_args, context)

    disc_attr, inst_attr = (filler.value_attr for filler in host.objectives[:2])
    candidates = []
    for i in front:
        S = mask_at(i)
        cols = [j for j in range(p) if (S >> j) & 1]
        labels = frozenset([work_target.factors_labels]
                           + [feature_terms[j].factors_labels for j in cols])
        # Materialization can follow a switch of the active search. Pin the
        # entire build, including procedural hooks and the final fit stamp.
        candidates.append(_Candidate({disc_attr: float(disc[i]), inst_attr: float(inst[i])},
                                     labels, partial(build, S, context=context)))
    return candidates


def _nondominated_systems(variants, value_attrs) -> list:
    """Indices of nondominated system variants. Compare materialized fits on
    every numerical coordinate. The subset-table path uses the structural
    comparison of ``check_dominance``."""
    if hasattr(variants[0][0], 'objective_vector'):
        values = [[v for eq in variant for v in eq.objective_vector] for variant in variants]
        return np.flatnonzero(nondominated_mask(values)).tolist()
    m, n = len(variants), len(variants[0])
    vals = np.array([[[getattr(eq, attr) for attr in value_attrs] for eq in variant]
                     for variant in variants], dtype=float)          # (m, n, types)
    ids = np.zeros((m, n), dtype=int)
    for e in range(n):
        lookup = {}
        for k, variant in enumerate(variants):
            ids[k, e] = lookup.setdefault(variant[e].terms_labels, len(lookup))
    keep = []
    for a in range(m):
        compared = (ids != ids[a])[:, :, None]                      # (m, n, 1)
        no_worse = np.all((vals <= vals[a]) | ~compared, axis=(1, 2))
        better = np.any((vals < vals[a]) & compared, axis=(1, 2))
        if not np.any(no_worse & better):
            keep.append(a)
    return keep


@fit_context_entry
def _apply_assignment(objective, eq_selector, eq_args, *, history=None, mating_sector=None, context=None) -> None:
    """``system_rps_mode='assignment'``: choose the system's targets and
    supports together.

    1. Every equation needs an admissible target, a term with a derivative of
       its own variable (restored if missing). Otherwise the system is not
       calculated: it is marked degenerate for the population operators.
    2. Every assignment of one such term per equation is enumerated (equal
       composite targets excluded). In each equation, the terms equal to
       another equation's chosen target are removed, so no equation carries
       another's target and no two equations can state one law.
    3. Per equation, the non-dominated subsets of its remaining terms
       (:func:`_equation_variants`, cached per target and removed set); the
       system variants of an assignment are their combinations.
    4. Variants already in the supplied population history are
       skipped; the rest are compared by dominance (:func:`_nondominated_systems`)
       and one non-dominated variant is installed -- uniformly at random when
       there are several (the mode's ``variant_pick='random'``). When every
       variant is already in history they are all compared, and the caller's
       duplicate check decides.
    """
    context = resolve_context(context)
    _, eq_subargs = eq_selector.parse_suboperator_args(arguments=eq_args)
    coeff_calc = eq_selector.suboperators['coeff_calc']
    host = eq_selector.suboperators['fitness_calculation']
    coeff_args = eq_subargs['coeff_calc']
    host_args = eq_subargs['fitness_calculation']

    keys = list(objective.vals.equation_keys)
    equations = list(objective)
    validate_fit_identity(equations, search_fit_identity(mode='assignment'))
    if not all(_ensure_own_derivative(eq) for eq in equations):
        _loop_stats.record('SoEqRPS.assign.no_target', 1, 1)
        _mark_unassignable(equations, host, mode='assignment', context=context)
        return

    candidates = [[term for term in eq.structure if term.contains_deriv(eq.main_var_to_explain)]
                  for eq in equations]
    space = active_config().search_space
    dyad_memo = _use_dyad_memo(len(equations))
    screen_size = rps_param(space, 'screen_size')
    screen_state = (_ScreenCallState(equations, rps_param(space, 'selected_terms_max_number'),
                                     screen_size, dyad_memo=dyad_memo, context=context)
                    if screen_size is not None or dyad_memo else None)
    cache = {}
    assignments = []          # per valid assignment: the per-equation variant lists
    for combo in itertools.product(*candidates):
        sigs = [term.factors_labels for term in combo]
        if len(set(sigs)) < len(sigs):
            continue
        per_equation = []
        for i, (equation, target_term) in enumerate(zip(equations, combo)):
            others = {sig for j, sig in enumerate(sigs) if j != i}
            removed = frozenset(term.factors_labels for term in equation.structure
                                if term is not target_term and term.factors_labels in others)
            # These objects belong to the same fixed candidate list for the whole sweep.
            cache_key = (i, id(target_term), removed)
            if cache_key not in cache:
                cache[cache_key] = call_with_context(
                    _equation_variants, context, equation, target_term, removed,
                    coeff_calc, coeff_args, host, host_args, screen_state=screen_state, equation_index=i)
            per_equation.append(cache[cache_key])
        if all(per_equation):
            assignments.append(per_equation)
    if screen_state is not None and screen_state.stats['keys']:
        # The exact screen's work per call: searches run (supersets included)
        # out of the keys screened, and keys answered from a searched superset.
        _loop_stats.record('SoEqRPS.assign.screen_searches', screen_state.stats['searches'],
                           screen_state.stats['keys'])
        _loop_stats.record('SoEqRPS.assign.screen_derived', screen_state.stats['derived'],
                           screen_state.stats['keys'])

    if not assignments:
        # Not calculated. Only the equations with no fitted variant under any
        # assignment are marked degenerate, so the population operators re-roll
        # just those (regenerate_degenerate_equations); each other equation gets
        # one of its fitted variants, so the system stays scoreable meanwhile.
        # When EVERY equation has some variant, but only under different
        # assignments, mixing them could break the target rule: all are marked.
        _loop_stats.record('SoEqRPS.assign.no_variant', 1, 1)
        fitted = [next((v for (j, *_), cands in cache.items() if j == i
                        for v in (c.materialize() for c in cands) if v is not None), None)
                  for i in range(len(equations))]
        if all(v is not None for v in fitted):
            _mark_unassignable(equations, host, mode='assignment', context=context)
            return
        for key, equation, variant in zip(keys, equations, fitted):
            if variant is None:
                _mark_unassignable([equation], host, mode='assignment', context=context)
            else:
                variant.metaparameters = equation.metaparameters
                objective.vals.replace_gene(gene_key=key, value=variant)
        return

    sizes = [int(np.prod([len(options) for options in per_equation]))
             for per_equation in assignments]
    if sum(sizes) <= MAX_SYSTEM_VARIANTS:
        variants = [variant for per_equation in assignments
                    for variant in itertools.product(*per_equation)]
    else:
        # Too many to compare: a uniform sample over ALL target assignments,
        # not the first ones in enumeration order.
        _loop_stats.record('SoEqRPS.assign.sampled', 1, 1)
        weights = np.asarray(sizes, dtype=float) / float(sum(sizes))
        drawn, variants = set(), []
        for _ in range(4 * MAX_SYSTEM_VARIANTS):
            if len(variants) >= MAX_SYSTEM_VARIANTS:
                break
            a = int(np.random.choice(len(assignments), p=weights))
            picks = tuple(int(np.random.randint(len(options))) for options in assignments[a])
            if (a, picks) in drawn:
                continue
            drawn.add((a, picks))
            variants.append(tuple(options[k] for options, k in zip(assignments[a], picks)))

    labels = [tuple(eq.terms_labels for eq in variant) for variant in variants]
    fresh = [k for k, label in enumerate(labels) if history is None or label not in history]
    _loop_stats.record('SoEqRPS.assign.variants', len(variants), MAX_SYSTEM_VARIANTS)
    _loop_stats.record('SoEqRPS.assign.fresh', len(fresh), max(len(variants), 1))
    pool = fresh if fresh else list(range(len(variants)))
    value_attrs = [filler.value_attr for filler in host.objectives]
    nondominated = [pool[k] for k in _nondominated_systems([variants[k] for k in pool],
                                                           value_attrs)]
    _loop_stats.record('SoEqRPS.assign.nondominated', len(nondominated), len(pool))
    # A mean fit was already scored by the host. A subset-table fit is built
    # when picked. A declined or redundant pick yields to another front member.
    from epde.operators.common.system_redundancy import redundant_equations
    remaining = list(nondominated)
    while remaining:
        if len(remaining) == 1:
            pick = remaining[0]
        else:
            pick = None
            if rps_param(active_config().search_space, 'variant_pick') == 'sector':
                pick = _sector_pick(variants, remaining, value_attrs, mating_sector)
            if pick is None:
                pick = remaining[np.random.randint(len(remaining))]
        built = [candidate.materialize() for candidate in variants[pick]]
        if all(variant is not None for variant in built) and call_with_context(redundant_equations, context, built):
            # One equation restates the others (system_redundancy): declined like a host refusal.
            _loop_stats.record('SoEqRPS.assign.redundant_pick', 1, 1)
            if candidate_history.active_history() is not None:
                from epde.operators.common.plain_fit import record_rejected_variant
                record_rejected_variant(objective, dict(zip(keys, built)), 'assignment_redundant_pick')
            remaining.remove(pick)
            continue
        if all(variant is not None for variant in built):
            # Built for this call only (and carrying the sparsity caches the
            # Instability filler reads), so they are installed as they are. The
            # system's equations share its metaparameter dict (SoEq.create); the
            # installed variant keeps the replaced gene's reference.
            for key, equation, variant in zip(keys, equations, built):
                variant.metaparameters = equation.metaparameters
                objective.vals.replace_gene(gene_key=key, value=variant)
            candidate_history.fitted(objective, 'assignment_pick')
            candidate_history.outcome(objective, 'handover', 'assignment_pick')
            return
        _loop_stats.record('SoEqRPS.assign.declined_pick', 1, 1)
        remaining.remove(pick)
    _mark_unassignable(equations, host, mode='assignment', context=context)


class SoEqRightPartSelector(CompoundOperator):
    """Chromosome-level RPS that enforces the system's cross-equation rules.

    Target-term rule: no equation may carry another equation's TARGET as a
    whole, standalone term of its active structure (``_carries_target_of``).
    ``du/dx0 = a*u + b*dv/dx0`` beside ``dv/dx0 = ...`` restates the
    v-equation inside the u-equation; such a form is a valid identity, but it
    crowds the true law off the front (LV loses both equations to it).
    Whole-term equality is deliberate. The target as a FACTOR of a product is
    coupling physics and stays legal: continuity's ``v_y`` in ``v*v_y``, the
    double pendulum's ``theta2''`` in ``cos(D)*theta2''``. A factor ban
    makes the double pendulum unreachable at two factors per term. Two
    equations explaining one composite target are flagged too.

    Duplicate-equation guard: no two equations may share an IDENTICAL active
    structure (``_equations_share_active_structure``) -- one law solved for
    two quantities leaves fewer independent equations than variables. Equal
    active sets always carry each other's targets, so the target-term rule
    catches every duplicate first; the guard stays as a backstop.

    A strict superset of another equation's active set always holds that
    equation's target, so the target-term rule repairs it too. Nothing else is
    constrained across equations: a shared non-target coupling term, another
    equation's non-target derivative and another equation's target as a
    factor of a product are all legal. A target without a derivative of its
    own variable reserves nothing, and a declined equation
    (:func:`_rps_declined`) takes no part in either rule.

    Mechanics: a plain per-equation forward pass first, then a bounded
    convergence loop. Each pass visits every pair ``j < k``. For each
    direction, later equation first, an equation carrying the other's target
    has that term rerolled (``_break_target_leak``; the redraw avoids every
    other equation's target) and its right part re-selected. Then a pair that
    still shares its active structure has one shared non-target term of the
    LATER equation rerolled (``_break_equation_duplication``). The loop exits
    at the first pass with no repair (fixed point) or when its pass budget is
    spent; a postcondition then reports any leak or duplicate still left.
    """
    key = 'SoEqRightPartSelector'

    @staticmethod
    def needs_selection(objective) -> bool:
        identity = search_fit_identity()
        validate_fit_identity(objective.vals, identity)
        if any(not equation.right_part_selected for equation in objective.vals):
            return True
        if identity[1] != 'plain':
            return False
        generation = getattr(resolve_context(), 'generation', None)
        return any(fit_generation_changed(equation, generation) for equation in objective.vals)

    @fit_context_entry
    @_loop_stats.timed('SoEqRPS.apply')
    def apply(self, objective, arguments: dict, *, context=None):
        """Run per-equation RPS, then resolve system degeneracies in-place.

        An equation ``EqRightPartSelector.apply`` declines leaves stamped
        fit-degenerate; this method forwards nothing for it -- the population
        operators read the stamp and redraw it, and pass ``resample=True`` so the forward pass keeps
        the equations that are still selected.
        """
        context = resolve_context(context)
        identity = search_fit_identity()
        validate_fit_identity(objective.vals, identity)
        self_args, subop_args = self.parse_suboperator_args(arguments=arguments)
        eq_selector = self.suboperators['eq_right_part_selector']
        eq_args = subop_args.get('eq_right_part_selector', arguments)

        if identity[1] == 'assignment':
            call_with_context(_apply_assignment, context, objective, eq_selector, eq_args,
                              history=arguments.get('system_history'), mating_sector=arguments.get('mating_sector'))
            return
        if identity[1] == 'plain':
            from epde.operators.common.plain_fit import apply_plain
            call_with_context(apply_plain, context, objective, eq_selector, eq_args)
            return

        equations = list(objective)

        # Forward pass: plain per-equation right-part selection. The
        # cross-equation rules are enforced after it, by the loop below.
        # During resampling only the redrawn equations
        # are selected; every other equation keeps the fit it has.
        resample = arguments.get('resample', False)
        for equation in equations:
            if resample and equation.right_part_selected:
                _loop_stats.record('SoEqRPS.resample_kept_fit', 1, 1)
                continue
            call_with_context(eq_selector.apply, context, objective=equation, arguments=eq_args)

        # Resolution: break target leaks and identical active structures until
        # a full pass makes no repair or the pass budget is exhausted.
        max_passes = 50
        passes_used = 0
        leaks_seen = False
        duplicates_seen = False
        for _ in range(max_passes):
            passes_used += 1
            any_changes = False
            # Whether THIS pass's scan still found a leak / a duplicate,
            # repaired or not -- the postcondition below reads the last pass's
            # values.
            leaks_seen = False
            duplicates_seen = False
            # Every unordered pair is visited once. The leak predicate is
            # directional, so both directions are checked, the later
            # equation's first; the duplicate predicate is symmetric, and the
            # LATER equation of a duplicate pair is the one repaired: the
            # earlier equations keep the fits the forward pass gave them.
            for k in range(1, len(equations)):
                for j in range(k):
                    for owner, carrier in ((equations[j], equations[k]),
                                           (equations[k], equations[j])):
                        if not _carries_target_of(owner, carrier):
                            continue
                        leaks_seen = True
                        banned = {_reserved_target_signature(eq) for eq in equations
                                  if eq is not carrier} - {None}
                        if not _break_target_leak(carrier,
                                                  _reserved_target_signature(owner),
                                                  banned):
                            continue
                        carrier.right_part_selected = False
                        call_with_context(eq_selector.apply, context, objective=carrier, arguments=eq_args)
                        _loop_stats.record('SoEqRPS.target_leak_repair', 1, 1)
                        any_changes = True

                    eq_j, eq_k = equations[j], equations[k]
                    if not _equations_share_active_structure(eq_j, eq_k):
                        continue
                    duplicates_seen = True
                    preferred = ({eq_j.target.factors_labels}
                                 if eq_j.target is not None else set())
                    if not _break_equation_duplication(
                            eq_k, eq_j.active_terms_labels,
                            preferred_sigs=preferred):
                        continue
                    # ``simplified`` / ``is_correct_right_part`` are locals of
                    # ``EqRightPartSelector.apply`` now, so re-invoking it is
                    # the whole mechanism -- it re-enters its loop from scratch.
                    eq_k.right_part_selected = False
                    call_with_context(eq_selector.apply, context, objective=eq_k, arguments=eq_args)
                    _loop_stats.record('SoEqRPS.duplicate_equation_repair', 1, 1)
                    any_changes = True

            if not any_changes:
                break
        _loop_stats.record('SoEqRPS.degeneracy_passes', passes_used, max_passes)

        # POSTCONDITION. The loop exits either at a fixed point or with its
        # pass budget spent, and both can leave a violation standing: the
        # budget can run out (a re-selection can put a leak straight back),
        # and a pass that finds a duplicate it cannot repair makes no change
        # either -- ``_break_equation_duplication`` has no candidate when the
        # shared structure is the target alone -- so the loop reads that as
        # its fixed point and stops. The system would then leave RPS breaking
        # a rule, silently.
        #
        # Rescan only when the LAST pass still saw a violation: a pass that
        # found none has already proved the invariants, so the normal exit adds
        # no scans at all. Either flag triggers BOTH rescans: with three or
        # more equations, a leak repair late in a pass can re-select an
        # equation into a duplicate of one a pair checked earlier in the same
        # pass, which that pass's duplicate scan never sees. Diagnostic, not fatal -- a leaked target or a
        # duplicate law is a quality defect (unlike a duplicate term, which
        # crashes the next operator), and aborting a whole evolutionary run
        # over one offspring would be worse. It reaches a user who asked for
        # search warnings (``init_verbose(show_warnings=True)``) and is always
        # measurable via ``EPDE_LOOP_STATS``.
        if leaks_seen or duplicates_seen:
            leaks = [f'{carrier.main_var_to_explain} carries the target of '
                     f'{owner.main_var_to_explain}'
                     for owner in equations for carrier in equations
                     if owner is not carrier and _carries_target_of(owner, carrier)]
            if leaks:
                _loop_stats.record('SoEqRPS.target_leaks_at_exit',
                                   len(leaks), max_passes)
                warnings.warn(
                    'SoEqRightPartSelector.apply: target-term rule not '
                    f'converged after {passes_used} of {max_passes} passes; '
                    f'{len(leaks)} leak(s) left: ' + '; '.join(leaks[:4]))
        if leaks_seen or duplicates_seen:
            duplicates = [f'{equations[j].main_var_to_explain} and '
                          f'{equations[k].main_var_to_explain}'
                          for k in range(1, len(equations)) for j in range(k)
                          if _equations_share_active_structure(equations[j],
                                                               equations[k])]
            if duplicates:
                _loop_stats.record('SoEqRPS.duplicate_equations_at_exit',
                                   len(duplicates), max_passes)
                warnings.warn(
                    'SoEqRightPartSelector.apply: duplicate-equation guard not '
                    f'converged after {passes_used} of {max_passes} passes; '
                    f'{len(duplicates)} pair(s) still encode one law: '
                    + '; '.join(duplicates[:4]))

    def use_default_tags(self):
        self._tags = {'right part selection', 'chromosome level',
                      'contains suboperators', 'inplace'}
