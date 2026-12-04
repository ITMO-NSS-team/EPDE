"""``evolution.niching='per_variable'``: NSGA-II with every equation ranked in
its own (discrepancy, instability) plane.

Nothing is summed or averaged across equations: only plane ranks and the
number of plane fronts a system holds are compared. The same structure is
the same equation, so each plane has one REPRESENTATIVE per structure label:
the copy minimising (its level in that plane, its sorted levels in the other
planes), the newest copy on a tie, so a freshly assembled system holding two
tied laws represents both. Non-representatives rank after every
representative of the plane; crowding is measured per plane level over the
representatives, identical points sharing one distance.

* Truncation (:func:`survivors`): a round-robin over the planes, starting at
  a plane that turns with every generation. First one copy of every front
  equation (systems holding more plane fronts first, then the less crowded),
  then the other systems whose every equation is on its plane's first level,
  then the deeper representatives by level and crowding, then the rest.
* Selection (:func:`select`): pair p draws parent A by a binary tournament in
  plane (turn + p) mod n and parent B in another plane drawn uniformly; B is
  redrawn up to three times while the assembled child would repeat A, B or a
  system in the history. A pair whose redraws are exhausted is planned anyway
  and flagged as a planned duplicate (``objective.pv_duplicates``).
* Crossover (:func:`crossover`): per pair, the ASSEMBLED child -- A with B's
  equation of B's plane (and, for more than two equations, each other
  equation from B by a fair coin) -- which skips its first mutation, and the
  A-side child of the usual chromosome crossover. The assembled child of a
  planned duplicate skips its first mutation too under
  ``evolution.planned_duplicates='fit'`` and is mutated before its first fit
  under ``'mutate'``; ``'auto'`` (the default) resolves to ``'mutate'`` under
  this niching. Every assembled child carries its plan status
  (:func:`take_plan_status`).
* Initial population (:class:`PerPlaneFirstLevelCount`): at most half the
  systems on level 0 of EVERY plane.
* Report (:func:`variable_fronts`): each variable's own first-level
  representatives, one equation per structure label, sorted by objectives.

Systems of one equation use the joint rules everywhere.
"""
from contextvars import ContextVar
from copy import deepcopy
from types import SimpleNamespace

import numpy as np

from epde import _loop_stats
from epde.optimizers.pareto import nondominated_mask

#: The attribute an assembled child carries until its first mutation.
SKIP_FIRST_MUTATION = '_skip_first_mutation'
#: The attribute an assembled child carries until its first fit: its plan status.
PLAN_STATUS = '_pv_plan_status'
#: The plan statuses: the mating plan predicted a repeat (redraws exhausted) or did not.
PLAN_DUPLICATE, PLAN_NEW = 'duplicate', 'new'
#: Redraws of parent B while the assembled child repeats A, B or the history.
PLAN_REDRAWS = 3

# Optional provenance available while the native selector fits the edited offspring.
observe_reorientation = ContextVar('epde_observe_cross_slot_reorientation', default=False)
reorientation_origin = ContextVar('epde_cross_slot_reorientation_origin', default=None)
reorientation_scan_observer = ContextVar('epde_cross_slot_reorientation_scan_observer', default=None)


def niching_per_variable(population) -> bool:
    """True when ``evolution.niching`` resolves to ``'per_variable'`` and the systems hold several equations."""
    from epde.interface.search_config import active_config, resolve_niching
    config = active_config()
    return (resolve_niching(config.evolution.niching, config.search_space.system_rps_mode,
                            config.evolution.engine) == 'per_variable'
            and len(population) > 0 and len(population[0].vals) > 1)


# ------------------------------------------------------------------ plane ranking
def _different(labels) -> np.ndarray:
    """ne[j, i] = labels[j] != labels[i]."""
    try:
        ids = {}
        codes = np.array([ids.setdefault(label, len(ids)) for label in labels], dtype=int)
        return codes[:, None] != codes[None, :]
    except TypeError:
        return np.array([[a != b for b in labels] for a in labels], dtype=bool).reshape(len(labels), len(labels))


def plane_levels_fast(points, labels) -> np.ndarray:
    """``moeadd_specific.plane_levels``, vectorised: j dominates i in the plane when their labels differ."""
    P = np.asarray(points, dtype=float)
    n = len(P)
    levels = np.full(n, -1, dtype=int)
    if n == 0:
        return levels
    if P.ndim == 1:
        P = P[:, None]
    D = (np.all(P[:, None, :] <= P[None, :, :], axis=2) & np.any(P[:, None, :] < P[None, :, :], axis=2)
         & _different(labels))
    remaining = np.ones(n, dtype=bool)
    level = 0
    while remaining.any():
        current = remaining & ~(D & remaining[:, None]).any(axis=0)
        if not current.any():           # unreachable: strict dominance has no cycle
            current = remaining.copy()
        levels[current] = level
        remaining &= ~current
        level += 1
    return levels


def _first_per_label(labels, order) -> list:
    """The first index of ``order`` for each distinct label."""
    try:
        best = {}
        for i in order:
            best.setdefault(labels[i], i)
        return list(best.values())
    except TypeError:
        seen, out = [], []
        for i in order:
            if not any(labels[i] == s for s in seen):
                seen.append(labels[i])
                out.append(i)
        return out


def plane_table(population):
    """The per-plane ranking of ``population`` (module docstring); arrays are n_eq x N."""
    from epde.operators.multiobjective.moeadd_specific import equation_planes
    planes, labels = equation_planes(population)
    return _rank_planes(list(population[0].vals.equation_keys), planes, labels, len(population))


def _rank_planes(keys, planes, labels, N):
    from epde.operators.multiobjective.moeadd_specific import _crowding_distances
    n_eq = len(keys)
    lev = np.array([plane_levels_fast(planes[e], labels[e]) for e in range(n_eq)], dtype=int).reshape(n_eq, N)
    partner = [[tuple(sorted(int(lev[f, i]) for f in range(n_eq) if f != e)) for i in range(N)]
               for e in range(n_eq)]
    rep = np.zeros((n_eq, N), dtype=bool)
    for e in range(n_eq):
        order = sorted(range(N), key=lambda i: (lev[e, i], partner[e][i], -i))
        rep[e, _first_per_label(labels[e], order)] = True
    adj = lev.copy()
    crowd = np.zeros((n_eq, N))
    for e in range(n_eq):
        if N:
            adj[e, ~rep[e]] = lev[e].max() + 1 + lev[e, ~rep[e]]
        for level in np.unique(lev[e, rep[e]]):
            idx = np.flatnonzero(rep[e] & (lev[e] == level))
            unique, inverse = np.unique(np.asarray(planes[e])[idx], axis=0, return_inverse=True)
            crowd[e, idx] = _crowding_distances(unique)[np.asarray(inverse).reshape(-1)]
    crowd = np.nan_to_num(crowd, nan=0.0, posinf=np.inf, neginf=-np.inf)
    front = rep & (lev == 0)
    # A system whose every equation is on its plane's first level, whichever copy represents it there: after
    # one copy of each front equation, a system made of front equations is kept before any deeper one.
    all_front = (lev == 0).all(axis=0) if N else np.zeros(0, dtype=bool)
    return SimpleNamespace(keys=keys, n_eq=n_eq, n=N, planes=planes, labels=labels, lev=lev, rep=rep, adj=adj,
                           crowd=crowd, partner=partner, front=front, front_count=front.sum(axis=0).astype(int),
                           all_front=all_front)


def _front_queues(T) -> list:
    return [sorted((int(i) for i in np.flatnonzero(T.front[e])),
                   key=lambda i: (-int(T.front_count[i]), -T.crowd[e, i], T.partner[e][i], i))
            for e in range(T.n_eq)]


def _all_front_queues(T) -> list:
    members = [int(i) for i in np.flatnonzero(T.all_front)]
    return [sorted(members, key=lambda i: (-T.crowd[e, i], i)) for e in range(T.n_eq)]


def _deeper_queues(T) -> list:
    queues = []
    for e in range(T.n_eq):
        reps = sorted((int(i) for i in np.flatnonzero(T.rep[e] & ~T.front[e])),
                      key=lambda i: (T.lev[e, i], -T.crowd[e, i], T.partner[e][i], i))
        rest = sorted((int(i) for i in np.flatnonzero(~T.rep[e])),
                      key=lambda i: (T.lev[e, i], T.partner[e][i], i))
        queues.append(reps + rest)
    return queues


def _fill(phases, mu, order) -> list:
    """Round-robin over the planes in ``order``, phase by phase; a plane with nothing left skips its turn."""
    kept, seen = [], set()
    for queues in phases:
        ptr = [0] * len(queues)
        while len(kept) < mu:
            moved = False
            for e in order:
                if len(kept) >= mu:
                    break
                q, p = queues[e], ptr[e]
                while p < len(q) and q[p] in seen:
                    p += 1
                if p < len(q):
                    kept.append(q[p])
                    seen.add(q[p])
                    p += 1
                    moved = True
                ptr[e] = p
            if not moved:
                break
    return kept


def survivors(T, mu, start=0) -> list:
    """The indices kept by the truncation to ``mu`` (module docstring), in pick order."""
    if T.lev.shape[1] <= mu:
        return list(range(T.lev.shape[1]))
    order = [(start + r) % T.n_eq for r in range(T.n_eq)]
    return _fill([_front_queues(T), _all_front_queues(T), _deeper_queues(T)], mu, order)


def plane_layers(T, population) -> list:
    """``population`` partitioned by the best adjusted plane rank over the planes; empty layers dropped."""
    if not len(population):
        return []
    best = T.adj.min(axis=0)
    return [[population[i] for i in range(len(population)) if best[i] == r] for r in sorted(set(best.tolist()))]


def _report_planes(systems, keys, schemas):
    """Align values by label, using the first system's coordinate order within each variable."""
    if all(schema is None for schema in schemas):
        matrix = np.asarray([s.obj_fun for s in systems], dtype=float)
        return [matrix[:, i::len(keys)] for i in range(len(keys))], {}
    if any(schema is None for schema in schemas):
        raise ValueError('Cannot compare labeled and unlabeled objective vectors.')

    first = schemas[0]
    grouped = {key: [label for label in first if label['variable'] == key] for key in keys}
    if not all(grouped.values()) or sum(map(len, grouped.values())) != len(first):
        raise ValueError('Objective labels must cover the system variables exactly.')
    order = [frozenset(label.items()) for label in first]
    expected = set(order)
    rows = []
    for system, schema in zip(systems, schemas):
        values = system.obj_fun
        coords = [frozenset(label.items()) for label in schema]
        if len(values) != len(coords) or len(coords) != len(expected) or set(coords) != expected:
            raise ValueError('Each system must have one value for each distinct objective label.')
        by_label = dict(zip(coords, values))
        rows.append([by_label[label] for label in order])
    matrix = np.asarray(rows, dtype=float)
    planes = [matrix[:, [i for i, label in enumerate(first) if label['variable'] == key]] for key in keys]
    return planes, grouped


def variable_fronts(systems) -> dict:
    """Return each variable's fitted equations and projected objective vectors."""
    fronts, _ = variable_front_report(systems)
    return fronts


def variable_front_report(systems):
    """Return projected fronts and their coordinate labels for live and portable reports."""
    from epde.optimizers.moeadd.supplementary import _structure_label
    systems = list(systems)
    if not systems:
        return {}, {}
    keys = list(systems[0].vals.equation_keys)
    planes, labels = _report_planes(systems, keys, [getattr(s, 'objective_labels', None) for s in systems])
    if (any('trajectory' in label for group in labels.values() for label in group)
            or any(getattr(f, 'full_vector_dominance', False) for f in getattr(systems[0], 'obj_funs', ()) or ())):
        fronts = {}
        for key, plane in zip(keys, planes):
            indices = np.flatnonzero(nondominated_mask(plane))
            fronts[key] = [(systems[i].vals[key], tuple(plane[i])) for i in indices]
        return fronts, labels
    structures = [[_structure_label(s.vals[key]) for s in systems] for key in keys]
    T = _rank_planes(keys, planes, structures, len(systems))
    fronts = {}
    for e, key in enumerate(T.keys):
        members = [(tuple(float(v) for v in np.atleast_1d(T.planes[e][i])), i) for i in np.flatnonzero(T.front[e])]
        members.sort()
        fronts[key] = [(systems[i].vals[key], objectives) for objectives, i in members]
    return fronts, labels


def truncate(optimizer) -> None:
    """``NSGAOptimizer._truncate`` under per-variable niching: mu + lambda -> mu by :func:`survivors`; the
    population keeps its order, the levels are :func:`plane_layers`."""
    levels_obj = optimizer.pareto_levels
    population = list(levels_obj.population)
    T = plane_table(population)
    turn = optimizer.__dict__.get('_pv_turn', 0)
    optimizer._pv_turn = turn + 1
    kept = [population[i] for i in sorted(survivors(T, optimizer._mu, turn % T.n_eq))]
    levels_obj.population = kept
    levels_obj.levels = (plane_layers(plane_table(kept), kept) if kept else []) or [[]]


# ------------------------------------------------------------------ selection and crossover
def _tournament(T, e, n) -> int:
    """Binary tournament in plane ``e`` on (adjusted level, -crowding); the first drawn wins a full tie."""
    first, second = int(np.random.randint(n)), int(np.random.randint(n))
    key = lambda i: (T.adj[e, i], -T.crowd[e, i])
    return second if key(second) < key(first) else first


def _eq_label(eq):
    label = getattr(eq, 'candidate_label', None)
    if label is None:
        label = getattr(eq, 'structure_label', None)
    return eq.terms_labels if label is None else label


def predicted_label(A, kA, B, kB, keys, from_b=frozenset()) -> tuple:
    """The equation labels the assembled child carries as planned: B's at kB (and ``from_b``), A's elsewhere."""
    return tuple(_eq_label((B if (k == kB or k in from_b) else A).vals[k]) for k in keys)


def select(operator, objective) -> None:
    """``NSGASelection`` under per-variable niching: the mating plan ``objective.pv_plan`` -- per pair
    (A, kA, B, kB) -- the coins ``objective.pv_coins`` and, per pair, whether its redraws were exhausted
    (``objective.pv_duplicates``; module docstring). Both parents' counters rise."""
    population = objective.population
    T = plane_table(population)
    n_eq, n = T.n_eq, len(population)
    turn = objective.__dict__.get('_pv_turn', 0)
    objective._pv_turn = turn + 1
    keys = list(population[0].vals.equation_keys)
    parents = int(n * operator.params['parents_fraction'])
    parents = min(max(2, parents + parents % 2), n + n % 2)
    history = getattr(objective, 'history', None) or ()
    plan, coins, duplicates = [], [], []
    for p in range(parents // 2):
        eA = (turn + p) % n_eq
        others = [e for e in range(n_eq) if e != eA]
        eB = others[int(np.random.randint(n_eq - 1))]
        kA, kB = keys[eA], keys[eB]
        A = population[_tournament(T, eA, n)]
        from_b = frozenset(k for k in keys if k not in (kA, kB) and np.random.random() < 0.5)
        for _ in range(PLAN_REDRAWS + 1):
            B = population[_tournament(T, eB, n)]
            predicted = predicted_label(A, kA, B, kB, keys, from_b)
            if predicted not in (A.equations_labels, B.equations_labels) and predicted not in history:
                exhausted = False
                break
        else:
            exhausted = True
        _loop_stats.record('PerVariable.plan.duplicate' if exhausted else 'PerVariable.plan.new', 1, 1)
        plan.append((A, kA, B, kB))
        coins.append(from_b)
        duplicates.append(exhausted)
        A.incr_counter()
        B.incr_counter()
    objective.forced_pair = None
    objective.pv_plan = plan
    objective.pv_coins = coins
    objective.pv_duplicates = duplicates


def _replace(vals, key, value) -> None:
    if hasattr(vals, 'replace_gene'):
        vals.replace_gene(gene_key=key, value=value)
    else:
        vals[key] = value


def _term_signature(term):
    return tuple(sorted((f.ftype, f.label, tuple(f.params)) for f in term.structure))


def _support_in_pool(terms, pool):
    """Each factor must retain its uniquely bound family in the receiving pool."""
    for term in terms:
        for factor in term.structure:
            receiver_families = [family for family in pool.families if factor.label in family.tokens]
            if len(receiver_families) != 1:
                return False
            family = receiver_families[0]
            if factor.ftype != family.ftype or factor.evaluator is not family._evaluator:
                return False
            if term.pool is not pool:
                source_families = [candidate for candidate in term.pool.families if factor.label in candidate.tokens]
                if len(source_families) != 1 or source_families[0] is not family:
                    return False
    return True


def _same_fitted_equation(a, b):
    """Compare actual ordered terms and coefficients, bypassing structural labels."""
    from epde.operators.common.plain_fit import _fitted

    return (_fitted(a) and _fitted(b)
            and (a is b or (a.target_idx == b.target_idx and a.metaparameters == b.metaparameters
                            and np.array_equal(a.weights_internal, b.weights_internal)
                            and np.array_equal(a.weights_final, b.weights_final)
                            and list(map(_term_signature, a.structure)) == list(map(_term_signature, b.structure))
                            and _support_in_pool(a.structure, b.pool))))


def _active_terms(equation):
    target = equation.target_idx
    return [term for idx, term in enumerate(equation.structure)
            if idx == target or equation.weights_final[equation.weight_index(idx, target)] != 0]


def _reorient_duplicate(A, kA, B, kB, keys, from_b):
    """Reuse this first offspring attempt if the assembled fit exactly repeats a parent."""
    from epde.interface.search_config import active_config, plain_kept_terms_cap, resolve_plain_params, target_axes_of
    from epde.operators.common.plain_fit import _fitted, is_target_term, target_gene
    from epde.operators.common.right_part_selection import _related_to_target

    proposed = {k: (B if k == kB or k in from_b else A).vals[k] for k in keys}
    for receiver, donor, receiver_start, donor_start in ((A, B, kA, kB), (B, A, kB, kA)):
        if (all(A.vals[k] == receiver.vals[k] for k in A.vals.params_keys)
                and all(_same_fitted_equation(proposed[k], receiver.vals[k]) for k in keys)):
            break
    else:
        return None

    _loop_stats.record('PerVariable.reorientation.exact_duplicate', 1, 1)
    observe_scan = reorientation_scan_observer.get()
    scan_id = None if observe_scan is None else observe_scan('exact_duplicate', None, None, None, None, None)
    config = active_config()
    params = resolve_plain_params(config)
    term_cap = plain_kept_terms_cap(config.search_space.equation_terms_max_number)
    # Use the mating planes to rotate the first examined source and destination.
    offset, source_offset = keys.index(receiver_start), keys.index(donor_start)
    sources = keys[source_offset:] + keys[:source_offset]
    found_legal_target = False
    for slot in keys[offset:] + keys[:offset]:
        axes = target_axes_of(params, slot)
        outgoing = receiver.vals[slot]
        factor_setting = outgoing.metaparameters['max_factors_in_term']['value']
        others = [receiver.vals[k] for k in keys if k != slot]
        taken = {eq.target.factors_labels for eq in others}
        occupied = {term.factors_labels for eq in others for term in eq.structure}
        unchanged = {_term_signature(term) for term in _active_terms(outgoing)}
        outgoing_target = _term_signature(outgoing.target)
        for source_slot in sources:
            source = donor.vals[source_slot]
            if (source_slot == slot or not _fitted(source)
                    or source.metaparameters['max_factors_in_term']['value'] != factor_setting):
                continue
            terms = _active_terms(source)
            # Any chosen target leaves one fewer feature. The native fitter
            # considers a new intercept only if those features leave room.
            if not 1 <= len(terms) - 1 <= term_cap:
                continue
            compatible_support = _support_in_pool(terms, outgoing.pool)
            distinct_pool_wrappers = source.pool is not outgoing.pool
            if observe_scan is not None:
                observe_scan('compatible_support' if compatible_support else 'incompatible_support',
                             scan_id, source_slot, slot, distinct_pool_wrappers, None)
            if not compatible_support:
                continue
            conflicts_with_other_target = any(term.factors_labels in taken for term in terms)
            signatures = tuple(map(_term_signature, terms))
            same_support = unchanged == set(signatures)
            for idx, target in enumerate(terms):
                if not is_target_term(target, slot, params['plain_target'], axes):
                    continue
                if observe_scan is not None:
                    observe_scan('legal_target', scan_id, source_slot, slot, distinct_pool_wrappers, signatures[idx])
                if not found_legal_target:
                    _loop_stats.record('PerVariable.reorientation.legal_target', 1, 1)
                    found_legal_target = True
                # These counters describe only candidates scanned before the first offer.
                if conflicts_with_other_target or target.factors_labels in occupied:
                    _loop_stats.record('PerVariable.reorientation.target_conflict', 1, 1)
                    if observe_scan is not None:
                        observe_scan('target_conflict', scan_id, source_slot, slot,
                                     distinct_pool_wrappers, signatures[idx])
                    continue
                if any(_related_to_target(term, target) for j, term in enumerate(terms) if j != idx):
                    _loop_stats.record('PerVariable.reorientation.target_related_rhs', 1, 1)
                    if observe_scan is not None:
                        observe_scan('target_related_rhs', scan_id, source_slot, slot,
                                     distinct_pool_wrappers, signatures[idx])
                    continue
                if same_support and signatures[idx] == outgoing_target:
                    continue
                # A supplies chromosome parameters. For a proven duplicate of B those
                # parameters and all of the assembled fits agree with B's.
                child = deepcopy(receiver)
                equation = child.vals[slot]
                equation.structure = deepcopy(terms)
                for term in equation.structure:
                    term.pool = equation.pool
                equation.reset_state(True)
                equation._plain_genes = target_gene(equation.structure[idx])
                if observe_reorientation.get():
                    from epde.optimizers.nsga.optimizer import _fitted_identity
                    child._cross_slot_reorientation = dict(
                        source_slot=source_slot, destination_slot=slot, source_system=_fitted_identity(donor),
                        recipient_system=_fitted_identity(receiver), target=signatures[idx],
                        rhs=signatures[:idx] + signatures[idx + 1:], scan_id=scan_id,
                        distinct_pool_wrappers=distinct_pool_wrappers)
                _loop_stats.record('PerVariable.reorientation.offered', 1, 1)
                if observe_scan is not None:
                    observe_scan('offered', scan_id, source_slot, slot, distinct_pool_wrappers, signatures[idx])
                return child
    return None


def assemble(A, kA, B, kB, keys, from_b, planned_duplicate=False):
    """deepcopy(A) with B's equation at kB and at every key of ``from_b``; no fit, no target. It carries its
    plan status (:data:`PLAN_STATUS`) and skips its first mutation, unless ``planned_duplicate`` and
    ``evolution.planned_duplicates`` resolves to ``'mutate'`` (:func:`resolve_planned_duplicates`)."""
    from epde.interface.search_config import active_config, resolve_planned_duplicates
    config = active_config()
    planned = resolve_planned_duplicates(
        config.evolution.planned_duplicates, config.evolution.niching,
        config.search_space.system_rps_mode, config.evolution.engine)
    if (planned_duplicate and planned == 'mutate' and config.evolution.cross_slot_reorientation
            and config.domain.evaluation_form == 'weak' and not config.solver.use_solver):
        child = _reorient_duplicate(A, kA, B, kB, keys, from_b)
        if child is not None:
            child.__dict__[PLAN_STATUS] = PLAN_DUPLICATE
            child.__dict__[SKIP_FIRST_MUTATION] = True
            return child
    child = deepcopy(A)
    _replace(child.vals, kB, deepcopy(B.vals[kB]))
    for k in keys:
        if k not in (kA, kB) and k in from_b:
            _replace(child.vals, k, deepcopy(B.vals[k]))
    if hasattr(child, 'reset_state'):
        child.reset_state(True)
    child.__dict__[PLAN_STATUS] = PLAN_DUPLICATE if planned_duplicate else PLAN_NEW
    if not (planned_duplicate and planned == 'mutate'):
        child.__dict__[SKIP_FIRST_MUTATION] = True
    return child


def crossover(operator, objective, plan, coins, subop_args, duplicates=None) -> None:
    """``ParetoLevelsCrossover`` under per-variable niching: per planned pair the assembled child and the
    A-side child of the chromosome crossover, into ``objective.unplaced_candidates``. ``duplicates`` holds
    per pair whether the plan predicted a repeat (``None``: none did)."""
    if duplicates is None:
        duplicates = [False] * len(plan)
    for solution in objective.population:
        solution.reset_counter()
    objective.forced_pair = None
    keys = list(objective.population[0].vals.equation_keys)
    offspring = []
    for (A, kA, B, kB), from_b, duplicate in zip(plan, coins, duplicates):
        child1 = assemble(A, kA, B, kB, keys, from_b, duplicate)
        a1, b1 = deepcopy(A), deepcopy(B)
        a1.reset_state(True)
        b1.reset_state(True)
        child2, _ = operator.suboperators['chromosome_crossover'].apply(
            objective=(a1, b1), arguments=subop_args['chromosome_crossover'])
        for eq_key in keys:
            for system in (child1, child2, A, B):
                assert len(system.vals[eq_key].terms_labels) == len(system.vals[eq_key].structure)
        offspring.extend([child1, child2])
    objective.unplaced_candidates = offspring


def skip_first_mutation(system) -> bool:
    """True (once) for an assembled child that has not been mutated yet; the flag is removed."""
    flags = getattr(system, '__dict__', None)
    return bool(flags is not None and flags.pop(SKIP_FIRST_MUTATION, False))


def take_plan_status(system):
    """``'duplicate'`` or ``'new'`` for an assembled child (once; the status is removed), None otherwise."""
    flags = getattr(system, '__dict__', None)
    return None if flags is None else flags.pop(PLAN_STATUS, None)


# ------------------------------------------------------------------ the initial population
class PerPlaneFirstLevelCount(object):
    """``moeadd_specific._FirstLevelCount`` per plane: each plane's level 0 is the members no member with a
    different structure label dominates in that plane (twins share a level). ``holds()`` iff at most half the
    members are on level 0 of every plane. Systems of one equation use the joint count."""

    def __init__(self):
        self.members = []
        self._joint = None
        self._points, self._labels, self.dominators = None, None, None

    def place(self, system) -> None:
        if self._joint is None and not self.members and len(system.vals) < 2:
            from epde.operators.multiobjective.moeadd_specific import _FirstLevelCount
            self._joint = _FirstLevelCount()
        if self._joint is not None:
            self._joint.place(system)
            self.members.append(system)
            return
        from epde.operators.multiobjective.moeadd_specific import equation_planes
        planes, labels = equation_planes([system])
        if self._points is None:
            self._points, self._labels, self.dominators = ([[] for _ in range(len(planes))] for _ in range(3))
        for e in range(len(planes)):
            p, lab = np.asarray(planes[e][0], dtype=float), labels[e][0]
            count = 0
            if self._points[e]:
                Q = np.asarray(self._points[e])
                other = np.array([label != lab for label in self._labels[e]], dtype=bool)
                count = int((np.all(Q <= p, axis=1) & np.any(Q < p, axis=1) & other).sum())
                for k in np.flatnonzero(np.all(p <= Q, axis=1) & np.any(p < Q, axis=1) & other):
                    self.dominators[e][k] += 1
            self._points[e].append(p)
            self._labels[e].append(lab)
            self.dominators[e].append(count)
        self.members.append(system)

    def plane_sizes(self) -> list:
        if self._joint is not None:
            return [self._joint.size]
        return [sum(1 for d in dom if d == 0) for dom in (self.dominators or [])]

    @property
    def size(self) -> int:
        return max(self.plane_sizes()) if self.members else 0

    def holds(self) -> bool:
        if self._joint is not None:
            return self._joint.holds()
        return all(2 * s <= len(self.members) for s in self.plane_sizes())
