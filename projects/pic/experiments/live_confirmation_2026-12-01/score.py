"""Score the complete live handover archive after EPDE has terminated."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from functools import cache
import gzip
import hashlib
from io import TextIOWrapper
import json
import os
from pathlib import Path
import re
import sys

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
HISTORY = EXPERIMENTS / 'history_patience_2026-11-30'
sys.path.insert(0, str(HISTORY))
from catalog import LOSS_NAN_VAL, pareto_witnesses

SUPPLIED = 'cos(t)sin(x)'
ANALYTIC = 'cos~1@0*sin~1@1'
POISSON_CORE = ('d^2p/dx1^2', 'd^2p/dx2^2', 'du/dx1*dv/dx2')
POISSON = {
    tuple(sorted((*POISSON_CORE, *extra))) for extra in (
        ('du/dx2^2',), ('dv/dx1^2',), ('du/dx2^2', 'dv/dx1^2'), ('du/dx2*dv/dx1',)
    )
}
FREQUENCY = re.compile(r'~[-+0-9.eE]+')


def read(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def write(path, data):
    pending = path.with_suffix('.pending')
    if path.suffix == '.gz':
        with pending.open('wb') as file:
            with gzip.GzipFile(filename='', mode='wb', fileobj=file, mtime=0, compresslevel=3) as stream:
                with TextIOWrapper(stream, encoding='utf-8') as output:
                    json.dump(data, output, allow_nan=False, separators=(',', ':'))
    else:
        pending.write_text(json.dumps(data, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    pending.replace(path)


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def json_hash(payload):
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(',', ':'), allow_nan=False
    ).encode()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


@cache
def dependencies():
    sys.path.insert(0, str(EXPERIMENTS / 'prospective_patience_2026-11-30'))
    from patience_score import pin_core
    pin_core()
    from epoch_settings import live
    from compare import previous
    return live, previous


def template(support):
    # Frequency value alone is free. Retain factor count, token, power and axis.
    return tuple(sorted(FREQUENCY.sub('~?', term) for term in support))


def row_key(supports):
    return tuple(sorted(supports))


def ns_support(support):
    return tuple(sorted(term.split('*')[0] + '^2' if term in (
        'du/dx2*du/dx2', 'dv/dx1*dv/dx1'
    ) else term for term in support))


def continuum_proof(problem, fields, data_hashes):
    sys.path.insert(0, str(EXPERIMENTS / 'continuity_gate_2026-11-28'))
    from gate import decisions, measure

    _, grid_y, grid_x = problem.grids
    cells = measure(fields, grid_x[0, 0, :], grid_y[0, :, 0])
    _, admissible = decisions(cells)
    return dict(
        algorithm_sha256=sha256(EXPERIMENTS / 'continuity_gate_2026-11-28' / 'gate.py'),
        full_record_hashes=data_hashes, admissible_axis_pairs=admissible,
        external_continuity_accepted=admissible == [('u', 'v')], cells=cells,
    )


def registered_forms(dataset, problem, previous, blind):
    variants, frequencies = previous.registry(dataset, problem)
    rows = [tuple(tuple(sorted(law)) for law in variant) for variant in variants]
    canonical = rows[0]
    if dataset == 'kdv_cossin':
        frequencies.add(1.)
        supplied = tuple(sorted(SUPPLIED if term == ANALYTIC else term for term in canonical[0]))
        require(SUPPLIED in supplied, 'Forced KdV registry lacks its supplied forcing column')
        analytic = tuple(sorted(ANALYTIC if term == SUPPLIED else term for term in supplied))
        canonical = (analytic,) if blind else (supplied,)
        rows = [(analytic,), (supplied,)]
    return canonical, rows, frequencies


def forced_duffing_templates(problem, previous):
    """Include either phase basis for the same externally driven Duffing support."""
    _, variants, _ = registered_forms('duffing', problem, previous, False)
    shapes = {
        tuple(sorted(term.replace('cos~?', phase + '~?') for term in template(law)))
        for variant in variants for law in variant for phase in ('cos', 'sin')
    }
    shapes.update(tuple(sorted((*template(law), 'sin~?@0'))) for variant in variants for law in variant)
    return shapes


def lorenz_point_keys(labels, points):
    from historical_lorenz import historical_label

    names = [historical_label(label) for label in labels]
    keys = []
    for _, target, pairs, *_ in points:
        terms = [term for term, weight in pairs if term != target and weight != 0]
        keys.append((names[target], tuple(sorted(names[j] for j in terms if j != 0)), 0 in terms))
    return keys


def registry(archive, problem, valid, blind, continuity):
    """Build equation and complete fitted-system masks. IDs refer to the source archive."""
    live, previous = dependencies()
    dataset = archive['system']
    canonical, variants, frequencies = registered_forms(dataset, problem, previous, blind)
    terms = [previous.label_key(label, frequencies) for label in archive['labels']]
    rows = archive['systems']
    points = archive['points']
    supports = [tuple(sorted(terms[j] for j, w in p[2] if w != 0)) for p in points]
    shapes = [template(support) for support in supports]
    allowed = {row_key(variant) for variant in variants}
    literal = row_key(canonical)
    templates = {row_key(map(template, variant)) for variant in variants}
    component_supports = sorted({law for variant in variants for law in variant})
    component_shapes = sorted({template(law) for law in component_supports})
    eq_tags = defaultdict(list)
    system_tags = defaultdict(list)
    for key in ('registered', 'literal', 'template'):
        system_tags[key] = []
    law_tags = defaultdict(set)
    for number, law in enumerate(component_supports):
        law_tags[law].add(f'law_{number}')
    shape_tags = {law: f'template_law_{number}' for number, law in enumerate(component_shapes)}
    ns_roles = {}
    if dataset == 'ns':
        x, y, c = canonical
        for axs, ays, continuity_law in variants:
            require(continuity_law == c, 'NS registry continuity varies across representations')
            ns_roles[axs] = 'x' if axs == x else 'x_alt'
            ns_roles[ays] = 'y' if ays == y else 'y_alt'
        ns_roles[c] = 'c'
        for label in POISSON:
            ns_roles[label] = 'p'
        for key in ('ns_internal', 'ns_internal_literal', 'ns_xy', 'ns_xyp',
                    'ns_external_xy', 'ns_external_xyp', 'ns_external_literal'):
            system_tags[key] = []
    if dataset == 'kdv_cossin':
        analytic, supplied = variants[0][0], variants[1][0]
        analytic_shape = template(analytic)
        for key in ('forcing_analytic_calibrated', 'forcing_analytic_template',
                    'forcing_supplied', 'forcing_union'):
            system_tags[key] = []
    negative_control = set()
    if dataset == 'vdp':
        negative_control = forced_duffing_templates(live.load_data('duffing'), previous)
        system_tags['vdp_forced_duffing_shape'] = []
    ns_tags = [ns_roles.get(ns_support(support)) for support in supports] if ns_roles else []

    lorenz_keys, accepted, lorenz_truth = None, None, None
    if dataset == 'lorenz':
        from lorenz_registry import LorenzRegistry
        from recovery import lorenz_classifier

        lorenz_keys = lorenz_point_keys(archive['labels'], points)
        classifier = LorenzRegistry(lorenz_classifier())
        verdicts = [classifier.verdict(key) if ok else (False, False)
                    for key, ok in zip(lorenz_keys, valid, strict=True)]
        accepted = [ok for ok, _ in verdicts]
        lorenz_truth = [ok and not tautology for ok, tautology in verdicts]
        identity_spans = cache(classifier.full)
        system_tags['lorenz_identity'] = []

    for point, (ok, support, shape) in enumerate(zip(valid, supports, shapes, strict=True)):
        if not ok:
            continue
        for tag in law_tags.get(support, ()):
            eq_tags[tag].append(point)
        if support in canonical:
            eq_tags['literal'].append(point)
        if shape in shape_tags:
            eq_tags[shape_tags[shape]].append(point)
            eq_tags['template'].append(point)
        if support in law_tags or (lorenz_truth is not None and lorenz_truth[point]):
            eq_tags['registered'].append(point)
        if lorenz_truth is not None and lorenz_truth[point]:
            eq_tags['lorenz_identity'].append(point)
        if ns_tags and ns_tags[point] is not None:
            eq_tags[f'ns_{ns_tags[point]}'].append(point)
        if shape in negative_control:
            eq_tags['vdp_forced_duffing_shape'].append(point)
        if dataset == 'kdv_cossin':
            if support == analytic:
                eq_tags['forcing_analytic_calibrated'].append(point)
            if shape == analytic_shape:
                eq_tags['forcing_analytic_template'].append(point)
            if support == supplied:
                eq_tags['forcing_supplied'].append(point)
            if support in (analytic, supplied):
                eq_tags['forcing_union'].append(point)

    measured = continuity is not None and continuity['external_continuity_accepted']
    patterns = defaultdict(list)
    for system, ids in enumerate(rows):
        if not all(valid[i] for i in ids):
            continue
        key = row_key(supports[i] for i in ids)
        shape_key = row_key(shapes[i] for i in ids)
        registered = key in allowed
        is_literal = key == literal
        is_template = shape_key in templates
        if accepted is not None and all(accepted[i] for i in ids):
            if identity_spans(tuple(lorenz_keys[i] for i in ids)):
                system_tags['lorenz_identity'].append(system)
                registered = True
        if dataset == 'ns':
            tags = tuple(ns_tags[i] for i in ids)
            roles = {'x' if tag == 'x_alt' else 'y' if tag == 'y_alt' else tag for tag in tags}
            if roles != {None}:
                patterns['+'.join(sorted(set(roles) - {None}))].append(system)
            if registered:
                system_tags['ns_internal'].append(system)
            if is_literal:
                system_tags['ns_internal_literal'].append(system)
            if {'x', 'y'} <= roles:
                system_tags['ns_xy'].append(system)
                if 'p' in roles:
                    system_tags['ns_xyp'].append(system)
                if measured and 'c' not in roles:
                    registered = is_template = True
                    system_tags['ns_external_xy'].append(system)
                    if 'p' in roles:
                        system_tags['ns_external_xyp'].append(system)
                    if {'x', 'y'} <= set(tags):
                        system_tags['ns_external_literal'].append(system)
        if dataset == 'kdv_cossin':
            if key == (analytic,):
                system_tags['forcing_analytic_calibrated'].append(system)
            if shape_key == (analytic_shape,):
                system_tags['forcing_analytic_template'].append(system)
            if key == (supplied,):
                system_tags['forcing_supplied'].append(system)
            if registered:
                system_tags['forcing_union'].append(system)
        if dataset == 'vdp' and shape_key[0] in negative_control:
            system_tags['vdp_forced_duffing_shape'].append(system)
        if registered:
            system_tags['registered'].append(system)
        if is_literal:
            system_tags['literal'].append(system)
        if is_template:
            system_tags['template'].append(system)
    return dict(
        canonical=canonical, registered=variants, reference_frequencies=sorted(frequencies),
        calibration_relative_tolerance=.01, component_supports=component_supports,
        component_templates=component_shapes, equation_tags=dict(eq_tags),
        system_tags=dict(system_tags), ns_role_patterns=dict(patterns),
    )


def validate_trace(archive, trace):
    """Cross-link every system ID to an eligible first handover and actual snapshots."""
    for key, source in (('dataset', 'system'), ('seed', 'seed'), ('noise_percent', 'noise_percent'),
                        ('arm', 'arm')):
        require(trace[key] == archive[source], f'Inconsistent archive and trace {key}')
    require(trace['protocol']['scope'] == 'full_trajectory', 'Expected full measurement scope')
    require(archive['epochs_completed'] >= 1, 'Expected one or more completed epochs')
    require(archive['labels'][0] == [], 'Archive constant term does not have ID zero')
    calls = archive['calls']
    points = archive['points']
    point_clocks = [point[5] for point in points]
    require(all(a < b for a, b in zip(point_clocks, point_clocks[1:])), 'Fit point clocks not strictly increasing')
    require(all(0 < first <= calls for first in point_clocks), 'Fit points outside the call clock')
    rows = [tuple(combo) for combo in archive['systems']]
    by_combo = {combo: system for system, combo in enumerate(rows)}
    require(len(by_combo) == len(rows), 'Duplicate archived handover IDs')
    require(all(all(type(p) is int and 0 <= p < len(points) for p in combo)
                and [points[p][0] for p in combo] == archive['variables'] for combo in rows),
            'Unexpected handover slot order')
    checkpoints = trace['checkpoints']
    require([c['epoch'] for c in checkpoints] == list(range(1, archive['epochs_completed'] + 1)),
            'Checkpoint epochs do not cover the archived optimizer run')
    require(len(archive['epoch_fronts']) == len(checkpoints), 'Incomplete optimizer epoch front history')
    event_rows = [None] * len(rows)
    event_ids = []
    attempt_events = [
        {(tuple(combo), event) for combo, event in attempt['handovers']} for attempt in trace['attempts']
    ]
    previous = (-1, -1, -1, -1.)
    for combo, event, call, epoch, elapsed, origin in trace['first_handovers']:
        combo = tuple(combo)
        system = by_combo[combo]
        require(event_rows[system] is None, 'Repeated first handover')
        require(event > previous[0] and call >= previous[1] and epoch >= previous[2] and elapsed >= previous[3],
                'Nonchronological first handovers')
        require(0 <= event < archive['system_events'] and max(points[p][5] for p in combo) <= call <= calls
                and 0 <= epoch < len(checkpoints), 'Handover lies outside the search clocks')
        require(origin in ('native', 'historical_profile') or
                (type(origin) is int and 1 <= origin <= len(trace['attempts'])),
                'Unknown handover provenance')
        if type(origin) is int:
            require((combo, event) in attempt_events[origin - 1],
                    'Mechanism first handover is missing from the associated attempt')
        event_rows[system] = [event, call, epoch, elapsed, origin]
        event_ids.append(system)
        previous = event, call, epoch, elapsed
    require(all(row is not None for row in event_rows), 'Source archive lacks an actual first handover')
    populations = []
    previous = (0, 0, 0.)
    for checkpoint in checkpoints:
        call, events, elapsed = [checkpoint[k] for k in ('calls', 'system_events', 'elapsed_seconds')]
        require(call >= previous[0] and events >= previous[1] and elapsed >= previous[2],
                'Nonchronological checkpoints')
        population = [None if combo is None else by_combo[tuple(combo)] for combo in checkpoint['population']]
        require(all(i is None or event_rows[i][0] < events for i in population),
                'Checkpoint member precedes its recorded first handover')
        populations.append(population)
        previous = call, events, elapsed
    require(checkpoints[-1]['calls'] == calls and checkpoints[-1]['system_events'] == archive['system_events'],
            'Final checkpoint does not cover the full archive')
    return rows, event_rows, event_ids, populations


def recorded_prefix(archive, trace):
    """Normalize the archived first epoch independently of the worker's in-memory repr."""
    checkpoint = trace['checkpoints'][0]
    points = [point for point in archive['points'] if point[5] <= checkpoint['calls']]
    last_label = max((label for row in points for label, _ in row[2]), default=0)
    handovers = [[combo, event, call, epoch, origin]
                 for combo, event, call, epoch, _, origin in trace['first_handovers']
                 if event < checkpoint['system_events']]
    return json_hash(dict(labels=archive['labels'][:last_label + 1], points=points, handovers=handovers,
                          population=checkpoint['population'], calls=checkpoint['calls'],
                          system_events=checkpoint['system_events']))


def search_receipt(folder, archive, blind, archive_hash, trace, trace_hash):
    path = folder / 'run_receipt.json'
    if not path.is_file():
        return None
    receipt = read(path)
    expected = {'archive.json.gz': archive_hash, 'handovers.json.gz': trace_hash}
    case = dict(dataset=archive['system'], seed=archive['seed'], noise=archive['noise_percent'],
                arm=archive['arm'], blind=blind)
    require(receipt['files'] == expected and receipt['stage'] == 'search'
            and receipt['case'] == case and receipt['epochs'] == archive['epochs_completed'],
            'Search receipt does not match case identity or input file hashes')
    program = 'worker.py' if case['arm'] == 'enhanced' else 'native_frozen.py'
    require(receipt['program'][program] == trace['protocol']['worker_sha256'],
            'Search trace worker hash differs from its sealed program')
    return sha256(path)


def verify_front(vectors, keep, witnesses):
    """Verify coverage by strict member witnesses and the front antichain independently."""
    excluded = ~keep
    rivals = witnesses[excluded]
    require(np.all(witnesses[keep] == -1), 'A Pareto member has an exclusion witness')
    require(np.all(rivals >= 0) and np.all(rivals < len(vectors)) and np.all(keep[rivals]),
            'An excluded candidate lacks a member witness')
    require(np.all(vectors[rivals] <= vectors[excluded]) and
            np.all(np.any(vectors[rivals] < vectors[excluded], axis=1)), 'A witness fails strict dominance')
    members = np.unique(vectors[keep], axis=0)
    if len(members) <= 1:
        return
    if members.shape[1] == 2:
        require(np.all(np.diff(members[:, 1]) < 0.), 'Pareto members contain a strict pairwise domination')
        return
    for rank, member in enumerate(members[:-1]):
        # The first coordinate is already sorted. Any dominator must precede its victim.
        after = members[rank + 1:]
        candidates = after[after[:, -1] >= member[-1]]
        require(not np.any(np.all(candidates[:, 1:-1] >= member[1:-1], axis=1)),
                'Pareto members contain a strict pairwise domination')


def front_data(ids, combos, values, valid, system_tags):
    ids = np.asarray(sorted(set(ids)), dtype=int)
    eligible = ids[valid[combos[ids]].all(axis=1)]
    vectors = values[combos[eligible]].reshape(len(eligible), combos.shape[1] * 2)
    keep, witnesses = pareto_witnesses(vectors)
    verify_front(vectors, keep, witnesses)
    members = eligible[keep].tolist()
    member_set = set(members)
    tags = {tag: [i for i in indices if i in member_set] for tag, indices in system_tags.items()}
    return dict(
        sources=len(ids), eligible=len(eligible), ineligible_ids=ids[~np.isin(ids, eligible)].tolist(),
        front_ids=members, front_vectors=vectors[keep].tolist(),
        dominated_and_witness_ids=np.column_stack((eligible[~keep], eligible[witnesses[~keep]])).tolist(),
        front_system_tags=tags,
    )


def first_events(equation_tags, system_tags, archive, trace, combos, event_rows, event_ids):
    points = archive['points']
    telemetry = archive['operator']
    fit_times = telemetry.get('fit_elapsed')
    fit_work = telemetry['full_cost']
    checkpoint_calls = [item['calls'] for item in trace['checkpoints']]
    attempts = trace['attempts']
    attempt_ends = [row['end_call'] for row in attempts]
    profiles = telemetry['profiles']
    first_by_point = {}
    for system in event_ids:
        for point in combos[system]:
            first_by_point.setdefault(point, system)

    def handover(system):
        if system is None:
            return None
        event, calls, epoch, elapsed, origin = event_rows[system]
        return dict(system_id=system, event=event, calls=calls, after_epoch=epoch,
                    elapsed_seconds=elapsed, provenance=origin)

    def fit_event(point):
        call = points[point][5]
        work = fit_work[call - 1]
        index = bisect_left(attempt_ends, call)
        profile = next((i for i, row in enumerate(profiles)
                        if row['start_cost'] < work <= row['end_cost']), None)
        provenance = 'native'
        if index < len(attempts) and attempts[index]['start_call'] < call:
            provenance = attempts[index]['index']
        elif profile is not None:
            provenance = 'historical_profile'
        return dict(point_id=point, calls=call, work=work,
                    after_epoch=bisect_left(checkpoint_calls, call), provenance=provenance,
                    elapsed_seconds=fit_times[call - 1] if fit_times else None)

    point_events = {}
    for tag, ids in equation_tags.items():
        point = min(ids, key=lambda p: points[p][5])
        handed = min((p for p in ids if p in first_by_point),
                     key=lambda p: event_rows[first_by_point[p]][0], default=None)
        data = dict(first_fit=fit_event(point),
                    first_handover=None, handed_over_point_ids=[p for p in ids if p in first_by_point])
        if handed is not None:
            data['first_handover'] = dict(point_id=handed, **handover(first_by_point[handed]))
        point_events[tag] = data
    system_events = {
        tag: handover(min(ids, key=lambda i: event_rows[i][0], default=None))
        for tag, ids in system_tags.items()
    }
    return dict(equations=point_events, systems=system_events)


def cost_summary(archive, trace):
    telemetry = archive['operator']
    attempts = trace['attempts']
    by_mechanism = defaultdict(Counter)
    for attempt in attempts:
        costs = by_mechanism[attempt['mechanism']]
        costs['attempts'] += 1
        costs['calls'] += attempt['end_call'] - attempt['start_call']
        costs['profile_solves'] += attempt['profile_solves']
        costs['handover_events'] += len(attempt['handovers'])
        for placement in attempt['placement']:
            costs[f"placement_{placement['status']}"] += 1
            costs['survived_batch'] += bool(placement.get('survived_batch'))
            costs['mating_occurrences'] += sum(placement.get('matings', {}).values())
    return dict(
        historical_profile_extra_fits=telemetry['extra_fits'],
        historical_profile_seconds=telemetry['frequency_seconds'],
        historical_profile_work=telemetry['work'],
        intervention=dict(by_mechanism), handover_events=archive['system_events'],
    )


def score(folder):
    archive_path = folder / 'archive.json.gz'
    trace_path = folder / 'handovers.json.gz'
    archive, trace = read(archive_path), read(trace_path)
    dataset = archive['system']
    protocol = trace['protocol']
    blind = protocol.get('supplied_column_removed', protocol.get('blind_requested', protocol['blind']))
    archive_hash, trace_hash = sha256(archive_path), sha256(trace_path)
    run_receipt_hash = search_receipt(folder, archive, blind, archive_hash, trace, trace_hash)
    if blind:
        require(dataset == 'kdv_cossin' and
                not any(name == SUPPLIED for term in archive['labels'] for name, _ in term),
                'Blind grammar contains the supplied forcing column')
    rows, event_rows, event_ids, populations = validate_trace(archive, trace)
    prefix_hash = recorded_prefix(archive, trace)
    live, _ = dependencies()
    problem = live.load_data(dataset, **archive['loader_options'])
    fields = problem.noisy(archive['noise_percent'], archive['seed'])
    full_hashes = {key: live.R.digest(value) for key, value in fields.items()}
    require(full_hashes == archive['train_hashes'] and list(problem.shape) == archive['input_shape'],
            'Search input does not match the reconstructed full observations')
    continuity = continuum_proof(problem, fields, full_hashes) if dataset == 'ns' else None
    values = np.asarray([p[3:5] for p in archive['points']], dtype=float).reshape(-1, 2)
    valid = np.isfinite(values).all(axis=1) & (values < LOSS_NAN_VAL).all(axis=1)
    valid &= np.asarray([all(np.isfinite(w) for _, w in p[2]) for p in archive['points']], dtype=bool)
    comps = np.asarray(rows, dtype=int).reshape(len(rows), len(archive['variables']))
    registry_data = registry(archive, problem, valid, blind, continuity)
    tags = registry_data['system_tags']
    cumulative = front_data(range(len(rows)), comps, values, valid, tags)
    active = front_data([i for i in populations[-1] if i is not None], comps, values, valid, tags)
    configuration = dict(dataset=dataset, arm=archive['arm'], settings=archive['settings'], plan=archive['plan'],
                         loader_options=archive['loader_options'], protocol=protocol)
    configuration_hash = json_hash(configuration)
    first = first_events(registry_data['equation_tags'], tags, archive, trace, rows, event_rows, event_ids)
    by_combo = {row: i for i, row in enumerate(rows)}
    evidence = dict(
        schema=1, archive_sha256=archive_hash, handovers_sha256=trace_hash, run_receipt_sha256=run_receipt_hash,
        configuration=configuration, configuration_sha256=configuration_hash, full_record_hashes=full_hashes,
        scope='full_trajectory', objective_names=[f'{metric}_{slot}' for slot in archive['variables']
                                                  for metric in ('wape', 'dyad')],
        registry=registry_data, continuity=continuity, first_events=first,
        checkpoints=[dict(c, population=pop) for c, pop in zip(trace['checkpoints'], populations, strict=True)],
        midpoint_record_prefix_sha256=prefix_hash,
        cumulative=cumulative, active=active,
        eligible_points=int(valid.sum()), eligible_points_wape_over_one=int(np.sum(valid & (values[:, 0] > 1.))),
        terminal_optimizer_reported_ids=[by_combo[tuple(combo)] for combo in archive['native_front']],
    )
    detail_path = folder / 'score_evidence.json.gz'
    write(detail_path, evidence)
    coverage = {
        tag: dict(history=bool(ids), active=bool(active['front_system_tags'][tag]),
                  cumulative=bool(cumulative['front_system_tags'][tag]))
        for tag, ids in tags.items()
    }
    costs = cost_summary(archive, trace)
    result = dict(
        schema=1, dataset=dataset, seed=archive['seed'], noise_percent=archive['noise_percent'],
        arm=archive['arm'], blind=blind, full_record_hashes=full_hashes, archive_sha256=archive_hash,
        handovers_sha256=trace_hash, configuration_sha256=configuration_hash,
        run_receipt_sha256=run_receipt_hash,
        scorer_sha256=sha256(Path(__file__)), score_evidence_sha256=sha256(detail_path),
        calls=archive['calls'], seconds=archive['seconds'], epochs=archive['epochs_completed'],
        midpoint_calls=trace['checkpoints'][0]['calls'], midpoint_prefix_sha256=trace['prefix_sha256'],
        midpoint_record_prefix_sha256=prefix_hash,
        prefix_sha256=trace['prefix_sha256'], insertion_attempts=len(trace['attempts']),
        history_registered=coverage['registered']['history'], history_literal=coverage['literal']['history'],
        history_template=coverage['template']['history'], active_registered=coverage['registered']['active'],
        cumulative_registered=coverage['registered']['cumulative'],
        coverage_flags=coverage,
        pool_counts=dict(handover_systems=len(rows), points=len(valid), eligible_points=int(valid.sum()),
                         active_front=len(active['front_ids']), cumulative_front=len(cumulative['front_ids']),
                         active_population=len(populations[-1]), active_eligible=active['eligible'],
                         cumulative_eligible=cumulative['eligible'],
                         eligible_points_wape_over_one=evidence['eligible_points_wape_over_one']),
        coverage_counts={tag: dict(history=len(ids), active=len(active['front_system_tags'][tag]),
                                  cumulative=len(cumulative['front_system_tags'][tag]))
                         for tag, ids in tags.items()},
        fitted_equation_counts={tag: len(ids) for tag, ids in registry_data['equation_tags'].items()},
        handed_equation_counts={tag: len(data['handed_over_point_ids'])
                                for tag, data in first['equations'].items()},
        external_continuity_accepted=None if continuity is None else continuity['external_continuity_accepted'],
        costs=costs,
    )
    write(folder / 'score.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case_directory', type=Path)
    args = parser.parse_args()
    result = score(args.case_directory)
    print(json.dumps({key: result[key] for key in (
        'dataset', 'seed', 'noise_percent', 'arm', 'blind', 'calls', 'epochs', 'history_registered',
        'history_literal', 'history_template', 'active_registered', 'cumulative_registered', 'pool_counts',
    )}, sort_keys=True))


if __name__ == '__main__':
    main()
