"""Compare verified cross-slot switch on/off receipts from one sealed release."""

import argparse
from collections import Counter
import gzip
from hashlib import file_digest
import json
from itertools import zip_longest
from pathlib import Path
from tempfile import NamedTemporaryFile


HERE = Path(__file__).resolve().parent
FILES = {'archive.json.gz', 'handovers.json.gz', 'score.json', 'score_evidence.json.gz', 'paired.json.gz'}
POOLS = ('history', 'active', 'cumulative')
ARMS = ('off', 'on')


def read(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf8') as stream:
        return json.load(stream)


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def case_key(identity):
    return '{dataset}:{seed}:{noise}'.format(**identity) + (':blind' if identity['blind'] else '')


def folder(root, identity, arm):
    cohort = 'hidden' if identity['blind'] else 'main'
    return root / arm / cohort / identity['dataset'] / str(identity['seed']) / f"noise{identity['noise']}"


def load_case(path, identity, arm, source):
    receipt = read(path / 'release_receipt.json')
    require(receipt['case'] == identity and receipt['treatment'] == arm
            and receipt['package_sha256'] == source['package_sha256'], f'Mismatched receipt at {path}')
    require(set(receipt['outputs']) == FILES and all(
        digest(path / name) == receipt['outputs'][name] for name in FILES), f'Invalid outputs at {path}')
    pair, archive, trace = (read(path / name) for name in ('paired.json.gz', 'archive.json.gz', 'handovers.json.gz'))
    enabled = arm == 'on'
    require(pair['treatment'] is enabled and trace['work']['cross_slot_reorientation'] is enabled
            and pair['candidate']['identity'] == dict(identity, arm='release')
            and trace['protocol']['release_package_sha256'] == source['package_sha256']
            and trace['protocol']['worker_sha256'] == source['runners']['worker.py'],
            f'Arm or source mismatch at {path}')
    require(pair['proposals']['offers'] == len(trace['attempts']), f'Offer count mismatch at {path}')
    require((enabled and len(archive['variables']) > 1) or not trace['attempts'], f'Ineligible offer at {path}')
    return pair, archive, trace


def freeze(value):
    return json.dumps(value, separators=(',', ':'), sort_keys=True, allow_nan=False)


def front_records(candidate, pool):
    front = candidate['fronts'][pool]
    require(len(set(front['members'])) == len(front['members']) == len(front['vectors']), 'Invalid front IDs')
    identities = Counter()
    for member, vector in zip(front['members'], front['vectors'], strict=True):
        equations = candidate['system_records'][str(member)]
        require([v for eq in equations for v in eq['objectives']] == vector, 'Member objectives mismatch')
        key = tuple((eq['slot'], freeze(eq['target']), tuple(sorted(map(freeze, eq['coefficients']))),
                     tuple(eq['objectives'])) for eq in equations)
        identities[key] += 1
    return identities


def fitted_key(archive, point):
    slot, target, weights, wape, dyad, call = archive['points'][point]
    labels = archive['labels']
    return (slot, labels[target], sorted((freeze(labels[i]), coefficient) for i, coefficient in weights),
            wape, dyad, call)


def first_difference(off, on):
    for index, (left, right) in enumerate(zip_longest(off, on)):
        if left != right:
            return dict(index=index, off=left, on=right)
    return None


def archive_differences(off, on):
    # Point IDs record first encounters. Resolve terms against each arm's own dictionary.
    def fits(run):
        archive = run[1]
        return (fitted_key(archive, i) for i in range(len(archive['points'])))

    def handovers(run):
        return ([event, call, epoch, combo] for combo, event, call, epoch, _, _ in run[2]['first_handovers'])

    def boundaries(run):
        return ([cp['epoch'], cp['calls'], cp['system_events'], cp['population']] for cp in run[2]['checkpoints'])

    def work(run):
        return enumerate(run[1]['operator']['full_cost'], start=1)

    return {key: first_difference(rows(off), rows(on)) for key, rows in (
        ('first_occurrences_of_fits', fits), ('first_occurrences_of_handovers', handovers),
        ('logical_work_by_call', work), ('epoch_populations', boundaries))}


def trace_comparison(off, on):
    off_trace, on_trace = off[2], on[2]
    def initial_state(run):
        initial = run[2]['initial']
        equations = [[fitted_key(run[1], p) for p in member] if member is not None else None
                     for member in initial['population']]
        return initial['calls'], initial['system_events'], equations

    initial_equal = initial_state(off) == initial_state(on)
    differences = archive_differences(off, on)
    call_positions = {'first_occurrences_of_fits': -1, 'first_occurrences_of_handovers': 1,
                      'logical_work_by_call': 0, 'epoch_populations': 1}
    dates = {name: min(diff[arm][call_positions[name]] for arm in ARMS if diff[arm] is not None)
             for name, diff in differences.items() if diff}
    earliest = min(dates.values(), default=None)
    chronology = dict(first_differing_logical_call=earliest,
                      fields_at_that_clock=[name for name, value in dates.items() if value == earliest],
                      first_recorded_differences=differences)
    telemetry = on_trace['clocked_reorientation_scans']
    first = next((row for row in telemetry['events'] if row[1] == 'offered'), None)
    if first is None:
        require(not on_trace['attempts'], 'Fit attempt without an offer')
        return dict(initial_equal=initial_equal, first_offer=None, **chronology,
                    equal_observed_history=initial_equal and not any(differences.values()))
    scan, _, epoch, calls, events, detail = first
    attempt = next(a for a in on_trace['attempts'] if a['provenance']['scan_id'] == scan)
    # In a differing pair either side can contain the first extra observation.
    clocks = {
        'first_occurrences_of_fits': (-1, calls),
        'first_occurrences_of_handovers': (0, events - 1),
        'logical_work_by_call': (0, calls),
        'epoch_populations': (0, epoch),
    }
    prior = []
    for name, (position, bound) in clocks.items():
        diff = differences[name]
        if diff and any(diff[arm] is not None and diff[arm][position] <= bound for arm in ARMS):
            prior.append(name)
    available = off[1]['calls'] >= calls and off[1]['system_events'] >= events
    return dict(initial_equal=initial_equal, first_offer=dict(scan_id=scan, fit_attempt_index=attempt['index'],
                after_epoch=epoch, start_call=calls, start_system_events=events,
                scan_detail=telemetry['details'][detail], provenance=attempt['provenance'],
                first_fit_entry={k: attempt[k] for k in ('start_call', 'start_system_events', 'after_epoch')}),
                control_covers_first_offer_clocks=available, pre_offer_differing_fields=prior,
                equal_observed_prefix=bool(available and initial_equal and not prior),
                **chronology)


def first_registered_origin(candidate, archive, trace):
    event = candidate['first_events']['systems'].get('registered')
    if event is None:
        return dict(status='no_registered_handover')
    origin = event['provenance']
    if type(origin) is not int:
        return dict(status=origin, event=event)
    attempt = trace['attempts'][origin - 1]
    combo = archive['systems'][event['system_id']]
    require([combo, event['event']] in attempt['handovers'], 'Unlinked registered first-handover provenance')
    record = next(row for row in attempt['fitted_handovers'] if row['event'] == event['event'])
    return dict(status='offered_orientation_preserved' if record['exact_orientation'] and record['other_slots_preserved']
                else 'offer_scoped_fit_with_changes', event=event, attempt=origin,
                source_slot=attempt['provenance']['source_slot'], destination_slot=attempt['provenance']['destination_slot'],
                exact_orientation=record['exact_orientation'], other_slots_preserved=record['other_slots_preserved'])


def compare(roots, native, source):
    ident = native['identity']
    runs = {arm: load_case(folder(roots[arm], ident, arm), ident, arm, source) for arm in ARMS}
    candidates = {arm: run[0]['candidate'] for arm, run in runs.items()}
    for name in ('observations', 'fit_configuration_sha256', 'settings', 'plan', 'objective_names'):
        require(all(item[name] == native[name] for item in candidates.values()), f'Unmatched {name} in {ident}')
    require(all(c['work']['epochs'] == native['work']['epochs'] for c in candidates.values()), 'Epoch mismatch')
    require(runs['on'][2]['work']['exact_fit_cache_active'] == runs['off'][2]['work']['exact_fit_cache_active'],
            'Cache setting differs')
    tags = sorted(set().union(*(c['coverage'] for c in candidates.values())))
    outcomes = {}
    for tag in tags:
        outcomes[tag] = {}
        for pool in POOLS:
            off, on = [candidates[arm]['coverage'].get(tag, {}).get(pool, False) for arm in ARMS]
            outcomes[tag][pool] = ('both' if on else 'off_only') if off else ('on_only' if on else 'neither')
    fronts = {}
    for pool in ('active', 'cumulative'):
        off, on = (front_records(candidates[arm], pool) for arm in ARMS)
        fronts[pool] = dict(same_fitted_members_with_multiplicity=(off == on), shared_members=(off & on).total())
        for arm in ARMS:
            # Each arm has its own system ID namespace. Its sealed paired file supplies the fitted equations.
            c = candidates[arm]
            fronts[pool][arm] = c['fronts'][pool]
    arms = {}
    for arm, (pair, archive, trace) in runs.items():
        arms[arm] = dict(
            evidence=(folder(roots[arm], ident, arm) / 'paired.json.gz').relative_to(roots[arm]).as_posix(),
            evidence_sha256=digest(folder(roots[arm], ident, arm) / 'paired.json.gz'),
            work=dict(logical_calls=archive['calls'], whole_system_events=archive['system_events'], **trace['work']),
            first_events=pair['candidate']['first_events'], proposals=pair['proposals'],
            first_registered_handover=first_registered_origin(candidates[arm], archive, trace),
            versus_historical_native=dict(first_epoch_equal=pair['same_first_epoch'],
                                          exact_fronts_equal=pair['same_exact_fronts']))
    return dict(identity=ident, eligible_slots=len(runs['on'][1]['variables']) > 1,
                objective_names=candidates['on']['objective_names'], paired=outcomes,
                complete_fronts=fronts, arms=arms, trace=trace_comparison(runs['off'], runs['on']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Root of the explicitly selected enrollment.')
    parser.add_argument('--off-root', type=Path, help='Defaults to the direct-controls directory inside --root.')
    parser.add_argument('--output', type=Path, help='Write an atomic JSON or .json.gz report.')
    parser.add_argument('--only', nargs='+', help='Restrict to dataset:seed:noise[:blind] keys.')
    args = parser.parse_args()
    root = args.root.resolve()
    roots = dict(on=root, off=(args.off_root or root / 'direct-controls').resolve())
    source = read(root / 'seal.json')['source']
    require(read(roots['off'] / 'seal.json')['source'] == source, 'On and off campaign seals differ')
    fixture = HERE.parent / 'coupled_transfer_release_2026-12-02' / 'native_baseline.json.gz'
    require(digest(fixture) == source['native_fixture_sha256'], 'Roster differs from the seal')
    roster = {case_key(c['identity']): c for c in read(fixture)['cases']}
    keys = args.only or (roots['off'] / 'registered-roster.txt').read_text(encoding='utf-8-sig').splitlines()
    require(len(set(keys)) == len(keys) and set(keys) <= roster.keys(), 'Invalid or repeated case selection')
    rows, pending, counts = [], [], Counter()
    for key in keys:
        native = roster[key]
        ident = native['identity']
        missing = [arm for arm in ARMS if not (folder(roots[arm], ident, arm) / 'release_receipt.json').is_file()]
        if missing:
            pending.append(dict(case=key, missing_receipts=missing))
            continue
        row = compare(roots, native, source)
        rows.append(row)
        for pool, result in row['paired']['registered'].items():
            counts[ident['dataset'], ident['blind'], ident['noise'], pool, result] += 1
    report = dict(
        package_sha256=source['package_sha256'], selected=len(keys), completed=len(rows), pending=pending,
        evidence_roots={arm: str(path) for arm, path in roots.items()}, cases=rows,
        registered_by_dataset=[dict(dataset=d, hidden=b, noise=n, pool=p, outcome=o, count=v)
                               for (d, b, n, p, o), v in sorted(counts.items())],
        trace_scope=('First recorded differences by stream. Fitted points and handovers record first occurrences. '
                     'Whole-run identities for repeated fits and handovers are unavailable. The offer clock '
                     'uses the actual assembly-time offer and links its later fit through its scan ID. Counters cover scanned candidates '
                     'up to the first legal offer. Later native-path successes require separate provenance.'))
    if args.output:
        path = args.output.resolve()
        with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            tmp = Path(temporary.name)
        try:
            opener = gzip.open if path.suffix == '.gz' else open
            with opener(tmp, 'wt', encoding='utf8') as stream:
                json.dump(report, stream, separators=(',', ':'), allow_nan=False)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        print(f'{len(rows)}/{len(keys)} directly paired cases. Report: {path}')
    else:
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
