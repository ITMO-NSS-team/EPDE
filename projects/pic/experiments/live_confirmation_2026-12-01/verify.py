"""Independently audit sealed live archives, exact Pareto evidence, and paired prefixes."""

import argparse
from collections import Counter
import gzip
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np

ROOT = Path(__file__).resolve().parent
LIMIT = 10_000_000.
ARCHIVE = 'archive.json.gz'
EVENTS = 'handovers.json.gz'
SCORE = 'score.json'
EVIDENCE = 'score_evidence.json.gz'
RECEIPTS = ('run_receipt.json', 'scoring_receipt.json')
CASE_FIELDS = ('dataset', 'seed', 'noise', 'blind', 'arm')


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig') as stream:
        return json.load(stream)


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def hash_json(payload):
    return sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def publish(path, value):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    pending.replace(path)


def verified_seals():
    manifest_path = ROOT / 'manifest.json'
    manifest = read(manifest_path)
    manifest_hash = digest(manifest_path)
    check(digest(ROOT / 'protocol.md') == manifest['protocol_sha256'], 'Experimental protocol hash changed')
    packages = {'native': {'native_frozen.py': manifest['native_sha256']}}
    for label in ('enhanced', 'scoring', 'scoring_ns'):
        path = ROOT / f'{label}_seal.json'
        if path.exists():
            seal = read(path)
            check(seal['manifest_sha256'] == manifest_hash, f'The {label} package has a different manifest')
            packages[label] = seal['files']
    if 'scoring_ns' in packages:
        base = packages['scoring']
        ns = packages['scoring_ns']
        check(set(ns) - set(base) == {'score_ns.py'}
              and all(ns.get(path) == expected for path, expected in base.items()),
              'The Navier–Stokes scoring package differs beyond its serialization wrapper')
    for label, files in packages.items():
        check(all(digest(ROOT / path) == expected for path, expected in files.items()),
              f'The {label} package differs from its file seal')
    return manifest, packages


def receipts(folder, pilot, packages):
    actual = {name: digest(folder / name) for name in (ARCHIVE, EVENTS, SCORE, EVIDENCE)}
    if pilot:
        return actual, None
    run, scoring = [read(folder / name) for name in RECEIPTS]
    check(run['stage'] == 'search' and scoring['stage'] == 'score', 'Receipt stage is inconsistent')
    check(run['case'] == scoring['case'] and run['epochs'] == scoring['epochs'],
          'Search and scoring receipts disagree on the case')
    scorers = [packages['scoring']]
    if run['case']['dataset'] == 'ns' and 'scoring_ns' in packages:
        scorers.append(packages['scoring_ns'])
    check(run['program'] == packages[run['case']['arm']] and scoring['program'] in scorers,
          'A case receipt differs from the registered package')
    check(run['files'] == {k: actual[k] for k in (ARCHIVE, EVENTS)} and
          scoring['files'] == {k: actual[k] for k in (SCORE, EVIDENCE)}, 'A case file differs from its receipt')
    return actual, run


def integer_ids(items, limit, name):
    check(all(type(i) is int and 0 <= i < limit for i in items), f'{name} contains an invalid ID')
    check(len(set(items)) == len(items), f'{name} repeats an ID')
    return set(items)


def front_antichain(vectors):
    """Seek a strictly better member of each distinct vector, with exact ties preserved."""
    distinct = np.unique(vectors, axis=0)
    if len(distinct) <= 1:
        return
    if distinct.shape[1] == 2:
        # On an antichain, ascending WAPE implies strictly descending dyad.
        check(np.all(distinct[1:, 1] < distinct[:-1, 1]), 'A 2D Pareto member has a strict dominator')
        return
    order = np.argsort(distinct, axis=0, kind='stable')
    coordinates = np.take_along_axis(distinct, order, axis=0)
    for row in distinct:
        ends = [np.searchsorted(coordinates[:, k], value, side='right') for k, value in enumerate(row)]
        axis = int(np.argmin(ends))
        possible = distinct[order[:ends[axis], axis]]
        check(np.count_nonzero(np.all(possible <= row, axis=1)) == 1,
              'A reported Pareto member has a strict dominator')


def verify_pool(name, export, source_ids, combos, good, vectors, tags):
    limit = len(combos)
    front = integer_ids(export['front_ids'], limit, f'{name} front')
    ineligible = integer_ids(export['ineligible_ids'], limit, f'{name} ineligible')
    pairs = export['dominated_and_witness_ids']
    check(all(len(row) == 2 for row in pairs), f'{name} malformed witness records')
    excluded = integer_ids([row[0] for row in pairs], limit, f'{name} excluded')
    exclusions = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    source = set(source_ids)
    invalid = {i for i in source if not good[i]}
    eligible = source - invalid
    check(ineligible == invalid and export['sources'] == len(source) and export['eligible'] == len(eligible),
          f'{name} pool eligibility differs from the source observations')
    check(not front & excluded and front | excluded == eligible, f'{name} membership does not partition the pool')
    check(all(type(witness) is int and witness in front for _, witness in pairs),
          f'{name} witness is not a member of its front')
    selected = vectors[export['front_ids']]
    written = np.asarray(export['front_vectors'], dtype=float).reshape(selected.shape)
    check(np.array_equal(selected, written), f'{name} Pareto objective vector differs from the archive')
    worse, better = exclusions.T
    check(np.all(vectors[better] <= vectors[worse]) and np.all(np.any(vectors[better] < vectors[worse], axis=1)),
          f'{name} witness fails strict full-vector dominance')
    front_antichain(selected)
    for tag, ids in tags.items():
        listed = integer_ids(export['front_system_tags'][tag], limit, f'{name} {tag}')
        check(listed == ids & front, f'{name} {tag} front counts disagree over source IDs')
    check(set(export['front_system_tags']) == set(tags), f'{name} registered labels are incomplete')
    return dict(source=len(source), eligible=len(eligible), front=len(front), strict_witnesses=len(excluded))


def event_index(archive, trace, index, point_calls):
    records = [None] * len(index)
    last = (-1, 0, 0, 0.)
    for combo, event, call, after_epoch, elapsed, origin in trace['first_handovers']:
        row = index[tuple(combo)]
        check(records[row] is None, 'Duplicate first handover')
        check(event > last[0] and call >= last[1] and after_epoch >= last[2] and elapsed >= last[3],
              'First handover clock moved backwards')
        check(max(point_calls[p] for p in combo) <= call <= archive['calls'] and event < archive['system_events'],
              'Handover precedes a component fit or lies outside the archive')
        records[row] = dict(system_id=row, event=event, calls=call, after_epoch=after_epoch,
                            elapsed_seconds=elapsed, provenance=origin)
        last = event, call, after_epoch, elapsed
    check(all(record is not None for record in records), 'A source system lacks a recorded handover')
    return records


def check_tag_events(archive, trace, evidence, tags, good_points, good_systems, event_records):
    first_point_handover = {}
    for i in sorted(range(len(event_records)), key=lambda row: event_records[row]['event']):
        for point in archive['systems'][i]:
            first_point_handover.setdefault(point, event_records[i])
    events = evidence['first_events']
    for tag, ids in tags.items():
        earliest = min(ids, key=lambda i: event_records[i]['event'], default=None)
        expected = None if earliest is None else event_records[earliest]
        check(events['systems'][tag] == expected, f'First {tag} handover differs from the raw trace')
        if expected and type(expected['provenance']) is int:
            attempt = trace['attempts'][expected['provenance'] - 1]
            actual = [archive['systems'][earliest], expected['event']]
            check(attempt['index'] == expected['provenance'] and actual in attempt['handovers'],
                  f'The first {tag} mechanism handover has no trace link')
    for tag, ids in evidence['registry']['equation_tags'].items():
        set_ids = integer_ids(ids, len(good_points), f'{tag} fitted points')
        check(set_ids and all(good_points[i] for i in set_ids), f'{tag} contains an ineligible fit')
        point = min(set_ids, key=lambda i: archive['points'][i][5])
        expected = events['equations'][tag]
        call = archive['points'][point][5]
        check((expected['first_fit']['point_id'], expected['first_fit']['calls'], expected['first_fit']['work'])
              == (point, call, archive['operator']['full_cost'][call - 1]), f'First {tag} fit differs from archive')
        appeared = {i for i in set_ids if i in first_point_handover}
        check(appeared == set(expected['handed_over_point_ids']), f'{tag} handed-over points differ')
        first = expected['first_handover']
        if appeared:
            check(first and first['point_id'] in appeared, f'{tag} has no eligible first point handover')
            actual = first_point_handover[first['point_id']]
            check(first == dict(point_id=first['point_id'], **actual) and
                  actual['event'] == min(first_point_handover[i]['event'] for i in appeared),
                  f'First {tag} component handover differs from the raw trace')
        else:
            check(first is None, f'{tag} has a first handover without a matching component')
    check(all(all(good_systems[i] for i in ids) for ids in tags.values()),
          'A registered system is ineligible')


def archived_prefix(archive, trace):
    cp = trace['checkpoints'][0]
    usable = [r for r in archive['points'] if r[5] <= cp['calls']]
    max_label = max((di for row in usable for di, _ in row[2]), default=0)
    hand = [row[:4] + [row[5]] for row in trace['first_handovers'] if row[1] < cp['system_events']]
    return hash_json(dict(labels=archive['labels'][:1 + max_label], points=usable, handovers=hand,
                          population=cp['population'], calls=cp['calls'], system_events=cp['system_events']))


def check_continuity(continuity, hashes, score, tags):
    check(continuity['full_record_hashes'] == hashes and
          continuity['external_continuity_accepted'] == score['external_continuity_accepted'],
          'External continuity proof refers to different observations')
    by_pair = {}
    for cell in continuity['cells']:
        pair = cell['x_field'], cell['y_field']
        key = cell['width'], cell['quarter']
        rows = by_pair.setdefault(pair, {})
        check(key not in rows, 'Continuity proof repeats a spatial scale and time quarter')
        check(cell['compatible'] == (cell['residual'] <= cell['bound']), 'Continuity cell compatibility differs')
        check(cell['resolved'] == (cell['activity'] > cell['roundoff']
                                   and cell['residual'] + cell['bound'] <= .05 * cell['activity']),
              'Continuity cell resolution differs')
        rows[key] = cell
    eligible_pairs = []
    expected_cells = {(scale, quarter) for scale in (4, 8, 16) for quarter in range(1, 5)}
    for pair, rows in by_pair.items():
        check(set(rows) == expected_cells, 'Continuity proof lacks a spatial scale or time quarter')
        if all(row['compatible'] for row in rows.values()) and all(
            any(rows[scale, q]['resolved'] for scale in (4, 8, 16)) for q in range(1, 5)
        ):
            eligible_pairs.append(list(pair))
    check(len(by_pair) == 6 and eligible_pairs == continuity['admissible_axis_pairs'],
          'External continuity proof decision disagrees with component cells')
    enabled = eligible_pairs == [['u', 'v']]
    check(enabled == score['external_continuity_accepted'], 'External continuity acceptance differs from gate')
    check(tags['ns_external_xyp'] <= tags['ns_external_xy'] <= tags['ns_xy'] and
          tags['ns_external_xyp'] <= tags['ns_xyp'] and
          tags['registered'] == tags['ns_internal'] | tags['ns_external_xy'],
          'Internal and external NS endpoint coverage disagrees')
    check(enabled or not tags['ns_external_xy'], 'External NS credit used without measured continuity')


def verify_case(folder, *, pilot=False, packages=None):
    hashes, receipt = receipts(folder, pilot, packages)
    score = read(folder / SCORE)
    evidence = read(folder / EVIDENCE)
    archive = read(folder / ARCHIVE)
    trace = read(folder / EVENTS)
    for record in (score, evidence):
        check(record['archive_sha256'] == hashes[ARCHIVE] and record['handovers_sha256'] == hashes[EVENTS],
              'Score does not reference its source archive and handovers')
    check(score['score_evidence_sha256'] == hashes[EVIDENCE], 'Summary does not reference its detailed score')
    if receipt:
        check(score['run_receipt_sha256'] == evidence['run_receipt_sha256'] == digest(folder / RECEIPTS[0]),
              'Score does not reference its search receipt')
        check(score['scorer_sha256'] == packages['scoring']['score.py'], 'Score came from an unregistered program')
        runner = 'native_frozen.py' if receipt['case']['arm'] == 'native' else 'worker.py'
        check(trace['protocol']['worker_sha256'] == receipt['program'][runner],
              'Archive worker differs from the sealed source')
    case = dict(dataset=archive['system'], seed=archive['seed'], noise=archive['noise_percent'],
                blind=trace['protocol'].get('supplied_column_removed',
                                            trace['protocol'].get('blind_requested', trace['protocol']['blind'])),
                arm=archive['arm'])
    check(case == dict(dataset=score['dataset'], seed=score['seed'], noise=score['noise_percent'],
                       blind=score['blind'], arm=score['arm']), 'Score case differs from the source')
    check((trace['dataset'], trace['seed'], trace['noise_percent'], trace['arm']) ==
          (case['dataset'], case['seed'], case['noise'], case['arm']), 'Handover trace case differs from the source')
    check(not receipt or receipt['case'] == case and receipt['epochs'] == archive['epochs_completed'],
          'Case identity or epoch budget differs from the sealed search receipt')
    if case['blind']:
        check(case['dataset'] == 'kdv_cossin' and
              all(token != 'cos(t)sin(x)' for label in archive['labels'] for token, _ in label),
              'Blind grammar used the supplied forcing column')
    check((archive['epochs_completed'], archive['calls'], archive['seconds']) ==
          (score['epochs'], score['calls'], score['seconds']), 'Score clock differs from the source archive')
    check(archive['train_hashes'] == score['full_record_hashes'] == evidence['full_record_hashes'] and
          trace['protocol']['scope'] == evidence['scope'] == 'full_trajectory', 'Full observations disagree')
    config = dict(dataset=case['dataset'], arm=case['arm'], settings=archive['settings'], plan=archive['plan'],
                  loader_options=archive['loader_options'], protocol=trace['protocol'])
    check(evidence['configuration'] == config and
          evidence['configuration_sha256'] == score['configuration_sha256'] == hash_json(config),
          'Score configuration hash disagrees with the archive and protocol')
    prefix = archived_prefix(archive, trace)
    check(prefix == score['midpoint_record_prefix_sha256'] == evidence['midpoint_record_prefix_sha256']
          and score['midpoint_prefix_sha256'] == score['prefix_sha256'] == trace['prefix_sha256'],
          'First-epoch prefix differs from the source checkpoint')
    points = archive['points']
    slots = archive['variables']
    combos = archive['systems']
    index = {tuple(combo): i for i, combo in enumerate(combos)}
    check(len(index) == len(combos), 'Source archive system IDs repeat')
    check(all(len(combo) == len(slots) and all(type(p) is int and 0 <= p < len(points) for p in combo)
              and [points[p][0] for p in combo] == slots for combo in combos), 'Invalid equation slot mapping')
    check(evidence['objective_names'] == [f'{m}_{v}' for v in slots for m in ('wape', 'dyad')],
          'Export changed the full objective vector')
    point_scores = np.asarray([p[3:5] for p in points], dtype=float).reshape(-1, 2)
    finite_weights = np.fromiter((all(np.isfinite(w) for _, w in p[2]) for p in points), dtype=bool)
    good_points = np.isfinite(point_scores).all(axis=1) & (point_scores < LIMIT).all(axis=1) & finite_weights
    matrix = np.asarray(combos, dtype=np.int64).reshape(-1, len(slots))
    good_systems = good_points[matrix].all(axis=1)
    vectors = point_scores[matrix].reshape(len(combos), 2 * len(slots))
    check(evidence['eligible_points'] == int(good_points.sum()) and evidence['eligible_points_wape_over_one'] ==
          int(np.sum(good_points & (point_scores[:, 0] > 1.))), 'Point eligibility totals disagree')
    records = event_index(archive, trace, index, [p[5] for p in points])
    checkpoints = trace['checkpoints']
    check(len(checkpoints) == archive['epochs_completed'] == len(evidence['checkpoints']),
          'Incomplete population checkpoint series')
    for checkpoint, written in zip(checkpoints, evidence['checkpoints'], strict=True):
        mapped = [None if combo is None else index[tuple(combo)] for combo in checkpoint['population']]
        check(written == dict(checkpoint, population=mapped), 'Exported population differs from the optimizer')
        check(all(i is None or records[i]['event'] < checkpoint['system_events'] for i in mapped),
              'An active population member is recorded before its first handover')
    terminal = evidence['checkpoints'][-1]
    check(terminal['calls'] == archive['calls'] and terminal['system_events'] == archive['system_events'],
          'Terminal snapshot clock does not cover the source run')
    check(evidence['terminal_optimizer_reported_ids'] == [index[tuple(c)] for c in archive['native_front']],
          'The raw optimizer report changed during export')
    tags = {tag: integer_ids(ids, len(combos), f'{tag} history')
            for tag, ids in evidence['registry']['system_tags'].items()}
    sources = dict(cumulative=range(len(combos)), active=[i for i in terminal['population'] if i is not None])
    pools = {pool: verify_pool(pool, evidence[pool], ids, combos, good_systems, vectors, tags)
             for pool, ids in sources.items()}
    check_tag_events(archive, trace, evidence, tags, good_points, good_systems, records)
    for key, ids in tags.items():
        counts = dict(history=len(ids), cumulative=len(evidence['cumulative']['front_system_tags'][key]),
                      active=len(evidence['active']['front_system_tags'][key]))
        check(score['coverage_counts'][key] == counts and
              score['coverage_flags'][key] == {pool: bool(value) for pool, value in counts.items()},
              f'Top-level {key} summary differs from verified IDs')
    for pool, tag in (('history', 'registered'), ('history', 'literal'), ('history', 'template'),
                      ('active', 'registered'), ('cumulative', 'registered')):
        check(score[f'{pool}_{tag}'] == score['coverage_flags'][tag][pool], 'Primary score flag is inconsistent')
    continuity = evidence['continuity']
    check((case['dataset'] == 'ns') == (continuity is not None), 'Unexpected continuity proof')
    if continuity is not None:
        check_continuity(continuity, archive['train_hashes'], score, tags)
    if case['dataset'] == 'kdv_cossin':
        calibrated = tags['forcing_analytic_calibrated']
        supplied = tags['forcing_supplied']
        check(calibrated <= tags['forcing_analytic_template'] and
              tags['registered'] == tags['forcing_union'] == calibrated | supplied,
              'Analytic versus supplied forcing coverage is inconsistent')
        check(tags['literal'] == (calibrated if case['blind'] else supplied),
              'Literal coverage does not reflect forcing grammar')
        check(not case['blind'] or not supplied, 'Blind archive credited the supplied forcing column')
    fit_configuration = {key: archive[key] for key in ('plan', 'settings', 'input_shape', 'loader_options')}
    return dict(
        case=case, inputs=hashes, epochs=score['epochs'], calls=score['calls'],
        full_record_hashes=score['full_record_hashes'], prefix_sha256=trace['prefix_sha256'],
        archived_prefix_sha256=prefix, first_epoch_calls=checkpoints[0]['calls'],
        fit_configuration_sha256=hash_json(fit_configuration), pools=pools,
    )


def verify_pair(native, enhanced):
    keys = CASE_FIELDS[:-1]
    check(native['case']['arm'] == 'native' and enhanced['case']['arm'] == 'enhanced' and
          all(native['case'][key] == enhanced['case'][key] for key in keys),
          'Pair does not compare native and enhanced arms of the same registered case')
    fields = ('full_record_hashes', 'prefix_sha256', 'archived_prefix_sha256', 'first_epoch_calls',
              'fit_configuration_sha256', 'epochs')
    check(all(native[key] == enhanced[key] for key in fields), 'Paired observations, plan, or first epoch differ')
    return dict(case={key: native['case'][key] for key in keys}, native=native, enhanced=enhanced)


def folder_for(case):
    grammar = 'blind' if case['blind'] else 'main'
    return ROOT / 'runs' / grammar / case['dataset'] / str(case['seed']) / f"noise{case['noise']}" / case['arm']


def verify_campaign(ready_only):
    manifest, packages = verified_seals()
    identities = {tuple(case[key] for key in CASE_FIELDS) for case in manifest['cases']}
    check(len(identities) == len(manifest['cases']), 'Registered roster contains duplicates')
    pairs = []
    pending = []
    verifier = digest(Path(__file__))
    destination = ROOT / ('verification_progress.json' if ready_only else 'verification.json')
    previous = read(destination) if ready_only and destination.exists() else {}
    cache = {tuple(pair['case'][key] for key in CASE_FIELDS[:-1]): pair for pair in previous.get('pairs', [])}
    if previous.get('verifier_sha256') != verifier:
        cache.clear()
    for case in manifest['cases']:
        if case['arm'] != 'native':
            continue
        key = tuple(case[key] for key in CASE_FIELDS[:-1])
        check((*key, 'enhanced') in identities, 'Registered case has no enhanced partner')
        native_folder, enhanced_folder = folder_for(case), folder_for(dict(case, arm='enhanced'))
        paths = [native_folder / RECEIPTS[1], enhanced_folder / RECEIPTS[1]]
        if not all(path.is_file() for path in paths):
            pending.append(dict(zip(CASE_FIELDS[:-1], key, strict=True)))
            continue
        receipt_hashes = [digest(path) for path in paths]
        cached = cache.get(key)
        if cached and cached['scoring_receipt_sha256'] == receipt_hashes:
            pairs.append(cached)
            continue
        native = verify_case(native_folder, packages=packages)
        enhanced = verify_case(enhanced_folder, packages=packages)
        check(native['case'] == case and enhanced['case'] == dict(case, arm='enhanced'),
              'Case receipt disagrees with its registered roster entry')
        pair = verify_pair(native, enhanced)
        pair['scoring_receipt_sha256'] = receipt_hashes
        pairs.append(pair)
    counts = Counter()
    for pair in pairs:
        for arm in ('native', 'enhanced'):
            for pool in pair[arm]['pools'].values():
                counts.update(pool)
    result = dict(
        verifier_sha256=verifier, manifest_sha256=digest(ROOT / 'manifest.json'),
        verified_pairs=len(pairs), expected_pairs=len(identities) // 2, pending=pending, counts=dict(counts),
        pairs=pairs,
    )
    if not ready_only:
        check(not pending, f'{len(pending)} registered pairs lack a completed score')
    publish(destination, result)
    return {k: value for k, value in result.items() if k not in ('pairs', 'pending')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    case = commands.add_parser('case')
    case.add_argument('directory', type=Path)
    pair = commands.add_parser('pair')
    pair.add_argument('native', type=Path)
    pair.add_argument('enhanced', type=Path)
    for command in (case, pair):
        command.add_argument('--pilot', action='store_true', help='Audit unregistered smoke outputs without receipts')
    campaign = commands.add_parser('campaign')
    campaign.add_argument('--ready-only', action='store_true', help='Verify available sealed pairs and allow pending cases')
    args = parser.parse_args()
    if args.command == 'campaign':
        result = verify_campaign(args.ready_only)
    else:
        packages = None if args.pilot else verified_seals()[1]
        if args.command == 'case':
            result = verify_case(args.directory, pilot=args.pilot, packages=packages)
        else:
            native = verify_case(args.native, pilot=args.pilot, packages=packages)
            enhanced = verify_case(args.enhanced, pilot=args.pilot, packages=packages)
            result = verify_pair(native, enhanced)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
