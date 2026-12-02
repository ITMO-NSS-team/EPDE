"""Score and independently verify one release arm against its compact native fixture."""

import argparse
from collections import Counter
from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys
from unittest.mock import patch

from audit_scan_trace import audit


HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
sys.path.insert(0, str(EXPERIMENTS / 'live_confirmation_2026-12-01'))

def load_module(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_scorer():
    global compact, prefix_data, score, verify, write
    historical = EXPERIMENTS / 'live_confirmation_2026-12-01'
    score = load_module('release_historical_score', historical / 'score.py')
    verify = load_module('release_historical_verify', historical / 'verify.py')
    with patch.dict(sys.modules, {'score': score, 'verify': verify}):
        serializer = load_module('release_historical_serializer', historical / 'score_ns.py')
        helpers = load_module('release_baseline_helpers', HERE / 'export_baseline.py')
    compact, prefix_data, write = helpers.compact, helpers.prefix_data, serializer.write


def canonical_front(case, pool):
    """Compare exact memberships, preserving distinct systems with tied vectors."""
    members = case['fronts'][pool]['members']
    return Counter(tuple((equation['slot'], score.json_hash({
        k: v for k, v in equation.items() if k not in ('point_id', 'first_point_call')
    })) for equation in case['system_records'][point]) for point in members)


def compare_prefix(native, archive, trace):
    initial = trace['initial']
    first = trace['attempts'][0] if trace['attempts'] else None
    baseline = native['first_epoch'].get('prefix')
    if baseline is None:
        return dict(initial=initial, first_offer_within_original_first_epoch=None)

    def match(calls, system_events):
        points = [point for point in baseline['points'] if point[-1] <= calls]
        last_label = max((label for row in points for label, _ in row[2]), default=0)
        handovers = [row for row in baseline['handovers'] if row[1] < system_events]
        expected = dict(points=points, labels=baseline['labels'][:last_label + 1], handovers=handovers)
        observed = prefix_data(archive, trace, calls, system_events)
        return {name: observed[name] == rows for name, rows in expected.items()}, handovers

    initial_match, native_initial_events = match(initial['calls'], initial['system_events'])
    init_candidates = {tuple(event[0]) for event in native_initial_events}
    first_within = first is not None and first['start_call'] <= native['first_epoch']['calls']
    first_match = (match(first['start_call'], first['start_system_events'])[0] if first_within else None)
    return dict(
        initial=initial, same_initial_archive_prefix=initial_match,
        all_release_initial_members_in_native_initial_handover_prefix=all(
            combo is None or tuple(combo) in init_candidates for combo in initial['population']),
        first_offer_within_original_first_epoch=first_within, same_before_first_offer=first_match,
    )


def compare_previous_pool_guard(native, archive, trace, scans):
    opportunity = scans['first_distinct_wrapper_offer']
    if opportunity is None:
        return dict(scope='no_distinct_wrapper_offer')
    identity = native['identity']
    old = (EXPERIMENTS / 'coupled_transfer_release_2026-12-02' / 'runs-final' / 'on'
           / ('hidden' if identity['blind'] else 'main') / identity['dataset']
           / str(identity['seed']) / f"noise{identity['noise']}")
    receipt_file = old / 'release_receipt.json'
    if not receipt_file.is_file():
        return dict(scope='no_verified_previous_policy_counterpart')
    receipt = verify.read(receipt_file)
    paths = old / verify.ARCHIVE, old / verify.EVENTS
    verify.check(all(verify.digest(path) == receipt['outputs'][path.name] for path in paths),
                 'Previous pool-guard receipt hash mismatch')
    old_archive, old_trace = map(verify.read, paths)
    _, calls, events = opportunity['clock']
    if calls > old_archive['calls'] or events > old_archive['system_events']:
        return dict(scope='previous_counterpart_does_not_reach_both_clocks')
    old_prefix = prefix_data(old_archive, old_trace, calls, events)
    actual = prefix_data(archive, trace, calls, events)
    return dict(
        scope='verified_previous_pool_guard', older_search_receipt_sha256=verify.digest(receipt_file),
        same_before_distinct_wrapper_offer={name: old_prefix[name] == rows for name, rows in actual.items()},
    )


def link_proposals(archive, trace, details):
    by_combo = {tuple(combo): i for i, combo in enumerate(archive['systems'])}
    pool_ids = {pool: set(details[pool]['front_ids']) for pool in ('active', 'cumulative')}
    tags = {tag: set(ids) for tag, ids in details['registry']['system_tags'].items()}
    fit_origin = archive['operator']['fit_origin']
    attempts = trace['attempts']
    clocks = archive['operator']['fit_elapsed']
    verify.check(len(fit_origin) == archive['calls'] == len(clocks), 'Incomplete logical fit trace')
    for entry in details['first_events']['equations'].values():
        first = entry['first_fit']
        call = first['calls'] - 1
        first['provenance'], first['elapsed_seconds'] = fit_origin[call], clocks[call]
    point_tags = {tag: set(ids) for tag, ids in details['registry']['equation_tags'].items()}
    totals = Counter()
    proofs = []
    for index, attempt in enumerate(attempts, start=1):
        provenance = attempt['provenance']
        source = provenance['source_slot']
        target = provenance['destination_slot']
        start, end = (attempt[key] for key in ('start_call', 'end_call'))
        verify.check(attempt['index'] == index and source != target and source in archive['variables']
                     and target in archive['variables'] and 0 <= start <= end <= archive['calls'],
                     'Invalid legal cross-slot offer')
        _, original_target, original_rhs, _ = next(
            row for row in provenance['source_system'] if row[0] == source
        )
        verify.check(sorted([provenance['target'], *provenance['rhs']])
                     == sorted([original_target, *(term for term, _ in original_rhs)]),
                     'Offered support adds or removes donor factors')
        for point, call in attempt['scored_points']:
            verify.check(start < call <= end and fit_origin[call - 1] == index
                         and archive['points'][point][5] <= call, 'Offer scoring call differs from source trace')
        by_stage = dict(
            scored_points=len(attempt['scored_points']), handovers=len(attempt['handovers']),
            placements=len(attempt['placement']),
            survived_generation=sum(row['survived_batch'] for row in attempt['placement']),
        )
        fits = {point for point, _ in attempt['scored_points']}
        handovers = {by_combo[tuple(combo)] for combo, _ in attempt['handovers']}
        fitted_tags = {tag: sorted(fits & candidates) for tag, candidates in point_tags.items() if fits & candidates}
        system_tags = {tag: sorted(handovers & candidates) for tag, candidates in tags.items()
                       if handovers & candidates}
        front_ids = {pool: sorted(handovers & ids) for pool, ids in pool_ids.items()}
        for placement in attempt['placement']:
            verify.check(by_combo[tuple(placement['system'])] in handovers,
                         'Placement lacks an exact handed system')
        exact = {record['event'] for record in attempt['fitted_handovers'] if
                 record['exact_orientation'] and record['other_slots_preserved']}
        verify.check([record['event'] for record in attempt['fitted_handovers']]
                     == [event for _, event in attempt['handovers']], 'Fit scope lacks a handed system')
        by_stage['exact_handover'] = len(exact)
        totals.update(by_stage)
        keep = bool(system_tags.get('registered') or any(front_ids.values()))
        if index == 1 or keep:
            proofs.append(dict(**attempt, front_ids=front_ids, fitted_tags=fitted_tags, system_tags=system_tags))
    return dict(offers=len(attempts), **totals, notable_attempts=proofs,
                counters=trace['work']['actual_cross_slot_counters'])


def compare(checkout, folder, native, package_hash):
    if native['identity']['dataset'] == 'lorenz':
        os.environ['EPDE_HISTORICAL_OPERATOR_DIR'] = str(HERE / 'lorenz_identity')
        os.environ['EPDE_HISTORICAL_SCORE_DATA'] = str(checkout / 'projects/pic/data')
    sys.path[:0] = [str(checkout), str(checkout / 'projects/pic'),
                    str(checkout / 'projects/pic/experiments/epoch_full_record_2026-11-23')]
    import epde
    from epoch_settings import live
    from compare import previous

    verify.check(Path(epde.__file__).resolve().parent == checkout / 'epde', 'Unexpected EPDE package while scoring')
    historical = checkout / 'projects/pic/experiments/live_operator_suite_2026-11-23'
    verify.check(Path(live.__file__).resolve().parent == Path(previous.__file__).resolve().parent == historical,
                 'Unexpected benchmark loader or registry module')
    read_once = cache(verify.read)
    with (patch.object(score, 'dependencies', return_value=(live, previous)),
          patch.object(score, 'write', write), patch.object(score, 'read', read_once),
          patch.object(verify, 'read', read_once)):
        result = score.score(folder)
        checked = verify.verify_case(folder, pilot=True)
    detail = read_once(folder / verify.EVIDENCE)
    archive = read_once(folder / verify.ARCHIVE)
    trace = read_once(folder / verify.EVENTS)
    verify.check(trace['prefix_sha256'] == score.json_hash(trace['checkpoints'][0]['population']),
                 'Release writer and historical scorer disagree on the byte-level prefix hash')
    identity = dict(native['identity'], arm='release')
    verify.check(checked['case'] == identity and archive['epochs_completed'] == native['work']['epochs'],
                 'Released runner changed case identities or registered epochs')
    verify.check(checked['full_record_hashes'] == native['observations']['hashes']
                 and archive['input_shape'] == native['observations']['shape']
                 and checked['fit_configuration_sha256'] == native['fit_configuration_sha256'],
                 'Release benchmark changed original observations or fit protocol')
    verify.check(trace['protocol']['release_package_sha256'] == package_hash,
                 'Release trace does not identify the registered source')
    proposals = link_proposals(archive, trace, detail)
    scans = audit(trace, detail['first_events'])
    if len(archive['variables']) == 1:
        verify.check(proposals['offers'] == 0, 'Cross-slot policy offered a scalar edit')
        verify.check(not scans['counts'], 'Cross-slot policy scanned a scalar edit')
    candidate = compact(archive, result, detail, checked)
    native['system_records'] = {int(k): v for k, v in native['system_records'].items()}
    same_fronts = {pool: canonical_front(native, pool) == canonical_front(candidate, pool)
                   for pool in ('active', 'cumulative')}
    treatment = trace['work']['cross_slot_reorientation']
    result = dict(
        candidate=candidate,
        same_first_epoch=checked['archived_prefix_sha256'] == native['first_epoch']['numerical_sha256'],
        same_exact_fronts=same_fronts, work=trace['work'], proposals=proposals, treatment=treatment,
        initial_comparison=compare_prefix(native, archive, trace),
        clocked_scan_verification=scans, previous_pool_guard=compare_previous_pool_guard(native, archive, trace, scans),
    )
    write(folder / 'paired.json.gz', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('fixture', type=Path)
    parser.add_argument('case_number', type=int)
    parser.add_argument('package_hash')
    args = parser.parse_args()
    sys.path[:0] = [str(EXPERIMENTS / directory)
                    for directory in ('frequency_grammar_2026-11-30', 'complementary_windows_2026-11-24')]
    from cpu_slot import cpu_slot
    from cpu_limit import cap_worker

    with cpu_slot():
        cap_worker()
        load_scorer()
        native = verify.read(args.fixture)['cases'][args.case_number]
        compare(args.checkout.resolve(), args.folder, native, args.package_hash)
