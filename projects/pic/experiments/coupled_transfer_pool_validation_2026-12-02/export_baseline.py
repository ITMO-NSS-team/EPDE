"""Export the sealed native comparison inputs without publishing optimizer histories."""

import argparse
from collections import Counter
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
LIVE = HERE.parent / 'live_confirmation_2026-12-01'
sys.path.insert(0, str(LIVE))

import score
import verify


def equations(archive, combo):
    for point_id in combo:
        slot, target, weights, wape, dyad, call = archive['points'][point_id]
        yield dict(
            point_id=point_id, slot=slot, target=archive['labels'][target], first_point_call=call,
            coefficients=[(archive['labels'][term], value) for term, value in weights],
            objectives=[wape, dyad],
        )


def prefix_data(archive, trace, calls, system_events):
    points = [row for row in archive['points'] if row[5] <= calls]
    last_label = max((label for row in points for label, _ in row[2]), default=0)
    handovers = [[combo, event, call, epoch, origin]
                 for combo, event, call, epoch, _, origin in trace['first_handovers']
                 if event < system_events]
    return dict(labels=archive['labels'][:last_label + 1], points=points, handovers=handovers)


def compact(archive, result, details, verified):
    memberships = {}
    retained_ids = set()
    for pool in ('active', 'cumulative'):
        recorded = details[pool]
        members = recorded['front_ids']
        vectors = recorded['front_vectors']
        verify.check(len(members) == verified['pools'][pool]['front'] == len(vectors),
                     'Complete front membership differs from the verified count')
        verify.check(len(set(members)) == len(members), 'A front repeats a system ID')
        memberships[pool] = dict(
            members=members, vectors=vectors, memberships=recorded['front_system_tags'],
            source_count=recorded['sources'], eligible_count=recorded['eligible'],
        )
        retained_ids.update(members)
    first = details['first_events']
    first_fits = sorted({entry['first_fit']['point_id'] for entry in first['equations'].values()})
    first_systems = {event['system_id'] for event in first['systems'].values() if event is not None}
    first_systems.update(entry['first_handover']['system_id'] for entry in first['equations'].values()
                         if entry['first_handover'] is not None)
    recorded_ids = retained_ids | first_systems | set(details['terminal_optimizer_reported_ids'])
    systems = {system_id: list(equations(archive, archive['systems'][system_id]))
               for system_id in sorted(recorded_ids)}
    for pool in memberships.values():
        for system_id, vector in zip(pool['members'], pool['vectors'], strict=True):
            actual = [value for equation in systems[system_id] for value in equation['objectives']]
            verify.check(actual == vector, 'Front vector differs from its archived equations')
    return dict(
        identity=verified['case'], hashes=verified['inputs'],
        observations=dict(hashes=result['full_record_hashes'], shape=archive['input_shape'],
                          loader_options=archive['loader_options']),
        fit_configuration_sha256=verified['fit_configuration_sha256'], settings=archive['settings'],
        plan=archive['plan'], objective_names=details['objective_names'],
        first_epoch=dict(calls=verified['first_epoch_calls'],
                         numerical_sha256=verified['archived_prefix_sha256']),
        work=dict(epochs=result['epochs'], elapsed_seconds=result['seconds'], calls=result['calls'],
                  **result['costs']),
        coverage=result['coverage_flags'], coverage_counts=result['coverage_counts'],
        fitted_equation_counts=result['fitted_equation_counts'],
        handed_equation_counts=result['handed_equation_counts'],
        first_events=first, first_fit_records=list(equations(archive, first_fits)),
        continuity=details['continuity'],
        terminal_optimizer_reported_ids=details['terminal_optimizer_reported_ids'],
        fronts=memberships, system_records=systems,
    )


def export(destination):
    manifest, packages = verify.verified_seals()
    verification_path = LIVE / 'verification.json'
    baseline = verify.read(verification_path)
    manifest_hash = verify.digest(LIVE / 'manifest.json')
    verify.check(manifest_hash == baseline['manifest_sha256'], 'Baseline verification uses a different roster')
    cases = [case for case in manifest['cases'] if case['arm'] == 'native']
    verify.check(baseline['verified_pairs'] == len(cases) == 96 and not baseline['pending'],
                 'Expected all 96 native pairs to be verified')
    verify.check(sum(case['blind'] for case in cases) == 6, 'Expected six hidden-column cases')
    entries = []
    for case, pair in zip(cases, baseline['pairs'], strict=True):
        verified = pair['native']
        verify.check(case == verified['case'], 'Verified native roster differs from the registered order')
        folder = verify.folder_for(case)
        actual, _ = verify.receipts(folder, pilot=False, packages=packages)
        verify.check(actual == verified['inputs'], 'Baseline receipts differ from the archived verification')
        archive, result, details = (verify.read(folder / file) for file in
                                    (verify.ARCHIVE, verify.SCORE, verify.EVIDENCE))
        entry = compact(archive, result, details, verified)
        if len(archive['variables']) > 1:
            trace = verify.read(folder / verify.EVENTS)
            boundary = trace['checkpoints'][0]
            entry['first_epoch']['prefix'] = prefix_data(archive, trace, boundary['calls'], boundary['system_events'])
        entries.append(entry)
    scope_counts = Counter('hidden_kdv' if case['blind'] else 'main' for case in cases)
    destination.parent.mkdir(parents=True, exist_ok=True)
    score.write(destination, dict(
        schema=1, scope='full_trajectory', native_manifest_sha256=manifest_hash,
        archived_verification_sha256=verify.digest(verification_path),
        scope_counts=dict(scope_counts), cases=entries,
    ))
    return len(entries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    print(f'Exported {export(args.destination)} verified native cases to {args.destination}.')
