"""Compute and verify the full native/on and off/on union fronts for active and cumulative pools.

From this directory, `python compare_union_fronts.py --verify` checks union-pareto-evidence.zip
against verified-panel.zip. To regenerate the fronts and work table on a different machine,
extract lorenz-scorer-inputs.json from the companion and pass it with --scorer-receipt.
The original publication uses --lorenz-registration to rehash the eleven pre-registered inputs.
"""

import argparse
import csv
from datetime import datetime, timezone
import gzip
from hashlib import file_digest
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from zipfile import ZipFile, ZIP_DEFLATED


HERE = Path(__file__).resolve().parent
PACKAGE = '015f8d990969683fee3c0afd24a75586aa6ef7a9d24573dec5acbb86897b0f0b'
COMMIT = 'f2382e4e9cde2fa807bc0a0789285b9a6c7f7246'
POOLS = ('active', 'cumulative')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def encode(value):
    return (json.dumps(value, allow_nan=False, separators=(',', ':')) + '\n').encode()


def read_lines(bundle, name):
    with bundle.open(name) as stream:
        for line in stream:
            yield json.loads(line)


def key_for(case):
    ident = case['identity']
    return '{dataset}:{seed}:{noise}'.format(**ident) + (':blind' if ident['blind'] else '')


def load_source(source):
    import export_panel
    export_panel.verify(source, COMMIT, PACKAGE)
    with ZipFile(source) as z:
        manifest = json.loads(z.read('manifest.json'))
        check((manifest['format'], manifest['verified_cases'], manifest['direct_pairs']) == (2, 115, 19),
              'The analysis requires the final verified 96+19 format-2 bundle')
        with z.open('native_baseline.json.gz') as raw, gzip.open(raw, 'rt', encoding='utf8') as stream:
            native = json.load(stream)['cases']
        cases = {key_for(c): {'native': compact(c)} for c in native}
        del native
        for row in read_lines(z, 'release-candidates.jsonl'):
            case = compact(row['candidate'])
            case['actual_work'] = row['work']
            cases[row['key']][row['arm']] = case
    check(len(cases) == 96 and all('on' in c for c in cases.values()) and
          sum('off' in c for c in cases.values()) == 19, 'Incomplete comparison roster')
    return cases


def compact(c):
    return dict(identity=c['identity'], objective_names=c['objective_names'], work=c['work'],
                fronts={pool: {k: c['fronts'][pool][k] for k in ('members', 'vectors')} for pool in POOLS})


def contexts(cases):
    for key, case in cases.items():
        for baseline in ('native', 'off'):
            if baseline not in case:
                continue
            left, right = case[baseline], case['on']
            names = left['objective_names']
            check(names == right['objective_names'], 'Paired objective order differs')
            for pool in POOLS:
                yield key, baseline, pool, names, {a: case[a]['fronts'][pool] for a in (baseline, 'on')}


def inputs(fronts, dimensions):
    import numpy as np
    ids, vectors = [], []
    for arm, front in fronts.items():
        check(len(front['members']) == len(set(front['members'])) == len(front['vectors']), 'Invalid input front')
        for member, vector in zip(front['members'], front['vectors'], strict=True):
            check(len(vector) == dimensions and all(
                type(x) is float or (type(x) is int and int(float(x)) == x) for x in vector), 'Invalid vector')
            ids.append((arm, member))
            vectors.append(vector)
    matrix = np.asarray(vectors, dtype=float).reshape(len(vectors), dimensions)
    check(np.isfinite(matrix).all(), 'Nonfinite front vector')
    return ids, matrix


def dominance_witnesses(matrix, candidates):
    """Return one strict minimization witness per vector, using bounded comparison blocks."""
    import numpy as np
    witnesses = np.full(len(matrix), -1, dtype=int)
    if not len(candidates):
        return witnesses
    comparators = matrix[candidates]
    for start in range(0, len(matrix), 64):
        targets = matrix[start:start + 64]
        weak = np.ones((len(candidates), len(targets)), dtype=bool)
        strict = np.zeros_like(weak)
        for j in range(matrix.shape[1]):
            values = comparators[:, j, None]
            weak &= values <= targets[:, j]
            strict |= values < targets[:, j]
        dominates = weak & strict
        hit = dominates.any(axis=0)
        witnesses[start + np.flatnonzero(hit)] = candidates[dominates[:, hit].argmax(axis=0)]
    return witnesses


def relation(fronts, survivors):
    # Each source arm is already a verified nondominated front. An excluded member
    # has a strict witness in the opposite arm. A retained one can be covered only by a tie.
    arms = list(fronts)
    vector_sets = {a: set(map(tuple, f['vectors'])) for a, f in fronts.items()}
    covered = {}
    for target, other in (arms, arms[::-1]):
        covered[other] = all((target, member) not in survivors or tuple(vector) in vector_sets[other]
                             for member, vector in zip(fronts[target]['members'], fronts[target]['vectors'], strict=True))
    return covered


def make_front(key, baseline, pool, names, fronts):
    import numpy as np
    ids, matrix = inputs(fronts, len(names))
    eliminated = dominance_witnesses(matrix, np.arange(len(ids)))
    survivor_indices = np.flatnonzero(eliminated < 0)
    # Excluded members link to a surviving, arm-qualified witness in the exported set.
    witnesses = dominance_witnesses(matrix, survivor_indices)
    check(np.array_equal(eliminated < 0, witnesses < 0), 'Final-front witness missing')
    members = [ids[i] for i in survivor_indices]
    return dict(key=key, comparator=baseline, intervention='on', pool=pool, objective_names=names,
                members=members, exclusions=[[ids[i], ids[w]] for i, w in enumerate(witnesses) if w >= 0],
                weakly_covers_other_arm=relation(fronts, set(members)))


def verify_front(row, key, baseline, pool, names, fronts):
    """Check the mathematical certificate directly, without the blockwise construction."""
    import numpy as np
    check((row['key'], row['comparator'], row['intervention'], row['pool'], row['objective_names'])
          == (key, baseline, 'on', pool, names), 'Mismatched union comparison')
    ids, matrix = inputs(fronts, len(names))
    coordinates = dict(zip(ids, matrix, strict=True))
    members = list(map(tuple, row['members']))
    retained = set(members)
    excluded = [tuple(member) for member, _ in row['exclusions']]
    check(len(retained) + len(excluded) == len(ids) and len(members) == len(retained)
          and not retained.intersection(excluded) and retained | set(excluded) == set(ids), 'Invalid union partition')
    for member, witness in row['exclusions']:
        victim, proof = tuple(member), tuple(witness)
        check(proof in retained and proof[0] != victim[0], 'Witness must survive in the opposite arm')
        pairs = list(zip(coordinates[proof], coordinates[victim], strict=True))
        check(all(a <= b for a, b in pairs) and any(a < b for a, b in pairs), 'Invalid strict-dominance witness')
    # Compare each surviving vector against the opposite source front directly.
    # Its own arm was independently verified in the hash-bound source ZIP.
    for arm, other in ((baseline, 'on'), ('on', baseline)):
        rivals = np.asarray(fronts[other]['vectors'], dtype=float).reshape(-1, len(names))
        survivor_vectors = {tuple(coordinates[member]) for member in members if member[0] == arm}
        covered = True
        for vector in survivor_vectors:
            weak = np.all(rivals <= vector, axis=1)
            strict = np.any(rivals < vector, axis=1)
            check(not np.any(weak & strict), 'A purported survivor has a strict dominator')
            if not weak.any():
                covered = False
        check(row['weakly_covers_other_arm'][other] == covered, 'Incorrect full-set weak coverage')


def paired_work(cases):
    records = []
    for key, arms in cases.items():
        if 'off' not in arms or len(arms['on']['objective_names']) == 2:
            continue
        ident = arms['on']['identity']
        out = dict(key=key, dataset=ident['dataset'], seed=ident['seed'], noise_percent=ident['noise'],
                   historical_wall_seconds_descriptive=arms['native']['work']['elapsed_seconds'])
        metrics = {}
        for arm in ('off', 'on'):
            logical, actual = arms[arm]['work'], arms[arm]['actual_work']
            metrics[arm] = dict(logical_scored_calls=logical['calls'], coefficient_solves=actual['coefficient_solves'],
                                coefficient_refits=actual['coefficient_refits'], joint_coefficient_solves=actual['joint_coefficient_solves'],
                                dyad_and_survival_solves=actual['instability_solves'],
                                frequency_profile_solves=logical['historical_profile_extra_fits'] +
                                sum(v['profile_solves'] for v in logical['intervention'].values()),
                                process_cpu_seconds=actual['process_cpu_seconds'])
        for k in metrics['on']:
            out[k + '_off'], out[k + '_on'] = metrics['off'][k], metrics['on'][k]
            out[k + '_on_minus_off'] = metrics['on'][k] - metrics['off'][k]
        records.append(out)
    check(len(records) == 18, 'Expected 18 multiple-slot paired work rows')
    stream = io.StringIO(newline='')
    csvout = csv.DictWriter(stream, list(records[0]))
    csvout.writeheader()
    csvout.writerows(records)
    return stream.getvalue().encode()


def scorer_receipt(registration):
    raw = json.loads(registration.read_text(encoding='utf8'))
    rows = []
    for item in raw['sources']:
        path = Path(item['path'])
        try:
            verified = path.stat().st_size == item['bytes'] and digest(path) == item['sha256']
        except OSError:
            verified = False
        check(verified, f'Scorer input could not be verified: {path.name}')
        rows.append(dict(filename=path.name, sha256=item['sha256'], bytes=item['bytes']))
    check(len(rows) == len({row['filename'] for row in rows}) == 11, 'Unexpected Lorenz input roster')
    return dict(registered_utc=raw['registered_utc'], verified_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                registration_sha256=digest(registration), sources=rows)


def verify_output(output, source_hash, cases):
    from itertools import zip_longest
    with ZipFile(output) as saved:
        receipt = json.loads(saved.read('manifest.json'))
        check(receipt['source_bundle_sha256'] == source_hash and receipt['release_commit'] == COMMIT
              and receipt['package_sha256'] == PACKAGE and receipt['format'] == 1, 'Companion source mismatch')
        expected = {'union-fronts.jsonl', 'paired-coupled-work.csv', 'lorenz-scorer-inputs.json'}
        check(set(saved.namelist()) == expected | {'manifest.json'} and len(saved.namelist()) == len(expected) + 1
              and set(receipt['data_sha256']) == expected, 'Invalid companion member list')
        for name, sha in receipt['data_sha256'].items():
            with saved.open(name) as stream:
                check(file_digest(stream, 'sha256').hexdigest() == sha, f'Invalid checksum for {name}')
        count = 0
        for context, row in zip_longest(contexts(cases), read_lines(saved, 'union-fronts.jsonl')):
            check(context is not None and row is not None, 'Missing or extra comparison')
            verify_front(row, *context)
            count += 1
        check(count == receipt['union_fronts'] == 230, 'Expected 230 paired union fronts')
        check(paired_work(cases) == saved.read('paired-coupled-work.csv'), 'Work differs from the parent evidence')
        lorenz = json.loads(saved.read('lorenz-scorer-inputs.json'))
        check(datetime.fromisoformat(lorenz['registered_utc']) <= datetime.fromisoformat(lorenz['verified_utc']),
              'Lorenz inputs rechecked before registration')
        check(len(lorenz['sources']) == len({v['filename'] for v in lorenz['sources']}) == 11
              and all(set(v) == {'filename', 'sha256', 'bytes'} and '/' not in v['filename']
                      and '\\' not in v['filename'] and len(v['sha256']) == 64 and v['bytes'] > 0
                      for v in lorenz['sources']), 'Invalid portable scorer input receipt')
    return count


def build(source, output, registration, scorer_file=None):
    from hashlib import sha256
    check(source.resolve() != output.resolve(), 'Choose a separate companion ZIP')
    source_hash = digest(source)
    cases = load_source(source)
    hashes = {}
    with NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        with ZipFile(staged, 'w', compression=ZIP_DEFLATED, compresslevel=1) as out:
            checksum = sha256()
            count = 0
            with out.open('union-fronts.jsonl', 'w', force_zip64=True) as stream:
                for context in contexts(cases):
                    payload = encode(make_front(*context))
                    stream.write(payload)
                    checksum.update(payload)
                    count += 1
            hashes['union-fronts.jsonl'] = checksum.hexdigest()
            scorer = scorer_receipt(registration) if scorer_file is None else json.loads(scorer_file.read_text(encoding='utf8'))
            for name, payload in (('paired-coupled-work.csv', paired_work(cases)),
                                  ('lorenz-scorer-inputs.json', encode(scorer))):
                out.writestr(name, payload)
                hashes[name] = sha256(payload).hexdigest()
            out.writestr('manifest.json', encode(dict(format=1, release_commit=COMMIT, package_sha256=PACKAGE,
                source_bundle_sha256=source_hash, source_filename=source.name, union_fronts=count, data_sha256=hashes,
                scope='Each matched case, measurement condition and pool separately; native/on or off/on.',
                members='[arm, system_id] indexes the original front in the source bundle. Equal vectors retain every ID.',
                exclusions='Each excluded [arm, ID] points to a retained [arm, ID] weakly better on all coordinates and strictly better on at least one.',
                weakly_covers_other_arm='For the named arm, every vector of the other arm has an equal or componentwise-better vector in this arm. Both flags true means equality in objective space for these verified fronts.',
                work='18 multiple-slot paired cases. On-minus-off differences use the same seed and measurement. Historical wall times are descriptive. Profile and coefficient counters describe distinct instrumented paths.')))
        count = verify_output(staged, source_hash, cases)
        check(source_hash == digest(source), 'Source bundle changed during comparison')
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)
    return count


def self_test():
    from copy import deepcopy
    # Use a literal all-pairs oracle on deliberately small, two-, four- and six-coordinate cases.
    for dimensions in (2, 4, 6):
        zeros = [0] * (dimensions - 2)
        left = [[0, *zeros, 4], [2, *zeros, 2], [2, *zeros, 2], [4, *zeros, 0]]
        right = [[0, *zeros, 3], [2, *zeros, 2], [3, *zeros, 1], [5, *zeros, -1]]
        for a, b in ((left, right), (right, left), (left, left), (left, []), ([], []),
                     (left, [[-1] * dimensions])):
            fronts = {arm: dict(members=list(range(len(vecs))), vectors=vecs) for arm, vecs in (('off', a), ('on', b))}
            names = [f'q{i}' for i in range(dimensions)]
            context = ('synthetic', 'off', 'active', names, fronts)
            result = make_front(*context)
            verify_front(result, *context)
            points = {(arm, i): v for arm, f in fronts.items() for i, v in enumerate(f['vectors'])}
            expected = {k for k, v in points.items() if not any(
                all(x <= y for x, y in zip(w, v)) and any(x < y for x, y in zip(w, v)) for w in points.values())}
            check(set(result['members']) == expected, 'Synthetic oracle disagrees')
            if result['exclusions']:
                altered = deepcopy(result)
                altered['exclusions'][0][1] = altered['exclusions'][0][0]
                try:
                    verify_front(altered, *context)
                except ValueError:
                    pass
                else:
                    raise AssertionError('Invalid dominance witness was accepted')
    print('Verified 18 synthetic controls covering mixed improvements, ties, strict dominance and empty fronts.')


def wait_for_final(source, root):
    import psutil
    from export_panel import launches
    while True:
        if source.is_file():
            with ZipFile(source) as z:
                m = json.loads(z.read('manifest.json'))
            check(m['release_commit'] == COMMIT and m['source']['package_sha256'] == PACKAGE,
                  'Unexpected source at the final bundle path')
            if (m['format'], m['verified_cases'], m['direct_pairs']) == (2, 115, 19):
                supervisor, _, workers = launches(root)
                if supervisor is not None and not psutil.pid_exists(supervisor) and not any(psutil.pid_exists(p) for p in workers):
                    return
        sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=HERE / 'verified-panel.zip')
    parser.add_argument('--output', type=Path, default=HERE / 'union-pareto-evidence.zip')
    parser.add_argument('--lorenz-registration', type=Path, default=HERE / 'runs-final' / 'lorenz-score-inputs.json')
    parser.add_argument('--scorer-receipt', type=Path, help='Reuse a published sanitized Lorenz receipt when rebuilding elsewhere.')
    parser.add_argument('--verify', action='store_true', help='Use the source ZIP to verify an existing companion.')
    parser.add_argument('--watch', action='store_true', help='Wait until publication and science shutdown before building.')
    parser.add_argument('--root', type=Path, default=HERE / 'runs-final')
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--core', type=int, help='Apply the native Windows job cap on the selected CPU.')
    args = parser.parse_args()
    if args.core is not None:
        from schedule_release import cap_and_measure
        job, policy = cap_and_measure(args.core)
        check(bool(job), 'Missing resource job')
        print('Resource readback', json.dumps(policy), flush=True)
    if args.self_test:
        self_test()
        return
    if args.watch:
        from filelock import FileLock
        check(args.scorer_receipt is None, 'Final publication rehashes the registered scorer inputs')
        with FileLock(args.root / 'union-pareto.lock', timeout=0):
            print('Waiting for the final 115 receipts, the published bundle and idle scientific lanes.', flush=True)
            wait_for_final(args.source, args.root)
            self_test()
            count = build(args.source, args.output, args.lorenz_registration)
    elif args.verify:
        count = verify_output(args.output, digest(args.source), load_source(args.source))
    else:
        count = build(args.source, args.output, args.lorenz_registration, args.scorer_receipt)
    print(f'Verified {count} complete union fronts; companion SHA-256 {digest(args.output)}.', flush=True)


if __name__ == '__main__':
    main()
