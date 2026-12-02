"""Seal and resume the equal-epoch release comparison under the shared CPU cap."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from filelock import FileLock


HERE = Path(__file__).resolve().parent
FIXTURE = HERE.parent / 'coupled_transfer_release_2026-12-02' / 'native_baseline.json.gz'
RUNNERS = ('campaign.py', 'worker.py', 'verify_release.py', 'export_baseline.py',
           'scan_trace.py', 'audit_scan_trace.py', 'lorenz_identity/identity_hits.py',
           'lorenz_identity/identity_info.py', 'lorenz_identity/lorenz_context.py', 'lorenz_identity/rescore.py')
DEPENDENCIES = {
    'live_confirmation_2026-12-01': ('score.py', 'score_ns.py', 'verify.py'),
    'exact_fit_reuse_2026-12-02': ('counters.py',),
    'frequency_grammar_2026-11-30': ('cpu_slot.py',),
    'complementary_windows_2026-11-24': ('cpu_limit.py',),
    'history_patience_2026-11-30': ('catalog.py', 'lorenz_registry.py'),
    'continuity_gate_2026-11-28': ('gate.py',),
    'ns_selection_confirmation_2026-11-24': ('continuity_axes.py',),
}


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def identify(checkout):
    roots = [checkout / name for name in ('epde', 'projects/pic/epde_bench')]
    paths = [
        path for root in roots for path in root.rglob('*')
        if path.is_file() and path.suffix in ('.py', '.yaml', '.yml', '.json')
    ]
    if not paths:
        raise ValueError(f'No package source found in {checkout}')
    entries = {path.relative_to(checkout).as_posix(): digest(path) for path in sorted(paths)}
    return dict(
        package_sha256=sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest(),
        package_files=entries, native_fixture_sha256=digest(FIXTURE),
        runners={name: digest(HERE / name) for name in RUNNERS},
        dependencies={f'{directory}/{name}': digest(HERE.parent / directory / name)
                      for directory, names in DEPENDENCIES.items() for name in names},
    )


def read(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf8') as stream:
        return json.load(stream)


def write(path, value):
    temporary = path.with_suffix('.pending')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf8')
    temporary.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def seal(root, checkout, register):
    source = identify(checkout)
    path = root / 'seal.json'
    if path.is_file():
        if read(path)['source'] != source:
            raise ValueError('Release, fixture, or runner differs from the campaign seal')
    elif register:
        write(path, dict(registered_utc=utc(), source=source))
    else:
        raise FileNotFoundError(f'Register the reviewed release first at {path}')
    return source['package_sha256']


def case_key(case):
    fields = case['identity']
    key = ':'.join(str(fields[name]) for name in ('dataset', 'seed', 'noise'))
    return key + ':blind' if fields['blind'] else key


def folder_for(root, case, treatment):
    fields = case['identity']
    return (root / treatment / ('hidden' if fields['blind'] else 'main')
            / fields['dataset'] / str(fields['seed']) / f"noise{fields['noise']}")


def checked_receipt(path, package_hash):
    if not path.exists():
        return None
    record = read(path)
    if (record['package_sha256'] != package_hash or
            not all(digest(path.parent / name) == expected for name, expected in record['outputs'].items())):
        raise RuntimeError(f'Sealed release evidence differs at {path}')
    return record


def run_child(script, args, log):
    env = dict(os.environ, PYTHONHASHSEED='0', EPDE_LOOP_STATS='1', PYTHONIOENCODING='utf-8')
    command = [sys.executable, '-X', 'utf8', '-u', str(HERE / script), *map(str, args)]
    with log.open('a', encoding='utf8') as stream:
        print(utc(), *args, file=stream, flush=True)
        child = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if child.returncode:
        raise RuntimeError(f'{script} exited with status {child.returncode}. See {log}.')


def run_case(root, checkout, number, case, package_hash, treatment):
    folder = folder_for(root, case, treatment)
    folder.mkdir(parents=True, exist_ok=True)
    completed = folder / 'release_receipt.json'
    if checked_receipt(completed, package_hash):
        return
    case_id = case['identity']
    started, begin = utc(), perf_counter()
    search_receipt = folder / 'search_finished.json'
    files = ('archive.json.gz', 'handovers.json.gz', 'score.json', 'score_evidence.json.gz', 'paired.json.gz')
    if not checked_receipt(search_receipt, package_hash):
        args = [checkout, folder, case_id['dataset'], case_id['seed'], case_id['noise'],
                case['work']['epochs'], package_hash, '--treatment', treatment]
        if case_id['blind']:
            args.append('--blind')
        run_child('worker.py', args, folder / 'search.log')
        write(search_receipt, dict(package_sha256=package_hash,
                                   outputs={name: digest(folder / name) for name in files[:2]}))
    run_child('verify_release.py', [checkout, folder, FIXTURE, number, package_hash], folder / 'verify.log')
    write(completed, dict(
        case=case_id, package_sha256=package_hash, started_utc=started, finished_utc=utc(),
        elapsed_seconds=perf_counter() - begin, treatment=treatment,
        outputs={name: digest(folder / name) for name in files},
    ))


def outcome(native, release):
    if native:
        return 'both' if release else 'native_only'
    return 'release_only' if release else 'neither'


def report(root, cases, package_hash, treatment):
    counts, rows = Counter(), []
    for native in cases:
        folder = folder_for(root, native, treatment)
        if not (folder / 'release_receipt.json').exists():
            continue
        result = read(folder / 'paired.json.gz')
        candidate = result['candidate']
        if candidate['identity'] != dict(native['identity'], arm='release'):
            raise RuntimeError(f'Invalid result identity at {folder}')
        endpoint = {}
        for tag in native['coverage'].keys() | candidate['coverage'].keys():
            common = ('history', 'active', 'cumulative')
            endpoint[tag] = {pool: outcome(native['coverage'].get(tag, {}).get(pool, False),
                                           candidate['coverage'].get(tag, {}).get(pool, False))
                             for pool in common}
        scope = 'hidden_kdv' if native['identity']['blind'] else 'main'
        for pool, paired in endpoint['registered'].items():
            counts[scope, native['identity']['noise'], pool, paired] += 1
        rows.append(dict(
            identity=native['identity'], paired=endpoint, same_first_epoch=result['same_first_epoch'],
            same_exact_fronts=result['same_exact_fronts'], work=result['work'],
            native_work=native['work'], proposal_counts={name: count for name, count in result['proposals'].items()
                                                        if name != 'notable_attempts'},
            paired_evidence=folder.relative_to(root).as_posix() + '/paired.json.gz',
        ))
    write(root / f'results-{treatment}.json', dict(
        package_sha256=package_hash, expected=len(cases), verified=len(rows), treatment=treatment,
        registered=[dict(scope=scope, noise=noise, pool=pool, paired=paired, count=count)
                    for (scope, noise, pool, paired), count in sorted(counts.items())],
        cases=rows,
    ))
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('identify', 'seal', 'run', 'report'))
    parser.add_argument('checkout', type=Path)
    parser.add_argument('--root', default=HERE / 'runs', type=Path)
    parser.add_argument('--treatment', choices=('on', 'off'), default='on')
    parser.add_argument('--only', nargs='+', metavar='DATASET:SEED:NOISE[:blind]')
    parser.add_argument('--first', nargs='+', default=[], metavar='DATASET:SEED:NOISE[:blind]')
    args = parser.parse_args()
    root, checkout = args.root.resolve(), args.checkout.resolve()
    if args.action == 'identify':
        print(identify(checkout)['package_sha256'])
        return
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / 'campaign.lock', timeout=0):
        package = seal(root, checkout, register=args.action == 'seal')
        print(f'Package seal {package}', flush=True)
        if args.action == 'seal':
            return
        cases = read(FIXTURE)['cases']
        if args.action == 'report':
            print(f'Verified {report(root, cases, package, args.treatment)}/{len(cases)} cases.', flush=True)
            return
        roster = {case_key(case): (i, case) for i, case in enumerate(cases)}
        if args.only and args.first:
            raise ValueError('Use either an exclusive selection or a prioritized full queue')
        selected = args.only or [
            *args.first, *sorted(set(roster).difference(args.first),
                                 key=lambda key: (roster[key][1]['work']['elapsed_seconds'], key)),
        ]
        if len(set(selected)) != len(selected) or any(key not in roster for key in selected):
            raise ValueError('Select unique case identities from the sealed native fixture')
        for key in selected:
            number, case = roster[key]
            print(f'{utc()} starting {key}', flush=True)
            run_case(root, checkout, number, case, package, args.treatment)
            count = report(root, cases, package, args.treatment)
            print(f'{utc()} verified {key} ({count}/{len(cases)})', flush=True)


if __name__ == '__main__':
    main()
