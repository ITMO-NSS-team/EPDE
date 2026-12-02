"""Export the release campaign's independently verified receipts as a portable ZIP."""

import argparse
import csv
import gzip
from hashlib import file_digest, sha256
import io
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import sleep
from zipfile import ZIP_DEFLATED, ZipFile

import compare_release_arms as direct


HERE = Path(__file__).resolve().parent
BEGIN = '<!-- verified release panel start -->'
END = '<!-- verified release panel end -->'
POOLS = direct.POOLS
OUTCOMES = ('gain', 'loss', 'both', 'neither')
CURRENT_FORMAT = 2
BASIC_MEMBERS = {'native_baseline.json.gz', 'release-candidates.jsonl', 'direct-pairs.jsonl',
                 'roster-and-status.json', 'paired-by-dataset.csv'}
SCAN_PHASES = ('exact_duplicate', 'compatible_support', 'incompatible_support', 'legal_target',
               'target_conflict', 'target_related_rhs', 'offered')


def line(value):
    return (json.dumps(value, separators=(',', ':'), allow_nan=False) + '\n').encode()


def launches(root):
    started, failures, supervisor = {}, {}, None
    with (root / 'resource-events.jsonl').open(encoding='utf8') as stream:
        for row in stream:
            if not row.endswith('\n'):
                continue
            event = json.loads(row)
            if event['event'] == 'run_registered':
                supervisor = event['supervisor_pid']
            elif event['event'] == 'worker_started':
                started[event['pid']] = Path(event['log']).parent
            elif event['event'] == 'worker_exited':
                path = started.pop(event['pid'], None)
                if path and event['exit_code']:
                    failures.setdefault(path, []).append({k: event[k] for k in ('utc', 'script', 'exit_code')})
    return supervisor, failures, set(started)


def snapshot_status(path, failures):
    history = failures.get(path, [])
    if (path / 'release_receipt.json').is_file():
        status = 'verified'
    elif history:
        status = 'failed_attempt_awaiting_receipt'
    elif (path / 'search_finished.json').exists():
        status = 'awaiting_verification'
    elif (path / 'search.log').exists():
        status = 'started_without_verified_receipt'
    else:
        status = 'awaiting_search'
    return dict(status=status, failed_attempts=history)


def event_cutoff(cutoff, attempts, field, inclusive):
    if cutoff is None:
        return dict(boundary=None, offers_through_run_cap=len(attempts))
    count = sum((a[field] <= cutoff if inclusive else a[field] < cutoff) for a in attempts)
    return dict(boundary=cutoff, offers_started_before_event=count)


def registered_scan_window(audit, first_events):
    total = audit['counts']
    cutoffs = audit['equation_fit_cutoffs']
    direct.require(set(cutoffs) == set(first_events['equations']), 'Incomplete first-fit scan cutoffs')
    for tag, cutoff in cutoffs.items():
        direct.require(cutoff['first_fit_call'] == first_events['equations'][tag]['first_fit']['calls']
                       and all(phase in SCAN_PHASES and 0 <= n <= total.get(phase, 0)
                               for phase, n in cutoff['stages_before_fit'].items()), 'Invalid first-fit scan counts')
    fit = cutoffs.get('registered')
    counts = total if fit is None else fit['stages_before_fit']
    return dict(scope='through_run_cap' if fit is None else 'strictly_before_first_registered_equation_fit',
                fit_call=None if fit is None else fit['first_fit_call'],
                phases={phase: counts.get(phase, 0) for phase in SCAN_PHASES})


def release_case(path, native, arm, source):
    identity = native['identity']
    receipt = direct.read(path / 'release_receipt.json')
    direct.require(receipt['case'] == identity and receipt['treatment'] == arm
                   and receipt['package_sha256'] == source['package_sha256']
                   and receipt['outputs'].keys() == direct.FILES
                   and all(direct.digest(path / name) == expected for name, expected in receipt['outputs'].items()),
                   f'Invalid receipt or source at {path}')
    pair = direct.read(path / 'paired.json.gz')
    candidate = pair['candidate']
    direct.require(candidate['identity'] == dict(identity, arm='release') and pair['treatment'] is (arm == 'on'),
                   f'Mismatched treatment at {path}')
    for key in ('observations', 'fit_configuration_sha256', 'settings', 'plan', 'objective_names'):
        direct.require(candidate[key] == native[key], f'Mismatched {key} at {path}')
    direct.require(candidate['work']['epochs'] == native['work']['epochs'], f'Wrong epochs at {path}')
    events = candidate['first_events']
    fit = events['equations'].get('registered', {}).get('first_fit')
    handover = events['systems'].get('registered')
    offers = pair['proposals']['offers']
    attempts = direct.read(path / 'handovers.json.gz')['attempts'] if offers else []
    direct.require(len(attempts) == offers and (arm == 'on' and len(candidate['objective_names']) > 2 or not offers),
                   f'Invalid offer trace at {path}')
    first_system = {} if handover is None else {
        handover['system_id']: [eq['point_id'] for eq in candidate['system_records'][str(handover['system_id'])]]}
    return dict(key=direct.case_key(identity), arm=arm, candidate=candidate, receipt=receipt,
                work=pair['work'], versus_native_exact_fronts=pair['same_exact_fronts'],
                versus_native_first_epoch=pair['same_first_epoch'],
                clocked_scan_verification=pair['clocked_scan_verification'],
                previous_pool_guard=pair['previous_pool_guard'], opportunities=dict(
                    registered_scan_window=registered_scan_window(pair['clocked_scan_verification'], events),
                    total_offers=len(attempts), counters=pair['work']['actual_cross_slot_counters'],
                    first_fit=event_cutoff(fit['calls'] if fit else None, attempts, 'start_call', False),
                    first_handover=event_cutoff(handover['event'] if handover else None,
                                                attempts, 'start_system_events', True),
                    first_registered_origin=direct.first_registered_origin(candidate, {'systems': first_system},
                                                                         {'attempts': attempts}),
                    stages={k: v for k, v in pair['proposals'].items() if k != 'notable_attempts'}))


def coverage(case):
    return case['coverage']


def tally(native, off_keys, observations):
    rows = {}
    criteria = {}
    for key, case in native.items():
        group = (case['identity']['dataset'], case['identity']['blind'])
        tags = criteria.setdefault(group, set())
        tags.update(coverage(case))
        for arm in direct.ARMS:
            tags.update(observations.get((arm, key), {}))
    for key, case in native.items():
        ident = case['identity']
        on = observations.get(('on', key))
        for comparison, baseline in (('historical_native_to_release_on', coverage(case)),
                                     ('release_off_to_release_on', observations.get(('off', key)))):
            if comparison == 'release_off_to_release_on' and key not in off_keys:
                continue
            for tag in criteria[ident['dataset'], ident['blind']]:
                for pool in POOLS:
                    group = (comparison, 'hidden_column' if ident['blind'] else 'main', ident['dataset'], ident['noise'], tag, pool)
                    row = rows.setdefault(group, dict(expected=0, paired=0, incomplete=0, **dict.fromkeys(OUTCOMES, 0)))
                    row['expected'] += 1
                    if on is None or baseline is None:
                        row['incomplete'] += 1
                        continue
                    left, right = baseline.get(tag, {}).get(pool, False), on.get(tag, {}).get(pool, False)
                    outcome = ('both' if right else 'loss') if left else ('gain' if right else 'neither')
                    row[outcome] += 1
                    row['paired'] += 1
    return [dict(comparison=c, cohort=h, dataset=d, noise_percent=n, criterion=t, pool=p, **v)
            for (c, h, d, n, t, p), v in sorted(rows.items())]


def csv_bytes(rows, fields=None):
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fields or list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


SCAN_FIELDS = ('dataset', 'seed', 'noise', 'blind', 'slots', 'treatment', 'scope', 'fit_call', *SCAN_PHASES,
               'first_registered_handover')


def scan_row(row):
    case = row['candidate']
    window = row['opportunities']['registered_scan_window']
    ident = case['identity']
    return dict(**{k: ident[k] for k in ('dataset', 'seed', 'noise', 'blind')},
                slots=len(case['objective_names']) // 2, treatment=row['arm'], scope=window['scope'],
                fit_call=window['fit_call'], **window['phases'],
                first_registered_handover=row['opportunities']['first_registered_origin']['status'])


def inspect_fronts(candidate):
    size = {}
    for pool in ('active', 'cumulative'):
        f = candidate['fronts'][pool]
        direct.front_records(candidate, pool)
        vectors = f['vectors']
        direct.require(all(len(v) == len(candidate['objective_names']) for v in vectors), 'Short objective vector')
        size[pool] = dict(members=len(vectors), tied_members_beyond_first=len(vectors) - len(set(map(tuple, vectors))))
    return size


def zip_lines(bundle, name):
    with bundle.open(name) as stream:
        for entry in stream:
            yield json.loads(entry)


def verify(path, expected_commit=None, expected_sha256=None):
    with ZipFile(path) as bundle:
        manifest = json.loads(bundle.read('manifest.json'))
        package = manifest['source']['package_sha256']
        commit = manifest['release_commit']
        version = manifest['format']
        direct.require(type(version) is int and version in (1, CURRENT_FORMAT), 'Unknown evidence format')
        direct.require(re.fullmatch('[0-9a-f]{64}', package) and re.fullmatch('[0-9a-f]{40}', commit),
                       'Invalid release identity')
        direct.require((expected_commit is None or commit == expected_commit) and
                       (expected_sha256 is None or package == expected_sha256), 'Unexpected bundle source')
        members = BASIC_MEMBERS if version == 1 else BASIC_MEMBERS | {'scan-windows.csv'}
        names = bundle.namelist()
        direct.require(len(names) == len(set(names)) and set(names) == members | {'manifest.json'},
                       f'Wrong members for format {version}; expected {sorted(members)} and manifest.json')
        direct.require(set(manifest['data_sha256']) == members, 'Missing ZIP member checksum')
        for name, expected in manifest['data_sha256'].items():
            with bundle.open(name) as stream:
                direct.require(file_digest(stream, 'sha256').hexdigest() == expected, f'Invalid bundle checksum for {name}')
        native_bytes = bundle.read('native_baseline.json.gz')
        direct.require(sha256(native_bytes).hexdigest() == manifest['source']['native_fixture_sha256'],
                       'Historical fixture checksum differs')
        native = {direct.case_key(c['identity']): c for c in json.loads(gzip.decompress(native_bytes))['cases']}
        statuses = json.loads(bundle.read('roster-and-status.json'))
        off_keys = set(statuses['off'])
        direct.require(set(statuses['on']) == native.keys() and off_keys <= native.keys(), 'Invalid roster')
        observations, candidate_fronts, scan_rows = {}, {}, []
        for row in zip_lines(bundle, 'release-candidates.jsonl'):
            arm, key, c = row['arm'], row['key'], row['candidate']
            ident = (arm, key)
            direct.require(ident not in observations and statuses[arm][key]['status'] == 'verified'
                           and direct.case_key(c['identity']) == key and c['identity']['arm'] == 'release'
                           and row['receipt']['package_sha256'] == manifest['source']['package_sha256']
                           and row['receipt']['treatment'] == arm, 'Invalid candidate identity or receipt')
            observations[ident] = coverage(c)
            if version == CURRENT_FORMAT:
                direct.require('clocked_scan_verification' in row and 'registered_scan_window' in row['opportunities'],
                               'Missing required format 2 clocked scan evidence')
                direct.require(registered_scan_window(row['clocked_scan_verification'], c['first_events'])
                               == row['opportunities']['registered_scan_window'], 'Portable scan-window mismatch')
                scan_rows.append(scan_row(row))
            else:
                direct.require('clocked_scan_verification' not in row and 'registered_scan_window' not in row['opportunities'],
                               'Clocked scan evidence requires format 2')
            counts = inspect_fronts(c)
            candidate_fronts[ident] = {pool: sha256(line(c['fronts'][pool])).hexdigest() for pool in counts}
        expected = {(arm, key) for arm, cases in statuses.items() for key, s in cases.items() if s['status'] == 'verified'}
        direct.require(set(observations) == expected, 'Candidate file omits or adds a verified receipt')
        paired = set()
        for row in zip_lines(bundle, 'direct-pairs.jsonl'):
            key = direct.case_key(row['identity'])
            direct.require(key not in paired, 'Duplicate direct pair')
            paired.add(key)
            for arm in direct.ARMS:
                for pool, front in row['complete_fronts'].items():
                    direct.require(sha256(line(front[arm])).hexdigest() == candidate_fronts[arm, key][pool],
                                   'Direct-pair front differs from the complete arm export')
            for pool in POOLS:
                left, right = (observations[a, key].get('registered', {}).get(pool, False) for a in direct.ARMS)
                label = ('both' if right else 'off_only') if left else ('on_only' if right else 'neither')
                direct.require(row['paired']['registered'][pool] == label, 'Direct-pair endpoint mismatch')
        direct.require(paired == {key for key in off_keys if all((a, key) in observations for a in direct.ARMS)},
                       'Direct pair roster differs from verified receipts')
        counts = tally(native, off_keys, observations)
        direct.require(csv_bytes(counts) == bundle.read('paired-by-dataset.csv'), 'Paired table differs')
        if version == CURRENT_FORMAT:
            direct.require(csv_bytes(scan_rows, SCAN_FIELDS) == bundle.read('scan-windows.csv'), 'Scan table differs')
        direct.require(manifest['verified_cases'] == len(observations) and manifest['direct_pairs'] == len(paired),
                       'Manifest totals differ')
    return manifest, counts


def export(root, path, fixture, commit, package):
    roots = dict(on=root, off=root / 'direct-controls')
    source = direct.read(root / 'seal.json')['source']
    direct.require(source['package_sha256'] == package and re.fullmatch('[0-9a-f]{40}', commit),
                   'Registered release source differs from the requested enrollment')
    direct.require(direct.read(roots['off'] / 'seal.json')['source'] == source, 'On/off source seals differ')
    direct.require(direct.digest(fixture) == source['native_fixture_sha256'], 'Fixture does not match source seal')
    native = {direct.case_key(c['identity']): c for c in direct.read(fixture)['cases']}
    off = (roots['off'] / 'registered-roster.txt').read_text(encoding='utf-8-sig').splitlines()
    direct.require(len(native) == 96 and len(set(off)) == len(off) == 19 and set(off) <= native.keys(),
                   'Campaign scope differs from 96 on and 19 off')
    _, failures, _ = launches(root)
    statuses = {arm: {key: snapshot_status(direct.folder(roots[arm], native[key]['identity'], arm), failures)
                      for key in keys} for arm, keys in (('on', native), ('off', off))}
    observed, n_pairs, scan_rows = {}, 0, []
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        digests = {'native_baseline.json.gz': source['native_fixture_sha256']}
        with ZipFile(staged, 'w', compression=ZIP_DEFLATED, compresslevel=1) as out:
            out.write(fixture, 'native_baseline.json.gz')
            sha = sha256()
            with out.open('release-candidates.jsonl', 'w', force_zip64=True) as stream:
                for arm, cases in statuses.items():
                    for key, status in cases.items():
                        if status['status'] != 'verified':
                            continue
                        folder = direct.folder(roots[arm], native[key]['identity'], arm)
                        record = release_case(folder, native[key], arm, source)
                        payload = line(record)
                        stream.write(payload)
                        sha.update(payload)
                        observed[arm, key] = coverage(record['candidate'])
                        scan_rows.append(scan_row(record))
            digests['release-candidates.jsonl'] = sha.hexdigest()
            sha = sha256()
            with out.open('direct-pairs.jsonl', 'w', force_zip64=True) as stream:
                for key in off:
                    if all((arm, key) in observed for arm in direct.ARMS):
                        payload = line(direct.compare(roots, native[key], source))
                        stream.write(payload)
                        sha.update(payload)
                        n_pairs += 1
            digests['direct-pairs.jsonl'] = sha.hexdigest()
            for name, data in (('paired-by-dataset.csv', csv_bytes(tally(native, off, observed))),
                               ('scan-windows.csv', csv_bytes(scan_rows, SCAN_FIELDS)),
                               ('roster-and-status.json', line(statuses))):
                out.writestr(name, data)
                digests[name] = sha256(data).hexdigest()
            out.writestr('manifest.json', line(dict(format=CURRENT_FORMAT, source=source, release_commit=commit, data_sha256=digests,
                verified_cases=len(observed), direct_pairs=n_pairs,
                units='Three optimizer seeds per dataset and noise level on one supplied full trajectory.',
                causal_scope='Only same-release on/off isolates the switch. Scoped first fits and exact recipient-preserving handovers support direct attribution. The archives omit repeated occurrence identities outside attempts.',
                fronts='All retained IDs, coefficients and objective vectors including exact ties. Source receipt hashes identify the independently verified raw candidate pool and dominance evidence.')))
        manifest, counts = verify(staged, commit, package)
        staged.replace(path)
        return manifest, counts
    finally:
        staged.unlink(missing_ok=True)


def publish(report, artifact, manifest, counts):
    direct.require(report.is_file(), 'The primary report must already exist')
    relative = Path(os.path.relpath(artifact, report.parent)).as_posix()
    status = 'Final' if manifest['verified_cases'] == 115 and manifest['direct_pairs'] == 19 else 'Interim'
    sections = [BEGIN, f'## {status} verified paired outcomes on the pool-compatible release', '',
        f"Production commit `{manifest['release_commit']}`. Package SHA-256 `{manifest['source']['package_sha256']}`.", '',
        f"{manifest['verified_cases']}/115 release searches and {manifest['direct_pairs']}/19 same-release pairs "
        'passed receipt verification. Each cell lists gains, losses, shared hits and shared misses in that order. '
        'A gain means recovery only with the release switch on. Each comparison uses its named baseline. '
        'The denominator excludes cases awaiting a verified pair.', '']
    for comparison, title in (('historical_native_to_release_on', 'Historical native against release on'),
                              ('release_off_to_release_on', 'Same release with the switch off and on')):
        sections += [f'### {title}', '', '| Dataset | Noise | Paired / planned | History | Active | Cumulative |',
                     '|---|---:|---:|---|---|---|']
        rows = {}
        for row in counts:
            if row['comparison'] == comparison and row['criterion'] == 'registered':
                rows.setdefault((row['cohort'], row['dataset'], row['noise_percent']), {})[row['pool']] = row
        for (cohort, name, noise), cells in rows.items():
            sample = cells['history']
            name += ' (hidden column)' if cohort == 'hidden_column' else ''
            numbers = [' / '.join(str(cells[p][k]) for k in OUTCOMES) for p in POOLS]
            sections.append(f"| {name} | {noise}% | {sample['paired']} / {sample['expected']} | "
                            + ' | '.join(numbers) + ' |')
        sections.append('')
    with ZipFile(artifact) as bundle:
        scan_rows = csv.DictReader(io.StringIO(bundle.read('scan-windows.csv').decode()))
        coupled = {}
        for row in scan_rows:
            if row['treatment'] != 'on' or int(row['slots']) < 2:
                continue
            coupled.setdefault((row['dataset'], row['noise']), []).append(row)
    if coupled:
        sections += ['### Offers before recovery in the coupled searches', '',
                     'The fit cutoff is the first registered equation in any slot. The final column counts first '
                     'registered whole-system handovers whose recorded transfer preserved the offered orientation '
                     'and every unrelated recipient equation.', '',
                     '| Dataset | Noise | Offer before fit / cases with a fit | Offer by cap / cases without a fit | Direct first system handovers |',
                     '|---|---:|---:|---:|---:|']
        for (dataset, noise), cases in sorted(coupled.items()):
            fitted = [r for r in cases if r['fit_call']]
            missed = [r for r in cases if not r['fit_call']]
            linked = sum(r['first_registered_handover'] == 'offered_orientation_preserved' for r in cases)
            sections.append(f"| {dataset} | {noise}% | {sum(int(r['offered'])>0 for r in fitted)} / {len(fitted)} | "
                            f"{sum(int(r['offered'])>0 for r in missed)} / {len(missed)} | {linked} |")
        sections.append('')
    sections += ['The historical comparison measures the release package as a whole. The same-release comparison '
                 'isolates the switch on these records and seeds. The event counts distinguish an offer that preceded '
                 'a registered fit or handover from a first handover directly linked to the transferred support. '
                 'Each archive records first occurrences and epoch populations. Repeated fit and handover identities '
                 'outside individual attempts are unavailable.', '',
                 'The portable ZIP includes the native fixture, all verified candidate front IDs, equations and '
                 'complete numerical vectors, direct comparisons, pre-law opportunity counts, failure records and '
                 'paired counts by dataset and noise. Run `python export_panel.py --verify <bundle.zip>` to check '
                 f'the portable evidence. [Download the verified panel evidence]({relative})', '', END]
    block = '\n'.join(sections)
    original = report.read_text(encoding='utf8')
    direct.require(original.count(BEGIN) == original.count(END) <= 1, 'Invalid generated section boundaries')
    if BEGIN in original:
        before, rest = original.split(BEGIN)
        _, after = rest.split(END)
        content = before + block + after
    else:
        content = original.rstrip() + '\n\n' + block + '\n'
    with NamedTemporaryFile(dir=report.parent, delete=False) as tmp:
        tmp.write(content.encode())
        staged = Path(tmp.name)
    try:
        direct.require(report.read_text(encoding='utf8') == original, 'Primary report edited during publication')
        staged.replace(report)
    finally:
        staged.unlink(missing_ok=True)


def watch(root, run, output):
    import psutil
    previous_status = last_export = None
    while True:
        supervisor, failures, worker_pids = launches(root)
        on = list((root / 'on').glob('*/*/*/*/release_receipt.json'))
        off = list((root / 'direct-controls' / 'off').glob('*/*/*/*/release_receipt.json'))
        complete = len(on) == 96 and len(off) == 19
        stopped = supervisor is None or not psutil.pid_exists(supervisor)
        state = (len(on), len(off), sum(map(len, failures.values())), stopped)
        if state != previous_status:
            print(f'Receipts: {len(on)}/96 on, {len(off)}/19 off. Recorded failed jobs: {state[2]}. '
                  f'Supervisor {supervisor} active: {not stopped}.', flush=True)
            previous_status = state
        if (complete or stopped) and state != last_export and not any(psutil.pid_exists(p) for p in worker_pids):
            try:
                run()
            except PermissionError as exc:
                print(f'Temporary publication access error: {exc}. Retrying after 60 seconds.', flush=True)
            else:
                last_export = state
                if complete:
                    print(f'All 115 release receipts verified in {output}', flush=True)
                    return
        sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, help='Root of the explicitly enrolled release campaign.')
    parser.add_argument('--commit', help='Full production Git commit for this enrollment.')
    parser.add_argument('--package-sha256', help='Expected scientific package digest in both campaign seals.')
    parser.add_argument('--output', type=Path, default=HERE / 'verified-panel.zip')
    parser.add_argument('--report', type=Path, help='Update the generated section of the existing primary report.')
    parser.add_argument('--verify', type=Path, help='Check a portable ZIP using only its contents.')
    parser.add_argument('--watch', action='store_true', help='Wait for final receipts or a stopped campaign before exporting.')
    parser.add_argument('--core', type=int, help='Use the campaign Windows job cap and the given logical CPU.')
    args = parser.parse_args()
    if args.core is not None:
        from schedule_release import cap_and_measure
        job, policy = cap_and_measure(args.core)
        direct.require(bool(job), 'Missing resource job')
        print('Resource readback', json.dumps(policy), flush=True)
    if args.verify:
        manifest, _ = verify(args.verify, args.commit, args.package_sha256)
        print(f"Verified format {manifest['format']}, {manifest['verified_cases']} release receipts, "
              f"{manifest['direct_pairs']} direct pairs.")
        return
    if not args.root or not args.commit or not args.package_sha256:
        parser.error('export requires --root, --commit and --package-sha256 from the selected enrollment')
    root = args.root.resolve()
    def run():
        fixture = HERE.parent / 'coupled_transfer_release_2026-12-02' / 'native_baseline.json.gz'
        manifest, counts = export(root, args.output.resolve(), fixture,
                                  args.commit, args.package_sha256)
        if args.report:
            publish(args.report.resolve(), args.output.resolve(), manifest, counts)
        print(f"Published {manifest['verified_cases']}/115 release cases and {manifest['direct_pairs']}/19 direct pairs.",
              flush=True)
    if args.watch:
        from filelock import FileLock
        source = direct.read(root / 'seal.json')['source']
        direct.require(source == direct.read(root / 'direct-controls' / 'seal.json')['source']
                       and source['package_sha256'] == args.package_sha256
                       and re.fullmatch('[0-9a-f]{40}', args.commit), 'Invalid watcher enrollment')
        print(f'Watching {root} at {args.commit} ({args.package_sha256}); output {args.output.resolve()}.', flush=True)
        with FileLock(root / 'portable-export.lock', timeout=0):
            watch(root, run, args.output)
    else:
        run()


if __name__ == '__main__':
    main()
