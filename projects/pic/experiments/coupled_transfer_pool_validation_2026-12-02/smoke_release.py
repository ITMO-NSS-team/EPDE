"""Run actual capped one-epoch discovery and scoring before campaign registration."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path

import psutil

import campaign
from schedule_release import Scheduler, bind_supervisor
from worker import json_hash


def run(case, epochs, core, checkout, package, scheduler):
    identity = case['identity']
    dataset = identity['dataset']
    scheduler.lane.core, scheduler.lane.dataset = core, dataset
    folder = scheduler.root / dataset
    folder.mkdir()
    worker_args = [checkout, folder, dataset, identity['seed'], identity['noise'], epochs,
                   package, '--treatment', 'on']
    scheduler.child('worker.py', worker_args, folder / 'search.log')
    # The scorer compares the real smoke archive to the original observation
    # and protocol. Only the registered horizon is different in this smoke.
    case['work']['epochs'] = epochs
    case['settings']['training_epochs'] = epochs
    case['fit_configuration_sha256'] = json_hash(dict(
        plan=case['plan'], settings=case['settings'], input_shape=case['observations']['shape'],
        loader_options=case['observations']['loader_options'],
    ))
    fixture = folder / 'smoke_protocol.json.gz'
    with gzip.open(fixture, 'wt', encoding='utf8') as stream:
        json.dump(dict(cases=[case]), stream, allow_nan=False)
    scheduler.child('verify_release.py', [checkout, folder, fixture, 0, package], folder / 'verify.log')
    result = campaign.read(folder / 'paired.json.gz')
    if dataset == 'burgers_inviscid' and not result['same_first_epoch']:
        raise RuntimeError('Scalar smoke did not reproduce the original numerical first-epoch hash')
    candidate = result['candidate']
    campaign.write(folder / 'smoke_receipt.json', dict(
        scientific_only_scope='runner_smoke', epochs=epochs, identity=identity, package_sha256=package,
        same_first_epoch=result['same_first_epoch'], initial_comparison=result['initial_comparison'],
        scored_calls=candidate['work']['calls'], handover_events=candidate['work']['handover_events'],
        unique_handovers=candidate['fronts']['cumulative']['source_count'],
        active_members=len(candidate['fronts']['active']['members']),
        cumulative_members=len(candidate['fronts']['cumulative']['members']),
        offers=result['proposals']['offers'],
        scan_verification=result.get('clocked_scan_verification'),
        files={name: campaign.digest(folder / name) for name in (
            'archive.json.gz', 'handovers.json.gz', 'score.json', 'score_evidence.json.gz', 'paired.json.gz')},
    ))
    print(f'{dataset}: {epochs} epoch(s), {candidate["work"]["calls"]} logical calls, verified', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cases', nargs='+', default=('lv:30129801:0', 'burgers_inviscid:30129801:0'))
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--cores', nargs='+', type=int)
    args = parser.parse_args()
    checkout, output = args.checkout.resolve(), args.output.resolve()
    source = campaign.identify(checkout)
    output.mkdir(parents=True)
    scheduler = Scheduler(checkout, output, source['package_sha256'])
    cases = {campaign.case_key(case): case for case in scheduler.cases}
    if args.epochs < 1 or not 1 <= len(args.cases) <= 2 or len(set(args.cases)) != len(args.cases):
        parser.error('Use a positive epoch count and select one or two distinct cases')
    if len({cases[key]['identity']['dataset'] for key in args.cases}) != len(args.cases):
        parser.error('Select distinct datasets within one smoke output directory')
    eligible = psutil.Process().cpu_affinity()
    cores = args.cores or eligible[-len(args.cases):]
    if len(cores) != len(args.cases) or len(set(cores)) != len(cores) or not set(cores) <= set(eligible):
        parser.error('Assign one distinct eligible core to each selected case')
    bind_supervisor(cores[-1])
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(run, cases[key], args.epochs, core, checkout, source['package_sha256'], scheduler)
                   for key, core in zip(args.cases, cores, strict=True)]
        for future in futures:
            future.result()
    if campaign.identify(checkout) != source:
        raise RuntimeError('Source changed during the smoke')
    campaign.write(output / 'smoke_source.json', source)


if __name__ == '__main__':
    main()
