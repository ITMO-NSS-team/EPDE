"""Compare the portable post-run classifier with historical Lorenz verdicts."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
FIXTURE = HERE / 'parity_fixture.json'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def classifier_probe(source, registry_dir, checkout):
    os.environ['EPDE_REPO'] = str(checkout)
    os.environ['EPDE_HISTORICAL_SCORE_DATA'] = str(checkout / 'projects/pic/data')
    sys.path[:0] = [str(source), str(registry_dir), str(checkout)]
    from identity_hits import Classifier
    from lorenz_registry import LorenzRegistry

    registry = LorenzRegistry(Classifier('lorenz', use_cache=False, progress=False))
    if not registry.replay_enabled:
        raise ValueError('Historical or portable scorer hashes failed the replay guard')
    fixture = read(FIXTURE)
    keys = [(target, tuple(terms), constant) for target, terms, constant in fixture['keys']]
    samples = [registry.verdict(key) for key in keys]
    systems = [registry.full(tuple(keys[index] for index in indices)) for indices in fixture['systems']]
    print(json.dumps(dict(equations=samples, systems=systems, counters=dict(registry.counts)),
                     allow_nan=False, sort_keys=True))


def result(source, registry, checkout):
    environment = dict(os.environ, PYTHONHASHSEED='0', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                       MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONIOENCODING='utf8')
    command = [sys.executable, '-X', 'utf8', str(Path(__file__)), '_probe',
               str(source), str(registry), str(checkout)]
    output = subprocess.check_output(command, env=environment, encoding='utf8')
    return json.loads(output.splitlines()[-1])


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '_probe':
        classifier_probe(*(Path(arg).resolve() for arg in sys.argv[2:]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout', type=Path)
    parser.add_argument('--core', type=int, required=True)
    parser.add_argument('--legacy-inputs', type=Path)
    parser.add_argument('--receipt', type=Path, default=HERE / 'parity_receipt.json')
    args = parser.parse_args()
    sys.path.insert(0, str(HERE.parent))
    from schedule_release import cap_and_measure

    job, resource = cap_and_measure(args.core)
    checkout = args.checkout.resolve()
    portable_registry = HERE.parents[1] / 'history_patience_2026-11-30'
    actual = result(HERE, portable_registry, checkout)
    if args.legacy_inputs is not None:
        pending = read(args.legacy_inputs)
        sources = {Path(row['path']).name: row for row in pending['sources']}
        for row in sources.values():
            if digest(Path(row['path'])) != row['sha256']:
                raise ValueError(f'Historical scorer source drifted at {row["path"]}')
        historic = Path(sources['identity_hits.py']['path']).parent
        registry = Path(sources['lorenz_registry.py']['path']).parent
        expected = result(historic, registry, checkout)
        if actual != expected:
            raise ValueError('Portable scorer disagrees with historical verdicts or counter path')
        receipt = dict(fixture_sha256=digest(FIXTURE), expected=expected,
                       original_sources={filename: row['sha256'] for filename, row in sources.items()},
                       resource=resource)
    else:
        receipt = read(args.receipt)
        if receipt['fixture_sha256'] != digest(FIXTURE) or receipt['expected'] != actual:
            raise ValueError('Portable scorer does not reproduce the parity receipt')
    accepted = sum(hit and not tautology for hit, tautology in actual['equations'])
    if not 0 < accepted < len(actual['equations']) or not any(actual['systems']) or all(actual['systems']):
        raise ValueError('The fixture must exercise both accepted and rejected equations and systems')
    for name in ('t.npy', 'lorenz.npy'):
        if digest(checkout / 'projects/pic/data/lorenz' / name) != receipt['original_sources'][name]:
            raise ValueError(f'Portable Lorenz context data differs for {name}')
    if args.legacy_inputs is not None:
        args.receipt.write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(f'{len(actual["equations"])} equation verdicts ({accepted} governing) and '
          f'{len(actual["systems"])} systems matched.')
    if not job:
        raise RuntimeError('Parity check lost its Windows CPU job')


if __name__ == '__main__':
    main()
