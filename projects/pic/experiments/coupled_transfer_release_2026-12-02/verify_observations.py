"""Compare checkout measurement fields and shapes with the sealed native observations."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys


def verify_observations(checkout, fixture):
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    checkout = checkout.resolve()
    sys.path[:0] = [str(checkout), str(checkout / 'projects/pic')]
    import epde
    import numpy as np
    from epde_bench import datasets

    if Path(epde.__file__).resolve().parent != checkout / 'epde':
        raise RuntimeError(f'Unexpected EPDE package {epde.__file__}')
    if not Path(datasets.__file__).resolve().is_relative_to(checkout / 'projects/pic'):
        raise RuntimeError(f'Unexpected benchmark package {datasets.__file__}')
    with gzip.open(fixture, 'rt', encoding='utf8') as stream:
        cases = json.load(stream)['cases']
    if len(cases) != 96:
        raise ValueError('The native fixture must contain all 96 registered cases')
    groups = defaultdict(list)
    for case in cases:
        groups[case['identity']['dataset']].append(case)
    for name, dataset_cases in groups.items():
        loader_options = dataset_cases[0]['observations']['loader_options']
        problem = datasets.load(name, **loader_options)
        for case in dataset_cases:
            identity, observations = case['identity'], case['observations']
            fields = problem.noisy(identity['noise'], identity['seed'])
            hashes = {key: sha256(np.ascontiguousarray(values).tobytes()).hexdigest()
                      for key, values in fields.items()}
            if (hashes != observations['hashes'] or list(problem.shape) != observations['shape']
                    or loader_options != observations['loader_options']):
                raise ValueError(f'Full observations differ for {identity}')
    return len(cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout', type=Path)
    parser.add_argument('--fixture', type=Path, default=Path(__file__).with_name('native_baseline.json.gz'))
    args = parser.parse_args()
    print(f'Full observations matched for {verify_observations(args.checkout, args.fixture)}/96 cases.')
