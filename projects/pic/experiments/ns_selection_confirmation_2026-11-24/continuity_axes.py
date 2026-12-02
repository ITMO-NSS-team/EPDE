"""Check spatial flux cancellation and the time derivatives in the archived wake rivals."""
import csv
import gzip
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import cumulative_trapezoid

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from epde_bench.datasets import load_ns


def face_differences(field, x, y, width):
    # field is (t,y,x). First integrate each face, then subtract opposite faces.
    ix = np.arange(0, len(x), width)
    iy = np.arange(0, len(y), width)
    vertical = cumulative_trapezoid(field, y, axis=1, initial=0)[:, iy][:, :, ix]
    horizontal = cumulative_trapezoid(field, x, axis=2, initial=0)[:, iy][:, :, ix]
    return (np.diff(np.diff(vertical, axis=1), axis=2),
            np.diff(np.diff(horizontal, axis=2), axis=1))


def flux_errors(data, x, y, width):
    flux = {k: face_differences(v, x, y, width) for k,v in data.items()}
    for a,b in permutations(data, 2):
        for slab, (fx, fy) in enumerate(zip(np.array_split(flux[a][0],4),
                                            np.array_split(flux[b][1],4), strict=True), 1):
            magnitude = np.abs(fx).sum() + np.abs(fy).sum()
            error = np.abs(fx+fy).sum()/magnitude if magnitude else None
            yield dict(width=width, time_quarter=slab, x_field=a, y_field=b,
                       rectangles=fx.size, flux_magnitude=magnitude, relative_imbalance=error)


def direct_accelerations(equations, ids):
    # For these specific fits each time derivative occurs linearly, alone in a
    # distinct equation. Counting the distinct pivots then gives the local rank.
    pivots = []
    for i in ids:
        found = []
        for term in equations[str(i)]['terms']:
            for factor, params in term:
                if '/dx0' in factor:
                    assert factor in ('du/dx0','dv/dx0') and len(term)==1 and dict(params)['power']==1
                    found.append(factor)
        assert len(found) <= 1
        pivots.extend(found)
    return set(pivots)


def main():
    problem = load_ns(subset='full')
    _, y_grid, x_grid = problem.grids
    x, y = x_grid[0,0,:], y_grid[0,:,0]
    with (ROOT/'continuity_axes.csv').open('w', encoding='utf8', newline='') as stream:
        writer = None
        for noise in (0, 5):
            data = problem.data if noise == 0 else problem.noisy(noise, 24112409)
            for width in (4, 8, 16):
                for row in flux_errors(data, x, y, width):
                    result = dict(noise_percent=noise, **row)
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(result))
                        writer.writeheader()
                    writer.writerow(result)
    for epoch in (100,125):
        with gzip.open(ROOT/'results'/'24112409'/f'front_epoch{epoch}.json.gz', 'rt', encoding='utf8') as f:
            data = json.load(f)
        pairs = []
        for hit in data['missed_systems']:
            witness, = [w for w in hit['witnesses'] if w['changed']==['p']]
            a = direct_accelerations(data['equations'], hit['equations'])
            b = direct_accelerations(data['equations'], witness['example'])
            structures = {json.dumps(data['equations'][str(i)]['terms'])
                          for i in hit['equations'] + witness['example']}
            assert len(structures) == 4
            pairs.append((len(a),len(b)))
        print(epoch, 'complete/witness direct acceleration ranks:', len(pairs), 'pairs,', sorted(set(pairs)))


if __name__ == '__main__':
    main()
