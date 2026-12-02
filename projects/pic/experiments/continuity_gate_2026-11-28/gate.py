"""Test observed channel-to-axis assignments for resolved spatial flux cancellation."""
from functools import cache
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'ns_selection_confirmation_2026-11-24'))
from continuity_axes import face_differences

WIDTHS = (4, 8, 16)
QUARTERS = 4
RESOLUTION = 0.05


def rms(arr):
    return np.sqrt(np.mean(np.square(arr)))


def noise_scale(field):
    diff = np.diff(field, n=4, axis=0)
    return np.median(np.abs(diff - np.median(diff))) / (0.67448975 * np.sqrt(70))


def face_noise(width, spacing, sigma):
    return np.sqrt(2 * width - 1) * spacing * sigma


@cache
def noise_multiplier(samples, comparisons):
    return np.sqrt(chi2.isf(0.01 / comparisons, samples) / samples)


def measure(fields, x, y, *, quadrature_components=False):
    dx, dy = np.diff(x), np.diff(y)
    if not (len(x) > max(WIDTHS) and len(y) > max(WIDTHS)
            and np.allclose(dx, dx[0]) and np.allclose(dy, dy[0]) and min(dx[0], dy[0]) > 0):
        raise ValueError('Expected increasing uniform spatial grids spanning each box width')
    shape = next(iter(fields.values())).shape
    if (shape[1:] != (len(y), len(x)) or shape[0] <= 4
            or any(f.shape != shape or not np.isfinite(f).all() for f in fields.values())):
        raise ValueError('Expected aligned finite fields with shape (time, y, x)')
    sigma = {key: noise_scale(f) for key, f in fields.items()}
    amplitude = {key: np.abs(f).max() for key, f in fields.items()}
    pairs = list(permutations(fields, 2))
    comparisons = len(pairs) * QUARTERS * len(WIDTHS)
    rows = []
    for width in WIDTHS:
        fine = {k: face_differences(f, x, y, width) for k, f in fields.items()}
        coarse = {k: face_differences(f[:, ::2, ::2], x[::2], y[::2], width // 2)
                  for k, f in fields.items()}
        for a, b in pairs:
            flux_x, flux_y = fine[a][0], fine[b][1]
            diff_x = (flux_x - coarse[a][0])[:, ::2, ::2]
            diff_y = (flux_y - coarse[b][1])[:, ::2, ::2]
            noise_x = face_noise(width, dy[0], sigma[a])
            noise_y = face_noise(width, dx[0], sigma[b])
            noise = np.hypot(noise_x, noise_y)
            # Cumulative quadrature traverses up to a whole domain before differencing.
            floor = 128 * np.finfo(float).eps * (np.ptp(y)*amplitude[a] + np.ptp(x)*amplitude[b])
            quarters = np.array_split(np.arange(shape[0]), QUARTERS)
            for quarter, idx in enumerate(quarters, 1):
                sl = slice(idx[0], idx[-1] + 1)
                all_x, all_y = flux_x[sl], flux_y[sl]
                total = np.abs(all_x).sum() + np.abs(all_y).sum()
                fx, fy = all_x[:, ::2, ::2], all_y[:, ::2, ::2]
                residual, activity = rms(fx + fy), rms(fx) + rms(fy)
                rms_x, rms_y = rms(diff_x[sl]), rms(diff_y[sl])
                quadrature = 2 / 3 * (rms_x + rms_y)
                noise_bound = noise * noise_multiplier(fx.size, comparisons)
                bound = noise_bound + quadrature + floor
                rows.append(dict(x_field=a, y_field=b, width=width, quarter=quarter, samples=fx.size,
                                 relative_l1=np.abs(all_x+all_y).sum()/total if total else None,
                                 sigma_x=sigma[a], sigma_y=sigma[b], residual=residual, activity=activity,
                                 noise_bound=noise_bound, quadrature=quadrature, roundoff=floor, bound=bound,
                                 compatible=residual <= bound,
                                 resolved=activity > floor and residual + bound <= RESOLUTION * activity))
                if quadrature_components:
                    rows[-1].update(diff_rms_x=rms_x, diff_rms_y=rms_y, diff_noise_x=noise_x,
                                    diff_noise_y=noise_y)
    return rows


def decisions(rows):
    by_pair = {}
    for r in rows:
        by_pair.setdefault((r['x_field'], r['y_field']), {})[r['width'], r['quarter']] = r
    relative, admissible = [], []
    for pair, cells in by_pair.items():
        if all(r['relative_l1'] is not None and other[cell]['relative_l1'] is not None
               and r['relative_l1'] < other[cell]['relative_l1']
               for cell, r in cells.items() for key, other in by_pair.items() if key != pair):
            relative.append(pair)
        if (all(r['compatible'] for r in cells.values()) and
                all(any(cells[w, q]['resolved'] for w in WIDTHS) for q in range(1, QUARTERS+1))):
            admissible.append(pair)
    return relative, admissible
