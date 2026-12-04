"""Numerical Pareto comparisons independent of the search engine and equation labels."""

import numpy as np


def nondominated_mask(values):
    """Strict minimization of equally sized objective vectors, with ties in input order."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError('Expected one nonempty objective vector per candidate')
    if not len(values):
        return np.zeros(0, dtype=bool)

    # Unique rows are lexicographically ordered. Only an earlier row can dominate,
    # and two distinct rows that compare <= already differ strictly somewhere.
    rows, inverse = np.unique(values, axis=0, return_inverse=True)
    if rows.shape[1] == 2 and not np.isnan(rows).any():
        keep = np.r_[True, rows[1:, 1] < np.minimum.accumulate(rows[:-1, 1])]
    else:
        keep = np.zeros(len(rows), dtype=bool)
        front = np.empty_like(rows)
        size = 0
        for index, row in enumerate(rows):
            if not np.any(np.all(front[:size] <= row, axis=1)):
                keep[index] = True
                front[size] = row
                size += 1
    return keep[inverse.ravel()]
