"""The full clean Lorenz record and listed supports from the historical scorer."""

import os
from pathlib import Path

import numpy as np


def load(name):
    if name != 'lorenz':
        raise KeyError(name)
    default_data = Path(__file__).resolve().parents[3] / 'data'
    folder = Path(os.environ.get('EPDE_HISTORICAL_SCORE_DATA', default_data)) / 'lorenz'
    values = np.load(folder / 'lorenz.npy')
    return [np.load(folder / 't.npy')], {key: values[:, i] for i, key in enumerate(('u', 'v', 'w'))}


def truth_forms(name):
    if name != 'lorenz':
        raise KeyError(name)
    return {
        'u': [('exact', 'du/dx0', ['u', 'v'])],
        'v': [('exact', 'dv/dx0', ['u', 'u*w', 'v'])],
        'w': [('exact', 'dw/dx0', ['u*v', 'w'])],
    }
