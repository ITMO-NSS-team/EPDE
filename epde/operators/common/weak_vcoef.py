"""Native varying-coefficient estimator with weakly integrated design columns."""
import numpy as np

from epde.operators.common.stability import VaryingCoefSetup
from epde.structure.evaluation_rows import current_rows


class WeakVaryingCoefSetup(VaryingCoefSetup):
    """Native score and regularization on a pre-integrated feature-major design."""

    def __init__(self, columns, mode_k, target, weights, grid_shape):
        phi = np.column_stack(columns)
        w = np.asarray(weights, dtype=float).reshape(-1)
        y = np.asarray(target, dtype=float).reshape(-1)
        self.G = phi.T @ (w[:, None] * phi)
        self.Phiy = phi.T @ (w * y)
        self.yWy = float(y @ (w * y))
        self.basis_mode_k = mode_k
        self.B, self.n_features = len(mode_k), len(columns)
        self.grid_shape, self.N_eff = tuple(grid_shape), float(w.sum())
        self.freq_coef, self.mode_decouple = self.FREQ_COEF, self.MODE_DECOUPLE
        self.eps_rel, self._Bvals = 1e-6, None


def equation_setup(equation, key, target, sample_weights, *, context=None):
    rows = current_rows(context)
    if getattr(rows, 'form', None) != 'weak':
        raise ValueError("vcoef_weak requires full weak rows")
    slot = equation.main_var_to_explain
    features = [term for i, term in enumerate(equation.structure) if i != equation.target_idx]
    columns = [rows.varying_columns(term, slot, key, context=context) for term in [*features, None]]
    return WeakVaryingCoefSetup([block for block, _ in columns], columns[0][1],
                                target, sample_weights, rows.shapes(slot)[key])
