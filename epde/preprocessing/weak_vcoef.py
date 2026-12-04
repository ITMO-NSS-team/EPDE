"""Weak measurements of an additive physical DCT-II coefficient field."""

from math import comb

import numpy as np

from epde.preprocessing import weak_form as wf


def field_modes(field, k_max=6):
    """Native Taylor-microscale rule on the whole measured field in sample units."""
    from epde.operators.common.stability import taylor_microscale
    scales = [taylor_microscale(field, field.shape, axis) for axis in range(field.ndim)]
    if all(not np.isfinite(scale) for scale in scales):
        return tuple(min(n, 3, k_max) for n in field.shape)
    return tuple(min(n, k_max, max(2, int(np.ceil(n / scale)) + 1
                                    if np.isfinite(scale) and scale > 0 else 2))
                 for n, scale in zip(field.shape, scales))


def basis_modes(modes):
    return [(axis, k) for axis, count in enumerate(modes) for k in range(1, count)]


def expanded_column(term, fields, plan, modes, constant):
    """Integrate each term with B*psi as test function on the native windows.

    For an IBP monomial containing D^g psi on the mode axis we evaluate
    sum_r binomial(g,r) B^(r) D^(g-r) psi. B is an analytic DCT-II
    cosine in physical coordinates. The constant column is supplied by
    the original measurement, including its literal unit intercept.
    """
    monos = term.monomials(psi_cap=plan.q)
    kernels = wf.window_kernels(plan.ms, fields.steps, plan.q, wf.psi_orders(monos, fields.D))
    modes_list = basis_modes(modes)
    result = np.zeros((len(constant), 1 + len(modes_list)))
    result[:, 0] = constant
    for (data, coords, orders), factor in monos.items():
        signal = wf._crop(fields.point(data, coords, term.opaque), plan.cut)
        partial = {}
        for index, (axis, k) in enumerate(modes_list, start=1):
            # The basis depends on one axis. Integrate all the other axes
            # once per monomial before multiplying by its derivatives.
            if axis not in partial:
                other_ms = tuple(0 if d == axis else m for d, m in enumerate(plan.ms))
                partial[axis] = wf.wint_s(signal, orders, other_ms, plan.ss, kernels)
            axis_ms = tuple(m if d == axis else 0 for d, m in enumerate(plan.ms))
            n = fields.shape[axis]
            omega = np.pi * k / (n * fields.steps[axis])
            phase = np.pi * k * (np.arange(n) + 0.5) / n
            cut = plan.cut[axis]
            phase = phase[cut:n-cut]
            shape = [1] * fields.D
            shape[axis] = -1
            for r in range(orders[axis] + 1):
                basis_deriv = np.sqrt(2.) * omega ** r * np.cos(phase + r * np.pi / 2)
                psi = list(orders)
                psi[axis] -= r
                values = wf.wint_s(partial[axis] * basis_deriv.reshape(shape), psi, axis_ms, plan.ss, kernels)
                result[:, index] += (factor * comb(orders[axis], r)) * values.reshape(-1)
    return result
