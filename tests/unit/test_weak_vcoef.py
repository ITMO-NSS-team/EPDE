"""Physical basis products and live entry points of weak varying-coefficient scoring."""
import random

import numpy as np
import pytest

import epde
from epde import globals as gv
from epde.interface.search_config import load_search_config
from epde.operators.common.objectives import Instability
from epde.preprocessing import weak_form as wf
from epde.preprocessing.weak_vcoef import expanded_column, field_modes


def test_manufactured_second_derivative_variable_coefficient():
    x = np.linspace(-3, 3, 1001)
    u = np.sin(2*x)
    fields = wf.Fields({'u': u}, [x])
    plan = wf.WindowPlan(1, (3,), (70,), (6,), (3,), wf.lattice_shape((995,), (70,), (6,)), 0.)
    term = wf.WeakTerm([('u', (2,))], (0,))
    const, _ = wf.weak_matrix([term.monomials(plan.q)], [()], fields, plan.cut, plan.ms, plan.ss, plan.q)
    cols = expanded_column(term, fields, plan, (3,), const[:, 0])
    np.testing.assert_array_equal(cols[:, 0], const[:, 0])
    basis = np.sqrt(2)*np.cos(np.pi*(np.arange(len(x)) + .5)/len(x))
    coefficient = 2.0 + .35*basis
    kernels = wf.window_kernels(plan.ms, fields.steps, plan.q, (0,))
    target = wf.wint_s((coefficient*(-4*u))[3:-3], (0,), plan.ms, plan.ss, kernels)
    np.testing.assert_allclose(cols[:, :2] @ [2., .35], target, atol=1e-7)
    np.testing.assert_allclose(np.linalg.lstsq(cols, target, rcond=None)[0], [2., .35, 0.], atol=1e-7)
    from epde.operators.common.weak_vcoef import WeakVaryingCoefSetup
    mode_k = np.arange(cols.shape[1])
    const_setup = WeakVaryingCoefSetup([cols], mode_k, 2*cols[:, 0], np.ones(len(target)), plan.shape)
    varied_setup = WeakVaryingCoefSetup([cols], mode_k, target, np.ones(len(target)), plan.shape)
    assert const_setup.score()[0] < 1e-14
    assert .02 < varied_setup.score()[0] < .04
    center_basis = basis[3 + 70 + np.arange(len(target))*6]
    assert np.max(np.abs(cols[:, 1] - center_basis*cols[:, 0])) > .005
    assert field_modes(np.ones((1, 7))) == (1, 3)


def test_coordinate_times_nonlinear_flux_on_two_physical_axes():
    time, x = np.linspace(0, 2, 101), np.linspace(-2, 3, 161)
    T, X = np.meshgrid(time, x, indexing='ij')
    u = (1 + T) * np.sin(X)
    fields = wf.Fields({'u': u}, [time, x])
    term = wf.WeakTerm([('u', (0, 0)), ('u', (0, 1))], (0, 1))
    plan = wf.WindowPlan(2, (1, 2), (5, 10), (3, 4), (2, 3),
                         wf.lattice_shape((97, 155), (5, 10), (3, 4)), 0.)
    native, _ = wf.weak_matrix([term.monomials(plan.q)], [()], fields, plan.cut, plan.ms, plan.ss, plan.q)
    cols = expanded_column(term, fields, plan, (2, 2), native[:, 0])
    kernels = wf.window_kernels(plan.ms, fields.steps, plan.q, (0, 0))
    for axis, n in enumerate((len(time), len(x))):
        basis = np.sqrt(2)*np.cos(np.pi*(np.arange(n) + .5)/n)
        basis = basis[:, None] if axis == 0 else basis[None, :]
        truth = basis * X * u * (1 + T) * np.cos(X)
        target = wf.wint_s(truth[2:-2, 3:-3], (0, 0), plan.ms, plan.ss, kernels)
        np.testing.assert_allclose(cols[:, axis + 1], target.ravel(), atol=1e-7)


@pytest.mark.parametrize('selection,joint,per_record', [
    ('plain', False, False), ('assignment', False, False), ('repair', False, False),
    ('plain', True, False), ('assignment', True, False), ('assignment', True, True)])
def test_live_weak_vcoef_matches_cold_reduction(selection, joint, per_record):
    from epde.operators.common.objectives import FitContext
    from epde.operators.common.weak_vcoef import equation_setup
    random.seed(10)
    np.random.seed(10)
    t = np.linspace(0., 12., 600)
    options = dict(engine='nsga2', multisample_discrepancy='per_record') if per_record else {}
    search = epde.EpdeSearch(evaluation_form='weak', instability_metric='vcoef_weak',
                             system_rps_mode=selection, population_size=6, training_epochs=0, memory_for_cache=2,
                             multisample_mode='joint' if joint else 'mean',
                             equation_terms_max_number=3, equation_factors_max_number=1,
                             verbose_params={'show_iter_idx': False}, **options)
    search.set_preprocessor(default_preprocessor_type='FD', preprocessor_kwargs={})
    try:
        domain = search.createDomain(t, ID=0)[1]
        data = search.createTrajectory({'u': np.sin(2*t) + .5*np.cos(2*t)}, domain, cache_id=0)[1]
        samples = [data]
        if joint:
            t2 = np.linspace(0., 3., 350)
            second = search.createDomain(t2, ID=1)[1]
            samples.append(search.createTrajectory({'u': np.cos(2*t2)}, second, cache_id=1)[1])
        search.fit(data=samples, max_deriv_order=(2,))
        equations = [eq for solution in search.optimizer.pareto_levels.population for eq in solution.vals
                     if np.any(eq.weights_internal[:-1])]
        assert equations
        for eq in equations:
            y, _ = eq.evaluate()
            rows = gv.samples_manager.evaluation_rows
            weights = rows.weights('u')
            active = np.array(eq.weights_internal) != 0
            local = [np.sum(equation_setup(eq, key, y[key], weights[key]).score(active)) for key in sorted(y)]
            direct = np.mean(local)
            ctx = FitContext(weights, rows.shapes('u'), 0.2, False)
            np.testing.assert_allclose(eq.coefficients_stability, direct, rtol=1e-8, atol=1e-12)
            if per_record:
                np.testing.assert_allclose(eq._record_instability, local, rtol=1e-8, atol=1e-12)
            eq._cached_vc_score = None
            np.testing.assert_allclose(Instability().compute(eq, ctx), direct, rtol=1e-10)
            if per_record:
                np.testing.assert_allclose(eq._record_instability, local, rtol=1e-10)
    finally:
        gv.samples_manager.reset()


def test_weak_vcoef_is_opt_in():
    assert load_search_config().objectives.instability_metric == 'dyad'
    with pytest.raises(ValueError, match='requires'):
        load_search_config(None, {'evaluation_form':'strong', 'instability_metric':'vcoef_weak'})
