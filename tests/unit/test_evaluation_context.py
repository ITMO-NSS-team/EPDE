"""Numerical measurements belong to the explicit discovery context."""

import gc
import weakref
from collections import OrderedDict
from copy import deepcopy

import numpy as np
import pytest

from epde import CustomTokens, EpdeSearch, TrajectoryData, TrigonometricTokens
from epde import _loop_stats
import epde.globals as state
from epde.evaluators import CustomEvaluator
from epde.interface.runtime import search_operation
from epde.interface.search_config import active_config
from epde.operators.common import plain_fit, right_part_selection as rps
from epde.operators.common.coeff_calculation import LinRegBasedCoeffsEquation
from epde.operators.common.fitness import SolverFreeFitness
from epde.operators.common.objectives import Discrepancy, Instability
from epde.operators.common.right_part_selection import EqRightPartSelector
from epde.operators.utils.template import add_base_param_to_operator
from epde.preprocessing.weak_form import window_kernels
from epde.structure.main_structures import Equation, SoEq, Term


RECORD = 'shared-id'
GRID = np.linspace(0., 9., 161)
FREQUENCY = 1.22


def _search(form='strong', boundary_width=2, instability_metric='dyad', system_rps_mode='plain', **options):
    return EpdeSearch(evaluation_form=form, system_rps_mode=system_rps_mode, engine='nsga2',
                      default_preprocessor_type='FD', boundary_width=boundary_width,
                      data_fun_pow=1, instability_metric=instability_metric, weak_window_gate='off',
                      multisample_discrepancy='mean', **options)


def _prepare(search, scale, grid=GRID, additional_tokens=()):
    data = TrajectoryData({'t': grid}, {'u': scale * np.sin(grid)},
                          derivatives={'u': (scale * np.cos(grid))[:, None]},
                          derivative_orders=(1,), external_inputs={'g': scale * np.sin(2 * grid)},
                          trajectory_id=RECORD)
    trig = TrigonometricTokens(freq=(1., 3.), meaningful=True, fit_frequencies=False)
    search.create_pool(data, max_deriv_order=(1,), additional_tokens=[trig, *additional_tokens])
    return _build_rows(search)


@search_operation
def _build_rows(search):
    search._prepare_evaluation_rows()
    context = search._evaluation_context
    assert context.manager is state.samples_manager
    return context


def _term(search, label):
    return Term(search.pool, passed_term=[search.pool.create(label=label, power=1)[1]])


def _equation(search):
    parameters = {'max_terms_number': {'value': 2, 'optimizable': False},
                  'max_factors_in_term': {'value': 1, 'optimizable': False}}
    equation = Equation(search.pool, [_term(search, 'du/dx0'), _term(search, 'g')], 'u', parameters)
    equation.target_idx = 0
    return equation


def _values(equation, context):
    target, features = equation.evaluate(context=context)
    assert set(target) == set(features) == {RECORD}
    return target[RECORD], features[RECORD][:, 0]


def _weak_integral(rows, points, derivative=0):
    plan = rows.plans[RECORD, 'u']
    half_width, = plan.ms
    stride, = plan.ss
    cut, = plan.cut
    kernel = window_kernels(plan.ms, rows.fields[RECORD].steps, plan.q, (derivative,))[0][derivative]
    interior = points[cut:len(points) - cut]
    windows = np.lib.stride_tricks.sliding_window_view(interior, 2 * half_width + 1)[::stride]
    return (-1) ** derivative * (windows @ kernel)


def _expected(form, context, scale, grid=GRID):
    if form == 'strong':
        return scale * np.cos(grid[2:-2]), scale * np.sin(2 * grid[2:-2])
    return (_weak_integral(context.rows, scale * np.sin(grid), derivative=1),
            _weak_integral(context.rows, scale * np.sin(2 * grid)))


@pytest.mark.parametrize('form_a,form_b', [('strong', 'strong'), ('weak', 'weak'),
                                         ('strong', 'weak'), ('weak', 'strong')])
def test_same_equation_uses_explicit_observations_with_another_search_active(form_a, form_b):
    with _search(form_a) as first, _search(form_b) as second:
        context_a = _prepare(first, 1.)
        equation = _equation(first)
        context_b = _prepare(second, 3.)

        # Both requests have the same trajectory, factor labels and coordinate grid.
        # The first access to A's columns happens while B is active.
        for form, context, scale in [(form_a, context_a, 1.), (form_b, context_b, 3.), (form_a, context_a, 1.)]:
            assert state.samples_manager is context_b.manager
            measured = _values(equation, context)
            for actual, expected in zip(measured, _expected(form, context, scale)):
                np.testing.assert_allclose(actual, expected, atol=1e-12)
            np.testing.assert_array_equal(equation.structure[1].evaluate(slot='u', context=context)[RECORD],
                                          measured[1])
        assert state.samples_manager is context_b.manager


def test_strong_trigonometric_factor_uses_the_explicit_masked_grid():
    with _search(boundary_width=2) as first, _search(boundary_width=5) as second:
        context_a = _prepare(first, 1.)
        factor = first.pool.create(label='cos', power=1, freq=FREQUENCY, dim=0)[1]
        context_b = _prepare(second, 3.)

        np.testing.assert_allclose(factor.evaluate(context=context_a)[RECORD],
                                   np.cos(FREQUENCY * GRID[2:-2]), atol=1e-12)
        np.testing.assert_allclose(factor.evaluate(context=context_b)[RECORD],
                                   np.cos(FREQUENCY * GRID[5:-5]), atol=1e-12)
        assert state.samples_manager is context_b.manager


def test_weak_opaque_evaluator_uses_the_explicit_full_grid():
    with _search('weak') as first, _search('weak') as second:
        context_a = _prepare(first, 1.)
        factor = first.pool.create(label='cos', power=1, freq=FREQUENCY, dim=0)[1]
        term = Term(first.pool, passed_term=[factor])
        shifted = GRID + 0.4
        context_b = _prepare(second, 3., grid=shifted)

        for context, grid in [(context_a, GRID), (context_b, shifted)]:
            expected = _weak_integral(context.rows, np.cos(FREQUENCY * grid))
            np.testing.assert_allclose(term.evaluate(slot='u', context=context)[RECORD], expected, atol=1e-12)
        assert state.samples_manager is context_b.manager


def test_legacy_weak_callback_reads_explicit_bindings_and_restores_the_active_search():
    def legacy_carrier(_grid, power):
        points, = state.samples_manager.grids()[RECORD]
        return np.cos(FREQUENCY * points) ** power

    evaluator = CustomEvaluator(legacy_carrier, ['power'], native_vectorized=True)
    carrier = CustomTokens('carrier', ['carrier'], evaluator, {'power': (1, 1)}, {'power': 0})
    with _search('weak') as first, _search('weak') as second:
        context_a = _prepare(first, 1., additional_tokens=[carrier])
        term = _term(first, 'carrier')
        context_b = _prepare(second, 3., grid=GRID + 0.4, additional_tokens=[carrier])

        expected = _weak_integral(context_a.rows, np.cos(FREQUENCY * GRID))
        np.testing.assert_allclose(term.evaluate(slot='u', context=context_a)[RECORD], expected, atol=1e-12)
        assert state.samples_manager is context_b.manager


def test_rebind_and_weak_row_rebuild_invalidate_warm_equation_values():
    with _search('weak') as search:
        context = _prepare(search, 1.)
        equation = _equation(search)
        original_rows = context.rows
        original_generation = context.generation
        _values(equation, context)
        context.plain_fits = {'old fit': object()}

        rebound = _prepare(search, 2.)
        assert rebound.rows is not original_rows
        assert rebound.generation != original_generation
        assert rebound.plain_fits is None
        measured = _values(equation, rebound)
        for actual, expected in zip(measured, _expected('weak', rebound, 2.)):
            np.testing.assert_allclose(actual, expected, atol=1e-12)

        previous_rows = rebound.rows
        previous_generation = rebound.generation
        rebound.plain_fits = {'old rows': object()}
        rebuilt = _build_rows(search)
        assert rebuilt.rows is not previous_rows
        assert rebuilt.generation != previous_generation
        assert not rebuilt.plain_fits
        for actual, previous in zip(_values(equation, rebuilt), measured):
            np.testing.assert_array_equal(actual, previous)
            assert not np.shares_memory(actual, previous)


def test_releasing_pointwise_tensors_preserves_weak_measurements():
    with _search('weak') as search:
        context = _prepare(search, 1.)
        equation = _equation(search)
        rows = context.rows
        generation = context.generation

        state.release_tensor_cache()

        assert context.rows is rows
        assert context.generation == generation
        for actual, expected in zip(_values(equation, context), _expected('weak', context, 1.)):
            np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_close_releases_one_search_and_equation_copies_do_not_own_its_context():
    with _search('weak') as second:
        with _search('weak') as first:
            context_a = _prepare(first, 1.)
            equation = _equation(first)
            _values(equation, context_a)
            clone = deepcopy(equation)
            assert not clone._eval_cache
            context_ref = weakref.ref(context_a)
            context_a.plain_fits = {'fit A': object()}

            context_b = _prepare(second, 3.)
            context_b.plain_fits = b_fits = {'fit B': object()}
            expected = _values(clone, context_b)
            b_rows = context_b.rows
            b_generation = context_b.generation

        assert first._evaluation_context.rows is None
        assert not first._evaluation_context.manager.trajecatoryIDs
        assert first._evaluation_context.plain_fits is None
        assert context_b.rows is b_rows
        assert context_b.generation == b_generation
        assert context_b.plain_fits is b_fits and 'fit B' in b_fits

        _ = second.cache  # Switch the legacy binding away from the closed search.
        del first, context_a
        gc.collect()
        assert context_ref() is None

        for actual, baseline in zip(_values(clone, context_b), expected):
            np.testing.assert_array_equal(actual, baseline)


def test_restoring_pending_siblings_does_not_observe_a_second_fit():
    from epde.structure.evaluation_rows import EvaluationContext

    class Member:
        pass

    context = EvaluationContext(None)
    parent, sibling = Member(), Member()
    plain_fit._hand_over(parent, [sibling], context=context)
    saved = plain_fit.checkpoint_state(context)
    assert plain_fit.take_siblings(parent, context=context) == [sibling]

    seen = []
    observer = plain_fit.evaluated_system_observer.set(seen.append)
    try:
        plain_fit.restore_checkpoint_state(saved, context)
    finally:
        plain_fit.evaluated_system_observer.reset(observer)
    assert seen == []
    assert plain_fit.pending_siblings(parent, context=context) == (sibling,)
    assert plain_fit.take_siblings(parent, context=context) == [sibling]
    assert plain_fit.pending_siblings(parent, context=context) == ()


def test_plain_fit_state_survives_operations_on_another_search():
    with _search() as first, _search() as second:
        context_a = _prepare(first, 1.)
        context_b = _prepare(second, 3.)
        equation = _equation(first)
        sibling_a, sibling_b = deepcopy(equation), deepcopy(equation)

        plain_fit.start_fit(7, context=context_a)
        plain_fit.start_fit(7, context=context_b)
        plain_fit._hand_over(equation, [sibling_a], context=context_a)
        plain_fit._check_plain_tokens(equation, context=context_a)
        assert plain_fit.take_siblings(equation, context=context_b) == []
        assert not context_b.plain_state.tokens

        plain_fit._hand_over(equation, [sibling_b], context=context_b)
        plain_fit._check_plain_tokens(equation, context=context_b)
        assert plain_fit.take_siblings(equation, context=context_a)[0] is sibling_a
        plain_fit._hand_over(equation, [sibling_a], context=context_a)

        rng_a = context_a.plain_state.order_rng
        rng_b = context_b.plain_state.order_rng
        expected_b = deepcopy(rng_b).permutation(12)
        np.testing.assert_array_equal(rng_a.permutation(12), expected_b)
        rng_a.permutation(12)
        expected_a = deepcopy(rng_a).permutation(12)

        _build_rows(first)
        assert plain_fit.take_siblings(equation, context=context_a) == []
        assert context_a.plain_state.tokens
        assert context_a.plain_state.order_rng is rng_a
        np.testing.assert_array_equal(rng_a.permutation(12), expected_a)

        plain_fit._hand_over(equation, [sibling_a], context=context_a)
        assert _prepare(first, 2.) is context_a
        assert not context_a.plain_state.tokens
        assert plain_fit.take_siblings(equation, context=context_a) == []
        assert context_a.plain_state.order_rng is None

        plain_fit.start_fit(19, context=context_a)
        plain_fit._hand_over(equation, [sibling_a], context=context_a)
        plain_fit._check_plain_tokens(equation, context=context_a)
        first.close()
        assert not context_a.plain_state.tokens
        assert plain_fit.take_siblings(equation, context=context_a) == []
        assert context_a.plain_state.order_rng is None

        assert context_b.plain_state.tokens
        assert plain_fit.take_siblings(equation, context=context_b)[0] is sibling_b
        assert context_b.plain_state.order_rng is rng_b
        np.testing.assert_array_equal(rng_b.permutation(12), expected_b)


def _prepare_fit(search, slope):
    points = np.sin(2 * GRID)
    observed = -0.5 * slope * np.cos(2 * GRID) + 0.2 * np.sin(GRID) + 0.45 * GRID
    derivative = slope * points + 0.2 * np.cos(GRID) + 0.45
    data = TrajectoryData({'t': GRID}, {'u': observed}, derivatives={'u': derivative[:, None]},
                          derivative_orders=(1,), external_inputs={'g': points}, trajectory_id=RECORD)
    search.create_pool(data, max_deriv_order=(1,))
    return _build_rows(search)


def _host():
    discrepancy = Discrepancy()
    host = SolverFreeFitness(['penalty_coeff'], objectives=[discrepancy, Instability()], primary=discrepancy)
    add_base_param_to_operator(host, {})
    return host


def _fit_result(equation, host):
    scores = np.array([getattr(equation, objective.value_attr) for objective in host.objectives])
    assert np.isfinite(scores).all()
    return equation.weights_final.copy(), scores


def _assignment_candidates(equation, **kwargs):
    return rps._equation_variants(equation, equation.target, frozenset(),
                                  LinRegBasedCoeffsEquation(), {}, _host(), {}, **kwargs)


def _assignment_results(candidates, context):
    assert candidates
    results = []
    for candidate in candidates:
        fit = candidate.materialize()
        assert fit is not None and candidate.materialize() is fit
        assert fit._plain_fit_generation == context.generation
        results.append((fit.target.name, fit.terms_labels, fit.weights_final.tolist(),
                        candidate.fitness_value, candidate.coefficients_stability,
                        fit.fitness_value, fit.coefficients_stability))
    return results


def test_deferred_assignment_materializes_on_original_observations():
    with _search(system_rps_mode='assignment') as first, _search(system_rps_mode='assignment') as second:
        owner = _prepare_fit(first, 1.3)
        expected = _assignment_results(_assignment_candidates(_equation(first)), owner)
        pending = _assignment_candidates(_equation(first))
        other = _prepare_fit(second, -2.1)
        other_result = _assignment_results(_assignment_candidates(_equation(second)), other)
        assert expected[0][2] != other_result[0][2]
        assert expected == _assignment_results(pending, owner)
        assert state.samples_manager is other.manager


@pytest.mark.parametrize(('form_a', 'form_b'), [('strong', 'weak'), ('weak', 'strong')])
def test_assignment_screen_and_fit_use_explicit_observations(form_a, form_b):
    options = dict(system_rps_mode='assignment',
                   system_rps_params={'selected_terms_max_number': 2, 'screen_size': 1})
    with _search(form_a, **options) as first, _search(form_b, **options) as second:
        owner = _prepare_fit(first, 1.3)
        equation = _equation(first)
        reference_screen = rps._ScreenCallState([equation], 2, 1, dyad_memo=True)
        expected = _assignment_results(_assignment_candidates(
            equation, screen_state=reference_screen, equation_index=0), owner)
        other = _prepare_fit(second, -2.1)
        screen = rps._ScreenCallState([equation], 2, 1, dyad_memo=True, context=owner)
        actual = _assignment_candidates(equation, screen_state=screen, equation_index=0, context=owner)
        assert _assignment_results(actual, owner) == expected
        assert screen.stats == reference_screen.stats
        assert screen.stats['searches'] and screen.stats['dyad_scored']
        assert state.samples_manager is other.manager


def test_rebinding_observations_expires_unbuilt_assignment():
    with _search(system_rps_mode='assignment') as search:
        _prepare_fit(search, 1.3)
        equation = _equation(search)
        screen = rps._ScreenCallState([equation], 2, 1)
        pending = _assignment_candidates(equation)
        assert pending
        _prepare_fit(search, -2.1)
        with pytest.raises(ValueError, match='observations'):
            pending[0].materialize()
        with pytest.raises(ValueError, match='observations'):
            _assignment_candidates(_equation(search), screen_state=screen, equation_index=0)


def test_deferred_assignment_restores_active_search_when_legacy_hook_raises(monkeypatch):
    with _search(system_rps_mode='assignment') as first, _search(system_rps_mode='assignment') as second:
        owner = _prepare_fit(first, 1.3)
        pending = _assignment_candidates(_equation(first))
        other = _prepare_fit(second, -2.1)

        def fail(self, variant, arguments):
            assert state.samples_manager is owner.manager
            raise RuntimeError('custom coefficient hook failed')

        with monkeypatch.context() as patch:
            patch.setattr(LinRegBasedCoeffsEquation, 'apply', fail)
            with pytest.raises(RuntimeError, match='custom coefficient hook failed'):
                pending[0].materialize()
        assert state.samples_manager is other.manager
        assert pending[0].materialize()._plain_fit_generation == owner.generation
        assert state.samples_manager is other.manager


def test_materialized_assignment_candidate_releases_its_context():
    with _search(system_rps_mode='assignment') as other:
        with _search(system_rps_mode='assignment') as search:
            owner = _prepare_fit(search, 1.3)
            owner_ref = weakref.ref(owner)
            candidate = _assignment_candidates(_equation(search))[0]
            fit = candidate.materialize()
        _ = other.cache
        del search, owner
        gc.collect()
        assert owner_ref() is None
        assert candidate.materialize() is fit


@pytest.mark.parametrize(('metric_a', 'metric_b'), [('dyad', 'vcoef'), ('vcoef', 'dyad')])
def test_joint_assignment_scoring_uses_owners_instability_metric(metric_a, metric_b):
    from epde.operators.common.multisample import joint_instability_table

    with _search(instability_metric=metric_a) as first, _search(instability_metric=metric_b) as second:
        owner = _prepare_fit(first, 1.3)
        target, column = _values(_equation(first), owner)
        weights = owner.row_weights('u')[RECORD]
        samples = [(RECORD, column[:, None], target, weights)]
        shapes = owner.row_shapes('u')
        coefficients = np.array([[1.3, 0.45]])
        args = samples, coefficients, shapes
        expected = joint_instability_table(*args, main_var='u')
        other = _prepare_fit(second, -2.1)
        assert not np.allclose(joint_instability_table(*args, main_var='u'), expected)
        actual = joint_instability_table(*args, main_var='u', context=owner)
        np.testing.assert_array_equal(actual, expected)
        assert state.samples_manager is other.manager


def _fit(equation, *, context=None):
    host = _host()
    version, = plain_fit._linear_versions(equation, 2, LinRegBasedCoeffsEquation(), {}, host, {},
                                          intercept=True, context=context)
    return _fit_result(version, host)


def test_interleaved_native_fits_match_each_search_and_restore_active_bindings():
    with _search(instability_metric='dyad') as first, _search(instability_metric='vcoef') as second:
        context_a = _prepare_fit(first, 1.3)
        equation = _equation(first)
        reference_a = _fit(_equation(first))
        context_b = _prepare_fit(second, -2.1)
        reference_b = _fit(_equation(second))
        assert not np.allclose(reference_a[0], reference_b[0])
        assert np.all(np.abs(reference_a[1] - reference_b[1]) > 1e-12)

        context_a.plain_fits, context_b.plain_fits = OrderedDict(), OrderedDict()
        config_b = active_config()
        tensor_cache_b = state.tensor_cache
        grid_cache_b = state.grid_cache
        for context, reference in [(context_a, reference_a), (context_b, reference_b), (context_a, reference_a)]:
            for actual, independent in zip(_fit(equation, context=context), reference):
                np.testing.assert_array_equal(actual, independent)
            assert state.samples_manager is context_b.manager
            assert state.tensor_cache is tensor_cache_b
            assert state.grid_cache is grid_cache_b
            assert active_config() is config_b
        assert len(context_a.plain_fits) == len(context_b.plain_fits) == 1


def _system(search):
    equation = _equation(search)
    system = SoEq(search.pool, equation.metaparameters)
    system.use_default_multiobjective_function()
    system.create(passed_equations=[equation])
    return system


def test_apply_plain_refits_a_system_from_another_generation_only_once(monkeypatch):
    host = _host()
    selector = EqRightPartSelector()
    selector.set_suboperators({'fitness_calculation': host, 'coeff_calc': LinRegBasedCoeffsEquation()})

    with _search(equation_terms_max_number=2) as first, _search(equation_terms_max_number=2) as second:
        context_a = _prepare_fit(first, 1.3)
        transferred = _system(first)
        plain_fit.apply_plain(transferred, selector, {}, context=context_a)
        fitted_a = transferred.vals['u']
        target_a = fitted_a.target.factors_labels
        assert fitted_a._plain_fit_generation == context_a.generation
        result_a = _fit_result(fitted_a, host)

        context_b = _prepare_fit(second, -2.1)
        fresh_b = _system(second)
        plain_fit.apply_plain(fresh_b, selector, {}, context=context_b)
        fitted_b = fresh_b.vals['u']
        result_b = _fit_result(fitted_b, host)
        assert not np.allclose(result_a[0], result_b[0])
        assert np.all(np.abs(result_a[1] - result_b[1]) > 1e-12)

        requests = []
        monkeypatch.setattr(_loop_stats, 'record', lambda site, *_: requests.append(site))
        plain_fit.apply_plain(transferred, selector, {}, context=context_b)
        refit = transferred.vals['u']
        assert refit.right_part_selected and refit.fitness_calculated
        assert refit.target.factors_labels == target_a == fitted_b.target.factors_labels
        assert refit.terms_labels == fitted_b.terms_labels
        for actual, expected in zip(_fit_result(refit, host), result_b):
            np.testing.assert_array_equal(actual, expected)
        assert refit._plain_fit_generation == context_b.generation
        assert requests.count('SoEqRPS.plain.fit_requests') == 1

        plain_fit.apply_plain(transferred, selector, {}, context=context_b)
        assert transferred.vals['u'] is refit
        assert requests.count('SoEqRPS.plain.fit_requests') == 1
        assert requests.count('SoEqRPS.plain.fit') == 1
