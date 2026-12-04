"""Repair target selection measures the observations owned by its search."""
from copy import deepcopy
import warnings

import numpy as np
import pytest

from epde import TrajectoryData
import epde.globals as state
from epde.operators.common.right_part_selection import EqRightPartSelector
from epde.operators.common.sparsity import LASSOSparsity, VWSRSparsity
from epde.operators.common.stability import VaryingCoefSetup
from epde.structure.main_structures import Equation
from test_evaluation_context import (GRID, RECORD, _build_rows, _equation, _fit_result, _host,
                                     _prepare_fit, _search, _system, _term)


@pytest.mark.parametrize('rebind', [False, True])
def test_matrix_from_previous_observations_is_discarded(rebind):
    with _search(system_rps_mode='repair') as first, _search(system_rps_mode='repair') as second:
        _prepare_fit(first, 1.3)
        equation = _equation(first)
        EqRightPartSelector._precompute_super_gram(equation)
        sparse = VWSRSparsity()
        original = _equation(first)
        sparse.apply(original, {})
        destination = first if rebind else second
        _prepare_fit(destination, -2.1)
        fresh = _equation(destination)
        sparse.apply(fresh, {})
        sparse.apply(equation, {})
        assert original.weights_internal[0] > 0 > fresh.weights_internal[0]
        assert equation._gram_super is None
        np.testing.assert_array_equal(equation.weights_internal, fresh.weights_internal)


@pytest.mark.parametrize(('form', 'metric'), [('strong', 'vcoef'), ('weak', 'dyad'), ('strong', 'cv')])
def test_repair_matrix_and_cached_fit_match_owner(form, metric):
    with (_search(form, system_rps_mode='repair', instability_metric=metric) as first,
          _search(system_rps_mode='repair', boundary_width=6) as second):
        owner = _prepare_fit(first, 1.3)
        reference = _equation(first)
        EqRightPartSelector._precompute_super_gram(reference)
        expected = reference._gram_super
        assert expected is not None
        VWSRSparsity().apply(reference, {})
        equation = _equation(first)
        other = _prepare_fit(second, -2.1)
        EqRightPartSelector._precompute_super_gram(equation, context=owner)
        matrix = equation._gram_super
        assert matrix['generation'] == owner.generation and matrix['mode'] == expected['mode']
        np.testing.assert_array_equal(matrix['Z'][RECORD], expected['Z'][RECORD])
        if metric == 'vcoef':
            np.testing.assert_array_equal(matrix['per_sample'][RECORD]['G_super'],
                                          expected['per_sample'][RECORD]['G_super'])
        VWSRSparsity().apply(equation, {}, context=owner)
        assert equation._gram_super is matrix
        np.testing.assert_array_equal(equation.weights_internal, reference.weights_internal)
        assert state.samples_manager is other.manager


def test_gram_fallback_warns_once_per_search_and_retries(monkeypatch):
    with (_search(system_rps_mode='repair', instability_metric='vcoef') as first,
          _search(system_rps_mode='repair', instability_metric='vcoef') as second):
        searches = []
        for search, slope in ((first, 1.3), (second, -2.1)):
            context = _prepare_fit(search, slope)
            searches.append((context, _equation(search)))

        def fail(*args, **kwargs):
            raise ValueError('injected Gram failure')

        counts = []
        with monkeypatch.context() as patch:
            patch.setattr(VaryingCoefSetup, 'precompute_super', staticmethod(fail))
            for context, equation in searches * 2:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    EqRightPartSelector._precompute_super_gram(equation, context=context)
                assert equation._gram_super is None
                counts.append(sum('injected Gram failure' in str(w.message) for w in caught))
        assert counts == [1, 1, 0, 0]
        for context, equation in searches:
            EqRightPartSelector._precompute_super_gram(equation, context=context)
            assert equation._gram_super['generation'] == context.generation
            assert np.isfinite(equation._gram_super['per_sample'][RECORD]['G_super']).all()


def test_repair_drops_only_columns_dependent_on_the_requested_recording():
    def prepare(search, g):
        data = TrajectoryData({'t': GRID}, {'u': np.sin(GRID)}, external_inputs={'g': g},
                              derivatives={'u': np.cos(GRID)[:, None]}, derivative_orders=(1,),
                              trajectory_id=RECORD)
        search.create_pool(data, max_deriv_order=(1,))
        return _build_rows(search)

    with _search(system_rps_mode='repair') as first, _search(system_rps_mode='repair') as second:
        owner = prepare(first, 2 * np.sin(GRID))
        terms = [_term(first, name) for name in ('du/dx0', 'u', 'g')]
        parameters = {'max_terms_number': {'value': 3}, 'max_factors_in_term': {'value': 1}}
        template = Equation(first.pool, terms, 'u', parameters)
        template.target_idx = 0
        template.weights_internal = np.array([1., 1., 0.])
        template.weights_internal_evald = True
        other = prepare(second, np.cos(2 * GRID))
        selector = EqRightPartSelector()
        for context, changed in [(other, False), (owner, True), (other, False)]:
            equation = deepcopy(template)
            assert selector.simplify_equation(equation, context=context) is changed
            assert len(equation.structure) == (2 if changed else 3)
            assert state.samples_manager is other.manager


def test_system_repair_and_legacy_hook_restore_the_calling_search(monkeypatch):
    with _search(system_rps_mode='repair') as first, _search(system_rps_mode='assignment') as second:
        owner = _prepare_fit(first, 1.3)
        sorter = first.director.builder.blocks_labeled['initial_sorter']._operator
        selector = sorter.suboperators['right_part_selector']._conditioned_operator
        reference, candidate = _system(first), _system(first)
        selector.apply(reference, {})
        host = _host()
        host.apply(reference.vals['u'], {})
        expected = _fit_result(reference.vals['u'], host)
        other = _prepare_fit(second, -2.1)

        def failing_hook(self, equation, arguments):
            assert state.samples_manager is owner.manager
            assert equation._gram_super['generation'] == owner.generation
            raise RuntimeError('failed during repair')

        with monkeypatch.context() as patch:
            patch.setattr(VWSRSparsity, 'apply', failing_hook)
            with pytest.raises(RuntimeError, match='failed during repair'):
                selector.apply(candidate, {}, context=owner)
        assert candidate.vals['u']._gram_super is None
        assert state.samples_manager is other.manager
        selector.apply(candidate, {}, context=owner)
        fitted = candidate.vals['u']
        host.apply(fitted, {}, context=owner)
        assert fitted._fit_search_identity == reference.vals['u']._fit_search_identity == ('nsga2', 'repair')
        assert fitted._plain_fit_generation == owner.generation
        assert fitted.target.name == reference.vals['u'].target.name
        for actual, baseline in zip(_fit_result(fitted, host), expected):
            np.testing.assert_array_equal(actual, baseline)
        assert state.samples_manager is other.manager


def test_lasso_repair_uses_owner_rows():
    with _search(system_rps_mode='repair') as first, _search(system_rps_mode='repair', boundary_width=5) as second:
        owner = _prepare_fit(first, 1.3)
        equation = _equation(first)
        equation.metaparameters['sparsity', 'u'] = {'value': 0.01}
        reference = deepcopy(equation)
        sparse = LASSOSparsity()
        np.random.seed(59)
        sparse.apply(reference, {})
        other = _prepare_fit(second, -2.1)
        owner.call_legacy(np.random.seed, 59)
        sparse.apply(equation, {}, context=owner)
        assert reference.weights_internal[0] > 0
        np.testing.assert_array_equal(equation.weights_internal, reference.weights_internal)
        assert len(sparse.g_fun_vals) == len(GRID) - 4
        assert state.samples_manager is other.manager
