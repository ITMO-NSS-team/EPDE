"""Guarded and direct right-part selection enforce native fit provenance."""

from copy import deepcopy
from itertools import permutations

import numpy as np
import pytest

from epde import EpdeSearch, _loop_stats
from epde.interface.runtime import search_operation
from epde.operators.common.plain_fit import apply_plain
from test_evaluation_context import _fit_result, _host, _prepare_fit, _system


def _search(mode, engine):
    single = engine == 'single_objective'
    return EpdeSearch(system_rps_mode=mode, engine='moeadd' if single else engine,
                      multiobjective_mode=not single, single_objective_metric='instability',
                      default_preprocessor_type='FD',
                      boundary_width=2, data_fun_pow=1, instability_metric='dyad',
                      multisample_discrepancy='mean', equation_terms_max_number=2)


@search_operation
def _select(search, system, entry='guarded'):
    blocks = search.director.builder.blocks_labeled
    if search.multiobjective_mode:
        sorter = blocks['initial_sorter']._operator
        selector = sorter.suboperators['right_part_selector']
        if entry == 'guarded':
            selector.apply(system, {})
        else:
            inner = selector._conditioned_operator
            if entry == 'plain':
                apply_plain(system, inner.suboperators['eq_right_part_selector'], {})
            else:
                inner.apply(system, {})
        sorter.suboperators['chromosome_fitness'].apply(system, {})
    else:
        blocks['right part selection 1']._operator.apply([system], {})
        blocks['fitness evaluation 1']._operator.apply([system], {})
    fitted = system.vals['u']
    return fitted, _fit_result(fitted, _host())


@pytest.mark.parametrize(('source_mode', 'destination_mode'),
                         list(permutations(('assignment', 'repair', 'plain'), 2)))
def test_changed_mode_rejected_before_mutation(source_mode, destination_mode):
    _assert_native_handover_rejected((source_mode, 'nsga2'), (destination_mode, 'nsga2'))


@pytest.mark.parametrize('mode', ['assignment', 'repair', 'plain'])
@pytest.mark.parametrize(('source_engine', 'destination_engine'),
                         [('nsga2', 'moeadd'), ('moeadd', 'nsga2')])
def test_changed_multiobjective_engine_rejected_before_mutation(mode, source_engine, destination_engine):
    _assert_native_handover_rejected((mode, source_engine), (mode, destination_engine))


@pytest.mark.parametrize(('source_engine', 'destination_engine'),
                         [('single_objective', 'moeadd'), ('moeadd', 'single_objective')])
def test_single_objective_has_its_own_optimizer_identity(source_engine, destination_engine):
    _assert_native_handover_rejected(('repair', source_engine), ('repair', destination_engine))


def _assert_native_handover_rejected(source_settings, destination_settings):
    source_mode, source_engine = source_settings
    destination_mode, destination_engine = destination_settings
    with _search(*source_settings) as source, _search(*destination_settings) as destination:
        context_a = _prepare_fit(source, 1.3)
        source_system = _system(source)
        fitted_a, result_a = _select(source, source_system)
        assert fitted_a._fit_search_identity == (source_engine, source_mode)
        assert fitted_a._plain_fit_generation == context_a.generation
        transferred = deepcopy(source_system)
        equation = transferred.vals['u']
        target = equation.target
        structure = equation.structure

        _prepare_fit(destination, -2.1)
        entries = ['guarded']
        if destination_engine != 'single_objective':
            entries.append('selector')
        if destination_mode == 'plain':
            entries.append('plain')
        for entry in entries:
            with pytest.raises(ValueError, match='Cannot transfer a fitted equation') as error:
                _select(destination, transferred, entry)
            assert repr(source_engine) in str(error.value)
            assert repr(source_mode) in str(error.value)
            assert repr(destination_engine) in str(error.value)
            assert repr(destination_mode) in str(error.value)
            assert transferred.vals['u'] is equation
            assert equation.target is target
            assert equation.structure is structure
            assert equation.right_part_selected and equation.fitness_calculated
            assert equation._fit_search_identity == (source_engine, source_mode)
            assert equation._plain_fit_generation == context_a.generation
            for actual, expected in zip(_fit_result(equation, _host()), result_a):
                np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('engine', ['nsga2', 'moeadd'])
def test_low_level_plain_refits_on_new_recording_with_same_optimizer(engine, monkeypatch):
    with _search('plain', engine) as source, \
            _search('plain', engine) as reference, \
            _search('plain', engine) as destination:
        context_a = _prepare_fit(source, 1.3)
        source_system = _system(source)
        fitted_a, result_a = _select(source, source_system)
        transferred = deepcopy(source_system)
        legacy = deepcopy(source_system)
        legacy_eq = legacy.vals['u']
        legacy_eq._plain_fit_generation = None
        legacy_eq._fit_search_identity = None

        _prepare_fit(reference, -2.1)
        fitted_b, result_b = _select(reference, _system(reference))
        assert not np.allclose(result_a[0], result_b[0])
        assert np.all(np.abs(result_a[1] - result_b[1]) > 1e-12)

        context_b = _prepare_fit(destination, -2.1)
        work = []
        monkeypatch.setattr(_loop_stats, 'record', lambda site, *_: work.append(site))
        refit, result = _select(destination, transferred)

        assert refit.target.factors_labels == fitted_b.target.factors_labels
        assert refit.active_terms_labels == fitted_b.active_terms_labels
        for actual, expected in zip(result, result_b):
            np.testing.assert_array_equal(actual, expected)
        assert fitted_a._plain_fit_generation == context_a.generation
        assert refit._plain_fit_generation == context_b.generation
        assert refit._fit_search_identity == (engine, 'plain')
        assert work.count('SoEqRPS.plain.fit_requests') == 1
        assert work.count('SoEqRPS.plain.fit') == 1

        retained, retained_result = _select(destination, legacy)
        assert retained is legacy_eq
        for actual, expected in zip(retained_result, result_a):
            np.testing.assert_array_equal(actual, expected)
        assert work.count('SoEqRPS.plain.fit_requests') == 1
        assert work.count('SoEqRPS.plain.fit_reused') == 0

        repeated, repeated_result = _select(destination, transferred)
        assert repeated is refit
        for actual, expected in zip(repeated_result, result_b):
            np.testing.assert_array_equal(actual, expected)
        assert work.count('SoEqRPS.plain.fit_requests') == 1
        assert work.count('SoEqRPS.plain.fit') == 1
