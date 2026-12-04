"""Numerical columns retain the exact parameters of structurally equal terms."""

import numpy as np
import pytest

from epde import CustomTokens, EpdeSearch, TrajectoryData, TrigonometricTokens
import epde.globals as state
from epde.evaluators import CustomEvaluator
from epde.interface.runtime import search_operation
from epde.operators.common import fill_prune, frequency_fit
from epde.operators.multiobjective.mutations import EquationMutation, TermMutation
from epde.preprocessing.weak_form import window_kernels
from epde.structure.main_structures import Equation, Term
from epde.structure.weak_rows import WeakRows


FREQUENCIES = (1.22, 1.28)
TRAJECTORY = 'tone'


def _search(form, *, mode='plain'):
    return EpdeSearch(evaluation_form=form, system_rps_mode=mode, engine='nsga2',
                      default_preprocessor_type='FD', population_size=5, training_epochs=1,
                      boundary_width=2, data_fun_pow=1, instability_metric='dyad',
                      weak_window_gate='off', multisample_discrepancy='mean')


def _prepare(search, tokens=None):
    t = np.linspace(0, 9, 161)
    trajectory = TrajectoryData({'t': t}, {'u': np.sin(1.19 * t) / 1.19},
                                trajectory_id=TRAJECTORY)
    if tokens is None:
        tokens = [TrigonometricTokens(freq=(1., 3.), meaningful=True, fit_frequencies=False)]
    search.create_pool(trajectory, additional_tokens=tokens)


def _cosine(search, frequency):
    return search.pool.create(label='cos', power=1, freq=frequency, dim=0)[1]


def _term(search, frequencies):
    factors = [_cosine(search, frequency) for frequency in frequencies]
    return Term(search.pool, passed_term=factors, max_factors_in_term=len(factors), collapse_powers=False)


def _column(term):
    return term.evaluate(slot='u')[TRAJECTORY]


def _equation(search, target, feature, slot='u'):
    metaparameters = {'max_terms_number': {'value': 2}, 'max_factors_in_term': {'value': 2}}
    equation = Equation(search.pool, [target, feature], slot, metaparameters)
    equation.target_idx = 0
    return equation


@search_operation
def _requested_columns(search, frequencies):
    search._prepare_evaluation_rows()
    terms = [_term(search, (frequency,)) for frequency in frequencies]
    if len(terms) == 2:
        assert terms[0] == terms[1]
        assert terms[0].factors_labels == terms[1].factors_labels
    columns = [_column(term) for term in terms]
    for frequency, column in zip(frequencies, columns):
        repeated = _column(_term(search, (frequency,)))
        assert np.shares_memory(repeated, column)
    return dict(zip(frequencies, columns))


def _fresh_columns(form, frequencies):
    with _search(form) as search:
        _prepare(search)
        return _requested_columns(search, frequencies)


@pytest.mark.parametrize('form', ['strong', 'weak', 'forward'])
def test_in_bucket_frequencies_match_fresh_columns_in_both_orders(form):
    fresh = {frequency: _fresh_columns(form, (frequency,))[frequency] for frequency in FREQUENCIES}
    assert not np.allclose(*fresh.values())

    for order in (FREQUENCIES, FREQUENCIES[::-1]):
        measured = _fresh_columns(form, order)
        for frequency in order:
            np.testing.assert_array_equal(measured[frequency], fresh[frequency])


@search_operation
def _check_factor_lookup(search):
    first, second = (_cosine(search, frequency) for frequency in FREQUENCIES)
    assert first.structural_label == second.structural_label
    assert first.cache_label != second.cache_label

    cold_first, cold_second = first.evaluate(), second.evaluate()
    assert not np.allclose(cold_first[TRAJECTORY], cold_second[TRAJECTORY])

    # Cold grid-function evaluation does not populate the factor lookup.
    assert state.samples_manager.add(first.cache_label, cold_first, normalized=False)
    exact_repeat = _cosine(search, FREQUENCIES[0]).evaluate()[TRAJECTORY]
    assert np.shares_memory(exact_repeat, cold_first[TRAJECTORY])
    np.testing.assert_array_equal(second.evaluate()[TRAJECTORY], cold_second[TRAJECTORY])


def test_strong_factor_lookup_reuses_only_the_seeded_exact_frequency():
    with _search('strong') as search:
        _prepare(search)
        _check_factor_lookup(search)


@search_operation
def _check_weak_product(search):
    search._prepare_evaluation_rows()
    rows = state.samples_manager.evaluation_rows
    plan = rows.plans[TRAJECTORY, 'u']
    t, = rows.fields[TRAJECTORY].axes
    half_width, = plan.ms
    stride, = plan.ss
    cut, = plan.cut
    kernel = window_kernels(plan.ms, rows.fields[TRAJECTORY].steps, plan.q, (0,))[0][0]

    product = _term(search, FREQUENCIES)
    single = _term(search, FREQUENCIES[:1])
    assert len(product.structure) == 2
    assert product.factors_labels == single.factors_labels

    # Independent pointwise multiplication followed by one weak quadrature.
    first, second = (np.cos(frequency * t) for frequency in FREQUENCIES)
    values = (first * second)[cut:len(t) - cut]
    expected = np.lib.stride_tricks.sliding_window_view(values, 2 * half_width + 1)[::stride] @ kernel
    measured = _column(product)
    np.testing.assert_allclose(measured, expected, rtol=1e-12, atol=1e-12)
    assert not np.allclose(_column(single), measured)
    assert np.shares_memory(_column(_term(search, FREQUENCIES)), measured)


def test_weak_product_uses_each_in_bucket_opaque_factor():
    with _search('weak') as search:
        _prepare(search)
        _check_weak_product(search)


@search_operation
def _check_profile_cache(search, monkeypatch):
    rows = WeakRows({}, {}, [])
    calls = []

    def record_fit(rows, target, slot, terms, intercept):
        calls.append((target, slot, terms, intercept))
        return [1.4 + 0.1 * len(calls)]

    monkeypatch.setattr(frequency_fit, '_fit_values', record_fit)

    def equation(fixed=1.22, guess=1.31, target=1.22, slot='u'):
        fixed_factor = _cosine(search, fixed)
        fitted_factor = search.pool.create(label='sin', power=1, freq=guess, dim=0)[1]
        fitted_factor.status = dict(fitted_factor.status, fit_frequencies=True)
        target_factor = search.pool.create(label='sin', power=1, freq=target, dim=0)[1]
        rhs = Term(search.pool, passed_term=[fixed_factor, fitted_factor], max_factors_in_term=2,
                   collapse_powers=False)
        lhs = Term(search.pool, passed_term=[target_factor])
        return _equation(search, lhs, rhs, slot)

    baseline = equation()
    fixed_change = equation(fixed=1.28)
    target_change = equation(target=1.28)
    assert fixed_change.structure[1].factors_labels == baseline.structure[1].factors_labels
    assert target_change.target.factors_labels == baseline.target.factors_labels

    def request(candidate, intercept, expected_fit, expected_calls):
        fitted = frequency_fit.fit_support(candidate, [1], intercept, rows)
        factor, = frequency_fit.fitted_factors(fitted.structure[1])
        assert factor.param(name='freq') == pytest.approx(expected_fit)
        assert len(calls) == expected_calls

    request(baseline, False, 1.5, 1)
    request(equation(guess=2.21), False, 1.5, 1)
    request(fixed_change, False, 1.6, 2)
    request(target_change, False, 1.7, 3)
    request(equation(slot='v'), False, 1.8, 4)
    request(equation(), True, 1.9, 5)
    request(equation(), False, 1.5, 5)


def test_profile_cache_keys_fixed_parameters_and_ignores_fitted_guesses(monkeypatch):
    with _search('weak') as search:
        _prepare(search)
        _check_profile_cache(search, monkeypatch)


@search_operation
def _check_repair_redraw(search, monkeypatch, frequency, preserves_fit):
    target = Term(search.pool, passed_term='du/dx0')
    feature = _term(search, FREQUENCIES[:1])
    equation = _equation(search, target, feature)
    equation.n_immutable = 1
    equation.right_part_selected = True
    equation.weights_internal = np.array([1., 0.])
    equation.weights_final = np.array([0.75, 0.])
    equation.weights_internal_evald = equation.weights_final_evald = True
    equation.fitness_calculated = True
    before = equation.terms_labels

    def redraw(term):
        assert term is feature
        term.structure = [_cosine(search, frequency)]

    monkeypatch.setattr(Term, 'randomize', redraw)
    params = {'r_mutation': 1., 'n_added_terms': 0, 'term_addition_prob': 0.}
    mutation = EquationMutation(list(params))
    mutation.params = params
    mutation.set_suboperators({'mutation': TermMutation()})
    assert mutation.apply(equation, {}) is equation
    assert feature.structure[0].param(name='freq') == frequency
    assert equation.terms_labels == before

    assert equation.weights_internal_evald is preserves_fit
    assert equation.weights_final_evald is preserves_fit
    assert equation.fitness_calculated is preserves_fit
    assert equation.right_part_selected is preserves_fit
    assert equation.target is (target if preserves_fit else None)


@pytest.mark.parametrize('frequency,preserves_fit', [(1.22, True), (1.28, False)])
def test_repair_redraw_invalidates_only_changed_numerical_columns(monkeypatch, frequency, preserves_fit):
    with _search('strong', mode='repair') as search:
        _prepare(search)
        _check_repair_redraw(search, monkeypatch, frequency, preserves_fit)


@search_operation
def _check_target_gram_stores(search):
    search._prepare_evaluation_rows()
    rows = state.samples_manager.evaluation_rows
    assert rows.fit_frequencies
    weights = rows.weights('u')[TRAJECTORY]

    def target(frequency):
        factor = search.pool.create(label='carrier', power=1, freq=frequency)[1]
        return Term(search.pool, passed_term=[factor])

    first, second = 1.22, 2.78
    first_target, second_target = target(first), target(second)
    assert first_target.factors_labels == second_target.factors_labels
    equation = _equation(search, first_target, Term(search.pool, passed_term='u'))

    first_store = fill_prune.gram_store(equation, TRAJECTORY, weights, 'u', first_target)
    second_store = fill_prune.gram_store(equation, TRAJECTORY, weights, 'u', second_target)
    assert first_store is not second_store

    def library_frequencies(store):
        return {factor.param(name='freq') for term in store['lib']
                for factor in frequency_fit.fitted_factors(term)}

    first_grid, second_grid = library_frequencies(first_store), library_frequencies(second_store)
    assert len(first_grid) == len(second_grid) == 2
    assert len(first_grid & second_grid) == 1
    assert fill_prune.gram_store(equation, TRAJECTORY, weights, 'u', target(first)) is first_store
    assert fill_prune.gram_store(equation, TRAJECTORY, weights, 'u', target(second)) is second_store


def test_fill_gram_stores_use_exact_target_for_residual_frequency_grid():
    evaluator = CustomEvaluator(lambda t, power, freq: np.cos(freq * t) ** power,
                                ['power', 'freq'], native_vectorized=True)
    carrier = CustomTokens('carrier', ['carrier'], evaluator, {'power': (1, 1), 'freq': (1., 3.)},
                           {'power': 0, 'freq': 2.})
    with _search('weak') as search:
        _prepare(search, [carrier, TrigonometricTokens(fit_frequencies=True, allow_products=False)])
        _check_target_gram_stores(search)
