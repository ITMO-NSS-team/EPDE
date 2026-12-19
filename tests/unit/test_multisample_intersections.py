"""Independent checks for structural and physical coefficient intersections."""
from fractions import Fraction

import numpy as np
import pytest

from epde.multisample import CoefficientIntersector, RecordEvaluator, StructuralIntersector


fit = CoefficientIntersector.fit
intersect = StructuralIntersector.intersect


def assert_replay(records, result):
    assert result['status'] == 'witness'
    for key, record in records.items():
        coefficients = list(map(Fraction, result['exact_coefficients'][key]))
        assert record.evaluate(coefficients)['status'] == 'witness'


def test_singular_fibres_intersect_away_from_separate_minimum_norm_fits():
    records = {'a': RecordEvaluator([[1, 1, 0]], [4], radius=0),
               'b': RecordEvaluator([[1, -1, 0]], [2], radius=0)}
    result = fit(records)
    assert_replay(records, result)
    assert (result['rank'], result['parameters']) == (2, 3)
    for c in result['coefficients'].values():
        assert c[:2] == [3, 1]
    result = fit(records, shared=())
    assert_replay(records, result)
    assert (result['rank'], result['parameters']) == (2, 6)


def test_one_ulp_perturbation_changes_exact_rank():
    delta = np.spacing(1.)
    record = RecordEvaluator([[1, 1], [1, 1 + delta]], [0, delta], radius=0)
    result = fit({0: record})
    assert_replay({0: record}, result)
    assert result['rank'] == 2
    assert result['coefficients'][0] == [-1, 1]


def test_partial_sharing_binds_only_selected_coordinates_within_each_group():
    truth = {'first': [2, 7], 'second': [2, 8], 'third': [-2, 7]}
    records = {k: RecordEvaluator(np.eye(2), y, radius=0) for k, y in truth.items()}
    groups = {'first': 'x', 'second': 'x', 'third': 'y'}
    result = fit(records, shared=[0], groups=groups)
    assert_replay(records, result)
    assert result['coefficients'] == truth
    assert (result['rank'], result['parameters']) == (5, 5)
    assert fit(records, shared=[0])['status'] == 'excluded'
    assert fit(records, groups=groups)['status'] == 'excluded'
    assert fit(records, shared=())['coefficients'] == truth


def test_incompatible_centres_have_independent_positive_lower_bound():
    # For any c, (c+2)^2 + (c-2)^2 - 2 = 2*c^2 + 6.
    records = {s: RecordEvaluator([[1]], [s], radius=1) for s in (-2, 2)}
    result = fit(records)
    assert result['status'] == 'excluded'
    a, b = [Fraction(result['certificate'][s]) for s in (-2, 2)]
    assert min(a, b) >= 0 and a + b > 0
    assert 16 * a * b / (a + b) > a + b


def test_shared_rational_boundary_has_an_exact_replay():
    records = {0: RecordEvaluator([[3]], [1], radius=0)}
    result = fit(records)
    assert_replay(records, result)
    assert Fraction(result['exact_coefficients'][0][0]) == Fraction(1, 3)
    assert records[0].evaluate([1 / 3])['status'] == 'excluded'


def test_absent_calibration_cannot_supply_a_witness_even_for_perfect_fit():
    records = {0: RecordEvaluator([[1]], [1]), 1: RecordEvaluator([[1]], [1], radius=0)}
    assert records[0].evaluate([1])['status'] == 'unresolved'
    result = fit(records)
    assert (result['status'], result['reason']) == ('unresolved', 'missing_calibration')
    assert result['ratios'][0] is None


def test_empty_support_and_exact_radius_boundary():
    for radius, expected in [(5., 'witness'), (np.nextafter(5., 0.), 'excluded')]:
        record = RecordEvaluator(np.empty((2, 0)), [3, 4], radius=radius)
        assert record.evaluate([])['status'] == expected
        result = fit({0: record})
        assert result['status'] == expected
        assert result['rank'] == result['parameters'] == 0


def test_precision_weights_do_not_round_an_exact_physical_fit():
    records = {0: RecordEvaluator([[1], [1]], [3, 7], weights=[2, 0], radius=0),
               1: RecordEvaluator([[1]], [3], radius=0)}
    assert records[0].evaluate([3])['status'] == 'witness'
    assert_replay(records, fit(records))


def test_precision_weights_enter_the_objective_once():
    # c^2 + 3(c-4)^2 is stationary at 3. Both radii admit that point.
    records = {0: RecordEvaluator([[1]], [0], weights=[1], radius=4),
               1: RecordEvaluator([[1]], [4], weights=[3], radius=2)}
    for order in [records, dict(reversed(list(records.items())))]:
        result = fit(order)
        assert_replay(order, result)
        assert result['coefficients'] == {0: [3], 1: [3]}


def test_whitener_does_not_cancel_a_nonzero_residual_by_rounding():
    # The exact row sum is one, even when adding one to the first entry rounds it away.
    big = 2 ** (np.finfo(float).nmant + 2)
    record = RecordEvaluator([[1], [1], [1]], [1, 1, 1], whitener=[[big, 1, -big]], radius=0)
    assert record.evaluate([2])['status'] == 'excluded'
    assert record.evaluate([2])['residual'] == 1
    assert fit({0: record, 1: RecordEvaluator([[1]], [2], radius=0)})['status'] == 'excluded'


def test_uncalibrated_whitener_preserves_rank_and_reports_replayable_residual():
    big = 2 ** (np.finfo(float).nmant + 2)
    record = RecordEvaluator([[1], [1], [1]], [1, 1, 1], whitener=[[big, 1, -big]])
    result = fit({0: record})
    assert result['status'] == 'unresolved'
    assert result['rank'] == 1
    c = result['coefficients'][0]
    assert c == [1]
    assert result['residuals'][0] == record.evaluate(c)['residual'] == 0


def test_duplicate_ids_and_nan_groups_cannot_hide_a_contradiction():
    one = RecordEvaluator([[1]], [1], radius=0)
    two = RecordEvaluator([[1]], [2], radius=0)
    with pytest.raises((TypeError, ValueError)):
        fit([(0, one), (0, two)])
    with pytest.raises(ValueError):
        fit({0: one, 1: two}, groups={0: float('nan'), 1: float('nan')})


def test_exact_witness_with_denominator_beyond_python_decimal_limit():
    from epde.multisample.fit import exact_fraction

    # Back substitution gives c[-1] = 1 and c[i] = -tiny * c[i+1].
    # 15 * 1022 bits exceed Python's default 4300 decimal digit limit.
    tiny = np.finfo(float).tiny
    A = np.eye(16) + np.diag(np.full(15, tiny), 1)
    record = RecordEvaluator(A, A[-1], radius=0)
    result = fit({0: record})
    assert result['status'] == 'witness'
    c = list(map(exact_fraction, result['exact_coefficients'][0]))
    assert c[0] == (-Fraction(tiny))**15
    assert record.evaluate(c)['status'] == 'witness'


def test_uninitialized_record_and_external_mutation_cannot_change_a_result():
    raw = np.array([[1.]])
    record = RecordEvaluator(raw, raw[:, 0], radius=0)
    raw.fill(0)
    assert record.evaluate([2])['status'] == 'excluded'
    uninitialized = object.__new__(RecordEvaluator)
    with pytest.raises(TypeError):
        uninitialized.evaluate([1])
    with pytest.raises(TypeError):
        fit({0: uninitialized})


def test_mixed_integer_measurements_are_checked_before_dtype_inference():
    # Adding 2**63 forces numpy to infer floating point from this mixed list.
    with pytest.raises(ValueError):
        RecordEvaluator([[2**53 + 1, 2**63]], [2**53], radius=0)
    with pytest.raises(ValueError):
        RecordEvaluator(np.array([[2**53 + 1, 2**63]], dtype=np.uint64), [2**53], radius=0)
    with pytest.raises(TypeError):
        RecordEvaluator([[1., True]], [1.], radius=0)
    with pytest.raises(TypeError):
        RecordEvaluator([[1.]], [1.], radius=0).evaluate([1+0j])


@pytest.mark.parametrize('scale', [np.finfo(float).smallest_subnormal, np.finfo(float).tiny,
                                   np.finfo(float).max])
def test_norm_survives_when_its_square_is_outside_binary64(scale):
    record = RecordEvaluator([[0, 1]], [0], radius=scale)
    result = record.evaluate([1, scale])
    assert result == dict(status='witness', residual=scale, ratio=1.)


def test_an_extreme_infeasible_start_cannot_hide_a_feasible_start():
    records = {0: RecordEvaluator([[1]], [0], radius=np.finfo(float).tiny),
               1: RecordEvaluator([[1]], [1], radius=1)}
    # Pooled least squares gives 1/2. Squaring its ratio exceeds binary64.
    starts = [{0: [1], 1: [1]}, {0: [0], 1: [0]}]
    result = fit(records, starts=starts)
    assert_replay(records, result)
    assert result['coefficients'] == {0: [0], 1: [0]}


def test_inconsistent_start_does_not_prove_a_shared_fit(monkeypatch):
    records = {0: RecordEvaluator([[1]], [0], radius=1),
               1: RecordEvaluator([[1]], [3], radius=2)}

    def unavailable(*args, **kwargs):
        raise ArithmeticError

    # The intervals touch only at 1. Neither independent centre is a joint witness.
    monkeypatch.setattr('scipy.optimize.minimize', unavailable)
    result = fit(records, starts=[{0: [0], 1: [3]}])
    assert result['status'] == 'unresolved' and result['certificate'] is None
    assert_replay(records, fit(records, starts=[{0: [1], 1: [1]}]))


def test_reject_incomplete_or_incomparable_layouts():
    one = RecordEvaluator([[1]], [1], radius=0)
    two = RecordEvaluator([[1, 2]], [1], radius=0)
    with pytest.raises(ValueError):
        fit({})
    with pytest.raises(ValueError):
        fit({0: one, 1: two})
    with pytest.raises(ValueError):
        fit({0: one, 1: one}, groups={0: 'x'})
    for shared in [[True], [0, 0], [-1], [1]]:
        with pytest.raises(ValueError):
            fit({0: one}, shared=shared)
    with pytest.raises(ValueError):
        RecordEvaluator([[1]], [1], weights=[1], whitener=[[1]])
    with pytest.raises(ValueError):
        RecordEvaluator([[1]], [1], radius=-1)


def witness(*objectives):
    return dict(status='witness', objectives=objectives)


def test_intersect_before_minimizing_and_report_incomplete_supports():
    empty, a, b, ab, c = map(frozenset, ['', 'a', 'b', 'ab', 'c'])
    no = dict(status='excluded')
    records = {'first': {empty: no, a: witness(0), b: no, ab: witness(1), c: witness(2)},
               'second': {empty: no, a: no, b: witness(0), ab: witness(3)}}
    result = intersect(records)
    assert result['minimal'] == result['front'] == (ab,)
    assert result['provisional'] == ()
    assert result['objectives'][ab] == (2, 1, 3)
    assert result['states'][c] == 'unresolved'
    assert result['diagnostics'][c]['missing'] == ('second',)
    del records['first'][b]
    result = intersect(records)
    assert result['provisional'] == (ab,)
    assert result['states'][b] == 'unresolved'


def test_keep_all_ties_and_tradeoffs_across_the_full_vector():
    a, b, c, d, ab = map(frozenset, ['a', 'b', 'c', 'd', 'ab'])
    result = intersect({0: {a: witness(1, 3), b: witness(3, 1), c: witness(1, 3),
                            d: witness(2, 4), ab: witness(0, 0)}})
    assert set(result['minimal']) == {a, b, c, d}
    assert set(result['front']) == {a, b, c}


def test_aggregation_is_explicit_when_the_worst_record_hides_tradeoffs():
    a, b = map(frozenset, ['a', 'b'])
    records = {0: {a: witness(1), b: witness(8)}, 1: {a: witness(9), b: witness(8)}}
    full = intersect(records)
    assert full == intersect(records, aggregation='full')
    assert full['objectives'] == {a: (1, 1, 9), b: (1, 8, 8)}
    assert set(full['front']) == {a, b}
    worst = intersect(records, aggregation='worst_record')
    assert worst['objectives'] == {a: (1, 9), b: (1, 8)}
    assert worst['front'] == (b,)
    with pytest.raises(ValueError):
        intersect(records, aggregation='unknown')


def test_report_record_conflicts_even_when_global_intersection_hides_them():
    a, ab = map(frozenset, ['a', 'ab'])
    first = {a: witness(1), ab: dict(status='excluded')}
    assert intersect({0: first})['nesting_conflicts'] == ((a, ab),)
    result = intersect({0: first, 1: {a: dict(status='excluded'), ab: witness(1)}})
    assert result['nesting_conflicts'] == ()
    assert result['record_nesting_conflicts'][0] == ((a, ab),)


def test_reject_lossy_or_incomparable_objectives_instead_of_introducing_ties():
    a, b = map(frozenset, ['a', 'b'])
    with pytest.raises(ValueError):
        intersect({0: {a: witness(2**54), b: witness(2**54 + 1)}})
    with pytest.raises(ValueError):
        intersect({0: {a: witness(1), b: witness(1, 2)}})
    with pytest.raises(ValueError):
        intersect({0: {a: witness(np.inf)}})
    with pytest.raises(ValueError):
        intersect({})
