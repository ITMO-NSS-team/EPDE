"""Shared errors must survive exact dependence, duplicated windows and unit changes."""
from fractions import Fraction

import numpy as np
import pytest
from scipy.stats import f

from epde import NoiseScale, StructuralIntersector, coupled_test, holm_decisions


def test_repeated_observation_cannot_move_in_opposite_directions():
    for value in (1, -1):
        assert coupled_test([value], [[1]], radius=1)['status'] == 'compatible'
    invalid = coupled_test([1, -1], [[1], [1]], radius=1)
    assert invalid['reason'] == 'outside_affine_range'
    assert invalid['rank'] == 1
    assert not invalid['in_range']
    assert coupled_test([0], [[0]], radius=0)['reason'] == 'no_informative_direction'


def test_joint_solution_has_independent_exact_primal_and_dual_witnesses():
    # r = -J J.T [2,-1]. Hence J.T [2,-1] is primal feasible and
    # orthogonal to every feasible displacement in ker J.
    J = np.array([[1, 2, 0], [1, 0, 3]])
    solution = J.T @ [2, -1]
    r = -J @ solution
    for A in (np.eye(2), [[0, 1], [0, 0], [1, 1], [2, 3]],
              [[1, 0], [1, np.spacing(1.) * 32]]):
        result = coupled_test(A @ r, A @ J, return_correction=True)
        assert result['rank'] == 2
        assert result['reason'] == 'missing_calibration'
        assert list(map(Fraction, result['exact_correction'])) == list(solution)
        assert Fraction(result['exact_energy']) == int(solution @ solution)


def test_one_ulp_changes_the_range_and_extreme_units_preserve_the_decision():
    delta = np.spacing(1.)
    out = coupled_test([0, delta], [[1, 1], [1, 1+delta]], radius=1)
    assert out['rank'] == 2 and out['status'] == 'rejected'
    assert Fraction(out['exact_energy']) == 2
    for s in [np.finfo(float).smallest_subnormal, np.finfo(float).max]:
        result = coupled_test([s, -s], [[s, 0], [-s, 0]], radius=1, return_correction=True)
        assert result['exact_correction'] == ['-1', '0']
        assert result['status'] == 'compatible'
        assert result['pvalue'] is None


def test_pair_contrast_and_studentization_are_in_mean_coordinates():
    # The half difference is [1,-2,2,1].
    scale = NoiseScale.from_pairs([[4, 2], [4, 5]], [[2, 6], [0, 3]])
    assert (scale.df, scale.variance) == (4, 2.5)
    risk = 1/8
    assert scale.radius(3, risk=risk) == pytest.approx((7.5*f.isf(risk, 3, 4))**.5)
    result = coupled_test([3, 4, 3], [[1, 0], [0, 1], [1, 0]],
                          variance=scale.variance, df=scale.df, risk=risk)
    assert (result['statistic'], result['reduced']) == (10, 5)
    # F(2,4) survival has a closed form.
    assert result['pvalue'] == pytest.approx((1+5/2)**-2)
    assert result['status'] == 'rejected'
    assert coupled_test([1], [[1]], variance=1, df=2)['reason'] == 'diagnostic_only'


def test_family_size_does_not_shrink_on_missing_tests_and_ties_agree():
    out = holm_decisions([1/16, None, 1/128, 1/16], risk=1/8)
    assert out[0] == out[3] == dict(adjusted=3/16, rejected=False)
    assert out[1] is None
    assert out[2] == dict(adjusted=1/32, rejected=True)


@pytest.mark.parametrize('bad', [
    lambda: coupled_test([1], [[1]], variance=1),
    lambda: coupled_test([1], [[1]], variance=1, df=True),
    lambda: coupled_test([1], [[1]], variance=1, df=2, radius=1),
    lambda: coupled_test([1], [[1]], risk=1/2),
    lambda: coupled_test([1], [[1]], radius=-1),
    lambda: coupled_test([1], [[np.nan]]),
    lambda: coupled_test([1], [[1], [1]]),
    lambda: coupled_test([], []),
    lambda: NoiseScale.from_pairs([1], [1]),
    lambda: NoiseScale.from_pairs([1], [2, 3]),
    lambda: NoiseScale(1, 3).radius(1, risk=0),
    lambda: holm_decisions([2], risk=1/2),
])
def test_bad_calibration_or_geometry(bad):
    with pytest.raises((TypeError, ValueError)):
        bad()


def test_nested_witnesses_remain_on_full_complexity_free_front():
    a, ab, c, d = map(frozenset, ['a', 'ab', 'c', 'd'])
    archive = {0: {h: dict(status='witness', objectives=scores)
                   for h, scores in [(a, (2, 2)), (ab, (1, 1)), (c, (0, 3)), (d, (1, 1))]}}
    out = StructuralIntersector.intersect(archive, include_size=False)
    assert out['objectives'][ab] == (1, 1)
    assert out['full_front'] == (ab, c, d)
    assert out['front'] == (c, d)
    assert ab not in out['minimal']
