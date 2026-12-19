"""One latent measurement correction must explain every affected row."""
from fractions import Fraction

import numpy as np
import pytest

from epde import CoefficientIntersector, RecordEvaluator, MultisampleIntersection
from epde.multisample.discovery import _Analysis


def test_identical_sensor_error_cannot_correct_opposite_observation_errors():
    # y errors in both windows are copies of one readout.
    J = np.array([[[0], [1]], [[0], [1]]])
    bad = RecordEvaluator([[1], [1]], [1, -1], error_map=J, radius=1)
    assert bad.evaluate([0])['reason'] == 'outside_error_range'
    good = RecordEvaluator([[1], [1]], [1, 1], error_map=J, radius=1)
    replay = good.evaluate([0])
    assert replay['status'] == 'witness' and replay['error_rank'] == 1
    assert replay['exact_correction'] == ['-1']
    assert replay['residual'] == 1
    assert RecordEvaluator([[1], [1]], [1, 1], error_map=J).evaluate([0])['status'] == 'unresolved'


def test_coefficient_changes_the_direction_of_the_required_correction():
    # The same additive error appears on both sides: (2 + e)c = (3 + e).
    r = RecordEvaluator([[2]], [3], error_map=[[[1], [1]]], radius=1)
    assert r.evaluate([1])['status'] == 'excluded'
    assert r.evaluate([2])['exact_correction'] == ['-1']
    assert r.evaluate([Fraction(3, 2)])['residual'] == 0
    assert r.evaluate([0])['residual'] == 3
    with pytest.raises(ValueError):
        RecordEvaluator([[2]], [3], error_map=[[[1], [1]]], weights=[1])


def test_nonidentifiable_measurement_corrections_use_minimum_norm():
    r = RecordEvaluator([[0]], [1], error_map=[[[0, 0], [1, 1]]], radius=1)
    assert r.evaluate([0])['exact_correction'] == ['-1/2', '-1/2']


def test_shared_fit_replays_local_corrections_and_keeps_unresolved_failures(monkeypatch):
    J = [[[0], [1]]]
    records = {k: RecordEvaluator([[1]], [k], radius=k, error_map=J) for k in (0, 2)}
    def unavailable(*args, **kwargs):
        raise ArithmeticError
    monkeypatch.setattr('scipy.optimize.minimize', unavailable)
    result = CoefficientIntersector.fit(records)
    assert result['status'] == 'unresolved'
    verified = CoefficientIntersector.fit(records, starts=[{0: [0], 2: [0]}])
    assert verified['status'] == 'witness'
    assert verified['record_tests'][2]['exact_correction'] == ['-2']


def test_native_calibration_gets_actual_support_and_trajectory():
    seen = []
    def sensor(key, variable, target, features, X, y, weights):
        seen.append((key, variable, len(features)))
        J = np.zeros((len(y), len(features)+1, 1))
        J[:, -1, 0] = 1
        return dict(error_map=J, radius=0)
    options = MultisampleIntersection(calibration=sensor, probe_deletions=True)
    analysis = _Analysis(options, ('a', 'b'))
    design = analysis.rows.offer('u', [{'label':'du'}], [[{'label':'x'}]],
                                 [(k, [[3]], [1], [1]) for k in ('a', 'b')])
    analysis._add(design, 'offered')
    chart, = analysis.report()['charts']
    assert set(seen) == {(k, 'u', s) for s in (0, 1) for k in ('a', 'b')}
    assert chart['tiers']['universal']['minimal'] == [0]
    assert chart['tiers']['universal']['provisional'] == []
    fit = chart['supports'][0]['fits']['universal']
    assert fit['records'][0]['exact_coefficients'] == ['1/3']
    assert fit['records'][1]['measurement_test']['exact_correction'] == ['0']
