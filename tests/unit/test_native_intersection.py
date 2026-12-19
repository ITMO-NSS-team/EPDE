"""Integration checks from search offers to portable multisample reports."""
from fractions import Fraction
import random

import numpy as np
import pytest

from epde import (DiscoveryResult, EpdeSearch, MultisampleIntersection,
                  TrajectoryData)
from epde.multisample.discovery import _Analysis


def _feature(label):
    return [dict(label=label, family='test', derivative=None, parameters={})]


def _chart(options, samples):
    analysis = _Analysis(options, [key for key, *_ in samples])
    design = analysis.rows.offer('u', _feature("u'"), (_feature('x'), _feature('z')), samples)
    analysis._add(design, 'offered')
    return analysis.report()['charts'][0]


@pytest.mark.parametrize('scale', [1, 3])
def test_deletion_witness_is_replayed_in_the_parent_chart(scale):
    # Closed balls touch at a point. The child supplies its exact rational witness.
    samples = [('a', np.diag([scale, 1]), [1, 1], np.ones(2)),
               ('b', np.diag([scale, 1]), [1, -2], np.ones(2))]
    chart = _chart(MultisampleIntersection(radii={'a': 1, 'b': 2}, probe_deletions=True), samples)
    summary = chart['tiers']['universal']
    assert len(chart['supports']) == 4
    assert summary['provisional'] == summary['nesting_conflicts'] == []
    only, = summary['minimal']
    assert chart['supports'][only]['columns'] == [0]
    parent = chart['supports'][0]['fits']['universal']
    assert parent['status'] == 'witness'
    for record in parent['records']:
        assert list(map(Fraction, record['exact_coefficients'])) == [Fraction(1, scale), 0]


def test_local_minimal_support_can_be_redundant_only_on_one_tier():
    # Independently x explains both rows. A common x slope requires z as well.
    samples = [('a', [[1, 1]], [3], [1]), ('b', [[1, -1]], [1], [1])]
    options = MultisampleIntersection(radii={'a': 0, 'b': 0}, probe_deletions=True,
                                      share=lambda var, term: term == _feature('x'))
    chart = _chart(options, samples)
    assert len(chart['tiers']['structure']['minimal']) == 2
    assert len(chart['tiers']['partial']['minimal']) == 1
    assert chart['tiers']['universal']['minimal'] == [0]
    fit = chart['supports'][0]['fits']['universal']
    assert [r['coefficients'] for r in fit['records']] == [[2., 1.], [2., 1.]]
    assert fit['objectives'] == [2, 0., 0.]


def test_missing_predictor_does_not_remove_the_record_from_a_deletion():
    options = MultisampleIntersection(radii={'a': 0, 'b': 0}, probe_deletions=True)
    analysis = _Analysis(options, ('a', 'b'))
    for label, last in [('z', np.nan), ('w', 1)]:
        design = analysis.rows.offer('u', _feature("u'"), (_feature('x'), _feature(label)),
                                     [('a', np.eye(2), [1, 0], np.ones(2)),
                                      ('b', [[1, 0], [0, last]], [1, 0], np.ones(2))])
        analysis._add(design, 'offered')
    chart, = analysis.report()['charts']
    assert chart['supports'][0]['fits']['structure']['reason'] == 'missing_rows'
    only, = chart['tiers']['universal']['minimal']
    assert chart['supports'][only]['columns'] == [0]
    assert not chart['tiers']['universal']['provisional']


def test_no_calibration_no_false_physical_witness():
    chart = _chart(MultisampleIntersection(), [('a', [[1, 2]], [3], [1]), ('b', [[2, 1]], [3], [1])])
    fits = chart['supports'][0]['fits']
    assert fits['universal']['rank'] == 2
    assert all(fit['status'] == 'unresolved' for fit in fits.values())
    assert all(not tier['front'] for tier in chart['tiers'].values())


@pytest.mark.parametrize('form', ['weak', 'strong'])
def test_native_two_records_keep_opposing_slopes_and_portable_ids(tmp_path, form):
    random.seed(7)
    np.random.seed(7)
    t = np.linspace(0., 3., 121)
    data = [TrajectoryData({'t': t}, {'u': 2. + sign*t}, trajectory_id=key)
            for key, sign in [('descending', -1), ('ascending', 1)]]
    def sensor_map(key, equations):
        equation, = equations
        assert equation['X'].shape[1] == len(equation['coefficients'])
        if key == 'ascending':
            return None
        # A two-row test chart with one shared sensor.
        residual = (equation['X'] @ equation['coefficients'] - equation['y'])[0]
        return [residual, residual], [[1], [1]], 0.

    options = MultisampleIntersection(share=lambda var, term: term[0]['label'] != '1',
                                      probe_deletions=True, include_size=False,
                                      system_measurements=sensor_map)
    with EpdeSearch(default_preprocessor_type='FD', system_rps_mode='plain', engine='nsga2',
                    system_rps_params={'constant_token': True, 'variable_order_seed': 7},
                    multisample_mode='joint', evaluation_form=form, boundary_width=4,
                    population_size=4, training_epochs=1, equation_terms_max_number=3,
                    equation_factors_max_number=1, max_deriv_order=(1,), data_fun_pow=2) as search:
        result = search.discover(data, intersection=options)
        assert search.result.intersection == result.intersection
        assert search._candidate_history.analysis is None
    path = tmp_path / 'result.json'
    result.save(path)
    report = DiscoveryResult.load(path).intersection
    assert report == result.intersection
    assert report['trajectories'] == ['descending', 'ascending']
    assert not report['include_size']
    assert report['system_tests']
    for row in report['system_tests']:
        assert not result.candidate_history['systems'][row['system_id']]['stamped']
        one, two = row['records']
        assert one['test']['rank'] == 1 and one['test']['rows'] == 2
        assert two['test']['reason'] == 'missing_system_map'
    chart, = report['charts']
    unit, = [j for j, t in enumerate(chart['terms']) if t[0]['label'] == '1']
    intercept, = [s for s in chart['supports'] if s['columns'] == [unit]]
    slopes = [r['coefficients'][0] for r in intercept['fits']['structure']['records']]
    assert slopes[0] < 0 < slopes[1]
    assert intercept['fits']['universal']['status'] == 'unresolved'
    assert any('offered' in s['sources'] for s in chart['supports'])
    for item in chart['supports']:
        for sid in item['system_ids']:
            assert not result.candidate_history['systems'][sid]['stamped']
    assert all(not s['front'] for s in chart['tiers'].values())
