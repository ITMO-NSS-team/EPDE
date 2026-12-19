"""Native plain fits and the designs used for multisample comparisons."""
import pickle
import random

import numpy as np
import pytest

from epde import EpdeSearch, TrajectoryData
from epde.interface.candidate_history import CandidateHistory
from epde.interface.multisample_rows import EquationRows
from epde.structure.evaluation_rows import resolve_context, slot_of


@pytest.mark.parametrize('form,explicit', [('strong', True), ('weak', True), ('strong', False)])
def test_designs_match_live_history_and_survive_cache_release(monkeypatch, form, explicit):
    rows = EquationRows()
    measured = {}
    original = CandidateHistory._record

    def snapshot(history, system, record=None):
        sid = original(history, system, record)
        if sid not in measured and not history.systems[sid]['stamped']:
            rows.record(sid, system)
            context = resolve_context()
            measured[sid] = []
            for eq in system.vals:
                y, X = eq.evaluate(context=context)
                weights = context.row_weights(slot_of(eq, context), 'dm')
                measured[sid].append((y, X, weights, eq.weights_final[-1]))
        return sid

    monkeypatch.setattr(CandidateHistory, '_record', snapshot)
    random.seed(7)
    np.random.seed(7)
    data = []
    for n, amplitude in [(121, 1.5), (153, 1.2)]:
        t = np.linspace(0., 3., n)
        data.append(TrajectoryData({'t': t}, {'u': 2.5 - amplitude * np.exp(-t)}))
    with EpdeSearch(default_preprocessor_type='FD', system_rps_mode='plain', engine='nsga2',
                    system_rps_params={'constant_token': explicit, 'variable_order_seed': 7},
                    multisample_mode='joint', evaluation_form=form, boundary_width=4,
                    population_size=4, training_epochs=1, equation_terms_max_number=3,
                    equation_factors_max_number=1, max_deriv_order=(2,), data_fun_pow=2) as search:
        result = search.discover(data)

    restored = pickle.loads(pickle.dumps(rows))
    records = result.candidate_history['systems']
    assert measured and set(measured) == {s['id'] for s in records if not s['stamped']}
    found_constant = False
    for sid, observations in measured.items():
        designs = restored.equations(sid)
        assert len(designs) == len(records[sid]['equations']) == len(observations)
        for design, equation, saved in zip(designs, records[sid]['equations'], observations):
            y, X, weights, trailing = saved
            assert design.variable == equation['variable']
            assert design.target == equation['target']
            features = tuple(term['factors'] for term in equation['terms'])
            assert design.features[:len(features)] == features
            assert len(design.features) == len(features) + (trailing != 0)
            assert [s[0] for s in design.samples] == list(y)
            for key, matrix, target, w in design.samples:
                assert matrix.dtype == target.dtype == w.dtype == np.float64
                np.testing.assert_array_equal(target, y[key])
                np.testing.assert_array_equal(w, weights[key].reshape(-1))
                np.testing.assert_array_equal(matrix[:, :len(features)], X[key])
                ones = [i for i, factors in enumerate(design.features) if factors[0]['label'] == '1']
                if ones:
                    found_constant = True
                    assert len(ones) == 1
                    kind = 'unit_constant' if explicit else 'intercept'
                    assert design.features[ones[0]][0]['family'] == kind
                    np.testing.assert_array_equal(matrix[:, ones[0]], np.ones_like(target))
    assert found_constant


def test_pre_fit_support_preserves_singular_rows_and_exact_term_identity():
    rows = EquationRows()
    target = [{'label': 'du'}]
    first = [{'label': 'sin', 'parameters': {'freq': 1.0}}]
    second = [{'label': 'sin', 'parameters': {'freq': np.nextafter(1., 2.)}}]
    samples = [('B', np.ones((3, 2)), np.arange(3.), np.array([0., 1., 2.])),
               ('A', np.eye(2), np.arange(2.), np.ones(2))]
    design = rows.offer('u', target, [first, second], samples)
    reordered = rows.offer('u', target, [second, first],
                           [(k, X[:, ::-1], y, w) for k, X, y, w in samples])
    assert [block[0] for block in design.samples] == ['B', 'A']
    assert len(rows._columns) == 2 * (2 + 1 + 1)  # two terms, target and weights per record
    np.testing.assert_array_equal(reordered.samples[1][1], np.eye(2)[:, ::-1])
    samples[0][1].fill(0)
    design.samples[0][2].fill(0)
    np.testing.assert_array_equal(design.samples[0][1], np.ones((3, 2)))
    np.testing.assert_array_equal(design.samples[0][2], np.arange(3.))
    np.testing.assert_array_equal(design.samples[0][3], [0., 1., 2.])
    # A different weak slot can have different values for the same term and record.
    other = rows.offer('v', target, [first, second], samples)
    np.testing.assert_array_equal(other.samples[0][1], np.zeros((3, 2)))
