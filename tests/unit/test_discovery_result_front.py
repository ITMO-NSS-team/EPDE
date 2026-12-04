import numpy as np
import pytest

from epde import DiscoveryResult


def candidate(tag, values):
    return dict(equations=[{'text': tag}], objectives=list(values))


def test_saved_levels_can_add_and_remove_members_of_the_first_level(tmp_path):
    shared = candidate('same equation', [1., 0., 1., 2.])
    duplicate = candidate('second fit', shared['objectives'])
    near = candidate('same equation', [np.nextafter(1., 0.), 3., 1., 2.])
    worse = candidate('dominated', [1., 3., 1., 2.])
    invalid = [candidate(str(value), [0., 1., value, 0.]) for value in (np.inf, -np.inf, np.nan)]
    large = candidate('finite', [0., 2e7, 4., 9.])
    result = DiscoveryResult('multiobjective', [[worse, shared], [], [near, duplicate, large, *invalid]],
                             [], {}, [])
    path = tmp_path / 'systems.json'
    result.save(path)
    loaded = DiscoveryResult.load(path)
    assert loaded.front == [shared, near, duplicate, large]
    assert loaded.levels[0] == [worse, shared]
    loaded.levels[0][0]['objectives'] = [0.] * 4
    assert loaded.front == [loaded.levels[0][0]]


@pytest.mark.parametrize('width', [1, 2, 4, 6, 9])
def test_full_vector_front_matches_all_pairs_in_input_order(width):
    rng = np.random.default_rng(23)
    rows = rng.integers(0, 9, (85, width)).tolist()
    rows.extend([rows[0], rows[8], [0] * (width - 1) + [4]] * 2)
    systems = [candidate(str(i), v) for i, v in enumerate(rows)]
    levels = [systems[:11], systems[11:40], systems[40:]]
    expected = [s for s, v in zip(systems, rows) if not any(
        u != v and all(a <= b for a, b in zip(u, v)) for u in rows)]
    assert DiscoveryResult('multiobjective', levels, [], {}, []).front == expected


def test_empty_unmeasured_and_single_objective_results():
    for levels in ([], [[]], [[candidate('no finite measurement', [np.nan, 0.])]]):
        assert DiscoveryResult('multiobjective', levels, [], {}, []).front == []
    ranked = [candidate('first', [3.]), candidate('second', [1.])]
    assert DiscoveryResult('single', [], ranked, {}, []).front == ranked[:1]
    assert DiscoveryResult('single', [], [], {}, []).front == []
