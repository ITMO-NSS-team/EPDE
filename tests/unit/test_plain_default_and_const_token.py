"""Tests for system_rps_mode='plain' default and standalone unit-constant token ('1')."""

import numpy as np
import pytest

import epde
from epde.interface.prepared_tokens import UnitConstantToken
from epde.interface.search_config import SearchSpaceConfig, load_search_config
from epde.structure.main_structures import Term


def test_plain_is_default_with_legacy_fallbacks():
    cfg = load_search_config()
    assert cfg.search_space.system_rps_mode == 'plain'
    assert cfg.search_space.system_rps_params['constant_token'] is True
    assert SearchSpaceConfig().system_rps_mode == 'plain'

    # Omitting system_rps_mode with legacy-only options falls back to 'repair'
    assert load_search_config(overrides={'use_solver': True}).search_space.system_rps_mode == 'repair'
    assert load_search_config(overrides={'multiobjective_mode': False}).search_space.system_rps_mode == 'repair'
    assert load_search_config(overrides={'second_objective': 'complexity'}).search_space.system_rps_mode == 'repair'
    assert load_search_config(overrides={'sparsity_cls': 'lasso'}).search_space.system_rps_mode == 'repair'

    # Explicitly asking for 'plain' with incompatible flags still raises
    with pytest.raises(ValueError):
        load_search_config(overrides={'system_rps_mode': 'plain', 'use_solver': True})
    with pytest.raises(ValueError):
        load_search_config(overrides={'system_rps_mode': 'plain', 'multiobjective_mode': False})
    with pytest.raises(ValueError):
        load_search_config(overrides={'system_rps_mode': 'plain', 'second_objective': 'complexity'})
    with pytest.raises(ValueError):
        load_search_config(overrides={'system_rps_mode': 'plain', 'sparsity_cls': 'lasso'})


def test_unit_constant_token_pool_and_standalone_invariants():
    t = np.linspace(0.0, 2.0, 41)
    u = np.exp(-t) + 2.5
    search = epde.EpdeSearch(
        use_solver=False,
        evaluation_form='weak',
        boundary_width=2,
        population_size=6,
        training_epochs=1,
    )
    _, domain = search.createDomain([t], boundary_width=2)
    _, traj = search.createTrajectory({'u': u}, domain, cache_id=0)
    search.create_pool([traj], max_deriv_order=(1,))

    const_fams = [f for f in search.pool.families if f.status.get('standalone_only')]
    assert len(const_fams) == 1
    assert const_fams[0].tokens == ['1']

    # Random multi-factor terms must never combine '1' with another factor
    np.random.seed(42)
    saw_const = False
    for _ in range(200):
        term = Term(search.pool, max_factors_in_term=2)
        has_const = any(f.status.get('standalone_only') for f in term.structure)
        if has_const:
            saw_const = True
            assert len(term.structure) == 1
    assert saw_const


def test_plain_mode_single_fit_and_constant_ode_recovery():
    t = np.linspace(0.0, 3.0, 121)
    # du/dt = -u + 2.5  -> u(t) = 2.5 - 1.5 * exp(-t)
    u = 2.5 - 1.5 * np.exp(-t)
    np.random.seed(7)
    search = epde.EpdeSearch(
        use_solver=False,
        evaluation_form='weak',
        boundary_width=4,
        population_size=12,
        training_epochs=8,
        equation_terms_max_number=4,
        equation_factors_max_number=1,
    )
    _, domain = search.createDomain([t], boundary_width=4)
    _, traj = search.createTrajectory({'u': u}, domain, cache_id=0)
    search.fit([traj], max_deriv_order=(1,))

    # No siblings emitted under constant_token=True single-fit plain mode
    from epde.operators.common.plain_fit import take_siblings
    assert take_siblings(search._evaluation_context) == []

    # Check that the exact equation du/dt = -u + 2.5 is recovered via standalone '1' token
    found_const = False
    for level in search.equations(only_print=False):
        for sys in level:
            eq = sys.vals['u']
            if any(len(term.structure) == 1 and term.structure[0].status.get('standalone_only')
                   for i, term in enumerate(eq.structure) if i != eq.target_idx):
                found_const = True
                assert np.isfinite(eq.intercept)
                assert abs(eq.intercept - 2.5) < 1e-4 or abs(eq.intercept + 2.5) < 1e-4
                assert eq.weights_final[-1] == 0.0
    assert found_const
