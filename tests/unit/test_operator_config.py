import numpy as np
import pytest

from conftest import using_config
from epde import EpdeSearch, TrajectoryData
from epde.interface.search_config import active_config, load_search_config
from epde.operators.common.fitness import SolverBasedFitness
from epde.operators.multiobjective.moeadd_specific import OffspringUpdater
from epde.operators.multiobjective.mutations import get_basic_mutation
from epde.operators.singleobjective.mutations import get_singleobjective_mutation
from epde.operators.utils.template import add_base_param_to_operator


@pytest.mark.parametrize(
    'multiobjective, factory, default_probability, equation_defaults',
    [
        (True, get_basic_mutation, 1, {'r_mutation': 0.6, 'n_added_terms': 12,
                                       'term_addition_prob': 0.5}),
        (False, get_singleobjective_mutation, 0.7, {'r_mutation': 0.6}),
    ],
)
def test_standalone_factories_resolve_each_active_config(
        multiobjective, factory, default_probability, equation_defaults):
    with using_config(multiobjective_mode=multiobjective):
        baseline = factory({})
    with using_config(
        multiobjective_mode=multiobjective,
        operators={'EquationMutation': {'r_mutation': 0.3}},
    ):
        configured = factory({})
        direct = factory({'r_mutation': 0.1, 'indiv_mutation_prob': 0.4})
    with using_config(multiobjective_mode=multiobjective):
        assert factory({}).suboperators['equation_mutation'].params == equation_defaults

    assert baseline.params['indiv_mutation_prob'] == default_probability
    assert baseline.suboperators['equation_mutation'].params == equation_defaults
    assert configured.params['indiv_mutation_prob'] == default_probability
    assert configured.suboperators['equation_mutation'].params == {
        **equation_defaults, 'r_mutation': 0.3,
    }
    assert direct.params['indiv_mutation_prob'] == 0.4
    assert direct.suboperators['equation_mutation'].params == {
        **equation_defaults, 'r_mutation': 0.1,
    }


def test_factory_explicit_operator_defaults_win_over_ambient_search():
    config = load_search_config(overrides={
        'multiobjective_mode': False,
        'operators': {'SystemMutation': {'indiv_mutation_prob': 0.25}},
    })
    with using_config(multiobjective_mode=True) as ambient:
        mutation = get_singleobjective_mutation(
            {}, operator_defaults=config.evolution.operators,
        )
        assert active_config() is ambient

    assert mutation.params['indiv_mutation_prob'] == 0.25
    assert mutation.suboperators['equation_mutation'].params == {'r_mutation': 0.6}


def test_direct_operator_params_do_not_share_nested_values():
    configured = {'layers': [8, 8]}
    direct = {'layers': [16, 16]}
    config = load_search_config(overrides={
        'operators': {'SolverBasedFitness': {'deepxde_config': configured}},
    })
    defaults = config.evolution.operators
    first, second, overridden = [SolverBasedFitness(['deepxde_config']) for _ in range(3)]
    add_base_param_to_operator(first, {}, operator_defaults=defaults)
    add_base_param_to_operator(second, {}, operator_defaults=defaults)
    add_base_param_to_operator(overridden, {'deepxde_config': direct},
                               operator_defaults=defaults)

    assert overridden.params['deepxde_config']['layers'] == [16, 16]
    first.params['deepxde_config']['layers'].append(4)
    overridden.params['deepxde_config']['layers'].append(4)

    assert second.params['deepxde_config']['layers'] == [8, 8]
    assert defaults['SolverBasedFitness']['deepxde_config']['layers'] == [8, 8]
    assert configured['layers'] == [8, 8]
    assert direct['layers'] == [16, 16]


@pytest.mark.parametrize(
    'multiobjective, selection_key, default_fraction',
    [(True, 'MOEADDSelection', 0.2), (False, 'RouletteWheelSelection', 0.4)],
)
def test_search_assembles_operator_params_from_its_config(
        multiobjective, selection_key, default_fraction):
    with EpdeSearch(multiobjective_mode=multiobjective) as baseline:
        operator = baseline.director.builder.blocks_labeled['selection']._operator
        assert operator.params['parents_fraction'] == default_fraction

        with EpdeSearch(
            multiobjective_mode=multiobjective,
            config={'evolution': {'operators': {selection_key: {'parents_fraction': 0.5}}}},
        ) as configured:
            selected = configured.director.builder.blocks_labeled['selection']._operator
            assert selected.params['parents_fraction'] == 0.5
            assert operator.params['parents_fraction'] == default_fraction


def test_moeadd_setter_preserves_operator_params_when_omitted():
    operators = {
        'MOEADDSelection': {'delta': 0.3},
        'SortingBasedNeighborSelector': {'number_of_neighbors': 4},
        'PopulationUpdater': {'PBI_penalty': 7.0},
    }
    with EpdeSearch(
        engine='moeadd', operators=operators, subregion_mating_limitation=0.6,
        neighbors_number=2, PBI_penalty=5.0,
    ) as search:
        blocks = search.director.builder.blocks_labeled
        selection = blocks['selection']._operator
        neighborhood = selection.suboperators['neighborhood_selector']
        offspring = blocks['pareto_updater_compl']._operator
        updater = offspring.suboperators['pareto_level_updater']

        def assert_params(delta, neighbors, penalty):
            assert selection.params['delta'] == delta
            assert neighborhood.params['number_of_neighbors'] == neighbors
            assert search.optimizer_init_params['neighbors_number'] == neighbors
            assert updater.params['PBI_penalty'] == penalty

        assert_params(0.3, 4, 7.0)
        search.set_moeadd_params(training_epochs=2)
        assert search.optimizer_exec_params['epochs'] == 2
        assert_params(0.3, 4, 7.0)

        search.set_moeadd_params(
            subregion_mating_limitation=0.8, neighbors_number=3, PBI_penalty=9.0,
        )
        assert_params(0.8, 3, 9.0)
        search.set_moeadd_params(training_epochs=3)
        assert_params(0.8, 3, 9.0)
        for key, params in operators.items():
            assert search.config.evolution.operators[key].items() >= params.items()


@pytest.mark.parametrize('engine', ['moeadd', 'nsga2'])
def test_interleaved_searches_keep_retry_limits(monkeypatch, engine):
    observed = []
    update = OffspringUpdater._update

    def record(self, objective, arguments):
        if objective.unplaced_candidates:
            observed.append((active_config().evolution.operators, dict(self.params)))
        return update(self, objective, arguments)

    monkeypatch.setattr(OffspringUpdater, '_update', record)
    options = dict(
        engine=engine, system_rps_mode='plain', default_preprocessor_type='FD',
        population_size=5, training_epochs=1, equation_terms_max_number=3,
        equation_factors_max_number=1, max_deriv_order=2, boundary_width=4,
        verbose_params={'show_iter_idx': False, 'candidate_objectives': False},
    )
    t = np.linspace(0, 9, 100)
    data = TrajectoryData({'t': t}, {'u': np.sin(t), 'v': np.cos(t)})
    with EpdeSearch(**options, operators={
        'ParetoLevelUpdater': {'mutation_attempt_limit': 1},
    }) as first, EpdeSearch(**options, operators={
        'ParetoLevelUpdater': {'mutation_attempt_limit': 4, 'offspring_attempt_limit': 2},
    }, director_params={
        'pareto_combiner_params': {'mutation_attempt_limit': 2},
    }) as second:
        for search, mutation_limit, offspring_limit in (
            (first, 1, 3), (second, 2, 2), (first, 1, 3),
        ):
            observed.clear()
            result = search.discover(data)
            assert result.front
            assert observed
            for operator_defaults, operator_params in observed:
                assert operator_defaults is search.config.evolution.operators
                assert operator_params == {
                    'mutation_attempt_limit': mutation_limit,
                    'offspring_attempt_limit': offspring_limit,
                }

        configured = second.config.evolution.operators['ParetoLevelUpdater']
        assert configured == {'mutation_attempt_limit': 4, 'offspring_attempt_limit': 2}
