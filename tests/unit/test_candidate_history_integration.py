import json
import math
import random
from copy import deepcopy

import numpy as np
import pytest
import torch

from epde import DiscoveryResult
from epde.interface.search_config import RuntimeConfig
from test_discovery_pipeline import engine_search, observations, search


def full_vector_front(systems):
    finite = [system for system in systems if all(map(math.isfinite, system['objectives']))]
    front = []
    for candidate in finite:
        candidate_values = candidate['objectives']
        if not any(other['objectives'] != candidate_values and all(
                a <= b for a, b in zip(other['objectives'], candidate_values)) for other in finite):
            front.append(candidate)
    return front


def equations_and_objectives(systems):
    return [(system['equations'], system['objectives'], system.get('objective_labels')) for system in systems]


@pytest.mark.parametrize('engine', ['nsga2', 'moeadd', 'moeadd-plain', 'nsga2-records'])
def test_native_candidate_history_recomputes_complete_fronts_and_round_trips(tmp_path, engine):
    with engine_search(engine) as session:
        result = session.discover(observations(engine=engine))
        assert session.config.runtime.record_candidate_history
        history = result.candidate_history
        assert history is not None
        snapshot = deepcopy(result.as_dict())
        second_snapshot = session.result
        second_snapshot.candidate_history['systems'][0]['objectives'].clear()
        assert session.result.as_dict() == snapshot

    assert result.as_dict() == snapshot
    all_systems = history['systems']
    systems_by_id = {system['id']: system for system in all_systems}
    assert len(systems_by_id) == len(all_systems) > 0
    assert all(type(system_id) is int for system_id in systems_by_id)
    assert {len(system['objectives']) for system in all_systems} == {8 if engine == 'nsga2-records' else 4}
    if engine == 'nsga2-records':
        expected = [dict(metric=m, trajectory=r, variable=v) for r in (0, 1)
                    for m in ('wape', 'instability') for v in ('u', 'v')]
        assert all(system['objective_labels'] == expected for system in all_systems)

    terminal = [systems_by_id[system_id] for system_id in history['terminal_ids']]
    assert equations_and_objectives(terminal) == equations_and_objectives(
        [system for level in result.levels for system in level])
    terminal_front = full_vector_front(terminal)
    measured = [system for system in all_systems if not system['stamped']]
    cumulative_front = full_vector_front(measured)
    active = [systems_by_id[system_id] for system_id in history['active_ids']]
    assert active
    assert history['active_front_ids'] == [system['id'] for system in full_vector_front(active)]
    assert history['terminal_front_ids'] == [system['id'] for system in terminal_front]
    assert history['cumulative_front_ids'] == [system['id'] for system in cumulative_front]
    assert equations_and_objectives(result.front) == equations_and_objectives(terminal_front)
    assert result.cumulative_front == cumulative_front
    assert set(systems_by_id) > set(history['terminal_ids'])

    assert history['proposals'] and history['events']
    epochs = [event['epoch'] for event in history['events']]
    assert epochs == sorted(epochs)
    assert set(epochs) >= {0, 1, 2}
    assert all(event['action'] and event['source'] for event in history['events'])
    assert {event['action'] for event in history['events']} >= {'offered', 'fitted', 'admitted'}
    proposal_ids = {proposal['id'] for proposal in history['proposals']}
    assert len(proposal_ids) == len(history['proposals'])
    support_ids = {support['id'] for support in history['supports']}
    assert all(proposal['support_id'] in support_ids for proposal in history['proposals'])
    events = history['events']
    offered_at = {event['proposal_id']: index for index, event in enumerate(events) if event['action'] == 'offered'}
    assert set(offered_at) == proposal_ids
    assert {event['system_id'] for event in events if event['action'] == 'fitted'} == {
        system['id'] for system in measured}
    for event_index, event in enumerate(events):
        if event.get('system_id') is not None:
            assert event['system_id'] in systems_by_id
        if event.get('proposal_id') is not None:
            assert offered_at[event['proposal_id']] <= event_index
        if event.get('fit_id') is not None:
            assert 0 <= event['fit_id'] <= event_index
            fitted = events[event['fit_id']]
            assert fitted['action'] == 'fitted'
            assert fitted['system_id'] == event['system_id']
            assert fitted['proposal_id'] == event['proposal_id']

    path = tmp_path / 'with-candidate-history.json'
    result.save(path)
    loaded = DiscoveryResult.load(path)
    assert loaded.as_dict() == snapshot
    assert loaded.cumulative_front == cumulative_front

    payload = json.loads(path.read_text(encoding='utf-8'))
    payload.pop('candidate_history')
    payload['schema_version'] = 1
    loaded_legacy = DiscoveryResult.from_dict(payload)
    assert loaded_legacy.candidate_history is None
    assert loaded_legacy.cumulative_front is None
    assert loaded_legacy.front == result.front


def test_native_candidate_history_preserves_tied_ids(monkeypatch):
    from epde.structure.main_structures import SoEq

    objectives = SoEq.obj_fun.fget

    def tied_objectives(system):
        return np.ones_like(objectives(system))

    # Keep real candidates and fits while making every scored system an exact tie.
    monkeypatch.setattr(SoEq, 'obj_fun', property(tied_objectives))
    with engine_search('nsga2') as session:
        result = session.discover(observations())
    history = result.candidate_history
    system_ids = [system['id'] for system in history['systems'] if not system['stamped']]
    assert len(system_ids) > len(history['terminal_ids']) > 1
    assert {tuple(system['objectives']) for system in history['systems']} == {(1.,) * 4}
    assert history['terminal_front_ids'] == history['terminal_ids']
    assert history['cumulative_front_ids'] == system_ids


def test_declined_placeholder_does_not_inherit_the_previous_fitted_event():
    from epde.interface.candidate_history import CandidateHistory
    from epde.interface.results import _system
    from epde.operators.common.objectives import LOSS_NAN_VAL

    with engine_search('single') as session:
        session.discover(observations(engine='single'))
        candidate = session._resulting_population[0]
        history = CandidateHistory(session.config.objectives)
        history.offer(candidate, 'before_decline')
        history.fitted(candidate, 'before_decline')

        # A failed slot can still carry fitted flags and a provisional score.
        next(iter(candidate.vals)).fitness_value = LOSS_NAN_VAL
        history.fitted(candidate, 'after_decline')
        history.outcome(candidate, 'rejected', 'after_decline')
        candidate.set_objective_functions([lambda _: -1.])
        exported = history.export([candidate], [_system(candidate)], [candidate])

    assert [event['action'] for event in exported['events']] == ['offered', 'fitted', 'rejected']
    rejected = exported['events'][-1]
    assert rejected['proposal_id'] == 0
    assert rejected['system_id'] is None
    assert rejected['fit_id'] is None
    assert exported['terminal_ids'] == [1]
    assert exported['systems'][1]['stamped']
    assert exported['cumulative_front_ids'] == [0]


def test_candidate_history_opt_out_preserves_search_and_random_streams():
    def discover(runtime):
        random.seed(19)
        np.random.seed(19)
        torch.manual_seed(19)
        with search(config={'runtime': runtime}, training_epochs=2) as session:
            result = session.discover(observations())
            return result, deepcopy(session.pareto_history), (random.random(), np.random.random(), torch.rand(()).item())

    assert RuntimeConfig().record_candidate_history is True
    with_history, with_epochs, with_draws = discover({})
    without_history, without_epochs, without_draws = discover({'record_candidate_history': False})
    assert with_history.candidate_history['systems']
    assert without_history.candidate_history is None
    assert without_history.cumulative_front is None
    with_payload, without_payload = with_history.as_dict(), without_history.as_dict()
    with_payload.pop('candidate_history')
    without_payload.pop('candidate_history', None)
    assert with_payload == without_payload
    assert with_epochs == without_epochs
    assert with_draws == without_draws


def test_candidate_history_across_checkpoint_continuation(tmp_path, monkeypatch):
    from epde.interface.checkpoint import EpochCheckpoint

    data = observations()
    path = tmp_path / 'history.zip'
    with engine_search('nsga2') as session:
        expected = session.discover(data).candidate_history

    class Interrupted(Exception):
        pass

    save = EpochCheckpoint.save

    def interrupt(checkpoint, session, epoch, stopped):
        save(checkpoint, session, epoch, stopped)
        raise Interrupted

    with monkeypatch.context() as patch:
        patch.setattr(EpochCheckpoint, 'save', interrupt)
        with engine_search('nsga2') as session, pytest.raises(Interrupted):
            session.discover(data, checkpoint=path)

    with engine_search('nsga2') as session:
        resumed = session.resume(path, data).candidate_history
    assert resumed == expected


def test_single_objective_candidate_history_preserves_ranked_result():
    with engine_search('single') as session:
        result = session.discover(observations(engine='single'))
    history = result.candidate_history
    systems = history['systems']
    systems_by_id = {system['id']: system for system in systems}
    terminal = [systems_by_id[system_id] for system_id in history['terminal_ids']]
    assert {len(system['objectives']) for system in systems} == {1}
    assert equations_and_objectives(terminal) == equations_and_objectives(result.ranked)
    assert result.front == result.ranked[:1]
    assert history['terminal_front_ids'] == history['terminal_ids'][:1]
    eligible = [system for system in systems if not system['stamped'] and math.isfinite(system['objectives'][0])]
    best = min(system['objectives'][0] for system in eligible)
    assert result.cumulative_front == [system for system in eligible if system['objectives'][0] == best]

@pytest.mark.parametrize('layout,metrics', [
    ('single', ['l2_relative']),
    ('single-instability', ['instability']),
    ('default', ['wape', 'instability']),
    ('records', ['wape', 'instability']),
    ('legacy', ['wape', 'complexity']),
])
def test_objective_labels_follow_fits_and_survive_save_load(layout, metrics, tmp_path):
    random.seed(19)
    np.random.seed(19)
    torch.manual_seed(19)
    single = layout.startswith('single')
    options = dict(system_rps_mode='repair') if single or layout == 'legacy' else {}
    if single:
        options.update(multiobjective_mode=False, max_deriv_order=2, data_fun_pow=2,
                       equation_factors_max_number=2, discrepancy_metric='l2_relative',
                       single_objective_metric='instability' if layout.endswith('instability') else 'discrepancy')
    if layout == 'legacy':
        options.update(engine='moeadd', second_objective='complexity')
    if layout == 'records':
        options.update(multisample_discrepancy='per_record', multisample_mode='joint')
    variables = ['u'] if single else ['u', 'v']
    expected = [dict(metric=m, variable=v) for m in metrics for v in variables]
    if layout == 'records':
        expected = [dict(label, trajectory=r) for r in (0, 1) for label in expected]
    data = observations(engine='single' if single else 'nsga2-records' if layout == 'records' else None)
    with search(**options) as session:
        result = session.discover(data)
        population = session._resulting_population
        live = population if single else [s for level in population for s in level]
        terminal = result.ranked if single else [s for level in result.levels for s in level]
        assert live and len(live) == len(terminal)
        for system, row in zip(live, terminal):
            assert system.objective_labels == row['objective_labels'] == expected
            np.testing.assert_array_equal(system.obj_fun, row['objectives'])
            for label, value in zip(expected, row['objectives']):
                equation = system.vals[label['variable']]
                if layout == 'records':
                    scores = (equation._record_wape if label['metric'] == 'wape'
                              else equation._record_instability)
                    measured = scores[label['trajectory']]
                elif label['metric'] == 'complexity':
                    from epde.eq_mo_objectives import equation_complexity
                    measured = equation_complexity(system, equation_key=label['variable'])
                elif label['metric'] == 'instability':
                    measured = equation.coefficients_stability
                else:
                    measured = equation.fitness_value
                assert value == measured
    path = tmp_path / 'result.json'
    result.save(path)
    loaded = DiscoveryResult.load(path)
    assert loaded.as_dict() == result.as_dict()
    assert loaded.candidate_history['systems']
    for row in loaded.candidate_history['systems']:
        assert row['objective_labels'] == expected
        assert len(row['objectives']) == len(expected)
    if not single:
        assert loaded.front == full_vector_front(terminal)
        for key in variables:
            for row in loaded.variable_fronts[key]:
                assert row['objective_labels'] == [v for v in expected if v['variable'] == key]
                assert len(row['objectives']) == len(row['objective_labels'])
