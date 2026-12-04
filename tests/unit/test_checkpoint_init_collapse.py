import pytest

from epde.interface.checkpoint import EpochCheckpoint
from epde.operators.multiobjective.moeadd_specific import InitialParetoLevelSorting
from test_discovery_pipeline import engine_search, observations


@pytest.mark.parametrize('engine', ['moeadd-plain', 'nsga2', 'nsga2-records'])
@pytest.mark.parametrize('survivors', [0, 1])
def test_stopped_initialization_checkpoint_resumes_without_replaying(
        tmp_path, monkeypatch, engine, survivors):
    data = observations(engine=engine)
    checkpoint = tmp_path / 'collapsed.zip'
    initialize = InitialParetoLevelSorting.apply

    def collapse(self, population, arguments):
        population = initialize(self, population, arguments)
        population.population = population.population[:survivors]
        assert len(population.population) == survivors
        population.levels = [population.population]
        population.unplaced_candidates = []
        population._init_collapsed = True
        return population

    saved_epochs = []
    save = EpochCheckpoint.save

    def record_save(self, search, epoch, stopped):
        saved_epochs.append((epoch, stopped))
        return save(self, search, epoch, stopped)

    monkeypatch.setattr(InitialParetoLevelSorting, 'apply', collapse)
    monkeypatch.setattr(EpochCheckpoint, 'save', record_save)
    with engine_search(engine) as session:
        expected = session.discover(data, checkpoint=checkpoint)
    assert saved_epochs == [(0, True)]
    assert len(expected.candidate_history['active_ids']) == survivors

    def unexpected_initialization(*args, **kwargs):
        pytest.fail('Resume reran the initial population sorter.')

    monkeypatch.setattr(InitialParetoLevelSorting, 'apply', unexpected_initialization)
    with engine_search(engine) as session:
        resumed = session.resume(checkpoint, data)
    assert saved_epochs == [(0, True)]
    assert resumed.as_dict() == expected.as_dict()
