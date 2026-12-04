import json
import random
import subprocess
import sys
import numpy as np
import pytest

from epde import DiscoveryResult, EpdeSearch, TrajectoryData, read_trajectories_csv


def observations(offset=0, engine=None):
    t = np.linspace(0, 9, 100)
    fields = {'u': np.sin(t) + offset}
    if engine != 'single':
        fields['v'] = np.cos(t)
    if engine == 'nsga2-records':
        other = {'u': 1.1 * np.sin(t + 0.2) + offset, 'v': 1.1 * np.cos(t + 0.2)}
        return [TrajectoryData({'t': t}, fields), TrajectoryData({'t': t}, other)]
    return TrajectoryData({'t': t}, fields)


def search(**options):
    cfg = dict(system_rps_mode='plain', default_preprocessor_type='FD',
               population_size=5, training_epochs=1, equation_terms_max_number=3,
               instability_metric='dyad', boundary_width=2, verbose_params={'show_iter_idx': False})
    return EpdeSearch(**dict(cfg, **options))


def test_csv_reconstructs_axes_and_binds_columns(tmp_path):
    p = tmp_path / 'input.csv'
    p.write_text('id,t,x,y,dy,f\na,4,8,48,0,2\na,0,8,8,1,2\na,4,2,42,2,2\na,0,2,2,3,2\n')
    opts = dict(coordinates=['t', 'x'], fields={'u': 'y'}, derivatives={'u': ['dy']},
                derivative_orders=(1, 0), external_inputs=['f'], trajectory_id='id')
    d, = read_trajectories_csv(p, **opts)
    np.testing.assert_equal(d.fields['u'], [[2, 8], [42, 48]])
    np.testing.assert_equal(d.derivatives['u'][:, 0], [3, 1, 2, 0])
    assert d.trajectory_id == 'a'
    p.write_text(p.read_text().rsplit('a,0,2', 1)[0])
    with pytest.raises(ValueError, match='Incomplete'):
        read_trajectories_csv(p, **opts)
    p.write_text(p.read_text() + 'a,4,8,48,0,2\n')
    with pytest.raises(ValueError, match='Duplicate'):
        read_trajectories_csv(p, **opts)


def test_new_and_legacy_paths_and_detached_result(tmp_path):
    d = observations()
    np.random.seed(24)
    a = search()
    result = a.discover(d)
    np.random.seed(24)
    b = search()
    domain = b.createDomain(d.grids, ID=0)[1]
    trajectory = b.createTrajectory(d.fields, domain, cache_id=0)[1]
    assert b.fit([trajectory]) is None
    assert b.result == result
    b.close()
    assert a.result == result
    a.close()
    path = tmp_path / 'result.json'
    result.save(path)
    assert DiscoveryResult.load(path) == result
    assert set(result.variable_fronts) == {'u', 'v'}
    assert result.front[0]['equations'][0]['target']


def test_alternating_data_and_config():
    import epde.globals as g
    a, b = search(), search(evaluation_form='forward')
    a.create_pool(observations())
    acache = a.tensor_cache
    b.create_pool(observations(1))
    assert b.tensor_cache is not acache
    b.close()
    assert a.tensor_cache is acache
    np.testing.assert_equal(g.samples_manager[0].raw_field('u'), observations().fields['u'])


@pytest.mark.parametrize('replacement', ['new_pool', 'failed_tensor_rebuild',
                                         'failed_input_binding', 'interrupted_fit'])
def test_live_results_follow_the_fitted_observations(replacement, tmp_path):
    from epde.interface.prepared_tokens import PhasedSine1DTokens

    def record(key, count, offset):
        t = np.linspace(0, 9, count)
        return TrajectoryData({'t': t}, {'u': offset + np.sin(t), 'v': np.cos(t)}, trajectory_id=key)

    original, next_record = record('A', 100, 0), record('B', 121, 4)
    np.random.seed(19)
    with search(free_tensor_cache_after_fit=False) as session:
        saved = session.discover(original)
        path = tmp_path / 'original.json'
        saved.save(path)
        # A request rejected before touching the binding leaves the fit usable.
        with pytest.raises(ValueError, match='IDs must be unique'):
            session.create_pool([original, original])
        assert session.result == saved

        if replacement == 'new_pool':
            session.create_pool(next_record)
        elif replacement == 'failed_tensor_rebuild':
            # Use the already bound trajectory, bypassing input cache replacement.
            trajectory, = session._pool_data
            missing = PhasedSine1DTokens(freq=(100., 200.), freq_from_data=1)
            with pytest.raises(ValueError, match='no spectral peak'):
                session.create_pool(trajectory, additional_tokens=missing)
        elif replacement == 'failed_input_binding':
            with pytest.raises(IndexError, match='boundary'):
                session.create_pool(record('A', 3, 5))
        else:
            def interrupt(snapshot, epoch):
                raise KeyboardInterrupt('interrupted after an epoch')

            session.set_moeadd_params(early_stopping_callback=interrupt)
            with pytest.raises(KeyboardInterrupt, match='after an epoch'):
                session.fit(next_record)
            session.set_moeadd_params()

        assert not session.search_conducted
        assert session.measurement_summary == {}
        assert session.pareto_history == []
        for read in (lambda: session.result, lambda: session.equations(only_print=False),
                     lambda: session.equations_by_variable(only_print=False),
                     session.solver_forms, lambda: session.get_equations_by_complexity(1),
                     session.visualize_solutions):
            with pytest.raises(AttributeError, match='fit'):
                read()

        session.fit(next_record)
        assert session.search_conducted
        assert {(row['trajectory'], row['rows']) for row in session.result.measurements} == {('B', 117)}
        assert session.solver_forms()
        assert saved == DiscoveryResult.load(path)
        assert {(row['trajectory'], row['rows']) for row in saved.measurements} == {('A', 96)}


def test_forward_defers_native_derivatives_until_requested(monkeypatch):
    s = search(evaluation_form='forward', free_tensor_cache_after_fit=False)
    s.set_preprocessor()
    from unittest.mock import Mock
    run = Mock(wraps=s.preprocessor_pipeline.run)
    monkeypatch.setattr(s.preprocessor_pipeline, 'run', run)
    result = s.discover(observations())
    assert result.measurements[0]['form'] == 'forward'
    sample, = s._pool_data
    assert not run.called
    assert sample.base_derivs
    assert run.call_count == len(sample.variable_names)
    sample.base_derivs
    assert run.call_count == len(sample.variable_names)


def test_warning_preferences_are_scoped_to_the_search():
    import warnings
    from epde.interface.runtime import search_operation

    @search_operation
    def probe(search):
        warnings.warn('probe', RuntimeWarning)

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        filters = warnings.filters.copy()
        quiet = search(verbose_params={'show_warnings': False})
        verbose = search(verbose_params={'show_warnings': True})
        assert warnings.filters == filters
        probe(quiet)
        probe(verbose)
        warnings.warn('outside', RuntimeWarning)
        assert [str(w.message) for w in seen if str(w.message) in ('probe', 'outside')] == ['probe', 'outside']


def test_searches_retain_random_streams_and_token_bindings():
    import epde.globals as g
    from epde import GridTokens
    np.random.seed(7)
    a = search()
    shared = GridTokens()
    a.create_pool(observations(), additional_tokens=[shared])
    family = shared.token_family
    expected = np.random.RandomState()
    expected.set_state(np.random.get_state())
    np.random.seed(31)
    b = search()
    t, x = np.arange(10.), np.arange(11.)
    b.create_pool(TrajectoryData({'t': t, 'x': x}, {'u': np.sin(t[:, None]) + x}),
                  additional_tokens=[shared])
    assert family.token_params['dim'] == (0, 0)
    assert shared.token_family.token_params['dim'] == (0, 1)
    assert a.tensor_cache is g.tensor_cache
    assert np.random.randint(1000000) == expected.randint(1000000)


def test_external_csv_inputs_are_per_trajectory(tmp_path):
    import epde.globals as g
    t = np.arange(30)
    path = tmp_path / 'trials.csv'
    rows = ['trial,t,signal,input'] + [f'{key},{n},{np.cos(n)},{n+offset}'
            for key, offset in [('a', 0), ('b', 10)] for n in reversed(t)]
    path.write_text('\n'.join(rows))
    data = read_trajectories_csv(path, coordinates=['t'], fields={'u': 'signal'},
                                 external_inputs={'f': 'input'}, trajectory_id='trial')
    path.write_text('\n'.join([rows[0], *reversed(rows[1:])]))
    reordered = read_trajectories_csv(path, coordinates=['t'], fields={'u': 'signal'},
                                      external_inputs={'f': 'input'}, trajectory_id='trial')
    assert [d.trajectory_id for d in reordered] == [d.trajectory_id for d in data]
    s = search()
    s.create_pool(data)
    for d in data:
        np.testing.assert_array_equal(g.samples_manager[d.trajectory_id].raw_token('f'), d.external_inputs['f'])


@pytest.mark.parametrize('form', ['strong', 'weak', 'forward'])
def test_pde_result_matches_trajectory_api(form):
    t, x = np.linspace(0, 2, 69), np.linspace(-1, 1, 49)
    field = np.exp(-t[:, None]) * np.cos(2*x) + t[:, None]*x/10
    d = TrajectoryData({'t': t, 'x': x}, {'u': field})
    snapshots = []
    for typed in (False, True):
        np.random.seed(23)
        random.seed(23)
        with search(evaluation_form=form, population_size=4, neighbors_number=2,
                    max_deriv_order=(1, 2), data_fun_pow=2) as s:
            if typed:
                snapshots.append(s.discover(d))
            else:
                _, domain = s.createDomain(d.grids, ID=0)
                _, trajectory = s.createTrajectory(d.fields, domain, cache_id=0)
                s.fit([trajectory])
                snapshots.append(s.result)
    assert snapshots[0] == snapshots[1]
    assert snapshots[1].front
    assert snapshots[1].measurements[0]['form'] == form


def test_solver_backed_discovery_matches_legacy(monkeypatch, tmp_path):
    from epde.integrate.basis_integration import BasisAdapter

    solves = []
    solve = BasisAdapter.solve

    def record_solve(adapter, *args, **kwargs):
        value = solve(adapter, *args, **kwargs)
        solves.append(value[1])
        return value

    monkeypatch.setattr(BasisAdapter, 'solve', record_solve)
    d = observations(engine='single')
    snapshots = []
    cfg = dict(engine='moeadd', system_rps_mode='repair', population_size=4,
               neighbors_number=2, max_deriv_order=2, data_fun_pow=2,
               use_solver=True, device='cpu', solver_backend='basis',
               basis_config={'lbfgs_maxiter': 4, 'max_refinements': 0, 'threads': 1})
    checkpoint = tmp_path / 'basis.zip'
    for typed in (False, True):
        np.random.seed(23)
        random.seed(23)
        with search(**cfg) as s:
            if typed:
                snapshots.append(s.discover(d, checkpoint=checkpoint))
            else:
                _, domain = s.createDomain(d.grids, ID=0)
                _, trajectory = s.createTrajectory(d.fields, domain, cache_id=0)
                s.fit([trajectory])
                snapshots.append(s.result)
    assert solves and np.isfinite(solves).all()
    assert snapshots[0] == snapshots[1]
    assert snapshots[0].front
    with search(**cfg) as s:
        assert s.resume(checkpoint, d) == snapshots[0]


def engine_search(engine):
    import torch
    random.seed(19)
    np.random.seed(19)
    torch.manual_seed(19)
    options = dict(training_epochs=2)
    if engine == 'nsga2-records':
        options.update(multisample_discrepancy='per_record', multisample_mode='joint',
                       discrepancy_metric='wape', use_solver=False)
    elif engine == 'moeadd-plain':
        options.update(engine='moeadd', niching='system')
    elif engine.startswith('nsga2-'):
        options.update(evaluation_form=engine.split('-')[1], early_stopping_patience=1)
        if engine == 'nsga2-weak-reorientation':
            options.update(cross_slot_reorientation=True)
    elif engine == 'single':
        options.update(multiobjective_mode=False, system_rps_mode='repair', max_deriv_order=2,
                       data_fun_pow=2, equation_factors_max_number=2)
    elif engine == 'moeadd':
        options.update(engine='moeadd', system_rps_mode='repair')
    return search(**options)


def test_plain_fit_cache_preserves_front_history_and_random_draws(monkeypatch):
    from epde.operators.common import plain_fit
    data = observations()
    def discover():
        with engine_search('nsga2') as s:
            result = s.discover(data)
            return result, s.pareto_history, random.random(), np.random.random()

    cached = discover()
    monkeypatch.setattr(plain_fit, '_FIT_CACHE_SIZE', 0)
    assert discover() == cached


@pytest.mark.parametrize('engine', ['single', 'nsga2', 'moeadd'])
def test_keyword_forwarding_optimizer_receives_native_options(monkeypatch, engine):
    from epde.optimizers.moeadd.moeadd import MOEADDOptimizer
    from epde.optimizers.nsga.optimizer import NSGAOptimizer
    from epde.optimizers.single_criterion.optimizer import SimpleOptimizer

    def discover():
        with engine_search(engine) as session:
            if engine == 'single':
                # The multiobjective parameter setter can leave a callback slot
                # in a search later run with the single-objective engine.
                session.optimizer_exec_params['early_stopping_callback'] = None
            result = session.discover(observations(engine=engine))
            return result.as_dict(), session.pareto_history

    expected = discover()
    cls = {'single': SimpleOptimizer, 'nsga2': NSGAOptimizer, 'moeadd': MOEADDOptimizer}[engine]
    native = cls.optimize
    received = []

    def forward(self, **options):
        received.append(options)
        return native(self, **options)

    monkeypatch.setattr(cls, 'optimize', forward)
    assert discover() == expected
    options, = received
    assert options['epochs'] == 2
    assert ('patience' if engine == 'single' else 'early_stopping_callback') in options


def test_optimizer_execution_options_respect_keyword_capable_parameters():
    from epde.interface.interface import _optimizer_execution_options

    def narrow(epochs=None, /, patience=None, *args, epoch_observer=None):
        pass

    options = dict(epochs=3, patience=5, args=(), epoch_observer=object(), start_epoch=1)
    assert _optimizer_execution_options(narrow, options, multiobjective=False) == {
        'patience': 5, 'epoch_observer': options['epoch_observer']}

    def custom(*, early_stopping_callback, **options):
        pass

    options['early_stopping_callback'] = object()
    assert _optimizer_execution_options(custom, options, multiobjective=False) == options


def test_only_unfitted_populations_start_a_fresh_search():
    from copy import copy, deepcopy
    from epde.optimizers.moeadd.population_constr import SystemsPopulationConstructor

    data = observations()
    with engine_search('nsga2') as source:
        source.create_pool(data)
        seed = SystemsPopulationConstructor(source.pool, terms_number=3, max_factors_in_term=1).create()
        seeds = [seed]
        assert source.discover(data, population=seeds).front
        levels = source.optimizer.pareto_levels
        fitted = levels.population[0]
        original = tuple(fitted.obj_fun)
        old = deepcopy(fitted)
        for eq in old:
            eq._fit_search_identity = eq._plain_fit_generation = None
        pending = copy(levels)
        pending.population, pending.history, pending.unplaced_candidates = [], set(), [old]
        for options in (dict(population=[fitted]), dict(population=pending),
                        dict(population=levels), dict(optimizer=source.optimizer)):
            with pytest.raises(ValueError, match='resume'):
                source.fit(data, **options)
            assert source.search_conducted and tuple(fitted.obj_fun) == original

        with search(evaluation_form='forward') as destination:
            fresh = SystemsPopulationConstructor(source.pool, terms_number=3, max_factors_in_term=1).create()
            mixed = [fresh, fitted]
            with pytest.raises(ValueError, match='resume'):
                destination.discover(observations(1), population=mixed)
            assert mixed[0] is fresh and mixed[1] is fitted
            assert not any(eq.right_part_selected or eq.fitness_calculated for eq in fresh)
            assert not destination.search_conducted and tuple(fitted.obj_fun) == original
        with search(engine='moeadd') as other_engine:
            with pytest.raises(ValueError, match='optimizer'):
                other_engine.fit(data, optimizer=source.optimizer)


@pytest.mark.parametrize('engine', ['nsga2', 'moeadd', 'moeadd-plain', 'single',
                                    'nsga2-forward', 'nsga2-weak', 'nsga2-weak-reorientation', 'nsga2-records'])
def test_checkpoint_continues_in_fresh_process(tmp_path, monkeypatch, engine):
    from epde.interface.checkpoint import EpochCheckpoint
    d = observations(engine=engine)
    baseline = engine_search(engine)
    expected = baseline.discover(d)
    if engine.startswith('nsga2'):
        assert 'sectors' not in vars(baseline.optimizer.pareto_levels)
    elif engine.startswith('moeadd'):
        levels = baseline.optimizer.pareto_levels
        assert all(levels.sectors.assigned(s) is not None for s in levels.population)
    history = dict(epochs=baseline.pareto_history, next_draw=[random.random(), np.random.random()])
    baseline.close()
    save = EpochCheckpoint.save
    path = tmp_path / 'run.zip'

    class Interrupted(Exception):
        pass

    def interrupt(self, search, epoch, stopped):
        save(self, search, epoch, stopped)
        raise Interrupted()

    monkeypatch.setattr(EpochCheckpoint, 'save', interrupt)
    with pytest.raises(Interrupted):
        engine_search(engine).discover(d, checkpoint=path)
    with pytest.raises(ValueError, match='differ'):
        engine_search(engine).resume(path, observations(1, engine))
    if engine == 'nsga2':
        # Change just one setting on the original observations. The same
        # checkpoint below must still resume after each rejected attempt.
        for settings in (dict(engine='moeadd'), dict(system_rps_mode='repair')):
            with search(training_epochs=2, **settings) as changed:
                with pytest.raises(ValueError, match='differ'):
                    changed.resume(path, d)
    if engine == 'moeadd':
        from epde.interface.checkpoint import _Reader
        # A setter changes the assembled strategy after constructor config resolution.
        with monkeypatch.context() as guard:
            guard.setattr(_Reader, 'load', lambda self: pytest.fail('Loaded mismatched optimizer'))
            for setting in (dict(subregion_mating_limitation=0.55), dict(PBI_penalty=2.5)):
                with engine_search(engine) as changed:
                    changed.set_moeadd_params(**setting)
                    with pytest.raises(ValueError, match='settings'):
                        changed.resume(path, d)
    code = """import json, random, sys
import numpy as np
sys.path.insert(0, 'tests/unit')
from test_discovery_pipeline import engine_search, observations
s = engine_search(sys.argv[1])
random.seed(456)
np.random.seed(654)
r = s.resume(sys.argv[2], observations(engine=sys.argv[1]))
r.save(sys.argv[3])
with open(sys.argv[4], 'w') as f:
    json.dump(dict(epochs=s.pareto_history, next_draw=[random.random(), np.random.random()]), f)
"""
    result_file, history_file = tmp_path / 'result.json', tmp_path / 'history.json'
    run = subprocess.run([sys.executable, '-c', code, engine, str(path), str(result_file), str(history_file)],
                         capture_output=True, text=True, errors='replace')
    assert run.returncode == 0, run.stderr[-3000:]
    restored = DiscoveryResult.load(result_file)
    if restored != expected:
        expected.save(tmp_path / 'uninterrupted.json')
    assert restored == expected
    assert json.loads(history_file.read_text()) == history


def test_sector_population_export_restores_current_and_older_layouts():
    import dill
    from epde.loader import EPDELoader, LoaderAssistant, obj_to_pickle
    from epde.optimizers.moeadd.moeadd import ParetoLevels
    with engine_search('moeadd') as s:
        s.discover(observations(engine='moeadd'))
        levels = s.optimizer.pareto_levels
        indices = [levels.sectors.assigned(member) for member in levels.population]
        assert len(set(indices)) > 1
        loader = EPDELoader()
        saved = obj_to_pickle(levels)
        assert saved['population_sectors'] == indices
        # The serialized list order survives even though the reconstructed systems are new objects.
        for legacy in (False, True):
            if legacy:
                del saved['population_sectors']
                for member, index in zip(saved['population']['elements'], indices):
                    member.update(precomputed_domain=True, _domain=index, moeadd_set=True)
            payload = dill.dumps(saved) if legacy else loader.saves(levels)
            reloaded = loader.loads(payload, **LoaderAssistant.pareto_levels_preset(s.pool))
            assert isinstance(reloaded, ParetoLevels)
            assert [reloaded.sectors.assigned(member) for member in reloaded.population] == indices
            assert all(not hasattr(member, '_domain') for member in reloaded.population)
            assert reloaded.sectors.assigned(levels.population[0]) is None


def test_multiple_trajectories_with_supplied_derivatives_and_input():
    from epde import CacheStoredTokens
    samples = []
    for key, length in [('fast', 85), ('slow', 123)]:
        t = np.linspace(0, 8, length)
        samples.append(TrajectoryData({'t': t}, {'u': np.sin(t)}, derivatives={'u': np.cos(t)[:, None]},
                                      derivative_orders=(1,), external_inputs={'forcing': np.cos(t)},
                                      trajectory_id=key))
    snapshots = []
    for typed in (True, False):
        np.random.seed(12)
        random.seed(12)
        with search(population_size=4, neighbors_number=2) as s:
            family = CacheStoredTokens('inputs', ['forcing'], params_ranges={'power': (1, 1)}, meaningful=True)
            if typed:
                snapshots.append(s.discover(samples, additional_tokens=[family]))
            else:
                trajectories = []
                for d in samples:
                    _, domain = s.createDomain(d.grids, ID=d.trajectory_id)
                    _, trajectory = s.createTrajectory(d.fields, domain, derivs=d.derivatives,
                                                        cache_id=d.trajectory_id,
                                                        cached_token_tensors={family: d.external_inputs})
                    trajectories.append(trajectory)
                s.fit(trajectories, additional_tokens=[family])
                snapshots.append(s.result)
    assert snapshots[0] == snapshots[1]
    assert snapshots[0].front
    assert [m['trajectory'] for m in snapshots[0].measurements] == ['fast', 'slow']


@pytest.mark.parametrize('symbol', [('coordinate', 1), ('field', 'u', (1,))])
def test_discover_rejects_stored_jet_axis_outside_the_observation_grid(symbol):
    from epde import CacheStoredTokens

    t = np.linspace(0.1, 8, 80)
    data = TrajectoryData({'t': t}, {'u': np.sin(t), 'v': np.cos(t)}, trajectory_id='ode')
    with search(evaluation_form='weak') as s:
        family = CacheStoredTokens('stored', ['c'], {'c': t}, params_ranges={'power': (1, 1)},
                                   meaningful=True, jet_symbols={'c': symbol})
        with pytest.raises(ValueError, match=r"Trajectory 'ode'.*jet axis 1.*stored token 'c'.*1-dimensional grid"):
            s.discover(data, additional_tokens=[family])


def test_create_pool_binds_stored_jet_axis_to_different_record_grids():
    from epde import CacheStoredTokens

    def recording(key, shape):
        axes = tuple(np.linspace(0, 2, n) for n in shape)
        t, x, y = np.meshgrid(*axes, indexing='ij')
        return TrajectoryData(dict(zip(('t', 'x', 'y'), axes)), {'u': np.sin(t + x + y)},
                              external_inputs={'c': y}, trajectory_id=key)

    with search() as s:
        family = CacheStoredTokens('stored', ['c'], params_ranges={'power': (1, 1)}, meaningful=True,
                                   jet_symbols={'c': ('coordinate', 2)})
        samples = [recording('first', (11, 12, 13)), recording('second', (12, 13, 14))]
        s.create_pool(samples, additional_tokens=[family], max_deriv_order=(1, 0, 0))
        stored, = [item for item in s.pool.families if item.ftype == 'stored']
        assert stored.status['jet_symbols'] == {'c': ('coordinate', 2)}


def test_interrupted_checkpoint_write_preserves_previous_epoch(monkeypatch, tmp_path):
    from zipfile import ZipFile
    from epde.interface.checkpoint import _Writer
    d = observations(engine='single')
    path = tmp_path / 'run.zip'
    kwargs = dict(system_rps_mode='repair', multiobjective_mode=False,
                  training_epochs=1, max_deriv_order=2, equation_factors_max_number=2, data_fun_pow=2)
    np.random.seed(9)
    with search(**kwargs) as s:
        expected = s.discover(d, checkpoint=path)
    original = path.read_bytes()
    with ZipFile(path) as saved:
        manifest = json.loads(saved.read('manifest.json'))
    assert manifest['config']['evolution']['engine'] == 'single_objective'

    def fail(write, state):
        raise OSError('injected checkpoint write failure')

    monkeypatch.setattr(_Writer, 'dump', fail)
    with search(engine='single_objective', **kwargs) as s:
        assert s.resume(path, d) == expected
        with pytest.raises(OSError, match='injected'):
            s.resume(path, d, total_epochs=2)
        with pytest.raises(AttributeError, match='not been discovered'):
            _ = s.result
    assert path.read_bytes() == original
    with search(**kwargs) as s:
        assert s.resume(path, d) == expected
    with search(**dict(kwargs, data_fun_pow=3)) as s, pytest.raises(ValueError, match='differ'):
        s.resume(path, d)


def test_custom_callback_can_read_pointwise_data_from_a_reused_forward_pool():
    import epde.globals as g
    d = observations()
    with search(evaluation_form='forward') as s:
        _, domain = s.createDomain(d.grids, ID=0)
        _, sample = s.createTrajectory(d.fields, domain, cache_id=0)
        s.create_pool([sample])
        assert sample._pointwise_pending
        seen = []

        def stop(snapshot, epoch):
            seen.append(('du/dx0', (1.0,)) in g.tensor_cache.memory_default[sample.ID])
            return True

        s.optimizer_exec_params['early_stopping_callback'] = stop
        s.fit([sample])
        assert seen == [True]


def test_prediction_grids_keep_trajectory_ids():
    from types import SimpleNamespace
    from epde.evaluators import simple_function_evaluator
    x = np.arange(4.)
    factor = SimpleNamespace(params_description={0: {'name': 'power'}}, params=[2],
                             predict_with_ann=lambda axes: sum(axes))
    values = simple_function_evaluator(factor, grids={'first': x, 'second': [x, x]})
    np.testing.assert_equal(values['first'], x ** 2)
    np.testing.assert_equal(values['second'], (2 * x) ** 2)
    np.testing.assert_equal(simple_function_evaluator(factor, [x])[-1], x ** 2)


def test_gpu_preprocessor_is_rejected_before_training_or_checkpoint_write(tmp_path):
    with search(default_preprocessor_type='ANN', preprocessor_kwargs={'device': 'cuda'}) as s:
        with pytest.raises(ValueError, match='CPU ANN preprocessing'):
            s.discover(observations(), checkpoint=tmp_path / 'run.zip')
    assert not (tmp_path / 'run.zip').exists()
