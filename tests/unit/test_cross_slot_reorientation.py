from copy import deepcopy
import random
import warnings

import numpy as np
import pytest

from epde import EpdeSearch
from epde.interface.equation_translator import translate_equation
from epde.interface.search_config import active_config, set_active_config
from epde.operators.common import plain_fit
from epde.optimizers.nsga import per_variable


@pytest.fixture
def prepared():
    previous = active_config()
    observation = per_variable.observe_reorientation.set(True)
    np.random.seed(19)
    random.seed(19)
    search = EpdeSearch(engine='nsga2', system_rps_mode='plain', evaluation_form='weak',
                        cross_slot_reorientation=True, population_size=8, training_epochs=0,
                        equation_terms_max_number=4, equation_factors_max_number=1,
                        verbose_params={'show_iter_idx': False})
    try:
        search.set_preprocessor(default_preprocessor_type='FD', preprocessor_kwargs={})
        t = np.linspace(0, 16, 500)
        domain = search.createDomain(t, ID=0)[1]
        trajectory = search.createTrajectory({'u': np.sin(t), 'v': np.cos(t)}, domain, cache_id=0)[1]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            search.fit(data=[trajectory], max_deriv_order=(2,))
        yield search
    finally:
        search.close()
        set_active_config(previous)
        per_variable.observe_reorientation.reset(observation)


def _parents(search, *, source_du=-1.0, source_u=0.0, source_intercept=0.0):
    """The assembly takes u from A and v from B, so it repeats B exactly."""
    u, v = 'u{power: 1.0}', 'v{power: 1.0}'
    du, dv, dv2 = 'du/dx0{power: 1.0}', 'dv/dx0{power: 1.0}', 'd^2v/dx0^2{power: 1.0}'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        parents = [translate_equation({'u': f'{v} = {du}', 'v': relation}, search.pool, all_vars=['u', 'v'])
                   for relation in (f'{source_du} * {du} + {source_u} * {u} + {source_intercept} = {dv2}',
                                    f'{v} = {dv}')]
    for parent in parents:
        for equation in parent.vals:
            equation.right_part_selected = True
            equation.fitness_calculated = True
            equation.stability_calculated = True
            equation.fitness_value = 0.5
            equation.coefficients_stability = 0.5
            equation._plain_genes = plain_fit.target_gene(equation.target)
    return parents


def _assemble(a, b, duplicate=True):
    return per_variable.assemble(a, 'u', b, 'v', ['u', 'v'], frozenset(), duplicate)


@pytest.mark.parametrize('budget, source_u, source_intercept, rhs_count', [
    (3, 0.25, 0.0, 2),  # two RHS terms fill the budget without an intercept
    (2, 0.0, 0.0, 1),   # one RHS term fills the smallest legitimate budget
    (3, 0.0, 0.25, 1),  # the native refit may fit an intercept in the spare slot
    (2, 0.25, 0.0, None),
])
def test_reorientation_support_at_plain_rhs_capacity(prepared, budget, source_u, source_intercept, rhs_count):
    a, b = _parents(prepared, source_u=source_u, source_intercept=source_intercept)
    set_active_config(active_config().with_overrides(equation_terms_max_number=budget))
    child = _assemble(a, b)
    origin = getattr(child, '_cross_slot_reorientation', None)
    if rhs_count is None:
        assert origin is None
    else:
        assert len(origin['rhs']) == rhs_count
        assert len(child.vals['u'].structure) == rhs_count + 1


def test_reorientation_does_not_offer_intercept_only_support(prepared):
    a, b = _parents(prepared, source_du=0.0, source_intercept=0.25)
    assert not hasattr(_assemble(a, b), '_cross_slot_reorientation')


def test_reorientation_uses_native_first_fit_and_preserves_other_slot(prepared):
    a, b = _parents(prepared)
    original = a.text_form, b.text_form
    state = np.random.get_state()
    child = _assemble(a, b)
    after = np.random.get_state()
    np.testing.assert_equal(state, after)
    assert per_variable.skip_first_mutation(deepcopy(child))
    edit = child._cross_slot_reorientation
    assert edit['source_slot'] == 'v' and edit['destination_slot'] == 'u'
    assert len(edit['rhs']) == 1
    assert per_variable._same_fitted_equation(child.vals['v'], b.vals['v'])
    assert not plain_fit._fitted(child.vals['u'])

    opt = prepared.optimizer
    block = opt.sector_processer.linked_blocks.blocks_labeled['pareto_updater_compl']
    levels = opt.pareto_levels
    levels.unplaced_candidates = [child]
    levels.history = set()
    handovers = []

    def observe(system):
        assert per_variable.reorientation_origin.get() == edit
        handovers.append(system)

    token = plain_fit.evaluated_system_observer.set(observe)
    try:
        block._operator.apply(levels, arguments=opt.form_processer_args(0))
    finally:
        plain_fit.evaluated_system_observer.reset(token)
    assert len(handovers) >= 1
    fitted = handovers[0]
    assert plain_fit._fitted(fitted.vals['u'])
    assert fitted.vals['u'].target.name == 'du/dx0{power: 1.0}'
    assert 'd^2v/dx0^2{power: 1.0}' in {t.name for t in fitted.vals['u'].structure}
    assert per_variable._same_fitted_equation(fitted.vals['v'], b.vals['v'])
    assert any(system is fitted for system in levels.population)
    assert (a.text_form, b.text_form) == original
    assert per_variable.reorientation_origin.get() is None


def test_structure_only_twin_and_explicit_opt_out_follow_native_path(prepared):
    a, b = _parents(prepared)
    a.vals['u']._weights_final[0] += 0.01
    assert a.vals['u'].structure_label == b.vals['u'].structure_label
    child = _assemble(a, b)
    assert not hasattr(child, '_cross_slot_reorientation')
    assert not per_variable.skip_first_mutation(child)

    a, b = _parents(prepared)
    assert not hasattr(_assemble(a, b, duplicate=False), '_cross_slot_reorientation')
    set_active_config(active_config().with_overrides(cross_slot_reorientation=False))
    child = _assemble(a, b)
    assert not hasattr(child, '_cross_slot_reorientation')
    assert not per_variable.skip_first_mutation(child)


def test_first_fit_origin_does_not_leak_into_a_retry(prepared, monkeypatch):
    a, b = _parents(prepared)
    child = _assemble(a, b)
    opt = prepared.optimizer
    levels = opt.pareto_levels
    levels.unplaced_candidates = [child]
    levels.population = []
    updater = opt.sector_processer.linked_blocks.blocks_labeled['pareto_updater_compl']._operator
    selector = updater.suboperators['right_part_selector']
    apply = selector.apply
    origins = []

    class ReachedRetry(Exception):
        pass

    def force_retry(objective, arguments):
        origins.append(per_variable.reorientation_origin.get())
        if len(origins) == 2:
            raise ReachedRetry
        apply(objective=objective, arguments=arguments)
        levels.history.add(objective.equations_labels)

    monkeypatch.setattr(selector, 'apply', force_retry)
    with pytest.raises(ReachedRetry):
        updater.apply(levels, arguments=opt.form_processer_args(0))
    assert origins[0]['destination_slot'] == 'u' and origins[1] is None
    assert per_variable.reorientation_origin.get() is None
    assert not hasattr(child, '_cross_slot_reorientation')
