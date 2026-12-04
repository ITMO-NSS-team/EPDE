"""Numerical state for one search's bound trajectories and measurement rows."""
from functools import wraps
from uuid import uuid4


class FillPruneState:
    """Reusable term enumeration, per-slot Gram stores and once-per-fit warnings."""

    def __init__(self):
        self.library = {}
        self.stores = {}
        self.warned = set()

    def clear(self):
        self.library.clear()
        self.stores.clear()
        self.warned.clear()


class PlainFitState:
    """State shared by successive operator calls within one plain fit."""

    def __init__(self):
        # Systems compare structurally. Handovers use identity and check the weak reference.
        self.siblings = {}
        # (pool id, variable, allowed axes) -> (weak pool reference, token verdict)
        self.tokens = {}
        self.order_rng = None

    def clear(self):
        self.siblings.clear()
        self.tokens.clear()
        self.order_rng = None


class EvaluationContext:
    def __init__(self, manager, vc_modes_cache=None):
        self.manager = manager
        self.vc_modes_cache = {} if vc_modes_cache is None else vc_modes_cache
        self.fill_prune = FillPruneState()
        self.plain_state = PlainFitState()
        self.paired_grams = []
        self.invariant_rules = {}  # pool id -> (weak pool reference, rule or None)
        self.invariant_warnings = set()
        self.redundancy_warnings = set()
        self.super_gram_failure_reported = False
        self._runtime = None
        self.reset_binding()

    def bind_runtime(self, runtime):
        self._runtime = runtime

    def requires_activation(self):
        return self._runtime is not None and not self._runtime.in_bound_call()

    def call_legacy(self, operation, *args, **kwargs):
        """Call a procedural hook with its owner's configuration and globals."""
        if self._runtime is None:
            return operation(*args, **kwargs)
        return self._runtime.call_legacy(operation, *args, **kwargs)

    def reset_binding(self):
        self.plain_state.clear()
        self.fill_prune.clear()
        self.vc_modes_cache.clear()
        self.invariant_warnings.clear()
        self.redundancy_warnings.clear()
        self.plain_fits = None
        self.replace_rows(None)

    def replace_rows(self, rows):
        self.plain_state.siblings.clear()
        self.fill_prune.stores.clear()
        self.rows = rows
        self.paired_grams.clear()
        self.invariant_rules.clear()
        # Equations may outlive the search or travel through a saved population.
        # Store only this opaque value in them, never a reference to training data.
        self.generation = uuid4().int
        if self.plain_fits is not None:
            self.plain_fits.clear()

    def row_weights(self, slot, mode='dm'):
        return self.manager.gFunc(mode) if self.rows is None else self.rows.weights(slot)

    def row_shapes(self, slot):
        return self.manager.inner_shapes if self.rows is None else self.rows.shapes(slot)


def resolve_context(context=None):
    if context is not None:
        return context
    from epde import globals as global_var
    return getattr(getattr(global_var, 'samples_manager', None), 'context', None)


def search_fit_identity(config=None, *, mode=None):
    """Identify the optimizer and right-part selection mode that own a fit."""
    if config is None:
        from epde.interface.search_config import active_config
        config = active_config()
    optimizer = config.evolution.engine if config.objectives.multiobjective_mode else 'single_objective'
    return optimizer, config.search_space.system_rps_mode if mode is None else mode


def validate_fit_identity(equations, identity):
    """Reject a change of optimizer or selection mode before touching a native fit."""
    for equation in equations:
        source = getattr(equation, '_fit_search_identity', None)
        if source is not None and tuple(source) != identity:
            raise ValueError(
                f'Cannot transfer a fitted equation from optimizer {source[0]!r} and right-part '
                f'selection mode {source[1]!r} to optimizer {identity[0]!r} and mode {identity[1]!r}.')


def stamp_fit(equation, *, mode=None, context=None):
    context = resolve_context(context)
    equation._fit_search_identity = search_fit_identity(mode=mode)
    equation._plain_fit_generation = getattr(context, 'generation', None)


def fit_generation_changed(equation, generation):
    recorded = getattr(equation, '_plain_fit_generation', None)
    return recorded is not None and recorded != generation


def current_rows(context=None):
    if context is not None:
        return context.rows
    from epde import globals as global_var
    return getattr(getattr(global_var, 'samples_manager', None), 'evaluation_rows', None)


def active(context=None):
    return current_rows(context) is not None


def accepts_context(operation):
    """Opt this implementation into the internal keyword at a callback boundary."""
    operation._evaluation_context_impl = operation
    return operation


def fit_context_entry(operation):
    """Bind procedural settings and hooks for an explicitly requested fit."""
    @accepts_context
    @wraps(operation)
    def bound(*args, context=None, **kwargs):
        if context is not None and context.requires_activation():
            return context.call_legacy(operation, *args, context=context, **kwargs)
        return operation(*args, context=context, **kwargs)
    return bound


def call_with_context(operation, context, *args, **kwargs):
    if context is None:
        return operation(*args, **kwargs)
    # functools.wraps copies function attributes. A wrapper still needs to opt
    # in itself before we extend the arguments of its original hook contract.
    implementation = getattr(operation, '__func__', operation)
    if getattr(operation, '_evaluation_context_impl', None) is implementation:
        return operation(*args, context=context, **kwargs)
    return context.call_legacy(operation, *args, **kwargs)


def slot_of(equation, context=None):
    """Pointwise strong evaluation shares rows across equation slots."""
    return equation.main_var_to_explain if active(context) else None


def term_columns(term, slot, context=None):
    if slot is None:
        return call_with_context(term.evaluate, context)
    return call_with_context(term.evaluate, context, slot=slot)


def term_value_key(term):
    """Identify a numerical product by family, exact parameters and multiplication order."""
    return tuple((factor.ftype, factor.cache_label) for factor in term.structure)
