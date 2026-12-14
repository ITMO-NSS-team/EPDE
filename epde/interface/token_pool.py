"""Token-family binding, token-pool construction and reuse checks."""

import warnings

import numpy as np

import epde.globals as global_var
from epde.interface.prepared_tokens import ControlVarTokens, PreparedTokens, TrigonometricTokens, UnitConstantToken
from epde.interface.search_config import UNSET, build_tokens
from epde.interface.token_family import TFPool, TokenFamily


class _Same(object):
    """Compares by identity. Puts an object that has no usable value equality
    (an evaluator, an array of tensors) into the pool key; holding the
    reference keeps its identity from being reused."""
    __slots__ = ('obj',)

    def __init__(self, obj):
        self.obj = obj

    def __eq__(self, other):
        return isinstance(other, _Same) and other.obj is self.obj

    def __hash__(self):
        return id(self.obj)

    def __repr__(self):
        return f'_Same({type(self.obj).__name__} at {id(self.obj):#x})'


def resolve_settings(config, max_deriv_order, data_fun_pow, deriv_fun_pow):
    """Resolve the three settings that describe the pool, not the sample."""
    if max_deriv_order is UNSET:
        max_deriv_order = config.preprocessing.max_deriv_order
    # Copy mutable derivative orders before saving the pool key.
    if isinstance(max_deriv_order, list):
        max_deriv_order = tuple(max_deriv_order)
    if data_fun_pow is UNSET:
        data_fun_pow = config.search_space.data_fun_pow
    if deriv_fun_pow is UNSET:
        deriv_fun_pow = config.search_space.deriv_fun_pow
    return max_deriv_order, data_fun_pow, deriv_fun_pow


def resolve_families(config, additional_tokens) -> list:
    """Append call-site token families to the families declared in the configuration."""
    families = build_tokens(config.search_space.tokens)
    if additional_tokens is not None:
        if isinstance(additional_tokens, (TokenFamily, PreparedTokens)):
            additional_tokens = [additional_tokens]
        families = families + list(additional_tokens)
    if (config.search_space.system_rps_mode == 'plain'
            and config.search_space.system_rps_params.get('constant_token', True)):
        has_unit_const = any(
            (f if isinstance(f, TokenFamily) else f.token_family).status.get('standalone_only', False)
            for f in families
        )
        if not has_unit_const:
            families = families + [UnitConstantToken()]
    return families


def family_key(family) -> tuple:
    """What makes a token family the family it is: its type, labels, the
    ranges, equality ranges and grids of its parameters, and -- compared by
    identity -- its evaluation function and the tensors it ships. Computed
    when asked, so a grid installed in place (``install_param_grid``)
    changes it."""
    tf = family if isinstance(family, TokenFamily) else family.token_family

    def plain(value):
        if isinstance(value, np.ndarray):
            return _Same(value)
        if isinstance(value, (list, tuple)):
            return tuple(plain(v) for v in value)
        if isinstance(value, dict):         # a grid per axis
            return items(value)
        return value

    def items(mapping):
        return tuple(sorted(((key, plain(value)) for key, value in (mapping or {}).items()),
                            key=lambda pair: str(pair[0])))

    def function(evaluator):
        return _Same(getattr(evaluator, '_evaluator', evaluator))

    deriv_evaluators = getattr(tf, '_deriv_evaluators', None) or {}
    return (type(family).__name__, tf.ftype, getattr(tf, 'variable', None), tuple(getattr(tf, 'tokens', ())),
            items(getattr(tf, 'status', None)),
            items(getattr(tf, 'token_params', None)), items(getattr(tf, 'equality_ranges', None)),
            items(getattr(tf, 'param_grids', None)), items(getattr(tf, 'derivs_ords', None)),
            function(getattr(tf, '_evaluator', None)),
            tuple(sorted(((str(key), function(value)) for key, value in deriv_evaluators.items()),
                         key=lambda pair: pair[0])),
            _Same(getattr(family, 'token_tensors', None)))


def pool_key(data, additional_tokens, max_deriv_order, data_fun_pow, deriv_fun_pow):
    """Fingerprint the requested grammar. Trajectory identity is checked by built_on()."""
    if data is None:
        return None
    return {'variable_names': data[0].variable_names,
            'max_deriv_order': max_deriv_order,
            'data_fun_pow': data_fun_pow,
            'deriv_fun_pow': deriv_fun_pow,
            'additional_tokens': [family_key(family) for family in additional_tokens]}


def same_trajectories(previous, trajectories):
    return (previous is not None and len(previous) == len(trajectories)
            and all(old is new for old, new in zip(previous, trajectories)))


def built_on(previous, trajectories, registered):
    """Match the ordered input objects, live registration and surviving tensors."""
    return (same_trajectories(previous, trajectories) and len(registered) == len(trajectories)
            and all(any(sample is traj for sample in registered) for traj in trajectories)
            and all(traj.tensors_cached for traj in trajectories))


def can_reuse(saved_key, requested_key, families, previous, trajectories, registered):
    """Families with observation-derived frequencies must resolve them on each fit."""
    return (saved_key == requested_key
            and not any(getattr(family, '_freq_from_data', None) is not None for family in families)
            and built_on(previous, trajectories, registered))


def install_dimensionality(additional_tokens, trajectories) -> None:
    """Size every ``dimensionality='auto'`` family (``TrigonometricTokens``, ``GridTokens``)
    to the data: ``dim`` in 0 .. ndim - 1. Before the pool key is taken, so the key -- which
    holds the families' parameters -- is the same on every fit of the same data."""
    families = [family for family in additional_tokens
                if getattr(family, '_auto_dimensionality', False)]
    if not families:
        return
    ndims = {len(trajectory._domain.initial_shape) for trajectory in trajectories}
    if len(ndims) != 1:
        raise ValueError(f"dimensionality='auto' token families need trajectories of one "
                         f'dimensionality, got {sorted(ndims) or "none"}.')
    ndim = ndims.pop()
    for family in families:
        family.install_dimensionality(ndim)


def bind_families(config, families, trajectories):
    """Resolve search-dependent token settings before comparing or building pools."""
    from epde.operators.common.system_redundancy import validated_jet_symbols
    from epde.structure.weak_rows import axes_of
    for index, family in enumerate(families):
        tf = (family if isinstance(family, TokenFamily) else family.token_family).for_search()
        symbols = tf.status.get('jet_symbols')
        if symbols is not None:
            for trajectory in trajectories:
                ndim = len(trajectory._domain.initial_shape)
                try:
                    validated_jet_symbols(tf.declared_tokens, symbols, ndim)
                except ValueError as exc:
                    raise ValueError(f'Trajectory {trajectory.ID!r}: {exc}') from exc
        if hasattr(tf, '_auto_frequency_defaults'):
            tf = TrigonometricTokens.bind_frequency_mode(tf, config.supports_frequency_fitting)
        if isinstance(family, TokenFamily):
            families[index] = tf
        else:
            family._token_family = tf
        install_dimensionality([family], trajectories)
        if not tf.status.get('fit_frequencies'):
            continue
        if not config.supports_frequency_fitting:
            raise ValueError('fit_frequencies requires plain weak fitting with plain derivative targets '
                             'or causal forward fitting.')
        if not trajectories:
            raise ValueError('fit_frequencies needs trajectories to determine the sampling Nyquist bound.')
        grids = []
        for trajectory in trajectories:
            grid = trajectory.grids('full')
            pointwise = ()
            if config.domain.evaluation_form == 'forward':
                pointwise = (trajectory._domain._time_axis,) if config.domain.forward_space == 'weak' else range(len(grid))
            grids.append(axes_of(grid, pointwise_axes=pointwise))
        bounds = []
        for axis in range(int(tf.token_params['dim'][1]) + 1):
            if any(axis >= len(grid) or len(grid[axis]) < 2 for grid in grids):
                raise ValueError(f'Frequency axis {axis} needs at least two grid coordinates.')
            steps = np.concatenate([np.diff(grid[axis]) for grid in grids])
            if not np.all(np.isfinite(steps) & (steps > 0)):
                raise ValueError(f'Frequency axis {axis} needs finite, increasing coordinates.')
            bounds.append(float(np.pi / steps.max()))
        tf.status = dict(tf.status, frequency_nyquist=tuple(bounds))
        tf.install_param_range('freq', (0., max(bounds)))


def _warn_lattice_nyquist(trajectories, additional_tokens) -> None:
    """Say when a trigonometric family's highest frequency is at or above
    the Nyquist frequency of a strided axis: on the kept points its columns
    alias -- they may turn constant or collinear, and the fit drops them.

    ``'trigonometric'`` is ``sin(f x_d)``, an angular frequency on the axes
    of its ``dim`` range; ``'phased_sine_1d'`` is ``sin(2 pi f x_0 + ...)``,
    a cyclic one on axis 0. The frequencies are the family's grid when it
    has one (a frequency band found in the data keeps the band as bounds),
    else the upper bound of its continuous range.
    """
    for family in additional_tokens:
        tf = family if isinstance(family, TokenFamily) else family.token_family
        if tf.ftype == 'trigonometric':
            dims = tf.token_params.get('dim', (0, 0))
            axes, half_turn = range(int(dims[0]), int(dims[1]) + 1), np.pi
        elif tf.ftype == 'phased_sine_1d':
            axes, half_turn = (0,), 0.5
        else:
            continue
        grid = (getattr(tf, 'param_grids', None) or {}).get('freq')
        if isinstance(grid, dict):
            highest = None                      # per axis, below
        else:
            highest = float(np.max(grid)) if grid is not None and len(grid) else float(tf.token_params['freq'][1])
        for trajectory in trajectories:
            domain = trajectory._domain
            grids = domain.getGrids()
            for axis in axes:
                if axis >= len(grids) or domain.evaluation_stride[axis] == 1:
                    continue
                if isinstance(grid, dict):      # a grid per axis: this axis's own frequencies
                    if axis not in grid:
                        continue
                    highest = float(np.max(grid[axis]))
                step = float(np.median(np.abs(np.diff(np.asarray(grids[axis]), axis=axis))))
                if highest * domain.evaluation_stride[axis] * step >= half_turn:
                    warnings.warn(
                        f'{tf.ftype}: frequency {highest:.4g} is at or above the Nyquist frequency '
                        f'{half_turn / (domain.evaluation_stride[axis] * step):.4g} of axis {axis} on '
                        f'trajectory {trajectory.ID}\'s row-budget lattice (stride '
                        f'{domain.evaluation_stride[axis]}); its columns alias on the kept points.',
                        global_var.EPDEUsageWarning, stacklevel=3)


def strided_trajectories(data, additional_tokens):
    strided = [trajectory for trajectory in data
               if getattr(getattr(trajectory, '_domain', None), 'evaluation_stride', None) is not None]
    if strided and any(isinstance(family, ControlVarTokens) for family in additional_tokens):
        # Its tensors go into the cache unmasked, so they would not line up
        # with the lattice rows.
        raise ValueError('ControlVarTokens are not supported under a row budget '
                         '(domain.evaluation_stride).')
    return strided


def resolve_measured_frequencies(data, additional_tokens):
    """Measure all families before installing any frequencies."""
    from_data = [family for family in additional_tokens
                 if getattr(family, '_freq_from_data', None) is not None]
    found = [family.frequencies_from_data(data) for family in from_data]
    resolved = [(family.token_family.ftype, family.install_frequencies(values))
                for family, values in zip(from_data, found)]
    deferred = [family for family in additional_tokens
                if getattr(family if isinstance(family, TokenFamily) else family._token_family,
                           'deferred_params', None)]
    if deferred:
        raise ValueError('These token families still wait for values from the data and nothing resolves '
                         f'them: {[getattr(f, "ftype", None) or f._token_family.ftype for f in deferred]}.')
    return resolved


def assemble(data, additional_tokens, resolved, strided, evaluation_form):
    """Build search-local families after registering the trajectories."""
    declared_families = data[0].tokens + [
        tf if isinstance(tf, TokenFamily) else tf.token_family for tf in additional_tokens]
    pool = TFPool([family.for_search() for family in declared_families])
    print(f'The cardinality of defined token pool is {pool.families_cardinality()}')
    print(f'Among them, the pool contains {pool.families_cardinality(meaningful_only=True)}')
    for ftype, values in resolved:
        if isinstance(values, dict):
            print(f'Frequencies of {ftype} found in the data, per axis: '
                  f'{ {axis: list(axis_values) for axis, axis_values in values.items()} }')
        else:
            print(f'Frequencies of {ftype} found in the data: {list(values)}')
    before = {id(family): list(family.tokens) for family in pool.families} if strided else None
    # The cached derivative can be constant (e.g. a centred difference
    # on an alternating signal) while the measured forward change varies.
    # Let the existing rank checks operate on the actual forward columns.
    if evaluation_form != 'forward':
        for family in pool.families:
            family.chech_constancy()
    if strided:
        # Constancy is judged on the kept rows -- right for every scorer,
        # which sees only those, but worth saying.
        removed = [label for family in pool.families
                   for label in before[id(family)] if label not in family.tokens]
        if removed:
            warnings.warn(f'Constant on the row-budget lattice, removed from the pool: {removed}.',
                          global_var.EPDEUsageWarning, stacklevel=3)
        _warn_lattice_nyquist(strided, additional_tokens)
    return pool
