#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 14 13:26:56 2021

@author: mike_ubuntu
"""
import inspect
from abc import ABC
from collections import OrderedDict
from copy import copy
from typing import Union, Callable, List, Tuple, Dict, Optional

import numpy as np
import torch

from epde.supplementary import define_derivatives
from epde.preprocessing.derivatives import preprocess_derivatives
from epde.preprocessing.preprocessor import ConcretePrepBuilder, PreprocessingPipe

import epde.globals as global_var
# from epde.structure.domain import Domain
from epde.interface.token_family import TokenFamily
from epde.interface.token_frequencies import frequency_grid
from epde.cache.cache_refactored import uploadSimpleTokens, prepareVarTensor #upload_simple_tokens, prepareVarTensor  # np_ndarray_section,

from epde.evaluators import CustomEvaluator, EvaluatorTemplate, trigonometric_evaluator, \
     simple_function_evaluator, const_evaluator, const_grad_evaluator, unit_const_evaluator, \
     grid_evaluator, velocity_evaluator, velocity_grad_evaluators, phased_sine_evaluator, sign_evaluator

class PreparedTokens(ABC):
    """
    Parent class for all prepared tokens, that have corresponding class, defined here 

    Attributes:
        _token_family  (`TokenFamily`): the family of functions to which the token belongs
    """
    def __init__(self, *args, **kwargs):
        self._token_family = TokenFamily(token_type='Placeholder')

    def __hash__(self):
        # __hash__ must return an int; returning the ftype string made every family unusable as a
        # dict key, which is how createTrajectory(cached_token_tensors=...) takes per-trajectory tensors.
        return hash(self._token_family.ftype)

    @property
    def token_family(self):
        if not (self._token_family.evaluator_set and self._token_family.params_set):
            raise AttributeError(f'Some attributes of the token family have not been declared.')
        return self._token_family

class ArbitraryDataFunction(PreparedTokens):
    def __init__(self, token_type: str, var_name: str, token_labels: list,
                 evaluator: Union[CustomEvaluator, EvaluatorTemplate, Callable],
                 params_ranges: dict, params_equality_ranges: dict = None, unique_specific_token=True, 
                 unique_token_type=True, meaningful=True, non_default_power = False,
                 deriv_solver_orders: list = [[None,],]): # Add more intuitive method of declaring solver orders
        """
        Class for tokens, representing arbitrary functions of the modelled variable passed in `var_name` or its derivatives.  
        """        
        self._token_family = TokenFamily(token_type = token_type, variable = var_name,
                                         family_of_derivs=True)

        self._token_family.set_status(demands_equation=False, meaningful=meaningful,
                                      unique_specific_token=unique_specific_token, unique_token_type=unique_token_type,
                                      s_and_d_merged=False, non_default_power = non_default_power)

        self._token_family.set_params(token_labels, params_ranges, params_equality_ranges,
                                      derivs_solver_orders=deriv_solver_orders)  
        self._token_family.set_evaluator(evaluator)

class DerivSignFunction(PreparedTokens):
    def __init__(self, token_type: str, var_name: str, token_labels: list, unique_specific_token=True, 
                #  evaluator: Union[CustomEvaluator, EvaluatorTemplate, Callable], 
                #  params_ranges: dict, params_equality_ranges: dict = None,
                 unique_token_type=True, meaningful=True, non_default_power = False,
                 deriv_solver_orders: list = [[None,],]): # Add more intuitive method of declaring solver orders
        """
        Class for tokens, representing arbitrary functions of the modelled variable passed in `var_name` or its derivatives.  
        """        
        self._token_family = TokenFamily(token_type = token_type, variable = var_name,
                                         family_of_derivs=True)

        self._token_family.set_status(demands_equation=False, meaningful=meaningful,
                                      unique_specific_token=unique_specific_token, unique_token_type=unique_token_type,
                                      s_and_d_merged=False, non_default_power = non_default_power)

        params_ranges = OrderedDict([('power', (1, 1))])
        params_equality_ranges = {'power': 0}
        self._token_family.set_params(token_labels, params_ranges, params_equality_ranges,
                                      derivs_solver_orders=deriv_solver_orders)  
        self._token_family.set_evaluator(sign_evaluator)

class DataPolynomials(PreparedTokens):
    def __init__(self, var_name: str, max_power: int = 1):
        """
        Class for tokens, representing power products of the modelled variable. 
        Argument `max_power` represents the maximum power, in which the tokens will exponentiated.
        Should be included into the pool by default, replacing the default 1-st power of the data.
        """
        self._token_family = TokenFamily(token_type=f'poly of {var_name}', variable = var_name,
                                         family_of_derivs=True)
        
        def latex_form(label, **params):
            '''
            Parameters
            ----------
            label : str
                label of the token, for which we construct the latex form.
            **params : dict
                dictionary with parameter labels as keys and tuple of parameter values 
                and their output text forms as values.

            Returns
            -------
            form : str
                LaTeX-styled text form of token.
            '''            
            if '/' in label:
                label = label[:label.find('x')+1] + '_' + label[label.find('x')+1:]
                label = label.replace('d', r'\partial ').replace('/', r'}{')
                label = r'\frac{' + label + r'}'
                                
            if params['power'][0] > 1:
                label = r'\left(' + label + r'\right)^{{{0}}}'.format(params["power"][1])
            return label
        
        self._token_family.set_latex_form_constructor(latex_form)
        self._token_family.set_status(demands_equation=False, meaningful=True,
                                      unique_specific_token=True, unique_token_type=True,
                                      s_and_d_merged=False, non_default_power = True)
        self._token_family.set_params([var_name,], OrderedDict([('power', (1, max_power))]), 
                                      {'power': 0}, [[None,],])
        self._token_family.set_evaluator(simple_function_evaluator)
        
class DataSign(PreparedTokens):
    def __init__(self, var_name: str, max_power: int = 1):
        """
        Class for tokens, representing power products of the modelled variable. 
        Argument `max_power` represents the maximum power, in which the tokens will exponentiated.
        Should be included into the pool by default, replacing the default 1-st power of the data.
        """
        raise NotImplementedError('TBD.')
        self._token_family = TokenFamily(token_type=f'poly of {var_name}', variable = var_name,
                                         family_of_derivs=True)
        
        def latex_form(label, **params):
            '''
            Parameters
            ----------
            label : str
                label of the token, for which we construct the latex form.
            **params : dict
                dictionary with parameter labels as keys and tuple of parameter values 
                and their output text forms as values.

            Returns
            -------
            form : str
                LaTeX-styled text form of token.
            '''            
            if '/' in label:
                label = label[:label.find('x')+1] + '_' + label[label.find('x')+1:]
                label = label.replace('d', r'\partial ').replace('/', r'}{')
                label = r'\frac{' + label + r'}'
                                
            if params['power'][0] > 1:
                label = r'\left(' + label + r'\right)^{{{0}}}'.format(params["power"][1])
            return label
        
        self._token_family.set_latex_form_constructor(latex_form)
        self._token_family.set_status(demands_equation=False, meaningful=True,
                                      unique_specific_token=True, unique_token_type=True,
                                      s_and_d_merged=False, non_default_power = True)
        self._token_family.set_params([var_name,], OrderedDict([('power', (1, max_power))]), 
                                      {'power': 0}, [[None,],])
        self._token_family.set_evaluator(simple_function_evaluator)

class ControlVarTokens(PreparedTokens):
    def __init__(self, sample: Union[np.ndarray, List[np.ndarray]], ann: torch.nn.Sequential = None, 
                 var_name: Union[str, List[str]] = 'ctrl', arg_var: List[Tuple[Union[int, List]]] = [(0, [None,]),], 
                 eval_torch: Union[Callable, dict] = None, eval_np: Union[Callable, dict] = None, device:str = 'cpu'):
        vars, der_ords = zip(*arg_var)
        if isinstance(sample, List):
            assert isinstance(var_name, List), 'Both samples and var names have to be set as Lists or single elements.'
            num_ctrl_comp = len(var_name)
        else:
            num_ctrl_comp = 1

        token_params = OrderedDict([('power', (1, 1)),])
        
        equal_params = {'power': 0}

        self._token_family = TokenFamily(token_type = 'ctrl', variable = vars,
                                         family_of_derivs=True)

        self._token_family.set_status(demands_equation=False, meaningful=True,
                                      unique_specific_token=True, unique_token_type=True,
                                      s_and_d_merged=False, non_default_power = False)
        if isinstance(var_name, str): var_name = [var_name,]
        self._token_family.set_params(var_name, token_params, equal_params,
                                      derivs_solver_orders=[der_ords for label in var_name])
        
        def nn_eval_torch(*args, **kwargs):
            if isinstance(args[0], torch.Tensor):
                inp = torch.cat([torch.reshape(tensor, (-1, 1)) for tensor in args], dim = 1).to(device)
            else:
                inp = torch.cat([torch.reshape(torch.Tensor([elem,]), (-1, 1)) for elem in args], dim = 1).to(device)
            return global_var.control_nn.net(inp).to(device)

        def nn_eval_np(*args, **kwargs):
            return nn_eval_torch(*args, **kwargs).detach().cpu().numpy()

        if eval_np    is None: eval_np = nn_eval_np
        if eval_torch is None: eval_torch = nn_eval_torch

        eval = CustomEvaluator(evaluation_functions_np = eval_np,
                               evaluation_functions_torch = eval_torch,
                               eval_fun_params_labels = ['power'])

        global_var.reset_control_nn(n_control = num_ctrl_comp, ann = ann, 
                                    ctrl_args = arg_var, device = device)
        if isinstance(sample, np.ndarray):
            global_var.tensor_cache.add(tensor = sample, label = (var_name[0], (1.0,)))
        else:
            for idx, var_elem in enumerate(var_name):
                global_var.tensor_cache.add(tensor = sample[idx], label = (var_elem, (1.0,)))

        self._token_family.set_evaluator(eval)

#: The default frequency interval. Compared by identity, so a caller passing
#: ``freq`` explicitly (even the same numbers, or a JSON list) is told apart.
_DEFAULT_FREQ = (np.pi/2., 2*np.pi)

_FREQUENCY_KINDS_DOC = """\
The frequency is defined by ONE of these keyword sets (the others left None):
    freq=(lo, hi) alone              continuous: any value in the interval
    freq_num=n                       np.linspace(lo, hi, n) of freq=(lo, hi)
    freq_num=n, freq_spacing='log'   np.geomspace(lo, hi, n)
    freq_step=s                      lo, lo + s, ..., up to hi
    freq_values=[f1, f2, ...]        exactly these values (freq not passed)
    freq_base=f0, freq_num=n         harmonics f0, 2*f0, ..., n*f0 (freq not passed)
    freq_from_data=n                 the n strongest spectral peaks of the fit data, found when the pool
                                     is built; freq=(lo, hi), if given, bounds them. Needs a record of a
                                     few periods: a shorter one has no resolvable tone. With several axes
                                     each axis takes the n strongest of its own spectrum, and a factor
                                     draws its axis first, then one of that axis's frequencies.
On a grid (every kind but continuous) equal values are one factor (one label, one cached tensor),
different values are different factors, and every value is positive; freq=(f, f) with freq_num=1
fixes the frequency."""


class _FrequencyFromData(object):
    """A family whose frequency grid is found in the fit data (``freq_from_data``).
    ``EpdeSearch.create_pool`` calls ``resolve_from_data`` once the trajectories
    are built, before any factor is drawn."""
    _freq_from_data = None          # n, set only by the data kind; never cleared
    _freq_band = None
    _freq_axes = (0,)
    _freq_unit = 'angular'

    def _defer_frequencies(self, n, band, axes, unit):
        self._freq_from_data, self._freq_band = int(n), band
        self._freq_axes, self._freq_unit = tuple(axes), unit
        self._token_family.deferred_params = {'freq'}

    def frequencies_from_data(self, trajectories):
        """The ``freq_from_data`` strongest frequencies of ``trajectories``, in this family's unit:
        a tuple for a family of one axis, ``{axis: frequencies}`` from each axis's own spectrum for
        a family of several (``dominant_frequencies(per_axis=True)``). Changes nothing:
        ``create_pool`` finds every family's frequencies before installing any."""
        from epde.interface.token_frequencies import dominant_frequencies
        return dominant_frequencies(trajectories, axes=self._freq_axes, n=self._freq_from_data,
                                    unit=self._freq_unit, band=self._freq_band,
                                    per_axis=len(self._freq_axes) > 1)

    def install_frequencies(self, values) -> tuple:
        return self._token_family.install_param_grid('freq', values, bounds=self._freq_band)

    def resolve_from_data(self, trajectories) -> tuple:
        """Find and install the frequencies of ``trajectories``; returns the grid."""
        return self.install_frequencies(self.frequencies_from_data(trajectories))


class _DimensionFromData(object):
    """A family whose axis index range (``dim``, 0 .. ndim - 1) follows the fit data
    (``dimensionality='auto'``). ``EpdeSearch.create_pool`` / ``fit`` install it from the
    trajectories, before the pool key is taken, on every call -- so the same object follows the
    data it is used with."""
    _auto_dimensionality = False

    def _defer_dimensionality(self):
        self._auto_dimensionality = True
        self._token_family.deferred_params = set(self._token_family.deferred_params) | {'dim'}

    def install_dimensionality(self, ndim: int) -> int:
        """Install ``dim`` in (0, ``ndim`` - 1); returns that dimensionality."""
        dimensionality = int(ndim) - 1
        self._dimensionality_installed(dimensionality)
        self._token_family.install_param_range('dim', (0, dimensionality))
        return dimensionality

    def _dimensionality_installed(self, dimensionality: int) -> None:
        pass


def _checked_dimensionality(dimensionality):
    """True for 'auto'; refuses anything but 'auto' or a non-negative int."""
    if isinstance(dimensionality, str):
        if dimensionality != 'auto':
            raise ValueError(f"dimensionality must be 'auto' or a non-negative int, got {dimensionality!r}.")
        return True
    if int(dimensionality) != dimensionality or dimensionality < 0:
        raise ValueError(f"dimensionality must be 'auto' or a non-negative int, got {dimensionality!r}.")
    return False


class TrigonometricTokens(_DimensionFromData, _FrequencyFromData, PreparedTokens):
    """
    Class for prepared tokens, that belongs to the trigonometric family
    """
    def __init__(self, freq: tuple = _DEFAULT_FREQ, dimensionality='auto', meaningful: Optional[bool] = None,
                 freq_num: int = None, freq_spacing: str = None, freq_step: float = None,
                 freq_values: list = None, freq_base: float = None, freq_from_data: int = None,
                 fit_frequencies: Optional[bool] = None, allow_products: Optional[bool] = None):
        """
        Initialization of class

        Args:
            freq (`tuple`): optional interval for the angular frequency in sin(freq * x).
                Supplying an interval selects ordinary parameter sampling.
            dimensionality (`int` or 'auto'): optional, default - 'auto'
                the largest axis index the tokens take their argument from (the data dimension - 1);
                'auto' takes it from the data when the pool is built.
            meaningful: Allow the token to start a term. Defaults to fit_frequencies.
            fit_frequencies: By default a causal forward search or a plain weak search with plain derivative targets fits each
                angular frequency together with the equation coefficients, up to its axis's Nyquist
                bound. The two strongest resolvable peaks per axis in the training observations
                supplement the residual-based starts. The fit with the lowest weighted training
                residual supplies the frequency. An explicit band or grid selects ordinary sampling.
                Other searches sample from (pi/2, 2*pi) by default. False opts out and True
                requires equation fitting.
            allow_products: Allow sine and cosine factors in the same term. Defaults to fit_frequencies.
            freq_num, freq_spacing, freq_step, freq_values, freq_base, freq_from_data: optional, default - None
                how the frequency is defined; see the table below.
        """
        explicit_frequency = ((freq is not _DEFAULT_FREQ and freq is not None) or
                              any(v is not None for v in (freq_num, freq_spacing, freq_step,
                                                          freq_values, freq_base, freq_from_data)))
        if fit_frequencies and explicit_frequency:
            raise ValueError('fit_frequencies uses the sampling Nyquist bound and takes no frequency grid or band.')
        if freq is None:                        # JSON null: the same as not passing it
            freq = _DEFAULT_FREQ
        auto_dim = _checked_dimensionality(dimensionality)
        if auto_dim:
            dimensionality = 0                  # placeholder until the data is known
        kind, bounds, grid = frequency_grid(freq, freq is not _DEFAULT_FREQ, freq_num=freq_num,
                                            freq_spacing=freq_spacing, freq_step=freq_step,
                                            freq_values=freq_values, freq_base=freq_base,
                                            freq_from_data=freq_from_data)
        if kind == 'continuous':
            assert freq[1] > freq[0] and len(freq) == 2, 'The tuple, defining frequncy interval, shall contain 2 elements with first - the left boundary of interval and the second - the right one. '
            # Float bounds: integer ones (a JSON [1, 3]) sent the draw and the
            # parameter mutation to their integer branches, so only whole
            # frequencies were ever tried.
            freq = (float(freq[0]), float(freq[1]))
        else:
            # The grid kinds' bounds are floats already. The data kind's
            # placeholder is the band (or 0..inf) until the pool is built.
            freq = bounds if bounds is not None else (0.0, np.inf)

        self._token_family = TokenFamily(token_type='trigonometric')
        products = bool(fit_frequencies) if allow_products is None else allow_products
        self._token_family.set_status(unique_specific_token=True, unique_token_type=not products,
                                      meaningful=bool(fit_frequencies) if meaningful is None else meaningful,
                                      available_at_origin=True)
        if fit_frequencies:
            self._token_family.status['fit_frequencies'] = True
            
        def latex_form(label, **params):
            '''
            Parameters
            ----------
            label : str
                label of the token, for which we construct the latex form.
            **params : dict
                dictionary with parameter labels as keys and tuple of parameter values 
                and their output text forms as values.

            Returns
            -------
            form : str
                LaTeX-styled text form of token.
            '''
            form = label + r'^{{{0}}}'.format(params["power"][1]) + \
                    r'(' + params["freq"][1] + r' x_{' + params["dim"][1] + r'})'
            return form
        
        self._token_family.set_latex_form_constructor(latex_form)
        trig_token_params = OrderedDict([('power', (1, 1)),
                                         ('freq', freq),
                                         ('dim', (0, dimensionality))])
        print(f'trig_token_params: VALUES = {trig_token_params["dim"]}')
        freq_equality_fraction = 0.05  # fraction of allowed frequency interval, that is considered as the same
        # 5% OF the declared interval, hence a MULTIPLICATION. This read
        # ``/ freq_equality_fraction``, which is 20x the whole interval rather
        # than a twentieth of it, so every admissible frequency quantised to
        # bucket 0: ``Factor._quantized_params`` computes
        # ``int((v - bounds[0]) / tol)`` and the numerator can never reach the
        # denominator. All sin/cos factors then shared one ``structural_label``,
        # one ``Term.factors_labels`` and therefore ONE cached tensor -- so the
        # first frequency evaluated was reused for every later one and the
        # frequency printed in an equation was not the frequency that had been
        # scored. It also made the trig tokens mutually "equal" under
        # ``Factor.__eq__``, which collapses dedup across the whole family.
        trig_equal_params = {'power': 0,
                             'freq': 0. if kind == 'data' or fit_frequencies else (freq[1] - freq[0]) * freq_equality_fraction,
                             'dim': 0}
        # With a grid the family replaces the freq equality range by half the grid's gap.
        self._token_family.set_params(['sin', 'cos'], trig_token_params, trig_equal_params,
                                      param_grids=None if grid is None else {'freq': grid})
        if fit_frequencies is None and not explicit_frequency:
            self._token_family._auto_frequency_defaults = (
                meaningful, allow_products, freq, trig_equal_params['freq'])
        self._token_family.set_evaluator(trigonometric_evaluator)
        if kind == 'data':
            self._defer_frequencies(freq_from_data, bounds, axes=range(dimensionality + 1), unit='angular')
        if auto_dim:
            self._defer_dimensionality()

    @staticmethod
    def bind_frequency_mode(family, supported):
        """Bind an automatic family to one pool, preserving earlier pools and their factors."""
        meaningful, products, band, tolerance = family._auto_frequency_defaults
        bound = copy(family)
        bound.tokens = family.tokens.copy()
        bound.status = family.status.copy()
        has_grid = 'freq' in (family.param_grids or {})
        enabled = supported and not has_grid
        if meaningful is None:
            bound.status['meaningful'] = enabled
        if products is None:
            bound.status['unique_token_type'] = not enabled
        if enabled:
            bound.status['fit_frequencies'] = True
            bound.equality_ranges = dict(family.equality_ranges, freq=0.)
        elif bound.status.pop('fit_frequencies', False):
            bound.status.pop('frequency_nyquist', None)
            if not has_grid:
                bound.install_param_range('freq', band)
                bound.equality_ranges = dict(family.equality_ranges, freq=tolerance)
        return bound

    def _dimensionality_installed(self, dimensionality: int) -> None:
        if self._freq_from_data is not None:
            self._freq_axes = tuple(range(dimensionality + 1))


class PhasedSine1DTokens(_FrequencyFromData, PreparedTokens):
    def __init__(self, freq: tuple = _DEFAULT_FREQ, freq_num: int = None, freq_spacing: str = None,
                 freq_step: float = None, freq_values: list = None, freq_base: float = None,
                 freq_from_data: int = None):
        """
        sin(2*pi*freq*(x + phase/freq)) along the first axis, so ``freq`` is a CYCLIC
        frequency; ``phase`` stays continuous in (0, 1).

        Args:
            freq (`tuple`): optional, default - (pi/2., 2*pi)
            freq_num, freq_spacing, freq_step, freq_values, freq_base, freq_from_data: optional, default - None
                how the frequency is defined; see the table below.
        """
        if freq is None:                        # JSON null: the same as not passing it
            freq = _DEFAULT_FREQ
        kind, bounds, grid = frequency_grid(freq, freq is not _DEFAULT_FREQ, freq_num=freq_num,
                                            freq_spacing=freq_spacing, freq_step=freq_step,
                                            freq_values=freq_values, freq_base=freq_base,
                                            freq_from_data=freq_from_data)
        if kind == 'continuous':
            try:
                ok = len(freq) == 2 and freq[1] >= freq[0]
            except TypeError:
                ok = False
            if not ok:
                raise ValueError(f'freq must be (low, high) with low <= high, got {freq!r}.')
            freq = (float(freq[0]), float(freq[1]))       # see TrigonometricTokens: integer bounds draw integers
        else:
            freq = bounds if bounds is not None else (0.0, np.inf)
        self._token_family = TokenFamily(token_type='phased_sine_1d')
        self._token_family.set_status(unique_specific_token=True, unique_token_type=True,
                                      meaningful=False, available_at_origin=True)
        
        sine_token_params = OrderedDict([('power', (1, 1)),#tuple([(1, 1) for idx in range(dimensionality)])),
                                         ('freq', freq),
                                         ('phase', (0., 1.))])

        freq_equality_fraction = 0.05  # fraction of allowed frequency interval, that is considered as the same

        def latex_form(label, **params):
            '''
            Parameters
            ----------
            label : str
                label of the token, for which we construct the latex form.
            **params : dict
                dictionary with parameter labels as keys and tuple of parameter values 
                and their output text forms as values.

            Returns
            -------
            form : str
                LaTeX-styled text form of token.
            '''            
            # phased_sine_1d_np evaluates sin(2*pi*freq*(x + phase/freq)) on the
            # first axis, i.e. sin(2*pi*(freq*x_0 + phase)): cyclic freq, phase in
            # cycles. Mathtext-safe, for the Pareto plots' $...$.
            pwr_sign = r'^{{{0}}}'.format(params["power"][1]) if params["power"][0] != 1 else ''
            return (r'\sin' + pwr_sign + r'\left(2\pi\left(' + params["freq"][1] + r'\,x_{0} + '
                    + params["phase"][1] + r'\right)\right)')
        
        self._token_family.set_latex_form_constructor(latex_form)
        # Same divide-for-multiply as TrigonometricTokens above; see there.
        sine_equal_params = {'power': 0,
                             'freq': 0. if kind == 'data' else (freq[1] - freq[0]) * freq_equality_fraction,
                             'phase': 0.05}
        self._token_family.set_params(['sine',], sine_token_params, sine_equal_params,
                                      param_grids=None if grid is None else {'freq': grid})
        self._token_family.set_evaluator(phased_sine_evaluator)
        if kind == 'data':
            self._defer_frequencies(freq_from_data, bounds, axes=(0,), unit='cyclic')


for _cls in (TrigonometricTokens, PhasedSine1DTokens):
    if _cls.__init__.__doc__:                       # None under python -OO
        # cleandoc: Python 3.13+ already dedents docstrings, older versions do not.
        _cls.__init__.__doc__ = inspect.cleandoc(_cls.__init__.__doc__) + '\n\n' + _FREQUENCY_KINDS_DOC
del _cls


class GridTokens(_DimensionFromData, PreparedTokens):
    """
    Class for prepared tokens, that describe family of grids as values
    """
    def __init__(self, labels = ['t',], max_power: int = 1, dimensionality='auto'):
        """
        Initialization of class

        Args:
            labels (`list`): optional, default - ['t']
                one name, whose ``dim`` parameter picks the axis (any axis); or one name per axis,
                ``labels[k]`` being the coordinate of axis ``k`` (``['t', 'x']``).
            dimensionality (`int` or 'auto'): optional, default - 'auto'
                the largest axis index a grid token takes (the data dimension - 1); 'auto' takes
                it from the data when the pool is built.
        """
        self._labels = list(labels)
        auto_dim = _checked_dimensionality(dimensionality)
        if auto_dim:
            dimensionality = max(len(labels) - 1, 0)      # placeholder until the data is known
        # Two configurations:
        # 1. Single label (``['x']``): the ``dim`` parameter is the axis.
        # 2. One label per axis (``['t', 'x']``, ``['x_0', ..., 'x_N']``): label k
        #    IS axis k -- its ``dim`` is fixed to k (TokenFamily.fix_token_params).
        #    With ``dim`` drawn freely, as it used to be, ``x`` on axis 0 was the
        #    same column as ``t`` on axis 0, and identities such as
        #    ``x u_t = t u_t`` fitted exactly and took the first Pareto level.
        # ``set_status(unique_token_type=True)`` restricts to one grid factor per
        # term in either configuration.
        assert 1 <= len(labels) <= dimensionality + 1, (
            f'Grid labels must be either a single name or one per axis; '
            f'got {len(labels)} labels for dimensionality={dimensionality}'
        )
        
        self._token_family = TokenFamily(token_type='grids')
        self._token_family.set_status(unique_specific_token=True, unique_token_type=True,
                                      meaningful=True, non_default_power = True)

        def latex_form(label, **params):
            '''
            Parameters
            ----------
            label : str
                label of the token, for which we construct the latex form.
            **params : dict
                dictionary with parameter labels as keys and tuple of parameter values 
                and their output text forms as values.

            Returns
            -------
            form : str
                LaTeX-styled text form of token.
            '''
            form = label            
            if params['power'][0] > 1:
                form = r'(' + form + r')^{{{0}}}'.format(params["power"][0])
            return form
        

        self._token_family.set_latex_form_constructor(latex_form)
        grid_token_params = OrderedDict([('power', (1, max_power)), ('dim', (0, dimensionality))])

        grid_equal_params = {'power': 0, 'dim': 0}
        self._token_family.set_params(labels, grid_token_params, grid_equal_params)
        if len(labels) > 1:
            self._token_family.fix_token_params({label: {'dim': axis} for axis, label in enumerate(labels)})
        self._token_family.set_evaluator(grid_evaluator)
        if auto_dim:
            self._defer_dimensionality()

    def _dimensionality_installed(self, dimensionality: int) -> None:
        if not 1 <= len(self._labels) <= dimensionality + 1:
            raise ValueError(f'Grid labels must be either a single name or one per axis; got '
                             f'{len(self._labels)} labels for data of {dimensionality + 1} axes.')


class LogfunTokens(PreparedTokens):
    def __init__(self, *args, **kwargs):
        raise NotImplementedError


class CustomTokens(PreparedTokens):
    """
    User-defined tokens. For forward fitting, ``available_at_origin=True``
    declares that each value can be computed from information available at
    its timestamp. This declaration also covers tensors in CacheStoredTokens.
    """
    def __init__(self, token_type: str, token_labels: list,
                 evaluator: Union[CustomEvaluator, EvaluatorTemplate, Callable],
                 params_ranges: dict, params_equality_ranges: dict = None, dimensionality: int = 1,
                 unique_specific_token=True, unique_token_type=True, meaningful=False, non_default_power = False,
                 available_at_origin=False):
        
        """
        Initialization of class

        Args:
            token_type (`str`): type of token for class `TokenFamily`
            token_labels (`list`): name of parameters of customer token
            evaluator (`CustomEvaluator|EvaluatorTemplate|Callable`): method for evaluating customer token
            params_range (`dict`): intervals for each parameter for customer token
            params_equality_ranges (`dict`): optional, default - None
                acceptable deviations of parameters for equivalence tokens
            unique_specific_token (`boolean`): optional, default - True 
                if True, a specific token can be present only once per term
            unique_token_type (`boolean`): optional, default - True 
                if True, only one token of the family can be present in the term
            meaningful (`boolean`): optional, default - True
                token significance flag
        """
        self._token_family = TokenFamily(token_type=token_type)
        self._token_family.set_status(unique_specific_token=unique_specific_token,
                                      available_at_origin=available_at_origin,
                                      unique_token_type=unique_token_type, 
                                      meaningful=meaningful,
                                      non_default_power = non_default_power)
        default_param_eq_fraction = 0.5
        if params_equality_ranges is not None:
            for param_key, interval in params_ranges.items():
                if param_key not in params_equality_ranges.keys():
                    if isinstance(interval[0], float):
                        params_equality_ranges[param_key] = (interval[1] - interval[0]) * default_param_eq_fraction
                    elif isinstance(interval[0], int):
                        params_equality_ranges[param_key] = 0
        else:
            params_equality_ranges = dict()
            for param_key, interval in params_ranges.items():
                if isinstance(interval[0], float):
                    params_equality_ranges[param_key] = (interval[1] - interval[0]) * default_param_eq_fraction
                elif isinstance(interval[0], int):
                    params_equality_ranges[param_key] = 0

        self._token_family.set_params(token_labels, params_ranges, params_equality_ranges)
        self._token_family.set_evaluator(evaluator)


class CacheStoredTokens(CustomTokens):
    """A token family whose values are supplied as tensors rather than computed.

    ``token_tensors`` is declared here, with the family, exactly as before the
    domain refactor: a family is part of the token POOL, which is one structure
    however many trajectories feed it. Trajectories differ in evaluation only,
    so the same declared tensors are uploaded into each trajectory's subcache
    (masked by that trajectory's domain) when ``create_pool`` runs -- which is
    the first moment a domain is known. With the single trajectory these
    families are normally used with, that is the old behaviour exactly.

    The optional ``jet_symbols`` mapping describes stored labels for the coupled
    redundancy check. A field uses ('field', variable, derivative_axes), with
    an empty axis tuple for the field itself. Coordinates use ('coordinate', axis)
    or ('reciprocal', axis). Harmonics use ('sin', axis, frequency) or
    ('cos', axis, frequency). Axis indices are checked against each observation
    grid when the token family is bound to a search.
    For reciprocals the stored value must be zero where abs(x) <= 1e-12.
    Numerical fitting continues to read the supplied tensors.
    """

    def __init__(self, token_type: str, token_labels: list,
                 token_tensors: Dict[str, np.ndarray] = None,
                 params_ranges: dict = None, params_equality_ranges: Union[None, dict] = None,
                 dimensionality: int = 1,
                 unique_specific_token=True, unique_token_type=True, meaningful=False,non_default_power = True,
                 available_at_origin=False, jet_symbols=None):
        try:
            assert global_var.samples_manager is not None, 'Unintended logic: sample manager was initialized as None.'
        except AttributeError:
            # TODO: init error handling
            raise NotImplementedError('...')

        if token_tensors is not None and set(token_labels) != set(token_tensors.keys()):
            raise KeyError('The labels of tokens {0} do not match the labels of passed tensors {1}'.format(
                sorted(token_labels), sorted(token_tensors.keys())))

        #: Declared with the family, uploaded per trajectory by ``create_pool``.
        self.token_tensors = token_tensors

        super().__init__(token_type=token_type, token_labels=token_labels, evaluator=simple_function_evaluator,
                         available_at_origin=available_at_origin,
                         params_ranges=params_ranges, params_equality_ranges=params_equality_ranges,
                         dimensionality=dimensionality, unique_specific_token=unique_specific_token,
                         unique_token_type=unique_token_type, meaningful=meaningful, non_default_power = non_default_power)

        if jet_symbols is not None:
            from epde.operators.common.system_redundancy import validated_jet_symbols
            self._token_family.status['jet_symbols'] = validated_jet_symbols(token_labels, jet_symbols)

    def upload(self, trajectory: Dict[str, np.ndarray], cache, traj_id: int = 0, *args, **kwargs) -> None:
        """``self`` was missing, so every call through ``Trajectory`` raised
        TypeError on the duplicated ``trajectory`` argument."""
        uploadSimpleTokens(list(trajectory.keys()), cache = cache, tensors = list(trajectory.values()), subcache_ID = traj_id)


class ExternalDerivativesTokens(CustomTokens):
    def __init__(self, token_type: str, time_axis: int, base_token_label: list, # token_tensor: np.ndarray,
                 max_orders: Union[int, tuple], params_ranges: dict, # deriv_method: str, deriv_method_kwargs: dict, 
                 params_equality_ranges: Union[None, dict], dimensionality: int = 1,
                 unique_specific_token=True, unique_token_type=True, meaningful=False):
        self._max_orders = max_orders # deriv_method_kwargs['max_order'] =
        self._time_axis = time_axis

        # TODO: rewrite preprocessing of external derivatives to match selected preprocessing pipelines
        # data_tensor, derivs_tensor = preprocess_derivatives(token_tensor, method=deriv_method,
        #                                                     method_kwargs=deriv_method_kwargs)

        self.base_name = base_token_label
        self.deriv_names = []; self.deriv_sorted = []
        self.d_ords = max_orders
        for label in base_token_label:
            dnames, _ = define_derivatives(label,
                                           dimensionality=dimensionality,
                                           max_order=max_orders)
            self.deriv_names.extend(dnames); self.deriv_sorted.append(dnames) 
            # self.d_ords.extend(dord)

        super().__init__(token_type=token_type, token_labels=self.deriv_names,
                         evaluator=simple_function_evaluator, params_ranges=params_ranges,
                         params_equality_ranges=params_equality_ranges,
                         dimensionality=dimensionality, unique_specific_token=unique_specific_token,
                         unique_token_type=unique_token_type, meaningful=meaningful)

    def upload(self, trajectory: Dict[str, np.ndarray], cache, preprocesser: PreprocessingPipe, grid: list = [], # deriv_method: str, deriv_method_kwargs: dict,
               traj_id: int = 0, *args, **kwargs) -> None:
        assert set(trajectory.keys()) == set(self.base_name), 'Mismatching keys for trajectories and base name tokens.'

        for t_key, t_vals in trajectory.items():
            # _, derivs_tensor = preprocess_derivatives(t_vals, method=deriv_method,
            #                                           method_kwargs=deriv_method_kwargs)

            # derivs_stacked = prepareVarTensor(t_vals, derivs_tensor, self._time_axis)

            _, derivatives = preprocesser.run(t_vals, grid=grid, max_order=self.d_ords)

            uploadSimpleTokens(self.deriv_names[t_key], cache = cache, tensors = derivatives, subcache_ID = traj_id)


class UnitConstantToken(PreparedTokens):
    """Standalone unit constant token ('1') representing an explicit intercept gene in the search space."""

    def __init__(self):
        self._token_family = TokenFamily(token_type='unit_constant')
        self._token_family.set_status(
            demands_equation=False,
            meaningful=True,
            s_and_d_merged=True,
            unique_specific_token=True,
            unique_token_type=True,
            requires_grid=True,
            non_default_power=False,
            available_at_origin=True,
            standalone_only=True,
        )
        self._token_family.set_params(['1'], OrderedDict([('power', (1, 1))]), {'power': 0})
        self._token_family.set_evaluator(unit_const_evaluator)


class ConstantToken(PreparedTokens):
    """
    Variety of tokens for keeping constanting variables
    """
    def __init__(self, values_range=(-np.inf, np.inf)):
        """
        Initialization of constant token

        Args:
            values_range (`tuple`): optional, default - (-inf, +inf)
                interval in which the value of token exist

        Returns:
            None
        """
        assert len(values_range) == 2 and values_range[0] < values_range[1], 'Range of the values has not been stated correctly.'
        self._token_family = TokenFamily(token_type='constants')
        self._token_family.set_status(unique_specific_token=True, unique_token_type=True,
                                      meaningful=False, available_at_origin=True)
        const_token_params = OrderedDict([('power', (1, 1)),
                                          ('value', values_range)])
        if - values_range[0] == np.inf or values_range[0] == np.inf:
            value_equal_range = 0.1
        else:
            val_equality_fraction = 0.01
            # 1% OF the range, a multiplication. Dividing made it 100x the whole
            # range: every value quantised to one bucket -- one label, one cached
            # tensor -- the TrigonometricTokens bug, fixed there before.
            value_equal_range = (values_range[1] - values_range[0]) * val_equality_fraction
        const_equal_params = {'power': 0, 'value': value_equal_range}
        print('Conducting init procedure for ConstantToken:')
        self._token_family.set_params(['const'], const_token_params, const_equal_params)
        print('Parameters set')
        self._token_family.set_evaluator(const_evaluator)
        print('Evaluator set')
        self._token_family.set_deriv_evaluator({'value': const_grad_evaluator})


class VelocityHEQTokens(PreparedTokens):
    """
    Сustom type of tokens for the equation of thermal conductivity
    """
    def __init__(self, param_ranges):
        assert len(param_ranges) == 15
        self._token_family = TokenFamily(token_type='velocity_assuption')
        self._token_family.set_status(unique_specific_token=True, unique_token_type=True,
                                      meaningful=False)

        opt_params = [('p' + str(idx+1), p_range) for idx, p_range in enumerate(param_ranges)]
        token_params = OrderedDict([('power', (1, 1)),] + opt_params)
        # print(token_params)

        p_equality_fraction = 0.05  # fraction of allowed frequency interval, that is considered as the same
        # 5% OF each range (a multiplication; dividing gave 20x the range, one bucket -- see ConstantToken).
        opt_params_equality = {'p' + str(idx+1): (p_range[1] - p_range[0]) * p_equality_fraction for idx, p_range in enumerate(param_ranges)}
        equal_params = {'power': 0}
        equal_params.update(opt_params_equality)
        self._token_family.set_params(['v'], token_params, equal_params)
        self._token_family.set_evaluator(velocity_evaluator)
        grad_eval_labeled = {'p'+str(idx+1): fun for idx, fun in enumerate(velocity_grad_evaluators)}
        self._token_family.set_deriv_evaluator(grad_eval_labeled, [])
