import warnings

import numpy as np
import torch
from collections import OrderedDict
from copy import deepcopy

from typing import Callable, Tuple, List, Union, Literal, Dict, Optional
from functools import singledispatchmethod, singledispatch

from epde.cache.cache_refactored import Cache, prepareVarTensor, uploadSimpleTokens, uploadGrids
from epde.decorators import BoundaryExclusion
from epde.preprocessing.domain_pruning import DomainPruner
from epde.structure.evaluation_rows import EvaluationContext

from epde.supplementary import define_derivatives
from epde.evaluators import simple_function_evaluator # , trigonometric_evaluator

from epde.interface.prepared_tokens import DataPolynomials, CustomTokens, ExternalDerivativesTokens
from epde.interface.type_checks import *
from epde.interface.token_family import TFPool, TokenFamily

from epde.preprocessing.preprocessor import ConcretePrepBuilder, PreprocessingPipe, prepare_field


RELATIVE_BC_LOC_DIR = {0: (), 1: (0.,), 2: (0., 1.),
                       3: (0., 0., 1.), 4: (0., 0., 1., 1.)}

#: An evaluation stride never thins an axis below this many levels (or below
#: its whole box, when the box is shorter): the dyad, tile and chi2 partitions
#: need at least three levels along an axis.
LATTICE_MIN_LEN = 3


def _lattice_len(box_len: int, stride: int) -> int:
    """Levels a stride keeps of a box: ``len(range(0, box_len, stride))``."""
    return -(-int(box_len) // int(stride))


def _is_positive_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value >= 1


def resolve_evaluation_stride(shape, boundary_per_axis, stride=None) -> Union[None, Tuple[int, ...]]:
    """The per-axis evaluation strides, or ``None`` for every interior point.

    The interior box of a grid of ``shape`` with ``boundary_per_axis`` cut off
    each end keeps, along axis ``i``, the points ``b_i, b_i + k_i, ...`` below
    ``n_i - b_i``: ``ceil((n_i - 2 b_i) / k_i)`` levels. No axis goes below
    ``min(box_i, LATTICE_MIN_LEN)`` levels.

    ``stride``: the strides as given (an int strides every axis); each axis is
    thinned only by its own stride, so time and space are never traded against
    each other. Derivatives come from the full grid, so a stride drops rows and
    never coarsens a stencil. A result of all ones is ``None``.
    """
    shape = tuple(int(n) for n in shape)
    bnd = tuple(int(b) for b in boundary_per_axis)
    if len(bnd) != len(shape):
        raise ValueError(f'{len(bnd)} boundary widths for a {len(shape)}-axis grid.')
    box = tuple(n - 2 * b for n, b in zip(shape, bnd))
    floor = tuple(min(n, LATTICE_MIN_LEN) for n in box)
    if stride is None:
        return None
    strides = tuple(stride) if isinstance(stride, (list, tuple)) else (stride,) * len(box)
    if len(strides) != len(box) or not all(_is_positive_int(k) for k in strides):
        raise ValueError(f'evaluation_stride must be a positive integer or {len(box)} of '
                         f'them (one per axis), instead got {stride!r}.')
    strides = tuple(int(k) for k in strides)
    short = [axis for axis, (n, k) in enumerate(zip(box, strides))
             if _lattice_len(n, k) < floor[axis]]
    if short:
        raise ValueError(
            f'evaluation_stride {strides} keeps fewer than {LATTICE_MIN_LEN} levels along '
            f'axes {short} of the interior box {box}.')
    return None if all(k == 1 for k in strides) else strides


def _lattice_slices(shape, boundary_per_axis, stride) -> tuple:
    """Full-grid slices of the kept points: ``b_i : n_i - b_i : k_i`` per axis."""
    return tuple(slice(int(b), int(n) - int(b), int(k))
                 for n, b, k in zip(shape, boundary_per_axis, stride))

# class Subdomain(object):
#     def __init__(self, grid: Union[np.ndarray, List[np.ndarray]]):
#         self._g_func = None
#         self._grid_cache = None
#         self._token_cache = None
#         if isinstance(grid, np.ndarray): # or (isinstance(grid, (list, tuple)) and len(grid) == 1):
#             self._dim = 1
#             self._grids = [grid,]
#         elif isinstance(grid, (tuple, list)):
#             self._dim = len(grid)
#             self._grids = grid

    # def upload_g_func(self, g_func: Union[Callable, np.ndarray, list] = None):
    #     def baseline_exp_function(grids):
    #         def uniformize(data):
    #             temp = -(data - np.mean(data))**2
    #             if np.min(temp) == np.max(temp):
    #                 return np.ones_like(temp)
    #             else:
    #                 return (temp - np.min(temp)) / (np.max(temp) - np.min(temp))

    #         exponent_partial = np.array([uniformize(grid) for grid in grids])
    #         exponent = np.multiply.reduce(exponent_partial, axis=0)
    #         return exponent

    #     if isinstance(g_func, (np.ndarray, list)):
    #         self._g_func = g_func
    #     elif isinstance(g_func, Callable):
    #             decorator = BoundaryExclusion(boundary_width=self.boundary_width)
    #             if isinstance(g_func, (Callable, np.ndarray, list)):
    #                 self._g_func = decorator(baseline_exp_function)
    #             else:
    #                 self._g_func = decorator(g_func)

    # @property
    # def pruned(self):
    #     return self._pruner.prune(self._grid)

    # def set_boundaries(self, boundary_width: Union[int, list, tuple]):
    #     """
    #     Setting the number of unaccounted elements at the edges
    #     """
        
    #     assert '0' in self.memory_default['numpy'].keys(), 'Boundaries should be specified for grid cache.'
    #     shape = self.get('0')[1].shape
    #     if isinstance(boundary_width, int):
    #         if any([elem <= 2*boundary_width for elem in shape]):
    #             raise IndexError(f'Mismatching shapes: boundary of {boundary_width} does not fit data of shape {shape}')
    #     elif isinstance(boundary_width, (list, tuple)):
    #         if any([elem <= 2*boundary_width[idx] for idx, elem in enumerate(shape)]):
    #             raise IndexError(f'Mismatching shapes: boundary of {boundary_width} does not fit data of shape {shape}')                
    #     else:
    #         raise TypeError(f'Incorrect type of boundaries: {type(boundary_width)}, instead of expected int or list/tuple')

    #     self.boundary_width = boundary_width

    # def getBCLocation(self, bc_info):
    #     return ...

    # def __call__(self, function: Callable, mode: Literal['numpy', 'torch'] = 'numpy') -> Union[torch.Tensor, np.ndarray]:
    #     # Type checks on function signature?
    #     return function(self._grid_cache)

    # def set_cache(self, cache: Cache, token_cache: bool):
    #     if token_cache:
    #         self._token_cache = cache
    #         if self._g_func is not None:
    #             self._token_cache.g_func = self._g_func
    #     else:
    #         self._grid_cache = cache
    #         if self._g_func is not None:
    #             self._grid_cache.g_func = self._g_func

class InputEntry(object):
    def __init__(self, var_name: str, data_tensor: np.ndarray):
        self.names = var_name
        self.var_name = var_name

        if isinstance(data_tensor, np.ndarray):
            check_nparray(data_tensor) 
            self.ndim = data_tensor.ndim
        else:
            raise TypeError(f'data_tensor arg. in InputEntry.__init__(...) must be a np.ndarray.')
        
        #: Keep the original observations for weak rows and solver scoring.
        self.raw_tensor = data_tensor.copy()
        self.data_tensor = self.raw_tensor

    def setDerivatives(self, preprocesser: PreprocessingPipe, deriv_tensors: Union[list, np.ndarray] = None,
                        max_order: Union[list, tuple, int] = 1, grid: list = []):
        """
        Method for setting derivatives ot calculate derivatives from data

        Args:
            preprocesser (`PreprocessingPipe`): operator for preprocessing data (smooting and calculating derivatives).
                Typically, we use the one, initialized in EpdeSearch objects: EpdeSearch.preprocessor_pipeline
            deriv_tensor (`np.ndarray`): values of derivatives
            max_order (`list`|`tuple`|`int`): order for derivatives
            grid: value of grid

        Returns:
            None
        """
        deriv_names, deriv_orders = define_derivatives(self.var_name, dimensionality=self.ndim,
                                                       max_order=max_order)

        self.names = deriv_names
        self.d_orders = deriv_orders

        self.data_tensor, self.derivatives = prepare_field(
            self.var_name, self.raw_tensor, grid, max_order, preprocesser, supplied=deriv_tensors)
        self.deriv_properties = {'max order': max_order, 'dimensionality': self.ndim}


class VariableEntry(InputEntry):
    """
    Class for keeping input data

    Attributes:
        var_name (`str`): name of input data dependent variable
        data_tensor (`np.ndarray`): value of the input data
        names (`list`): keys for derivatides
        d_orders (`list`): keys for derivatides on `int` format for `solver`
        derivatives (`np.ndarray`): values of derivatives
        deriv_properties (`dict`): settings of derivatives
    """
    def __init__(self, var_name: str, var_idx: int, data_tensor: np.ndarray): # Union[List[np.ndarray], np.ndarray]
        super().__init__(var_name, data_tensor)
        self.var_idx = var_idx

    # def use_global_cache(self): # , var_idx: int, deriv_codes: list
    #     """
    #     Method for add calculated derivatives in the cache
    #     """
    #     var_idx = self.var_idx
    #     deriv_codes = self.d_orders
    #     self.data_tensor = self.data_tensor[self.boundary != 0]
    #     self.derivatives = np.array([derivative[self.boundary.flatten() != 0] for derivative in self.derivatives.T]).T
    #     derivs_stacked = prepareVarTensor(self.data_tensor, self.derivatives, 
    #                                         time_axis=global_var.time_axis)
    #     deriv_codes = [(var_idx, code) for code in deriv_codes]

    #     try:
    #         upload_simple_tokens(self.names, global_var.tensor_cache, derivs_stacked, 
    #                              deriv_codes=deriv_codes)
    #         upload_simple_tokens([self.var_name,], global_var.tensor_cache, [self.data_tensor,],
    #                              deriv_codes=[(var_idx, [None,]),])
    #         upload_simple_tokens([self.var_name,], global_var.initial_data_cache, [self.data_tensor,])

    #     except AttributeError:
    #         raise NameError('Cache has not been declared before tensor addition.')
    #     print(f'Size of linked labels is {len(global_var.tensor_cache._deriv_codes)}')
    #     global_var.tensor_cache.use_structural()

    @staticmethod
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

    def create_derivs_family(self, max_deriv_power: int = 1):
        self._derivs_family = TokenFamily(token_type=f'deriv of {self.var_name}', variable = self.var_name, 
                                          family_of_derivs=True)
        
        self._derivs_family.set_latex_form_constructor(self.latex_form)
        self._derivs_family.set_status(demands_equation=True, unique_specific_token=False,
                                       unique_token_type=False, s_and_d_merged=False,
                                       meaningful=True)
        self._derivs_family.set_params(self.names, OrderedDict([('power', (1, max_deriv_power))]),
                                      {'power': 0}, self.d_orders)
        self._derivs_family.set_evaluator(simple_function_evaluator)

    def create_polynomial_family(self, max_power):
        polynomials = DataPolynomials(self.var_name, max_power = max_power)
        self._polynomial_family = polynomials.token_family

    def get_families(self):
        return [self._polynomial_family, self._derivs_family]

    def matched_derivs(self, max_order: int = 1, time_axis: int = 0):
        derivs_stacked = prepareVarTensor(self.data_tensor, self.derivatives, 
                                            time_axis = time_axis)
        # print(f'Creating matched derivs: {[[self.var_idx, key, len(key) <= max_order] for idx, 
        #                                    key in enumerate(self.d_orders)]}')
        # print(f'From {self.d_orders}')
        return [(self.var_idx, key, derivs_stacked[idx, ...]) for idx, key in enumerate(self.d_orders)
                if len(key) <= max_order]


class Domain(object): # inheritance from cache objects?
    def __init__(self, 
                 grids: Union[np.ndarray, Tuple[np.ndarray], List[np.ndarray]], 
                 grid_cache: Cache,
                 time_axis: int = 0,
                 ID: int = 0,
                 boundary: Union[int, List[int], Tuple[int]] = 0,
                 evaluation_stride: Union[None, int, List[int], Tuple[int]] = None):
        """``evaluation_stride``: the opt-in per-axis row budget (see
        :func:`resolve_evaluation_stride`), fixed for the life of the domain.
        ``EpdeSearch.createDomain`` passes the ``domain`` config group's value.

        ``boundary='auto'`` leaves the width to the preprocessing: the domain
        has no boundary (and no test function) until :meth:`resolve_boundary`
        sets the width the pool build asks for (``boundary_pending`` until
        then); the inner shape and the row-budget strides follow from it, and
        stay fixed from then on. Coordinates are copied on creation."""
        self._ID = ID
        self._time_axis = time_axis
        self._boundary_auto = isinstance(boundary, str) and boundary == 'auto'
        self._boundary_resolved = not self._boundary_auto
        #: The test function form ``createDomain`` was given, for an 'auto'
        #: boundary to rebuild the boundary-excluding g-function from.
        self.g_func_form = None

        self._g_func = None
        self._g_func_val_cache = None
        self._g_func_flat_cache = None
        self._g_func_mask_cache = None

        self._pruner = None
        self.inner_shape = None
        self.box_shape = None
        self._eval_request = evaluation_stride
        self._eval_stride = None

        if isinstance(grids, np.ndarray): # or (isinstance(grid, (list, tuple)) and len(grid) == 1):
            self._dim = 1
            grids = [grids,]
        elif isinstance(grids, (tuple, list)):
            self._dim = len(grids)
        
        self._grid_cache: Cache = grid_cache
        uploadGrids([np.array(grid, copy=True) for grid in grids], grid_cache,
                    domain_id=self._ID)
        self.setBoundaries(0 if self._boundary_auto else boundary)

    @property
    def boundary_auto(self) -> bool:
        """The domain was created with ``boundary='auto'``."""
        return getattr(self, '_boundary_auto', False)      # a domain restored from before 'auto'

    @property
    def boundary_pending(self) -> bool:
        """An 'auto' boundary not resolved yet: no width, inner shape or test
        function is final."""
        return not getattr(self, '_boundary_resolved', True)

    def resolve_boundary(self, boundary_width: Union[int, List[int], Tuple[int]],
                         g_func: Union[Callable, np.ndarray, list]) -> None:
        """Set an 'auto' domain's boundary once, with the test function that
        excludes it (``EpdeSearch`` builds both from the preprocessing's edge
        reach), and validate the pair as ``createDomain`` does."""
        if not self.boundary_pending:
            raise RuntimeError(f'Domain {self._ID} has no pending boundary to resolve.')
        self._boundary_resolved = True
        try:
            self.setBoundaries(boundary_width)
            self.g_func = g_func
            self.validateTestFunction()
        except Exception:
            self._boundary_resolved = False
            raise

    def set_pruner(self, pivotal_tensor: np.ndarray, pruner: DomainPruner = None,
                   threshold : float = 1e-5, division_fractions = 3,
                   rectangular : bool = True):
        """
        Method for select only subdomains with variable dynamics.

        Args:
            pivotal_tensor_label (`np.ndarray`): 
                Pattern that guides the domain pruning will be cutting areas, where values of the 
                `pivotal_tensor` are closed to zero.
            pruner (`DomainPruner`): 
                Custom object for selecting domain region by pruning out areas with no dynamics.
            threshold (`float`): optional, default - 1e-5
                The boundary at which values are considered zero.
            division_fractions (`int`): optional, default - 3
                Number of fraction for each axis (if this is integer than all axis are dividing by same fractions).
            rectangular (`bool`): default - True
                Flag indecating that area is rectangle.
                
        Returns:
            None
        """

        if pruner is not None:
            self.pruner = pruner
        else:
            self.pruner = DomainPruner(domain_selector_kwargs={'threshold': threshold})  

        if not self.pruner.bds_init:
            self.pruner.get_boundaries(pivotal_tensor, division_fractions=division_fractions,
                                       rectangular=rectangular)

    @property
    def ID(self) -> int:
        return self._ID

    def prune(self) -> None:
        raise NotImplementedError('Pruning is not implemented yet.')

    @staticmethod
    def getBCIdxs(tensor_shape, axis, rel_loc) -> Tuple[np.ndarray]:
        return tuple(np.meshgrid(*[np.arange(shape) if dim_idx != axis else min(int(rel_loc * shape), shape-1)
                                   for dim_idx, shape in enumerate(tensor_shape)], indexing='ij'))

    def get(self, key) -> np.ndarray:
        return self._grid_cache.get(label = key, subcache_ID = self._ID)

    def getGrids(self, mode: Literal['full', 'solver'] = 'full') -> List[np.ndarray]:
        _, grids = self._grid_cache.get_all(subcache_ID = self._ID)

        if mode == 'solver':
            if self._eval_stride is not None:
                raise ValueError(
                    f'Domain {self._ID} evaluates on a sub-lattice (evaluation_stride '
                    f'{self._eval_stride}), so it has no solver grid: a solution is defined on '
                    'the whole interior. Build the domain without a row budget to use the solver.')
            for grid_idx in range(len(grids)):
                for dim_idx, bnd in enumerate(self.boundary_width_per_axis):
                    grids[grid_idx] = np.take(a       = grids[grid_idx], 
                                              indices = np.r_[bnd : grids[grid_idx].shape[dim_idx]-bnd],
                                              axis    = dim_idx)
        return grids

    @property
    def g_func(self) -> np.ndarray:
        """The test function evaluated on the FULL grid.

        Memoized like its flat and mask views below. Uncached this rebuilt the
        whole grid-shaped field on every read -- and it is read at least twice
        per equation per generation (once here, once through ``g_func_mask``),
        plus once per ``g_func_masked_val`` in the coefficient fit. The setter
        drops all three caches together, so a re-declared test function is
        picked up exactly as before.
        """
        if self._g_func_val_cache is None:
            value = self._g_func(self.getGrids(mode='full')) if callable(self._g_func) else self._g_func
            # Keep the cached weights and mask consistent if the caller edits the array.
            self._g_func_val_cache = np.array(value, copy=True)
        return self._g_func_val_cache

    @g_func.setter
    def g_func(self, function: Union[Callable, np.ndarray, list]) -> None:
        self._g_func = function
        self._g_func_val_cache = None
        self._g_func_flat_cache = None
        self._g_func_mask_cache = None

    @property
    def g_func_flat(self) -> np.ndarray:
        if self._g_func_flat_cache is None:
            self._g_func_flat_cache = self.g_func.reshape(-1)
        return self._g_func_flat_cache

    @property
    def g_func_mask(self) -> np.ndarray:
        """The points that become cache rows. Under a row budget, only the
        kept lattice points of the box: the weights (``g_func_masked_val``)
        and ``inner_shape`` follow from the same stride, so every scorer sees
        the same rows, weights and shape."""
        if self._g_func_mask_cache is None:
            mask = self.g_func != 0
            if self._eval_stride is not None:
                mask = mask & self._lattice_mask()
            self._g_func_mask_cache = mask
        return self._g_func_mask_cache

    def _lattice_mask(self) -> np.ndarray:
        lattice = np.zeros(self.initial_shape, dtype=bool)
        lattice[_lattice_slices(self.initial_shape, self.boundary_width_per_axis,
                                self._eval_stride)] = True
        return lattice

    def _box_mask(self) -> np.ndarray:
        box = np.zeros(self.initial_shape, dtype=bool)
        box[self.box_slices()] = True
        return box

    @property
    def evaluation_stride(self) -> Union[None, Tuple[int, ...]]:
        """The per-axis strides of the kept lattice; ``None`` without a row budget."""
        return self._eval_stride

    @property
    def evaluation_request(self):
        """``evaluation_stride`` as passed to the constructor."""
        return self._eval_request

    def box_slices(self) -> tuple:
        """Full-grid slices of the interior box, every point."""
        return _lattice_slices(self.initial_shape, self.boundary_width_per_axis,
                               (1,) * len(self.initial_shape))

    @property
    def g_func_mask_flat(self) -> np.ndarray:
        """``g_func_mask`` flattened, for tensors held as (points, channels).

        Derivatives come back from the preprocessor flat -- ``(n_points,
        n_derivs)`` -- while the data tensor keeps the grid shape, so the two
        need different forms of the same mask. They coincide in 1-D, which is
        why indexing a derivative column with the grid-shaped mask worked for
        ODEs and raised ``IndexError: too many indices`` for every 2-D system.
        """
        return self.g_func_mask.reshape(-1)

    @property
    def g_func_masked_val(self) -> np.ndarray:
        return self.g_func[self.g_func_mask]

    @property
    def g_func_masked_flat(self) -> np.ndarray:
        return self.g_func_masked_val.reshape(-1)

    def getBCLocation(self, bc_info: dict) -> Tuple[Tuple[np.ndarray], List[np.ndarray]]:
        '''
        Method to get bc locations as indexes of numpy ndarrays, or torch Tensors.

        Args:
            bc_info (dict):
                Information about the boundary condition, which location is to be retrieved.
                Example of such info dict: {'axis': 0, 'order': 1, 'var': 0, 'loc': 0}, which denotes that the equation requires 
                0-th (i.e. original function) of the first (0-th) variable along the first (0-th) axis.

        Returns:
            (indexes, coords) (Tuple[List[np.ndarray]]):
                tuple: first element - indexes of the points, that are employed in the BC formulation, 
                second - coordinates of these BC evaluation points.  
        '''

        grids = self.getGrids()
        bc_idxs = self.getBCIdxs(grids[0].shape, bc_info['axis'], bc_info['loc'])

        bc_locs = []
        for grid in grids:
            bc_locs.append(grid[bc_idxs])

        return (bc_idxs, bc_locs)

    def setBoundaries(self, boundary_width: Union[int, list, tuple]):
        """
        Setting the number of unaccounted elements at the edges
        """
        # ``self.get`` reads THIS domain's subcache. Reading the cache
        # directly (``self._grid_cache.get('0')``) hit the default subcache
        # instead, so with several domains registered the fit-check validated
        # the width against whichever grid happened to be uploaded last --
        # and, for a scalar width, derived the per-axis form from that grid's
        # dimensionality rather than this one's.
        shape = self.get('0').shape

        self.initial_shape = shape
        if isinstance(boundary_width, int):
            if any([elem <= 2*boundary_width for elem in shape]):
                raise IndexError(f'Mismatching shapes: boundary of {boundary_width} does not fit data of shape {shape}')
        elif isinstance(boundary_width, (list, tuple)):
            if any([elem <= 2*boundary_width[idx] for idx, elem in enumerate(shape)]):
                raise IndexError(f'Mismatching shapes: boundary of {boundary_width} does not fit data of shape {shape}')                
        else:
            raise TypeError(f'Incorrect type of boundaries: {type(boundary_width)}, instead of expected int or list/tuple')

        self.boundary_width = boundary_width
        # Per-axis form, for callers that need to index by dimension.
        # ``getGrids(mode='solver')`` read a ``_boundary_width`` attribute that
        # was never assigned (AttributeError on every call), and iterating the
        # scalar form would have failed even after fixing the name.
        self.boundary_width_per_axis = ([boundary_width] * len(shape)
                                        if isinstance(boundary_width, int)
                                        else list(boundary_width))
        self.box_shape = np.array(shape) - 2 * np.array(self.boundary_width_per_axis)
        # The row budget: the stride, the mask (g_func_mask) and the shape all
        # follow from this one resolution.
        self._eval_stride = resolve_evaluation_stride(shape, self.boundary_width_per_axis,
                                                      self._eval_request)
        self._g_func_mask_cache = None
        if self._eval_stride is None:
            self.inner_shape = np.array(shape) - 2 * np.array(self.boundary_width_per_axis)
        elif self.boundary_pending:
            # The provisional box of an 'auto' boundary: nothing to announce yet.
            stride = np.array(self._eval_stride)
            self.inner_shape = (self.box_shape + stride - 1) // stride
        else:
            stride = np.array(self._eval_stride)
            self.inner_shape = (self.box_shape + stride - 1) // stride
            from epde.globals import EPDEUsageWarning
            warnings.warn(
                f'Domain {self._ID} evaluates on a sub-lattice of its interior box '
                f'{tuple(int(n) for n in self.box_shape)}: every {self._eval_stride} points, '
                f'shape {tuple(int(n) for n in self.inner_shape)}, '
                f'{int(np.prod(self.inner_shape))} of {int(np.prod(self.box_shape))} rows.',
                EPDEUsageWarning, stacklevel=2)
        if not self.boundary_pending:
            print(f'Set domain {self} with inner shape of {self.inner_shape}')

    def validateTestFunction(self) -> None:
        """Require finite weights that are positive exactly on the interior box.

        The mask must select the solver grid, including under a row budget.
        A shifted box can have the correct row count and still select the
        wrong coordinates. A hole can create false neighbours on reshape.
        """
        weights = self.g_func
        if weights.shape != tuple(self.initial_shape):
            raise ValueError(f'The test function has shape {weights.shape}, expected the full '
                             f'grid shape {tuple(self.initial_shape)}.')
        numeric = np.issubdtype(weights.dtype, np.number) or np.issubdtype(weights.dtype, np.bool_)
        if (not numeric or not np.isrealobj(weights)
                or not np.all(np.isfinite(weights)) or np.any(weights < 0)):
            raise ValueError('The test function must contain finite nonnegative real weights.')
        if not np.array_equal(weights != 0, self._box_mask()):
            raise ValueError(
                'The test function is not nonzero exactly on the interior box '
                f'(boundary_width={self.boundary_width}). Cached rows and solver '
                'coordinates require the same rectangular support, with or without '
                'an evaluation stride; shifted support and interior zeros are unsupported.')
        kept = int(np.count_nonzero(self.g_func_mask))
        expected = int(np.prod(self.inner_shape))
        if kept != expected:
            raise ValueError(
                f'The test function keeps {kept} points, but the declared inner '
                f'shape {tuple(self.inner_shape)} accounts for {expected}. The '
                'g_func mask must be exactly the rectangular interior box: every '
                'grid-structure consumer reshapes the flat rows to inner_shape. '
                'A g_func with interior zeros, or one reaching zero inside the '
                f'boundary margin (boundary_width={self.boundary_width}), breaks '
                'that contract.')


@singledispatch
def addEntryToCache(input_entry, domain: Domain, cache: Cache, trajectory_id: int = 0):
    raise NotImplementedError('Trying to call default addEntryToCache function.')

@addEntryToCache.register
def _(input_entry: InputEntry, domain: Domain, cache: Cache, trajectory_id: int = 0):
    try:
        uploadSimpleTokens(labels = input_entry.names, cache = cache, # tensors = , 
                           subcache_ID = trajectory_id) # , deriv_codes = deriv_codes

    except AttributeError:
        raise NameError('Cache has not been declared before tensor addition.')      

@addEntryToCache.register
def _(input_entry: VariableEntry, domain: Domain, cache: Cache, trajectory_id: int = 0):
    deriv_codes = [(input_entry.var_idx, code) for code in input_entry.d_orders]

    # Mask flattened rows in grid order to keep derivatives aligned with the field.
    derivs_stacked = input_entry.derivatives[domain.g_func_mask_flat].T
    
    try:
        uploadSimpleTokens(labels = input_entry.names, cache = cache, tensors = derivs_stacked, 
                           subcache_ID = trajectory_id, deriv_codes = deriv_codes)
        uploadSimpleTokens(labels = [input_entry.var_name,], cache = cache, tensors = [input_entry.data_tensor[domain.g_func_mask],],
                           subcache_ID = trajectory_id, deriv_codes=[(input_entry.var_idx, [None,]),])
        uploadSimpleTokens(labels = [input_entry.var_name,], cache = cache, tensors = [input_entry.data_tensor[domain.g_func_mask],])

    except AttributeError:
        raise NameError('Cache has not been declared before tensor addition.')      


class Trajectory(object): # Pass around in evo. operators or init in globals. Use instead of caches!
    """One record with its domain and preprocessing pipeline.

    Derivative orders and powers come from the shared token pool. Observations,
    supplied derivatives and per-record token tensors are copied on creation.
    Create a new trajectory to supply new data. Pool-level tensors are copied
    when uploaded for a build.
    """

    def __init__(self, entries: Union[List[VariableEntry], Dict[str, np.ndarray]],
                 domain: Domain, cache: Cache,
                 cache_id = None, # ID: int = 0,
                 preprocessor_pipeline: PreprocessingPipe = None,
                 additional_cached_tokens: Dict[CustomTokens, Dict[str, np.ndarray]] = None,
                 derivs: Union[List[np.ndarray], np.ndarray] = None):
        self._data_tokens: List[TokenFamily]    = None

        self._domain: Domain = domain
        self._cache_id: int  = cache_id
        self._cache: Cache   = cache

        # Resolved now and kept, so that a later set_preprocessor() does not
        # retroactively change how already-registered data is differentiated.
        self._preprocessor_pipeline = preprocessor_pipeline
        self._derivs = deepcopy(derivs)
        self._raw_token_tensors: Dict[str, np.ndarray] = {}

        if additional_cached_tokens is not None and not isinstance(additional_cached_tokens, dict):
            raise TypeError(f'additional_cached_tokens were passed incorrectly, expected dict, got {type(additional_cached_tokens)}')
        # Copy token values and keep the family keys shared.
        self._additional_cached_tokens = (None if additional_cached_tokens is None else
                                         {family: deepcopy(tensors)
                                          for family, tensors in additional_cached_tokens.items()})

        if isinstance(entries, list):
            for entry in entries:
                assert isinstance(entry, VariableEntry), \
                    'Entries have to be passed as list of VariableEntry objects or specific dicts.'
            # A reused entry needs separate preprocessing state in each trajectory.
            self._entries = [VariableEntry(entry.var_name, entry.var_idx, entry.raw_tensor)
                             for entry in entries]

        elif isinstance(entries, dict):
            self._entries = []
            for key_idx, key in enumerate(entries.keys()):
                assert isinstance(key, str) and isinstance(entries[key], np.ndarray), \
                    'Dict of entries has to have str as keys and np.ndarrays as values.'
                self._entries.append(VariableEntry(key, key_idx, entries[key]))
        else:
            raise TypeError(f'Incorrect type of entries inputs for Trajectory: \
                              expected list[VariableEntry] or dict[str, np.ndarray], instead got {type(entries)}.')

        # Available before build(): pool invalidation and the legacy shim both
        # need to know which variables a trajectory carries.
        self.variable_names = [entry.var_name for entry in self._entries]

        self.families, self._base_derivs = [], []
        self._pointwise_pending = False
        # Recorded by build(), not left at zero: EpdeSearch keys its
        # pool-invalidation check on this, and a constant made that check
        # meaningless -- a pool built for max_deriv_order=1 would be reused
        # for a request of 3.
        self.max_deriv_order = None
        self._built = None

    def build(self, max_deriv_order: Union[int, List[int], Tuple[int]] = 1,
              data_fun_pow: int = 1, deriv_fun_pow: int = 1, force: bool = False, pointwise: bool = True) -> 'Trajectory':
        """Differentiate the data and derive the token families from it.

        Called by ``create_pool`` with the search-level orders and powers, so
        every trajectory in one pool is described by the same families. Calling
        it again with the same arguments is a no-op while its tensors are still
        cached; calling it with different ones, after the tensors were released
        or taken over, or with ``force`` (a pool of other families, whose cached
        term tensors no longer apply) recomputes, which is what makes a pool
        rebuild honest.
        """
        # Copy mutable derivative orders before saving the build key.
        if isinstance(max_deriv_order, list):
            max_deriv_order = tuple(max_deriv_order)
        request = (max_deriv_order, data_fun_pow, deriv_fun_pow, pointwise)
        if not force and self._built == request and self.tensors_cached:
            return self

        # A real build starts from an empty subcache. The cache never overwrites
        # a label, so tensors left by an earlier build -- or by another sample
        # that used this cache id -- would be read in place of the new ones.
        self._cache.drop_subcache(self.ID)
        self._raw_token_tensors = {}
        self.max_deriv_order = max_deriv_order
        self._check_forward_boundary(max_deriv_order)
        self.families, self._base_derivs = [], []
        self._pointwise_pending = False
        for idx, entry in enumerate(self._entries):
            if pointwise:
                fam, bd = self.setEntry(entry, self._preprocessor_pipeline, self._entry_derivs(entry, idx),
                                        max_deriv_order, data_fun_pow, deriv_fun_pow)
                self._base_derivs.extend(bd)
            else:
                entry.names, entry.d_orders = define_derivatives(entry.var_name, dimensionality=entry.ndim,
                                                                 max_order=max_deriv_order)
                entry.create_derivs_family(max_deriv_power=deriv_fun_pow)
                entry.create_polynomial_family(max_power=data_fun_pow)
                fam = entry.get_families()
                self._pointwise_pending = True
            self.families.extend(fam)

        if isinstance(self._additional_cached_tokens, dict):
            for token_type, tokens_val in self._additional_cached_tokens.items():
                self.uploadTokenTensors(token_type, tokens_val)

        self._built = request
        self._cache.claim_subcache(self.ID, self)
        return self

    def prepare_pointwise(self):
        """Materialize native strong measurements when an explicit consumer needs them."""
        if not self._pointwise_pending:
            return
        base = []
        for idx, entry in enumerate(self._entries):
            entry.setDerivatives(self._preprocessor_pipeline, self._entry_derivs(entry, idx),
                                 self.max_deriv_order, self.grids())
            addEntryToCache(entry, self._domain, self._cache, self.ID)
            base.extend(entry.matched_derivs(max_order=2))
        self._base_derivs = base
        self._pointwise_pending = False

    @property
    def base_derivs(self):
        self.prepare_pointwise()
        return self._base_derivs

    def edge_reach(self, max_deriv_order) -> Union[None, List[int]]:
        """Samples per end of every axis whose derivatives the preprocessing corrupts at the edges
        (``PreprocessingPipe.edge_reach`` on each variable, the widest per axis); a variable with
        pre-computed derivatives is neither smoothed nor differentiated, so it adds nothing. None
        when the pipeline does not say."""
        reach = [0] * len(self._domain.initial_shape)
        for idx, entry in enumerate(self._entries):
            if self._entry_derivs(entry, idx) is not None:
                continue
            pipe = self._preprocessor_pipeline
            own = None if pipe is None else pipe.edge_reach(entry.data_tensor, max_deriv_order)
            if own is None:
                return None
            reach = [max(int(a), int(b)) for a, b in zip(reach, own)]
        return reach

    def _check_forward_boundary(self, max_deriv_order) -> None:
        """A forward-increment derivative is undefined on the last ``lag * order`` samples of the
        time axis (they repeat the last defined value). Those samples must fall inside the
        boundary the domain excludes from fitting, or the search fits on padded values."""
        pipe = self._preprocessor_pipeline
        required = getattr(getattr(pipe, 'deriv_calculator', None), 'required_boundary', None)
        if required is None or all(self._entry_derivs(entry, idx) is not None
                                   for idx, entry in enumerate(self._entries)):
            return
        kwargs = pipe.deriv_calculator_kwargs
        t_ax = kwargs.get('time_axis', 0)
        order = (max_deriv_order[t_ax] if isinstance(max_deriv_order, (list, tuple))
                 else max_deriv_order)
        need = required(kwargs.get('lag', 1), order)
        have = self._domain.boundary_width_per_axis[t_ax]
        if have < need:
            end = getattr(pipe.deriv_calculator, 'undefined_end', 'last')
            raise ValueError(
                f'{"Forward" if end == "last" else "Backward"}-increment derivatives of order {order} '
                f'at lag {kwargs.get("lag", 1)} are undefined on the {end} {need} samples of time '
                f'axis {t_ax}, but the domain boundary there is {have}. Create the domain with '
                f'boundary_width >= {need}.')

    def _entry_derivs(self, entry: VariableEntry, idx: int):
        """This entry's pre-computed derivative tensor, or ``None``.

        A derivative tensor describes ONE variable -- ``(n_points, n_derivs)``
        with the columns ordered by ``define_derivatives`` -- so a system of
        several variables needs one per variable. ``build`` used to hand the
        whole ``derivs`` argument to every entry, which made the
        pre-computed-derivative path single-variable only: a list raised
        ``AttributeError: 'list' object has no attribute 'T'`` in
        ``addEntryToCache``, and a bare array silently gave EVERY variable the
        first one's derivatives.

        Accepted forms: ``None`` (differentiate with the preprocessor), a dict
        keyed by variable name, a list/tuple positionally matching the entries,
        or a bare array when there is only one variable. A bare array for a
        multi-variable trajectory raises rather than guessing -- that is the
        silent case above.
        """
        if self._derivs is None:
            return None
        if isinstance(self._derivs, dict):
            try:
                return self._derivs[entry.var_name]
            except KeyError:
                raise KeyError(
                    'No pre-computed derivatives for variable '
                    f'{entry.var_name!r}; got keys '
                    f'{sorted(self._derivs.keys())}.')
        if isinstance(self._derivs, (list, tuple)):
            if len(self._derivs) != len(self._entries):
                raise ValueError(
                    f'{len(self._derivs)} derivative tensors passed for '
                    f'{len(self._entries)} variables. Pass one per variable, '
                    'positionally or as a dict keyed by variable name.')
            return self._derivs[idx]
        if len(self._entries) > 1:
            raise ValueError(
                'A single derivative tensor was passed for the '
                f'{len(self._entries)}-variable trajectory '
                f'{[e.var_name for e in self._entries]}. Every variable would '
                'receive the same derivatives. Pass a dict keyed by variable '
                'name, or a list in entry order.')
        return self._derivs

    def uploadTokenTensors(self, family, tensors: Dict[str, np.ndarray]) -> None:
        """Mask full-grid token tensors and cache the selected rows.

        Keep the first full-grid copy per label for weak rows until the next
        build. External derivative tokens supply base tensors only and require
        the full interior grid for differentiation.
        """
        if (self._domain.evaluation_stride is not None
                and isinstance(family, ExternalDerivativesTokens)):
            raise ValueError(
                f'{type(family).__name__} differentiates its tensors after the domain mask, so '
                f'under a row budget (evaluation_stride {self._domain.evaluation_stride}) its '
                'derivatives would come from the sub-lattice. Build the domain without a row '
                'budget to use them.')
        staged = {}
        if not isinstance(family, ExternalDerivativesTokens):
            staged = {label: (self._raw_token_tensors[label]
                              if label in self._raw_token_tensors else np.array(tensor, copy=True))
                      for label, tensor in tensors.items()}
            tensors = staged
        masked = {label: np.asarray(tensor)[self._domain.g_func_mask]
                  for label, tensor in tensors.items()}
        family.upload(trajectory = masked, cache = self._cache,
                      traj_id = self._cache_id)
        # Cache the copy only after upload succeeds so the caller can retry.
        self._raw_token_tensors.update(staged)

    @property
    def built(self) -> bool:
        return self._built is not None

    @property
    def tensors_cached(self) -> bool:
        """This trajectory's own build filled its subcache and the tensors are
        still there. The end-of-fit release (``free_tensor_cache_after_fit``)
        empties the cache, and another sample with this cache id may have taken
        the subcache over; a non-empty subcache alone proves neither -- every
        build also copies its variables into subcache 0."""
        return (self._cache.subcache_owner(self.ID) is self
                and (self._pointwise_pending or bool(self._cache.memory_default.get(self.ID))))

    @property
    def tokens(self):
        if self._built is None:
            raise RuntimeError(
                'Trajectory.tokens was read before build(): the token families '
                'follow from max_deriv_order/data_fun_pow/deriv_fun_pow, which '
                'are create_pool/fit arguments. Pass this trajectory to '
                'create_pool(...) rather than reading its families directly.')
        return self.families # _data_tokens

    def setEntry(self, entry: VariableEntry, preprocessor_pipeline: PreprocessingPipe = None,
                 derivs: np.ndarray = None, max_deriv_order: Union[int, List[int], Tuple[int]] = 1,
                 data_fun_pow: int = 1, deriv_fun_pow: int = 1) -> tuple:
        '''
        Returns tuple: first element is a list  matched labled for derivatives
        '''
        entry.setDerivatives(preprocesser = preprocessor_pipeline, deriv_tensors = derivs,
                             grid = self._domain.getGrids(), max_order = max_deriv_order)
        
        addEntryToCache(entry, self._domain, self._cache, self.ID)

        entry.create_derivs_family(max_deriv_power=deriv_fun_pow)
        entry.create_polynomial_family(max_power=data_fun_pow)

        return entry.get_families(), entry.matched_derivs(max_order = 2)

    @property
    def inner_shape(self) -> np.ndarray:        # Tuple[int]:
        return self._domain.inner_shape

    def checkShapes(self, domain: Domain) -> bool:
        """Compare domain geometry and the number of cached, flattened rows."""
        sample_tensor = self._cache.get(subcache_ID = self._cache_id)
        return (tuple(self._domain.initial_shape) == tuple(domain.initial_shape)
                and tuple(self.inner_shape) == tuple(domain.inner_shape)
                and sample_tensor.shape == (int(np.prod(domain.inner_shape)),))

    @property
    def ID(self) -> int:
        return self._cache_id

    def raw_field(self, var_name: str) -> np.ndarray:
        """Return the original observations of ``var_name`` on the full grid."""
        for entry in self._entries:
            if entry.var_name == var_name:
                return entry.raw_tensor
        raise KeyError(f'no variable {var_name!r} in trajectory {self.ID}; '
                       f'has {self.variable_names}')

    def raw_token(self, label: str) -> np.ndarray:
        """Return the full-grid copy of stored token ``label`` for this build."""
        try:
            return self._raw_token_tensors[label]
        except KeyError:
            raise KeyError(f'no stored token {label!r} in trajectory {self.ID}; '
                           f'has {sorted(self._raw_token_tensors)}') from None

    def raw_tokens(self) -> Dict[str, np.ndarray]:
        """Every stored token's full-grid tensor of this trajectory, by label (a shallow copy)."""
        return dict(self._raw_token_tensors)

    def values_at(self, values, coordinates):
        """Gather observed values at nodes of this trajectory's Cartesian grid."""
        grids = self.grids()
        if len(coordinates) != len(grids):
            raise ValueError(f'Expected {len(grids)} coordinate arrays for trajectory {self.ID!r}.')
        if all(np.array_equal(grid, points) for grid, points in zip(grids, coordinates)):
            return values
        indices = []
        for axis, (grid, points) in enumerate(zip(grids, coordinates)):
            axis_values = grid[(0,) * axis + (slice(None),) + (0,) * (grid.ndim - axis - 1)]
            order = np.argsort(axis_values)
            positions = np.searchsorted(axis_values, points, sorter=order)
            indices.append(order[np.minimum(positions, len(order) - 1)])
        indices = tuple(indices)
        if any(not np.array_equal(grid[indices], points) for grid, points in zip(grids, coordinates)):
            raise ValueError(f'Requested coordinates have no observed values on trajectory {self.ID!r}.')
        return values[indices]

    def box_field(self, var_name: str) -> np.ndarray:
        """The preprocessed field of ``var_name`` on EVERY point of the
        interior box, grid-shaped -- what the cache holds without a row budget,
        whatever lattice of it the cache holds now."""
        self.prepare_pointwise()
        for entry in self._entries:
            if entry.var_name == var_name:
                return np.asarray(entry.data_tensor)[self._domain.box_slices()]
        raise KeyError(f'no variable {var_name!r} in trajectory {self.ID}; '
                       f'has {self.variable_names}')

    def grids(self, mode: Literal['full', 'solver'] = 'full') -> np.ndarray:
        """``mode='solver'`` trims ``boundary_width`` off every axis -- the
        INNER domain the cached tensors and ``Equation.evaluate`` live on.
        ``Domain.getGrids`` has always offered it; the trajectory accessors
        did not pass it through, so the solver was handed full grids and
        indexed inner-domain values with full-grid indices."""
        return self._domain.getGrids(mode=mode)
    
    def gFuncs(self, mode: Literal['d', 'f', 'm', 'dmf', 'dm'] = 'd') -> np.ndarray:
        match mode:
            case 'd':
                return self._domain.g_func
            case 'f':
                return self._domain.g_func_flat
            case 'm':
                return self._domain.g_func_mask
            case 'dmf':
                return self._domain.g_func_masked_flat
            case 'dm':
                return self._domain.g_func_masked_val
            case _:
                raise NotImplementedError("Incorrect mode for calling g_func of the domain.")

    def get(self, label, normalized=False, saved_as=None, deriv_code = None) -> np.ndarray:
        self.prepare_pointwise()
        return self._cache.get(label = label,
                               subcache_ID = self._cache_id,
                               normalized = normalized,
                               # saved_as = saved_as,
                               deriv_code = deriv_code)
        
    def add(self, label, tensor: np.ndarray, normalized: bool = False,
            deriv_code = None, indication: bool = False) -> bool:
        return self._cache.add(label, tensor, self._cache_id, normalized, deriv_code, indication)

    # def __call__(self, *args, **kwargs):
    #     return global_var.tensor_cache.get(*args, **kwargs)

    # def load(self, label):
    #     global_var.tensor_cache()

        # pass # Add logic to create

    # @singledispatchmethod
    # def set_cache(self, cache: Union[Cache, List[Cache]], token_cache: bool = True):
    #     pass
    
    # @set_cache.register
    # def _(self, cache: Cache, token_cache: bool = True):
    #     for subdomain in self.subdomains:
    #         subdomain.set_cache(cache, token_cache)

    # @set_cache.register
    # def _(self, cache: List[Cache], token_cache: bool = True):
    #     assert len(self.subdomains) == len(cache), 'Mismatching lengths of subdomains and caches'
    #     for domain_idx, subcache in enumerate(cache):
    #         self.subdomains[domain_idx].set_cache(subcache, token_cache)

class TrajectoriesManager(object):
    def __init__(self, *, vc_modes_cache: Optional[dict] = None):
        self.context = EvaluationContext(self, vc_modes_cache)
        self.reset()

    def reset(self):
        self._traj: Dict[int, Trajectory] = dict()
        self._domains: Dict[int, Domain] = dict()
        self._axis_ranges_memo = None                 # (grid state, ranges): axis_ranges()
        self.context.reset_binding()

    @property
    def evaluation_rows(self):
        return self.context.rows

    @evaluation_rows.setter
    def evaluation_rows(self, rows):
        self.context.replace_rows(rows)

    @property
    def plain_fits(self):
        return self.context.plain_fits

    @plain_fits.setter
    def plain_fits(self, fits):
        self.context.plain_fits = fits

    @property
    def weak(self):
        """Legacy accessor for the full weak-form provider."""
        rows = self.evaluation_rows
        return rows if getattr(rows, 'form', 'weak') == 'weak' else None

    @weak.setter
    def weak(self, rows):
        self.evaluation_rows = rows

    @property
    def weak_mode(self) -> bool:
        return getattr(self, 'weak', None) is not None

    def _require_pointwise_rows(self, what: str) -> None:
        if self.evaluation_rows is not None:
            raise RuntimeError(
                f"{what} holds the strong (pointwise) rows, but this fit evaluates "
                f"{self.evaluation_rows.form} rows per equation slot. Use "
                'row_weights(slot, mode) / row_shapes(slot).')

    def row_weights(self, slot: str, mode: Literal['dm', 'dmf'] = 'dm') -> Dict[int, np.ndarray]:
        """The row weights of equation slot ``slot`` per trajectory. Strong rows: the boundary-masked
        test function (``gFunc(mode)``). Weak rows: ones, one per row of the slot's window lattice."""
        return self.context.row_weights(slot, mode)

    def row_shapes(self, slot: str) -> Dict[int, tuple]:
        """The row lattice of equation slot ``slot`` per trajectory: the interior box (strong rows) or the
        slot's window lattice (weak rows)."""
        return self.context.row_shapes(slot)

    def addTrajectory(self, trajectory: Trajectory, domain: Domain):
        print(f'Added trajectory {trajectory.ID} to exist. traj: {self._traj.keys()}')
        # The guard is against two DIFFERENT samples claiming one cache id --
        # re-registering the same object is not that, and it happens whenever
        # a pool is rebuilt for new orders or powers (create_pool called twice
        # with the same trajectories), which used to raise here.
        if (trajectory.ID in self._traj.keys()
                and self._traj[trajectory.ID] is not trajectory):
            raise KeyError(f'Trajectory with key {trajectory.ID}')

        if domain._ID not in self._domains.keys():
            self._domains[domain._ID] = domain
        elif self._domains[domain.ID] is not domain:
            previous = self._domains[domain.ID]
            if (previous._time_axis != domain._time_axis or not np.array_equal(previous.g_func, domain.g_func)
                    or not all(np.array_equal(a, b) for a, b in zip(previous.getGrids(), domain.getGrids()))):
                raise ValueError(f'Domain ID {domain.ID!r} names different geometries in one fit')
        if trajectory.ID not in self._traj:
            self.context.reset_binding()
        self._traj[trajectory.ID] = trajectory
        self._axis_ranges_memo = None

    @property
    def inner_shapes(self):
        self._require_pointwise_rows('inner_shapes')
        return {key: trajectory.inner_shape for key, trajectory in self._traj.items()}

    @property
    def evaluation_strided(self) -> bool:
        """Some registered trajectory is evaluated on a row-budget lattice."""
        return any(getattr(trajectory._domain, 'evaluation_stride', None) is not None
                   for trajectory in self._traj.values())

    def require_unstrided(self, where: str) -> None:
        """Refuse a whole-grid consumer (the solver) on lattice-evaluated data."""
        strided = {key: trajectory._domain.evaluation_stride for key, trajectory in self._traj.items()
                   if getattr(trajectory._domain, 'evaluation_stride', None) is not None}
        if strided:
            raise ValueError(
                f'{where} needs the whole grid, but trajectories {sorted(strided)} are evaluated '
                f'on a sub-lattice (evaluation_stride {strided}). Build their domains without a '
                'row budget (domain.evaluation_stride None).')

    def box_field(self, var_name: str, key: int) -> np.ndarray:
        """Trajectory ``key``'s preprocessed ``var_name`` on every interior point."""
        return self._traj[key].box_field(var_name)

    def __getitem__(self, key) -> np.ndarray:
        if key not in self._traj:
            raise KeyError(f"Missing key {key!r} from trajectories: {tuple(self._traj)}")
        
        return self._traj[key]

    def __contains__(self, obj):
        '''
        Valid input type:
            'label' (checked in unnormalized data); ('label1', normalized), where normalized is bool (T if norm, else F);
            np.ndarray of values (checked in unnormalized data); (np.ndarray, normalized), where normalized is bool
            (T if norm, else F) and np.ndarray is np.ndarray of tensor values. Does not support scaled vals
        '''
        return all(trajectory._cache.contains(obj, trajectory.ID)
                   for trajectory in self._traj.values())

    @property
    def trajecatoryIDs(self) -> List[int]:
        return [key for key in self._traj.keys()]

    def grids(self, mode: Literal['full', 'solver'] = 'full') -> Dict[int, np.ndarray]:
        return {key: trajectory.grids(mode) for key, trajectory in self._traj.items()}

    def _grid_state(self) -> list:
        """What :meth:`axis_ranges` reads, per trajectory: its key, its domain, the domain's cached
        grid arrays (held, so a rebuilt grid is another object), boundary widths and evaluation
        stride."""
        state = []
        for key, trajectory in self._traj.items():
            domain = trajectory._domain
            _, grids = domain._grid_cache.get_all(subcache_ID=domain._ID)
            state.append((key, domain, grids, list(domain.boundary_width_per_axis), domain._eval_stride))
        return state

    @staticmethod
    def _same_grid_state(old: list, new: list) -> bool:
        return len(old) == len(new) and all(
            k_old == k_new and d_old is d_new and len(g_old) == len(g_new)
            and all(a is b for a, b in zip(g_old, g_new)) and w_old == w_new and s_old == s_new
            for (k_old, d_old, g_old, w_old, s_old), (k_new, d_new, g_new, w_new, s_new) in zip(old, new))

    def axis_ranges(self) -> Optional[list]:
        """``(min, max)`` of every axis over the trajectories' solver (inner) grids; None with no
        trajectory, or when one has no solver grid (a row-budget lattice). Memoised on
        :meth:`_grid_state` -- the system-redundancy test asks on every fit -- and dropped by
        :meth:`reset` and :meth:`addTrajectory`."""
        try:
            state = self._grid_state()
        except Exception:
            return None
        memo = getattr(self, '_axis_ranges_memo', None)
        if memo is not None and self._same_grid_state(memo[0], state):
            return None if memo[1] is None else list(memo[1])
        try:
            grids = self.grids(mode='solver')
        except Exception:
            grids = {}
        ranges = None
        for axes in grids.values():
            current = [(float(np.min(axis)), float(np.max(axis))) for axis in axes]
            ranges = current if ranges is None else [(min(lo, c[0]), max(hi, c[1]))
                                                     for (lo, hi), c in zip(ranges, current)]
        self._axis_ranges_memo = (state, ranges)
        return None if ranges is None else list(ranges)

    @property
    def grid_keys(self) -> list:
        traj_ID = self.trajecatoryIDs[0]
        domain = self._traj[traj_ID]._domain
        return domain._grid_cache.getKeys(subcache_ID=domain.ID)

    @property
    def ndim(self) -> int:
        traj_ID = self.trajecatoryIDs[0]
        return len(self._traj[traj_ID]._domain.initial_shape)

    def raw_fields(self, key: int) -> Dict[str, np.ndarray]:
        """Every observed field of trajectory ``key`` on its full grid, raw."""
        trajectory = self._traj[key]
        return {name: trajectory.raw_field(name) for name in trajectory.variable_names}

    def gFunc(self, mode_key: Literal['d', 'f', 'm', 'dmf', 'dm']) -> Dict[int, np.ndarray]:
        if mode_key in ('dm', 'dmf'):
            self._require_pointwise_rows(f'gFunc({mode_key!r})')
        return {key: trajectory.gFuncs(mode_key) for key, trajectory in self._traj.items()}

    def get(self, label, normalized=False, saved_as=None, deriv_code = None, sample_key: int = None, ) -> Dict[int, np.ndarray]:
        '''
        Method, mirroring eponymous method of the cache, aimed on calling the method for all samples.
        '''
        # for trajectory in self._traj.values():
        #     print(label, trajectory.get(label, normalized, saved_as, deriv_code).shape)
        if sample_key is None:
            return {key : trajectory.get(label, normalized, saved_as, deriv_code) for key, trajectory in self._traj.items()}
        else:
            return {sample_key: self._traj[sample_key].get(label, normalized, saved_as, deriv_code)}
    
    def getSingleTrajectory(self, label, traj_key, normalized=False, saved_as=None, deriv_code = None) -> Dict[int, np.ndarray]:
        '''
        Method, mirroring eponymous method of the cache, aimed on calling the method for all samples.
        '''
        return self._traj[traj_key].get(label, normalized, saved_as, deriv_code)


    def add(self, label, tensors: Dict[int, np.ndarray], normalized: bool = False,
            deriv_code = None, indication: bool = False) -> bool:
        success_flag: bool = True

        for key in self._traj.keys():
            if key not in tensors:
                raise RuntimeError(f'Missing tensor for sample {key} from tensor dict argument.')
            sf_new = self._traj[key].add(label, tensors[key], normalized = normalized, 
                                         deriv_code = deriv_code, indication = indication)
            success_flag = (success_flag and sf_new)

        return success_flag
    
