'''
The cache object is introduced to reduce memory usage by storing the values of terms/factors of the discovered equations.

Functions:
    upload_simple_tokens: uploads the basic factor into the cache with its value in ndimensional numpy.array
    download_variable: download a variable from the disc by its and its derivatives file names, select axis for time (for normalization purposes) & cut values near area boundary

Objects:
    Cache: see object description (tbd)

The recommended way to declare the cache object isto declare it as a global variable:
    >>> import src.globals as global_var
    >>> global_var.cache.memoryUsageProperties(obj_test_case=XX, mem_for_cache_frac = 25) #  XX - np.ndarray from np.meshgrid, mem_for_cache_frac - max part of memory to be used for cache, %
    >>> print(global_var.cache.consumed_memory)

'''

# !/usr/bin/env python3
# -*- coding: utf-8 -*-

from warnings import warn
import numpy as np
import random
import psutil

from typing import Union, Callable, List, Literal, Tuple

import torch
from collections import OrderedDict
try:
    from collections.abc import Iterable
except ImportError:
    from collections import Iterable


class Cache(object):
    """Class for keeping values of terms/factors of equations.

    Args:
        max_allowed_tensors (`int`): limitation on the number of allowed tensors to load into the cache.
        memory_default (`dict`): key - name of tensor (tuple - (name_of_term, params)), value - derivative. Objects without changes after evolutional step
        memory_normalized (`dict`): key - name of tensor (tuple - (name_of_term, params)), value - derivative. Objects with normalize
    """
    def __init__(self, device: Literal['cpu', 'cuda'] = 'cpu', backend: Literal['torch', 'numpy'] = 'numpy'):
        if device == 'cuda' and backend == 'numpy':
            raise NotImplementedError('Numpy operations for graphics cards is not implemented.')
            # TODO: implement cupy versions of conventional numpy operations

        self._device = device
        self._backend = backend

        self.max_allowed_tensors = None

        self.initMemory()

    def initMemory(self) -> None:
        self.memory_default    = dict() # In this dict, keys should be IDs of domains, arguments - matching types of tensors/arrays
        self.memory_normalized = dict() #
        # self.memory_anns       = dict() # Maybe, initialize storage for trained NNs
        # Elements of this list must be tuples with the first element - deriv
        # code ([var, term]) like ([1], [0]) for dy/dt in LV, and the second -
        # cache label in standard form ('dy/dx1', (1.0,)). Emptied with the
        # memory: the codes name tensors, and kept they only piled up again on
        # every rebuild.
        self._deriv_codes = []
        # Derivative codes are local to each subcache. Keep the flat list for compatibility.
        self._deriv_codes_by_subcache = {}
        # subcache ID -> the object (a Trajectory) whose build filled it. A
        # subcache is not proof of ownership: every trajectory build also
        # copies its variables into subcache 0.
        self._owners = {}

    def drop_subcache(self, subcache_ID) -> None:
        """Forget every tensor of one subcache (a trajectory's, or a domain's grids) and its owner."""
        self.memory_default.pop(subcache_ID, None)
        self.memory_normalized.pop(subcache_ID, None)
        getattr(self, '_owners', {}).pop(subcache_ID, None)
        codes = getattr(self, '_deriv_codes_by_subcache', None)
        if codes is not None:
            codes.pop(subcache_ID, None)
            remaining = [record for records in codes.values() for record in records]
            self._deriv_codes = [record for record in self._deriv_codes if record in remaining]

    def claim_subcache(self, subcache_ID, owner) -> None:
        self._owners[subcache_ID] = owner

    def subcache_owner(self, subcache_ID):
        return getattr(self, '_owners', {}).get(subcache_ID)

    def _subcache(self, subcache_ID):
        """``None`` names the None subcache when one exists -- a trajectory made
        without a cache id keeps its tensors there -- and otherwise the first
        registered one. Taking the first unconditionally only worked while the
        None subcache happened to be first, which a rebuild changes."""
        if subcache_ID is None and None not in self.memory_default:
            return next(iter(self.memory_default.keys()))
        return subcache_ID

    # ---------------------- Commented due to the method's logic being transfered to the Domain class ----------------------
    #
    # def set_boundaries(self, boundary_width: Union[int, list, tuple]):
    #     """
    #     Setting the number of unaccounted elements at the edges
    #     """
    #     assert '0' in self.memory_default['numpy'].keys(), 'Boundaries should be specified for grid cache.'
    #     shape = self.get('0').shape
    #     self.initial_shape = shape
    #     if isinstance(boundary_width, int):
    #         if any([elem <= 2*boundary_width for elem in shape]):
    #             raise IndexError(f'Mismatching shapes: boundary of {boundary_width} does not fit data of shape {shape}')
    #     elif isinstance(boundary_width, (list, tuple)):
    #         if any([elem <= 2*boundary_width[idx] for idx, elem in enumerate(shape)]):
    #             raise IndexError(f'Mismatching shapes: boundary of {boundary_width} does not fit data of shape {shape}')                
    #     else:
    #         raise TypeError(f'Incorrect type of boundaries: {type(boundary_width)}, instead of expected int or list/tuple')

    #     self.boundary_width = boundary_width
    #     if isinstance(boundary_width, int):
    #         self.inner_shape = np.array(self.get('0').shape) - 2 * boundary_width
    #     elif isinstance(boundary_width, (list, tuple)):
    #         self.inner_shape = np.array(self.get('0').shape) - np.multiply(np.array(boundary_width), 2)

    @staticmethod
    def getMemLen(mem_dict: dict) -> int: # self
        try:
            return sum([len(elem) for elem in mem_dict.values()])
        except:
            return 0

    def attrsFromDict(self, attributes, except_attrs: dict = {}) -> None:
        except_attrs['obj_type'] = None
        self.__dict__ = {key : item for key, item in attributes.items()
                         if key not in except_attrs.keys}
        for key, elem in except_attrs.items():
            if elem is not None:
                self.__dict__[key] = elem

    def memoryUsageProperties(self, obj_test_case=None, mem_for_cache_frac=None, mem_for_cache_abs=None):
        """
        Method for setting of memory using in algorithm's process

        Args:
            obj_test_case (`ndarray`): referntial tensor to evaluate memory consuption by tensors equation search
            mem_for_cache_frac (`int`): memory available for cache (in fraction of RAM). The default - None.
            mem_for_cache_abs (`int`): memory available for cache (in byte). The default - None.
        
        Returns:
            None
        """
        assert not (mem_for_cache_frac is None and mem_for_cache_abs is None), 'Avalable memory space not defined'
        assert obj_test_case is not None or self.getMemLen(self.memory_default) > 0, \
             'Method needs sample of stored matrix  to evaluate memory allocation'
        vm = psutil.virtual_memory()
        if mem_for_cache_abs is None:
            if mem_for_cache_frac < 0:
                raise ValueError(f'mem_for_cache_frac must be non-negative, got {mem_for_cache_frac}')
            requested_mem = mem_for_cache_frac / 100. * vm.total  # Allocated memory for tensor storage, bytes
        else:
            if mem_for_cache_abs < 0:
                raise ValueError(f'mem_for_cache_abs must be non-negative, got {mem_for_cache_abs}')
            requested_mem = float(mem_for_cache_abs)

        if requested_mem >= vm.available:
            safe_budget = 0.5 * vm.available if vm.available > 0 else 0.0
            from epde.globals import EPDEUsageWarning
            warn(
                f'Requested cache memory ({requested_mem / (1024 ** 2):.1f} MiB) meets or exceeds '
                f'available RAM ({vm.available / (1024 ** 2):.1f} MiB); clamping cache budget to '
                f'{safe_budget / (1024 ** 2):.1f} MiB.',
                EPDEUsageWarning,
                stacklevel=2,
            )
            self.available_mem = safe_budget
        else:
            self.available_mem = requested_mem

        if self.getMemLen(self.memory_default) == 0:
            assert obj_test_case is not None
            sample_nbytes = max(1, int(obj_test_case.nbytes))
            self.max_allowed_tensors = int(np.floor(self.available_mem / sample_nbytes) / 2)
        else:
            sample_tensor = next(
                tensor for subcache in self.memory_default.values() for tensor in subcache.values()
            )
            sample_nbytes = max(1, int(sample_tensor.nbytes))
            self.max_allowed_tensors = int(np.floor(self.available_mem / sample_nbytes))

        eps = 1e-7
        if np.abs(self.available_mem) < eps:
            print('The memory can not containg any tensor even if it is entirely free (This message can not appear)')

    def clear(self, full=False) -> None:
        raise NotImplementedError('Depricated method! Cache is not expected to be cleared.')

    def add(self, label, tensor, subcache_ID: int = 0, normalized: bool = False,
            deriv_code = None, indication: bool = False) -> bool:
        '''
        Method for addition of a new tensor into the cache.
        Returns True if there was enough memory and the tensor was save, and False otherwise.
        '''
        if subcache_ID not in self.memory_default.keys():
            self.memory_default[subcache_ID] = {}
        if subcache_ID not in self.memory_normalized.keys():
            self.memory_normalized[subcache_ID] = {}

        if deriv_code is not None:
            record = (deriv_code, label)
            if record not in self._deriv_codes:
                self._deriv_codes.append(record)
            records = self._deriv_codes_by_subcache.setdefault(subcache_ID, [])
            if record not in records:
                records.append(record)
        
        if normalized:
            if self.max_allowed_tensors is None:
                self.memoryUsageProperties(obj_test_case=tensor, mem_for_cache_frac=5)
            if ((self.getMemLen(self.memory_normalized) + # ADD FUNCTION TO RETURN TOTAL LEN OF THE SPECIFIC MEMORY
                 self.getMemLen(self.memory_default)) < self.max_allowed_tensors and
                label not in self.memory_normalized[subcache_ID].keys()):
                self.memory_normalized[subcache_ID][label] = tensor
                if indication:
                    print('Enough space for saved normalized term ', label, tensor.nbytes)
                return True
            elif label in self.memory_normalized[subcache_ID].keys():
                if indication:
                    print('The term already present in normalized cache, no addition required', label, tensor.nbytes)
                return True
            else:
                if indication:
                    print('Not enough space for term ', label, tensor.nbytes, 'Can save only', self.max_allowed_tensors, 
                          'tensors. While already uploaded ', self.getMemLen(self.memory_normalized) + self.getMemLen(self.memory_default))
                return False
        else:
            if self.max_allowed_tensors is None:
                self.memoryUsageProperties(obj_test_case=tensor, mem_for_cache_frac=5)
            if ((self.getMemLen(self.memory_normalized) +
                 self.getMemLen(self.memory_default)) < self.max_allowed_tensors and
                label not in self.memory_default[subcache_ID].keys()):
                self.memory_default[subcache_ID][label] = tensor
                if indication:
                    print('Enough space for saved unnormalized term ', label, tensor.nbytes)
                return True
            elif label in self.memory_default[subcache_ID].keys():
                if indication:
                    print('The term already present in unnormalized cache, no addition required', label, tensor.nbytes)
                return True
            else:
                if indication:
                    print('Not enough space for term ', label, tensor.nbytes)
                return False

    def deleteEntry(self, entry_label):
        print(f'Deleting {entry_label} from all memory dicts in cache.')
        if not all(entry_label in memdict.keys() for memdict in self.memory_default.values()):
            raise ValueError('deleted element already not in memory')
        
        for memkey in self.memory_default.keys():
            del self.memory_default[memkey][entry_label]

            try:
                del self.memory_normalized[memkey][entry_label]
            except KeyError:
                pass    

    def get(self, label: tuple = None, subcache_ID: int = None, normalized: bool = False, deriv_code = None) -> np.ndarray:
        subcache_ID = self._subcache(subcache_ID)

        if deriv_code is not None: # Condition not verified in rework due to looking plausible
            assert label is None, 'Get method got both deriv_code and explicit label'
            codes = getattr(self, '_deriv_codes_by_subcache', None)
            records = self._deriv_codes if codes is None else codes.get(subcache_ID, [])
            labels = [entry_label for code, entry_label in records if code == deriv_code]
            if not labels:
                raise KeyError(f'No derivative code {deriv_code!r} in subcache {subcache_ID!r}.')
            label = labels[0]

        if label is None:
            # print(f'[subcache_ID]: {subcache_ID}, keys: {self.memory_default.keys()}')
            # print(f'cache.get: self.memory_default.values() {self.memory_default[subcache_ID].values()}')
            # print(f'selection from: {list(self.memory_default[subcache_ID].values())}')
            temp1 = random.choice(list(self.memory_default[subcache_ID].values())) # list(iter())
            # print(f'temp1.shape is: {temp1.shape}')
            return temp1 # np.random.choice(list(next(())))
        
        if normalized:
            return self.memory_normalized[subcache_ID][label]              
        else:
            return self.memory_default[subcache_ID][label]

    def get_all(self, normalized: bool = False, subcache_ID: int = None):
        subcache_ID = self._subcache(subcache_ID)

        if normalized:
            processed_mem = self.memory_normalized[subcache_ID]
        else:
            processed_mem = self.memory_default[subcache_ID]

        keys = []
        tensors = []
        for key, value in processed_mem.items():
            keys.append(key)
            tensors.append(value)

        return keys, tensors
    
    def getKeys(self, subcache_ID: int = None) -> list:    # List[Tuple[int, list]]:
        # ``subcache_ID`` was read without being declared -- an
        # ``UnboundLocalError`` on every call. Mirrors ``get_all``'s
        # signature: None means the None subcache, else "the first registered subcache".
        subcache_ID = self._subcache(subcache_ID)

        return list(self.memory_default[subcache_ID].keys())

    def contains(self, obj, subcache_ID) -> bool:
        """Check membership in a single subcache. None is a valid key."""
        return self._contains(obj, (subcache_ID,))

    def __contains__(self, obj):
        return self._contains(obj, self.memory_default)

    def _contains(self, obj, subcache_IDs):
        '''
        Valid input type:
            'label' (checked in unnormalized data); ('label1', normalized), where normalized is bool (T if norm, else F);
            np.ndarray of values (checked in unnormalized data); (np.ndarray, normalized), where normalized is bool
            (T if norm, else F) and np.ndarray is np.ndarray of tensor values. Does not support scaled vals
        
        Method returns True if only the required entry is present in every subcache.
        '''
        memory_default = [self.memory_default.get(key, {}) for key in subcache_IDs]
        memory_normalized = [self.memory_normalized.get(key, {}) for key in subcache_IDs]

        if isinstance(obj, (tuple, list)) and isinstance(obj[0], str):
            return all([obj in memdict.keys() for memdict in memory_default])

        elif isinstance(obj, (tuple, list)) and isinstance(obj[0], (tuple, frozenset)) and isinstance(obj[1], bool):
            if obj[1]:
                return all([obj[0] in memdict.keys() for memdict in memory_normalized])
            else:
                return all([obj[0] in memdict.keys() for memdict in memory_default])

        elif isinstance(obj, np.ndarray):
            try:
                return all([any([np.isclose(obj, entry_values) for entry_values in memdict.values()])
                            for memdict in memory_default])
            except:
                return False

        elif type(obj) == torch.Tensor:
            raise NotImplementedError('Depricated support of torch tensors.')

        elif isinstance(obj, (tuple, list)) and isinstance(obj[0], np.ndarray) and isinstance(obj[1], bool):
            try:
                if obj[1]:
                    return all([any([np.isclose(obj[0], entry_values) for entry_values in memdict.values()]) 
                                for memdict in memory_normalized])
                else:
                    return all([any([np.isclose(obj[0], entry_values) for entry_values in memdict.values()]) 
                                for memdict in memory_default])
            except:
                return False
            
        elif isinstance(obj, (tuple, list)) and isinstance(obj[0], torch.Tensor) and isinstance(obj[1], bool):
            raise NotImplementedError('Depricated support of torch tensors.')
    
        else:
            raise NotImplementedError('Invalid format of function input to check, if the object is in cache')

    def prune_tensors(self, pruner, subcache_ID: Union[int, List[int]] = None, mem_to_process: List[str] = ['default', 'normalized']):
        if subcache_ID is None:
            subcache_ID = list(self.memory_default.keys())
        elif isinstance(subcache_ID, int):
            subcache_ID = [subcache_ID,]
        elif not isinstance(subcache_ID, list):
            raise TypeError(f"subcache_ID argument of Cache.prune_tensors must be None, an int or a list of ints. Instead got: {type(subcache_ID)}")

        for sc_ID in subcache_ID:
            if 'default' in mem_to_process:
                for array_key in self.memory_default[sc_ID].keys():
                    try:
                        self.memory_default[sc_ID][array_key] = pruner.prune(self.memory_default[sc_ID][array_key])
                    except (NameError, KeyError) as e:
                        pass
            
            if 'normalized' in mem_to_process:
                for array_key in self.memory_normalized[sc_ID].keys():
                    try:
                        self.memory_normalized[sc_ID][array_key] = pruner.prune(self.memory_normalized[sc_ID][array_key])
                    except (NameError, KeyError) as e:
                        pass

    @property
    def consumed_memory(self):
        memsize = 0

        for subcache_idx in self.memory_default.keys():
            assert subcache_idx in self.memory_normalized.keys()
            memsize += sum([value.nbytes for value in self.memory_default[subcache_idx].values()])
            memsize += sum([value.nbytes for value in self.memory_normalized[subcache_idx].values()])

        return memsize


def upload_complex_token(label: str, params_values: OrderedDict, evaluator, tensor_cache: Cache, grid_cache: Cache):
    raise DeprecationWarning('Method has been made redundant.')
    try:
        evaluation_function = evaluator.evaluation_functions[label]
    except TypeError:
        evaluation_function = evaluator.evaluation_functions
    _, grids = grid_cache.get_all()
    grid_function = np.vectorize(lambda args: evaluation_function(*args, **params_values))
    indexes_vect = np.empty_like(grids[0], dtype=object)
    for tensor_idx, _ in np.ndenumerate(grids[0]):
        indexes_vect[tensor_idx] = tuple([grid[tensor_idx] for grid in grids])

    label_completed = (label, tuple(params_values.values()))
    tensor_cache.add(label_completed, grid_function(indexes_vect))

def uploadSimpleTokens(labels: List[str], cache: Cache, tensors: Union[np.ndarray, List[np.ndarray]], subcache_ID: int = 0, 
                       deriv_codes: List = None, grid_setting = False):
    """
    Uploads the basic factor into the cache with its value in ndimensional numpy.array

    Args:
        labels: list or 1-d array with string name of coefficients
        cache (`Cache`): keeping values of terms/factors of equations.
        tensors (`numpy.ndarray`): values for coefficients, shape of array: (n, m, ...), where n is number of coefficients
        grid_settings:  optional, boolean argument, default - False

    Returns:
        None
    """
    if deriv_codes is not None and len(deriv_codes) != len(labels):
        print(deriv_codes, labels)
        raise ValueError('Incorrect number of deriv codes passed, expected ')
    
    for idx, label in enumerate(labels):
        if grid_setting:
            label_completed = label
            deriv_code = None
        else:
            label_completed = (label, (1.0,))
            deriv_code = None if deriv_codes is None else deriv_codes[idx]
            
        cache.add(label_completed, tensors[idx], subcache_ID = subcache_ID, deriv_code = deriv_code)
        # cache.add_base_matrix(label_completed) 


def uploadGrids(grids: Union[List[np.ndarray], Tuple[np.ndarray]], cache: Cache, domain_id: int = 0):
    """
    Grids are saved into the base matrices of the cache

    Args:
        grids (`list|tuple|numpy.ndarray`): value of grids
        cache (`Cache`): object where grids wiil be stored
    
    Returns:
        None
    """
    if type(grids) == list or type(grids) == tuple:
        labels = [str(idx) for idx, _ in enumerate(grids)]
        tensors = grids
    elif type(grids) == np.ndarray:
        labels = ['0',]
        tensors = [grids,]

    uploadSimpleTokens(labels=labels, cache=cache, subcache_ID=domain_id, tensors=tensors, grid_setting=True)


def prepareVarTensor(var_tensor, derivs_tensor, time_axis):
    """
    Method for transformation of the input data, the time axis is placed first

    Args:
        var_tensor: numpy.array, 
        derivs_tensor: numpy.ndarray, 
        time_axis:
    Returns:
        result (`numpy.ndarray`): formed data for the algorithm

    """
    initial_shape = var_tensor.shape
    # print('initial_shape', initial_shape, 'derivs_tensor.shape', derivs_tensor.shape)
    var_tensor = np.moveaxis(var_tensor, time_axis, 0)
    result = np.ones((derivs_tensor.shape[-1], ) + tuple([shape for shape in var_tensor.shape]))

    increment = 0
    if derivs_tensor.ndim == 2:
        for i_outer in range(0, derivs_tensor.shape[1]):
            result[i_outer+increment, ...] = np.moveaxis(derivs_tensor[:, i_outer].reshape(initial_shape),
                                                         source=time_axis, destination=0)
    else:
        for i_outer in range(0, derivs_tensor.shape[-1]):
            assert derivs_tensor.ndim == var_tensor.ndim + 1, 'The shape of tensor of derivatives does not correspond '
            result[i_outer+increment, ...] = np.moveaxis(derivs_tensor[..., i_outer],
                                                         source=time_axis, destination=0)
    return result
