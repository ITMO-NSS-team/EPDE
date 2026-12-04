#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import inspect
from copy import deepcopy
from typing import Callable, Union, Dict, Tuple, Any, Hashable

from functools import wraps
from epde.interface.search_config import active_config

from epde.structure.main_structures import Term, Equation, SoEq
from epde.structure.encoding import Gene, Chromosome
from epde.optimizers.moeadd.moeadd import ParetoLevels

OPERATOR_LEVELS = ('custom level', 'term level', 'gene level', 'chromosome level',
                   'population level')

OPERATOR_LEVELS_SUPPORTED_TYPES = {'custom level': None, 'term level': Term, 'gene level': Gene,
                                   'chromosome level': Chromosome, 'population level': ParetoLevels}

def checkDicts(*args, suppressed=False) -> None:
    if suppressed:
        return
    for arg in args:
        assert all(isinstance(value, (np.ndarray, np.number, float, int, list)) for value in arg.values()), (
            'Per-trajectory values must be numeric arrays, lists, or scalars')
    assert all(arg.keys() == args[0].keys() for arg in args[1:]), 'Mismatching trajectory IDs'


def add_base_param_to_operator(operator, target_dict, *, operator_defaults=None):
    """Install this operator's resolved parameters, giving direct builder overrides precedence."""
    if operator_defaults is None:
        operator_defaults = active_config().evolution.operators
    if operator.key not in operator_defaults:
        raise KeyError(f'No operator defaults configured for {operator.key!r}')
    for name, value in operator_defaults[operator.key].items():
        operator.params[name] = deepcopy(target_dict.get(name, value))


def dictZerosLike(ref: Union[Dict[Hashable, np.ndarray], np.ndarray], dim: int = 0) \
        -> Union[Dict[Hashable, np.ndarray], np.ndarray]:
    if isinstance(ref, np.ndarray):
        return np.zeros(ref.shape[dim])
    else:
        # Zeros shaped like each sample's ``dim`` axis -- NOT the shape
        # itself (the pre-multisample single-array branch above returns an
        # array, and every caller, e.g. Discrepancy._compute_l2's
        # all-features-zeroed fallback, adds/subtracts the result).
        return {key: np.zeros(value.shape[dim]) for key, value in ref.items()}

def dictApplyUFunc(func: Union[np.ufunc, Callable], *args: Tuple[Union[np.ndarray, Dict[Hashable, np.ndarray], Any]],
                   suppressed: bool = False) -> Dict[Hashable, np.ndarray]:
    if all([isinstance(x, dict) for x in args]): # and isinstance(y, dict)
        checkDicts(*args, suppressed=suppressed)

    dict_idxs = [elem_idx for elem_idx, elem in enumerate(args) if isinstance(elem, dict)]
    if len(dict_idxs) == 0:
        return func(*args)
    else:
        new_args = []
        for elem in args:
            if isinstance(elem, dict):
                new_args.append(elem)
            else:
                new_args.append({key: elem for key in args[dict_idxs[0]].keys()})
        
        results = dict()
        for key in args[dict_idxs[0]].keys():
            results[key] = func(*[array[key] for array in new_args])
        
        return results

def dictDot(x: Union[Dict[Hashable, np.ndarray], np.ndarray], y: Union[Dict[Hashable, np.ndarray], np.ndarray],
            suppressed: bool = False) -> Dict[Hashable, np.ndarray]:
    if not (isinstance(x, (dict, np.ndarray)) or isinstance(y, (dict, np.ndarray))):
        raise TypeError(f'dictDot requires individual or dicts of numpy ndarrays as arguments, instead got {type(x)} and {type(y)}.')
    
    if isinstance(x, dict) and isinstance(y, dict):
        checkDicts(x, y, suppressed=suppressed)

    if isinstance(x, np.ndarray):
        if isinstance(y, np.ndarray):
            return {-1: np.dot(x, y)}
        else:
            assert isinstance(y, dict), 'Inputs in dictDot must be of type Dict[Hashable, np.ndarray], or np.ndarray'
            x = {key: x for key in y.keys()}
    
    if isinstance(y, np.ndarray):
        y = {key: y for key in x.keys()}

    results: Dict[Hashable, np.ndarray] = dict()
    for key in x.keys():
        results[key] = np.dot(x[key], y[key])

    return results

def dictFullLike(ref: Union[Dict[Hashable, np.ndarray], np.ndarray], val) -> Union[Dict[Hashable, np.ndarray], np.ndarray]:
    if isinstance(ref, np.ndarray):
        return np.full_like(ref, val)
    else:
        return {key: np.full_like(value, val) for key, value in ref.items()}
    
def dictAdd(x: Union[Dict[Hashable, np.ndarray], np.ndarray, Any], y: Union[Dict[Hashable, np.ndarray], np.ndarray, Any],
            suppressed: bool = False) -> Dict[Hashable, np.ndarray]:
    # if suppressed:
    #     if 
    if isinstance(x, dict) and isinstance(y, dict):
        checkDicts(x, y, suppressed=suppressed)

    if isinstance(x, (np.ndarray, float, int)):
        if isinstance(y, (np.ndarray, float, int)):
            return {-1: x + y}
        else:
            assert isinstance(y, dict), 'Inputs in dictDot must be of type Dict[Hashable, np.ndarray], or np.ndarray'
            x = {key: x for key in y.keys()}

    if isinstance(y, (np.ndarray, float, int)):
        y = {key: y for key in x.keys()}

    
    results: Dict[Hashable, np.ndarray] = dict()
    for key in x:
        results[key] = x[key] + y[key]

    return results

def dictSubtr(x: Union[Dict[Hashable, np.ndarray], np.ndarray, Any], y: Union[Dict[Hashable, np.ndarray], np.ndarray, Any],
              suppressed: bool = False) -> Dict[Hashable, np.ndarray]:
    if isinstance(x, dict) and isinstance(y, dict):
        checkDicts(x, y, suppressed=suppressed)

    if isinstance(x, (np.ndarray, float, int)):
        if isinstance(y, (np.ndarray, float, int)):
            return {-1: x - y}
        else:
            assert isinstance(y, dict), 'Inputs in dictDot must be of type Dict[Hashable, np.ndarray], or np.ndarray'
            x = {key: x for key in y.keys()}

    if isinstance(y, (np.ndarray, float, int)):
        y = {key: y for key in x.keys()}

    results: Dict[Hashable, np.ndarray] = dict()
    for key in x.keys():
        results[key] = x[key] - y[key]

    return results

class CompoundOperator():
    '''
    Universal class for operator of an arbitrary purpose

    Attributes:
        suboperators (`dict`): dictionary with name of suboperators and its argumetns
        params (`dict`): dictionary with names and values of parameters for the operator
        param_keys (`list`): names of parameters of the operator
        level_index (`tuple`): abstraction level, to indicate which classes of objects the operator is applied to
        operator_tags (`set`): log about operator
    '''

    def __init__(self, param_keys: list = []):
        self.param_keys = param_keys
        self._params = {}
        self._suboperators = {}

        self.use_default_tags()

    @property
    def params(self):
        return self._params

    @params.setter
    def params(self, param_dict: dict):
        if set(self.param_keys) != set(param_dict.keys()):
            print('self.param_keys:', set(self.param_keys),
                  ' param_dict.keys():', set(param_dict.keys()))
            raise KeyError('Wrong keys of param dict')
        self._params = param_dict

    @property
    def suboperators(self):
        return self._suboperators

    def set_suboperators(self, operators: dict, probas: dict = {}):
        """
        Setting suboperators

        Args:
            operators (`dict`): dictionary with names and methods for evoluation of operators
            probas (`dict`): dictionary with names of operators and them probability of execution

        Returns:
            None
        """
        if not all([isinstance(key, str) and (isinstance(value, (list, tuple, dict)) or
                                              issubclass(type(value), CompoundOperator))
                    for key, value in operators.items()]):
            print('set_suboperators: ', [(key, isinstance(key, str),
                                         value, (isinstance(value, (list, tuple, dict)) or 
                                                 issubclass(type(value), CompoundOperator)))
                                         for key, value in operators.items()])
            raise TypeError('The suboperators of an evolutionary operator must be declared in format key : value, where key is str and value - CompoundOperator, list, tuple or dict')
        self._suboperators = SuboperatorContainer(suboperators = operators, probas = probas) 

    def get_suboperator_args(self, personal=False):
        """
        Get arguments of the operator and its suboperators

        Args:
            personal (`boolean`): if True - gives unique arguments, default - True

        Returns:
            args (`list`): arguments of the operator and its suboperators.
        """
        args = self.arguments
        if not personal:
            for operator in self.suboperators:
                args = args.union(operator.get_suboperator_args())

        technical_args = ['arguments', 'objective', 'obj', 'self']
        for arg in technical_args:
            if arg in args:
                args.remove(arg)

        return args

    def _check_objective_type(method):
        @wraps
        def wrapper(self, *args, **kwargs):
            objective = args[0]
            try:
                level_descr = [
                    tag for tag in self.operator_tags if 'level' in tag][0]
            except IndexError:
                level_descr = 'custom level'
            if level_descr == 'custom level':
                result = method(self, *args, **kwargs)
            else:
                processing_type = OPERATOR_LEVELS_SUPPORTED_TYPES[level_descr]
                # TODO: переписать выбор типа и тэги под кастомные объекты
                if isinstance(objective, self.operator_tags[processing_type]):
                    result = method(self, *args, **kwargs)
                else:
                    raise TypeError(
                        f'Incorrect input type of the EA operator objective: {type(objective)} does not match {processing_type}')
                return result
        return wrapper

    def parse_suboperator_args(self, arguments: dict):
        """
        Getting args of suboperators in the from of a dictionary

        Args:
            arguments (`dict`): dictionary with names of operator's arguments and its values 

        Returns:
            `dict` with all parameters in one pile
            `dict` with parameters separated by each operator
        """
        def parse_args(keys, args):
            return {key: args[key] for key in keys}

        operators_args = {}
        for key in self.suboperators.keys():
            operators_args[key] = parse_args(
                self.suboperators[key].get_suboperator_args(), arguments)

        return parse_args(self.get_suboperator_args(True), arguments), operators_args

    @_check_objective_type
    def apply(self, objective, arguments: dict):
        self_args, subop_args = self.parse_suboperator_args(
            arguments=arguments)
        raise NotImplementedError('Trying to apply abstract superclass of the operator.')

    @property
    def level_index(self):
        try:
            return [(idx, level) for idx, level in enumerate(OPERATOR_LEVELS)
                    if level in self.operator_tags][0]
        except IndexError:
            return (0, 'custom level')

    def use_default_tags(self):
        self._tags = set()

    @property
    def operator_tags(self):
        return self._tags

    @property
    def arguments(self):
        return set()


class SuboperatorContainer():
    def __init__(self, suboperators: dict = {}, probas: dict = {}):
        '''
        Object, implemented to contain the suboperators of a CompoundOperator object. 
        Main purpose: support of uneven probabilities of similar suboperator application.
        '''
        self.suboperators = suboperators
        self.probas = {}

        for label, oper in suboperators.items():
            if isinstance(oper, CompoundOperator):
                operator_probability = 1
            elif isinstance(oper, (list, tuple, np.ndarray)) and label not in probas.keys():
                operator_probability = np.full(
                    fill_value=1./len(oper), shape=len(oper))
            elif isinstance(oper, (list, tuple, np.ndarray)) and label in probas.keys():
                if len(oper) != len(probas[label]):
                    raise ValueError(
                        f'Number of passed suboperators for {label} does not match defined probabilities.')
                operator_probability = probas[label]
            self.probas[label] = operator_probability

    def __getitem__(self, item):
        if isinstance(self.suboperators[item], CompoundOperator):
            return self.suboperators[item]
        elif isinstance(self.suboperators[item], (list, tuple, np.ndarray)):
            return np.random.choice(a=self.suboperators[item], p=self.probas[item])

    def keys(self):
        return self.suboperators.keys()

    def __iter__(self):
        return SuboperatorContainerIterator(self)


class SuboperatorContainerIterator(object):
    def __init__(self, container):
        self._suboperators = []
        for val in container.suboperators.values():
            self._suboperators.append(val) if isinstance(
                val, CompoundOperator) else self._suboperators.extend(val)
        self._idx = 0

    def __next__(self):
        if self._idx < len(self._suboperators):
            res = self._suboperators[self._idx]
            self._idx += 1
            return res
        else:
            raise StopIteration
