#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 31 20:17:30 2023

@author: maslyaev
"""

from typing import Iterable, Callable, Union, List
import warnings

import numpy as np

import epde.globals as global_var
from epde.optimizers.candidate_history import active_history, set_epoch
from epde.optimizers.strategy import Strategy
from epde.optimizers.single_criterion.ea_stop_conds import IterationLimit
from epde.optimizers.single_criterion.supplementary import simple_sorting
from epde.optimizers.single_criterion.population_constr import SystemsPopulationConstructor
from epde.optimizers.builder import OptimizationPatternDirector

class EvolutionaryStrategy(Strategy):
    """
    Evolutionary strategy for the single criterion optimization. Includes method ``iteration`` for a single 
    iteration of the algotirhm & ``run`` for executing a full optimization.

    Attributes:
        _stop_criterion (`IteratorLimit`): object for stored the condition for stopping the evolutionary algorithm
        run_performed (`bool`): flag about ranning evolutionary strategy
        linked_blocks (`LinkedBlocks`): the sequence (not necessarily chain: divergencies can be present) of blocks with evolutionary operators
    """
    def __init__(self, stop_criterion = IterationLimit, sc_init_kwargs: dict = {'limit' : 50}):
        super().__init__()
        self._stop_criterion = stop_criterion(**sc_init_kwargs)
        self.run_performed = False
    
    def run(self, initial_population: Iterable, EA_kwargs: dict, stop_criterion_params: dict = {}, *, start_epoch=0, epoch_observer=None):
        """
        Running evolutionary strategy for input population

        Args:
            intial_population (`Iterable`): population only after initialized
            EA_kwargs (`dict`): arguments for evolutionary algoritm
            stop_criterion_params (`dict`): parameters for stoping evolutionary

        Returns:
            None
        """
        if start_epoch:
            self._stop_criterion.limit = stop_criterion_params['limit']
        else:
            self._stop_criterion.reset(**stop_criterion_params)
        population = initial_population
        observe = getattr(self._stop_criterion, 'observe', None)
        history = active_history()
        epoch = start_epoch
        if history is not None and not start_epoch:
            set_epoch(0)
        while not self._stop_criterion.check():
            # A fresh run scores its initial pool before the first selection.
            # The selection operator then switches the first traversal to epoch 1.
            if history is not None and epoch:
                set_epoch(epoch + 1)
            epoch += 1
            self.linked_blocks.traversal(population, EA_kwargs)
            population = self.linked_blocks.output
            if observe is not None:
                observe(population)
            if epoch_observer:
                criterion = self._stop_criterion
                stopped = criterion.patience is not None and criterion._still >= criterion.patience
                epoch_observer(criterion.checks, stopped)
        self.run_performed = True

class Population(object):
    """
    Class for keeping population

    Attributes:
        population (`list`): list of individs
        length (`int`): number of individs in population
    """
    def __init__(self, elements: list, sorting_method: Callable = simple_sorting):
        """
        Args:
            elements (`list`): list of individs
            sorting_method (`Callable`): method for sortiing of individs in population
        """
        self.population = elements
        self.length = len(elements)
        self._sorting_method = sorting_method
    
    def manual_reconst(self, attribute:str, value, except_attrs:dict):
        from epde.loader import attrs_from_dict, get_typespec_attrs      
        supported_attrs = ['vals']
        if attribute not in supported_attrs:
            raise ValueError(f'Attribute {attribute} is not supported by manual_reconst method.')
    
    def sort(self):
        '''
        Method, that returns sorted population of the candidates. 
        Does not change anything inside the population.
        '''
        return self._sorting_method(self.population)
    
    def sorted(self):
        '''
        Method to sort the population. Operates in "in-place" mode.
        '''
        self.population = self.sort() 

    def update(self, point):
        """
        Adding new candidate to population
        """
        self.population.append(point)
        
    def delete_point(self, point):
        """
        Deleting specified candidate solution
        """
        self.population = [solution for solution in self.population if solution != point]

    def get_stats(self):
        return np.array([element.obj_fun for element in self.population])

    def __setitem__(self, key, value):
        self.population[key] = value

    def __getitem__(self, key):
        return self.population[key]
        
    def __iter__(self):
        return PopulationIterator(self)
    
    
class PopulationIterator(object):
    def __init__(self, population):
        self._population = population
        self._idx = 0

    def __next__(self):
        if self._idx < len(self._population.population):
            res = self._population.population[self._idx]
            self._idx += 1
            return res
        else:
            raise StopIteration


class SimpleOptimizer(object):
    """
    
    """
    def __init__(self, population_instruct, pop_size, solution_params, sorting_method = simple_sorting,
                 passed_population: Union[Population, List] = None, population_floor: int = None):
        """``population_floor`` (``population_size='auto'``): ``pop_size`` is the ceiling, and once
        that many individuals exist, a slot that finds no new one in the hard attempt limit ends the
        population instead of raising."""
        soluton_creation_attempts_softmax = 10
        soluton_creation_attempts_hardmax = 100

        pop_constructor = SystemsPopulationConstructor(**population_instruct)

        assert type(solution_params) == type(None) or type(solution_params) == dict, 'The solution parameters, passed into population constructor must be in dictionary'
        if (passed_population is None) or isinstance(passed_population, list):
            initial_population = [] if passed_population is None else passed_population

            exhausted = False
            for _ in range(pop_size):
                solution_gen_idx = 0
                while True:
                    if type(solution_params) == type(None): solution_params = {}
                    temp_solution = pop_constructor.create(**solution_params)
                    if not np.any([temp_solution == solution for solution in initial_population]):
                        initial_population.append(temp_solution)
                        print(f'New solution accepted, confirmed {len(initial_population)}/{pop_size} solutions.')
                        break
                    if solution_gen_idx == soluton_creation_attempts_softmax and global_var.verbose.show_warnings:
                        print('solutions tried:', solution_gen_idx)
                        warnings.warn('Too many failed attempts to create unique solutions for multiobjective optimization. Change solution parameters to allow more diversity.')
                    if solution_gen_idx == soluton_creation_attempts_hardmax:
                        if population_floor is not None and len(initial_population) >= population_floor:
                            exhausted = True
                            break
                        raise RuntimeError('Can not place an individual into the population even with many attempts.')
                    solution_gen_idx += 1
                if exhausted:
                    print(f'Population size: {len(initial_population)} distinct individuals (no further '
                          f'one in {soluton_creation_attempts_hardmax} attempts).')
                    break

            self.population = Population(elements = initial_population, sorting_method = sorting_method)

        else:
            if not isinstance(passed_population, Population):
                raise TypeError(f'Incorrect type of the population passed. Expected Population object, instead got \
                                 {type(passed_population)}')
            self.population = passed_population

    def set_strategy(self, strategy_director):
        builder = strategy_director.builder
        builder.assemble(True)
        self.strategy = builder.processer
        
    def optimize(self, EA_kwargs: dict = {},  epochs: int = None, patience: int = None, *, start_epoch=0, epoch_observer=None):
        """``patience`` (``early_stopping_patience``): also stop once the best individual's
        structure is unchanged for that many iterations."""
        scp = {'limit' : epochs} if epochs is not None else {'limit' : 50}
        scp['patience'] = patience
        if not start_epoch:
            global_var.reset_hist()
        
        continuation = dict(start_epoch=start_epoch, epoch_observer=epoch_observer) if epoch_observer else {}
        self.strategy.run(initial_population=self.population, EA_kwargs=EA_kwargs,
                          stop_criterion_params=scp, **continuation)
