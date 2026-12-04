#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multiobjective crossover operators (MOEA/D-D pipeline).

Ownership contract: ``ParetoLevelsCrossover.apply`` deepcopies both
parents once per pair before any variation. Every operator below it in
the hierarchy (``ChromosomeCrossover`` -> ``EquationCrossover`` ->
``TermParamCrossover`` / ``TermCrossover``) therefore owns its inputs
and is free to mutate them in place -- no further defensive copies are
made on the hot path.

Created on Wed Jun  2 15:43:19 2021

@author: mike_ubuntu
"""
from ast import operator
from operator import eq
import numpy as np
from copy import deepcopy

from functools import partial

from epde.structure.structure_template import check_uniqueness
from epde.optimizers.moeadd.moeadd import ParetoLevels

from epde.decorators import HistoryExtender

from epde.operators.utils.template import CompoundOperator, add_base_param_to_operator
from epde.operators.multiobjective.moeadd_specific import get_basic_populator_updater
from epde.operators.multiobjective.mutations import get_basic_mutation

from epde import _loop_stats
from epde.interface.search_config import active_config, plain_kept_terms_cap

#: Draws of a plain-mode offspring's unique terms before the length-preserving exchange is used.
MAX_SPLIT_DRAWS = 10


def _split_unique_terms(unique1, unique2, shared: int):
    """``system_rps_mode='plain'``: each offspring takes each unique term of the parents (``unique1`` +
    ``unique2``) with probability 1/2, independently of the other offspring, so an offspring can shrink
    to the terms its parents share -- the truth two parents carry with different extra terms -- or take
    both parents' extras. An offspring keeps ``shared`` terms plus its draw, between 2 and the plain cap
    plus its target; a draw outside that is redrawn up to ``MAX_SPLIT_DRAWS`` times. Returns the two
    offsprings' unique terms, or None (no unique term, or no admissible draw): the length-preserving
    exchange then runs."""
    pool = list(unique1) + list(unique2)
    if not pool:
        return None
    space = active_config().search_space
    most = plain_kept_terms_cap(space.equation_terms_max_number) + 1
    drawn = []
    for _ in range(2):
        for _ in range(MAX_SPLIT_DRAWS):
            take = np.random.random(len(pool)) < 0.5
            if 2 <= shared + int(take.sum()) <= most:
                drawn.append([term for term, taken in zip(pool, take) if taken])
                break
        else:
            _loop_stats.record('EquationCrossover.plain_split.FALLBACK', 1, 1)
            return None
    _loop_stats.record('EquationCrossover.plain_split', 1, 1)
    return drawn[0], drawn[1]


class ParetoLevelsCrossover(CompoundOperator):
    """
    Population-level crossover driver for the MOEA/DD loop.

    Builds the mating pool from each solution's ``crossover_times()``
    counter (incremented by selection), shuffles and pairs it, deepcopies
    every pair (establishing the ownership contract for the hierarchy
    below), runs the ``chromosome_crossover`` suboperator on each pair and
    stores the offspring in ``objective.unplaced_candidates`` for
    ``OffspringUpdater`` to consume.

    Noteable attributes:
    -----------
    suboperators : dict
        Single entry ``'chromosome_crossover'`` (ChromosomeCrossover),
        which per equation gene either swaps the gene wholesale between
        the offspring or recombines it via EquationCrossover.
    """
    key = 'ParetoLevelsCrossover'

    @_loop_stats.timed('ParetoLevelsCrossover.apply')
    def apply(self, objective : ParetoLevels, arguments : dict):
        """
        Method to obtain a new population by selection of parent individuals (equations) and performing a crossover between them to get the offsprings.
        
        Attributes:
        -----------
        population : list of Equation objects
            the population, to that the operator is applied;
            
        Returns:
        -----------
        population : list of Equation objects
            the new population, containing both parents and offsprings;
        
        """
        self_args, subop_args = self.parse_suboperator_args(arguments = arguments)

        # evolution.niching='per_variable': the selection planned the pairs and
        # each makes an assembled child (epde.optimizers.nsga.per_variable).
        plan = getattr(objective, 'pv_plan', None)
        if plan is not None:
            coins = objective.pv_coins
            duplicates = getattr(objective, 'pv_duplicates', None)
            objective.pv_plan = objective.pv_coins = objective.pv_duplicates = None
            if plan:
                from epde.optimizers.nsga.per_variable import crossover
                crossover(self, objective, plan, coins, subop_args, duplicates)
                return objective

        crossover_pool = []
        for solution in objective.population:
            crossover_pool.extend([solution,] * solution.crossover_times())
            solution.reset_counter()

        if len(crossover_pool) == 0:
            raise ValueError('crossover pool not created, probably solution.crossover_selected_times error')
        # evolution.complementary_mating_prob: the selection may have forced
        # one pair of complementary mates; it is paired first and the rest of
        # the pool is shuffled as usual. Without it this is the old code path.
        forced = getattr(objective, 'forced_pair', None)
        objective.forced_pair = None
        head = []
        if forced is not None:
            for mate in forced:
                position = next((k for k, sol in enumerate(crossover_pool) if sol is mate), None)
                if position is not None:
                    head.append(crossover_pool.pop(position))
            if len(head) != 2:
                crossover_pool.extend(head)
                head = []
        np.random.shuffle(crossover_pool)
        crossover_pool = head + crossover_pool
        if len(crossover_pool) % 2:
            crossover_pool = crossover_pool[:-1]
        crossover_pool = np.array(crossover_pool, dtype = object).reshape((-1,2))

        offsprings = []
        for pair_idx in np.arange(crossover_pool.shape[0]):
            # if len(crossover_pool[pair_idx, 0].vals) != len(crossover_pool[pair_idx, 1].vals):
            #     raise IndexError('Equations have diffferent number of terms')
            new_system_1 = deepcopy(crossover_pool[pair_idx, 0])
            new_system_2 = deepcopy(crossover_pool[pair_idx, 1])
            # OWNERSHIP CONTRACT: an offspring owns no fit and no target.
            # ``Equation.__deepcopy__`` carries both weight vectors and both
            # ``*_evald`` flags verbatim, so without this the offspring enters
            # crossover claiming its parent's coefficients -- and any gene that
            # neither crossover nor mutation structurally changed would ride all
            # the way out of RPS still carrying them. This is the boundary where
            # a candidate stops being its parent, so it is where the fitted
            # state dies.
            new_system_1.reset_state(True); new_system_2.reset_state(True)

            new_system_1, new_system_2 = self.suboperators['chromosome_crossover'].apply(objective = (new_system_1, new_system_2),
                                                                                         arguments = subop_args['chromosome_crossover'])

            for eq_key in new_system_1.vals.equation_keys:
                assert len(new_system_1.vals[eq_key].terms_labels) == len(new_system_1.vals[eq_key].structure)
                assert len(new_system_2.vals[eq_key].terms_labels) == len(new_system_2.vals[eq_key].structure)
                assert len(crossover_pool[pair_idx, 0].vals[eq_key].terms_labels) == len(crossover_pool[pair_idx, 0].vals[eq_key].structure)
                assert len(crossover_pool[pair_idx, 1].vals[eq_key].terms_labels) == len(crossover_pool[pair_idx, 1].vals[eq_key].structure)

            offsprings.extend([new_system_1, new_system_2])

        objective.unplaced_candidates = offsprings
        return objective

    def use_default_tags(self):
        self._tags = {'crossover', 'population level', 'contains suboperators', 'standard'}


class ChromosomeCrossover(CompoundOperator):
    key = 'ChromosomeCrossover'
    
    def apply(self, objective : tuple, arguments : dict):
        self_args, subop_args = self.parse_suboperator_args(arguments = arguments)
   
        assert objective[0].vals.same_encoding(objective[1].vals)
        offspring_1 = objective[0]; offspring_2 = objective[1]

        eqs_keys = offspring_1.vals.equation_keys

        # Canonical uniform crossover over equation genes: each gene is
        # either swapped wholesale between the offspring (with prob
        # ``equation_exchange_prob``) or recombined via equation-level
        # crossover. Ref-swap is safe: both offspring are already
        # exclusive deepcopies (see module ownership contract).
        for eq_key in eqs_keys:
            if len(eqs_keys) > 1 and np.random.random() < self.params['equation_exchange_prob']:
                temp_eq = offspring_1.vals[eq_key]
                offspring_1.vals.replace_gene(gene_key = eq_key, value = offspring_2.vals[eq_key])
                offspring_2.vals.replace_gene(gene_key = eq_key, value = temp_eq)
                # No flag clearing needed here any more: both offspring were
                # reset wholesale at the deepcopy site in
                # ``ParetoLevelsCrossover.apply``, so a swapped gene already
                # carries no fit, no scores and no right-part verdict. This
                # block used to clear four flags by hand while deliberately
                # KEEPING ``simplified`` / ``is_correct_right_part`` to spare
                # the gene a term-sweep -- but those two are what let RPS skip
                # its loop body, so the "saving" was the equation silently
                # keeping its parent's coefficients. They are locals of
                # ``EqRightPartSelector.apply`` now.
            else:
                temp_eq_1, temp_eq_2 = self.suboperators['equation_crossover'].apply(objective = (offspring_1.vals[eq_key],
                                                                                                  offspring_2.vals[eq_key]),
                                                                                     arguments = subop_args['equation_crossover'])
                offspring_1.vals.replace_gene(gene_key = eq_key, value = temp_eq_1)
                offspring_2.vals.replace_gene(gene_key = eq_key, value = temp_eq_2)

        # for param_key in params_keys:
        #     temp_param_1, temp_param_2 = self.suboperators['param_crossover'].apply(objective = (offspring_1.vals[param_key],
        #                                                                                          offspring_2.vals[param_key]),
        #                                                                             arguments = subop_args['param_crossover'])
        #     offspring_1.vals.replace_gene(gene_key = param_key, value = temp_param_1)
        #     offspring_2.vals.replace_gene(gene_key = param_key, value = temp_param_2)
        #
        #     offspring_1.vals.pass_parametric_gene(key = param_key, value = temp_param_1)
        #     offspring_2.vals.pass_parametric_gene(key = param_key, value = temp_param_2)

        return offspring_1, offspring_2

    def use_default_tags(self):
        self._tags = {'crossover', 'chromosome level', 'contains suboperators', 'standard'}


class MetaparamerCrossover(CompoundOperator):
    key = 'MetaparamerCrossover'
    
    def apply(self, objective : tuple, arguments : dict):
        self_args, subop_args = self.parse_suboperator_args(arguments = arguments)
        
        offspring_1 = objective[0] + self.params['metaparam_proportion'] * (objective[1] - objective[0])
        offspring_2 = objective[0] + (1 - self.params['metaparam_proportion']) * (objective[1] - objective[0])
        return offspring_1, offspring_2

    def use_default_tags(self):
        self._tags = {'crossover', 'gene level', 'no suboperators'}


class EquationCrossover(CompoundOperator):
    key = 'EquationCrossover'

    @_loop_stats.timed('EquationCrossover.apply')
    @HistoryExtender(f'\n -> performing equation crossover', 'ba')
    def apply(self, objective : tuple, arguments : dict):
        """Hybrid random-partition + parameter-blend crossover.

        Parents enter crossover in the post-RPS "non-zero" form: zero-
        weight terms were physically removed by ``remove_zero_terms`` at
        the end of the previous right_part_selector pass, so every term
        in ``parent.structure`` contributed meaningfully to the parent's
        fitness. See project memory ``project_mutation_crossover_non_zero_form``.

        Three-phase build:
          * **Anchor:** terms whose ``factors_labels`` match exactly
            across parents (full structural identity, including bucketed
            params) are preserved unchanged in both offspring.
          * **Param-blend pairs:** among the non-anchor terms, pair up
            across parents by the looser factor-function signature
            (frozenset of ``factor.label`` only, ignoring params). Each
            such pair is passed through ``TermParamCrossover`` to produce
            two distinct blended variants -- one per offspring.
          * **Unique-term exchange:** the remaining truly-unique terms
            (no anchor match, no param-blend match) are shuffled and
            paired across parents; each pair goes through the
            ``term_crossover`` sub-operator, which swaps the terms
            between offspring with its ``crossover_probability``.
            Unpaired leftovers stay with their originating parent, so
            the exchange is length-preserving. Under
            ``system_rps_mode='plain'`` each offspring instead takes each
            unique term at random (:func:`_split_unique_terms`), so an
            offspring can shrink to the shared terms or grow.

        The whole operator is gated by ``crossover_probability``: with
        probability ``1 - crossover_probability`` the parents are
        returned unchanged.

        The previous design called ``flatten(detect_similar_terms(...))``
        which produced two offspring containing the structural UNION of
        both parents -- i.e. clone offspring with zero diversity. This
        rewrite delivers genuinely-different offspring, activates the
        wired-but-dormant ``term_param_crossover`` sub-operator, and
        keeps the no-duplicate-term invariant.
        """
        self_args, subop_args = self.parse_suboperator_args(arguments = arguments)

        if np.random.random() > self.params['crossover_probability']:
            return objective[0], objective[1]

        parent1 = objective[0]
        parent2 = objective[1]
        # No target is read here. Parents arrive from the deepcopy site with
        # ``_target_term`` already cleared, and RPS re-derives the right part
        # from scratch on entry -- including the guarantee that a
        # deriv-carrying term exists at all (its inner ``restore_property(
        # deriv=True)`` loop). Crossover partitions terms; it does not have an
        # opinion about which one is the left-hand side.

        def factor_signature(term):
            """Factor-function-set signature, ignoring params.

            Two terms have the "same factor functions, different params"
            relation iff they share this signature but differ on
            ``factors_labels``.
            """
            return frozenset(factor.label for factor in term.structure)

        # Find same-anchor pairs (exact factors_labels match).
        # Pairs are stored as (i, j) so each offspring inherits its own
        # parent's instance of the anchored term: two terms with equal
        # ``factors_labels`` (bucketed structural identity) can still
        # carry slightly different ``factor.params`` within the bucket,
        # and that within-bucket variation is genuine signal we want to
        # preserve per-offspring.
        common_labels = parent1.terms_labels & parent2.terms_labels
        anchor_pairs = []
        e2_used = set()
        unique_e1_idxs = []
        for i, term_e1 in enumerate(parent1.structure):
            if term_e1.factors_labels in common_labels:
                matched = False
                for j, term_e2 in enumerate(parent2.structure):
                    if j in e2_used:
                        continue
                    if term_e2.factors_labels == term_e1.factors_labels:
                        anchor_pairs.append((i, j))
                        e2_used.add(j)
                        matched = True
                        break
                if not matched:
                    unique_e1_idxs.append(i)
            else:
                unique_e1_idxs.append(i)
        unique_e2_idxs = [j for j in range(len(parent2.structure))
                          if j not in e2_used]

        # Find param-blend pairs (matching factor function set, differing
        # params) among the unique-side terms.
        param_pairs = []
        remaining_e1 = list(unique_e1_idxs)
        remaining_e2 = list(unique_e2_idxs)
        for i in list(remaining_e1):
            sig_i = factor_signature(parent1.structure[i])
            for j in list(remaining_e2):
                if factor_signature(parent2.structure[j]) == sig_i:
                    param_pairs.append((i, j))
                    remaining_e1.remove(i)
                    remaining_e2.remove(j)
                    break

        # Assemble offspring. Each anchor pair contributes parent1's instance
        # to offspring1 and parent2's instance to offspring2 (preserving
        # per-parent within-bucket variation -- see the anchor-pair comment).
        offspring1_terms = [deepcopy(parent1.structure[i]) for i, _ in anchor_pairs]
        offspring2_terms = [deepcopy(parent2.structure[j]) for _, j in anchor_pairs]

        for i, j in param_pairs:
            t1 = deepcopy(parent1.structure[i])
            t2 = deepcopy(parent2.structure[j])
            blended1, blended2 = self.suboperators['term_param_crossover'].apply(
                objective=(t1, t2),
                arguments=subop_args['term_param_crossover'],
            )
            offspring1_terms.append(blended1)
            offspring2_terms.append(blended2)

        split = None
        if active_config().search_space.system_rps_mode == 'plain':
            split = _split_unique_terms([parent1.structure[i] for i in remaining_e1],
                                        [parent2.structure[j] for j in remaining_e2],
                                        len(offspring1_terms))
        if split is not None:
            offspring1_terms.extend(deepcopy(term) for term in split[0])
            offspring2_terms.extend(deepcopy(term) for term in split[1])
        else:
            e1_unique = list(remaining_e1)
            e2_unique = list(remaining_e2)
            np.random.shuffle(e1_unique)
            np.random.shuffle(e2_unique)
            n_pairs = min(len(e1_unique), len(e2_unique))
            for k in range(n_pairs):
                t1 = deepcopy(parent1.structure[e1_unique[k]])
                t2 = deepcopy(parent2.structure[e2_unique[k]])
                t1, t2 = self.suboperators['term_crossover'].apply(
                    objective=(t1, t2),
                    arguments=subop_args['term_crossover'],
                )
                offspring1_terms.append(t1)
                offspring2_terms.append(t2)
            for i in e1_unique[n_pairs:]:
                offspring1_terms.append(deepcopy(parent1.structure[i]))
            for j in e2_unique[n_pairs:]:
                offspring2_terms.append(deepcopy(parent2.structure[j]))

        # No target is force-included. RPS already guarantees a deriv-carrying
        # term on entry -- ``EqRightPartSelector.apply`` loops
        # ``restore_property(mandatory_family=False, deriv=True)`` until one
        # exists -- so duplicating that guarantee here only pinned the parent's
        # target into the offspring and grew the structure by a term. Offspring
        # length is now purely the partition result.

        # Post-assembly dedup gate. A param-blend pair can in principle
        # produce a structural_label that collides with an anchor term, and
        # we'd rather revert to parents than emit a duplicate-bearing
        # chromosome.
        eq1_sigs = [t.factors_labels for t in offspring1_terms]
        eq2_sigs = [t.factors_labels for t in offspring2_terms]
        had_duplicate = (len(set(eq1_sigs)) != len(eq1_sigs)
                         or len(set(eq2_sigs)) != len(eq2_sigs))
        _loop_stats.record(
            'EquationCrossover.duplicate_offspring' + ('.FAIL' if had_duplicate else ''),
            1, 1,
        )
        if had_duplicate:
            return objective[0], objective[1]

        # Build the offspring Equation objects via shell clones (no parent
        # ``structure`` deepcopy). The offspring term
        # list is freshly built above; cloning the full parent and then
        # overwriting ``.structure`` wasted a Term+Factor recursion that
        # was the heaviest single deepcopy in the crossover hot path.
        equation1 = parent1.clone_shell()
        equation2 = parent2.clone_shell()
        equation1.structure = offspring1_terms
        equation2.structure = offspring2_terms

        equation1._invalidate_label_cache()
        equation2._invalidate_label_cache()
        # ``clone_shell`` copies the parent's flags onto an EMPTY structure, so
        # the shells claim valid weights over the term list just assigned. Reset
        # both. (A target install used to sit above this pair -- it was dead
        # code: ``reset_state(True)`` nulls ``_target_term`` two lines later.)
        equation1.reset_state(reset_right_part=True)
        equation2.reset_state(reset_right_part=True)
        return equation1, equation2

    def use_default_tags(self):
        self._tags = {'crossover', 'gene level', 'contains suboperators', 'standard'}

class TermParamCrossover(CompoundOperator):
    """
    The crossover exchange between parent terms with the same factor functions, that differ only in the factor parameters. 

    Noteable attributes:
    -----------
    params : dict
        Inhereted from the Specific_Operator class. 
        Main key - 'proportion', value - proportion, in which the offsprings' parameter values are chosen.
        
    Methods:
    -----------
    apply(population)
        return the offspring terms, constructed as the parents' factors with parameter values, selected between the parents' ones.        
    """
    key = 'TermParamCrossover'
        
    def apply(self, objective : tuple, arguments : dict):
        """
        Get the offspring terms, constructed as the parents' factors with parameter values, selected between the parents' ones.
        
        Attributes:
        ------------
        term_1, term_2 : Term objects
            The parent terms.
        
        Returns:
        ------------
        offspring_1, offspring_2 : Term objects
            The offspring terms.
        
        """
        self_args, subop_args = self.parse_suboperator_args(arguments = arguments)
        
        objective[0].resetSavedState(); objective[1].resetSavedState()
        
        if len(objective[0].structure) != len(objective[1].structure):
            print([(token.label, token.params) for token in objective[0].structure], [(token.label, token.params) for token in objective[1].structure])
            raise Exception('Wrong terms passed:')
        # ``dim_param_idx`` deliberately persists across tokens: once any token
        # binds it (a real 'dim' entry or the power fallback below), later
        # tokens without a 'dim' param keep the stale index. Load-bearing
        # legacy semantics -- do not reset per token.
        dim_param_idx = None
        for term1_token_idx in np.arange(len(objective[0].structure)):
            term2_token_idx = [i for i in np.arange(len(objective[1].structure)) 
                               if objective[1].structure[i].label == objective[0].structure[term1_token_idx].label][0]
            for param_idx, param_descr in objective[0].structure[term1_token_idx].params_description.items():
                if param_descr['name'] == 'power': power_param_idx = param_idx
                if param_descr['name'] == 'dim': dim_param_idx = param_idx
            
            if dim_param_idx is None:
                dim_param_idx = power_param_idx

            for param_idx in np.arange(objective[0].structure[term1_token_idx].params.size):
                if param_idx != power_param_idx and param_idx != dim_param_idx:
                    factor1 = objective[0].structure[term1_token_idx]
                    factor2 = objective[1].structure[term2_token_idx]
                    # Canonical arithmetic blend, both offspring anchored
                    # on the ORIGINAL parent values (same formula as
                    # MetaparamerCrossover). Invariant: v1' + v2' = v1 + v2.
                    v1 = factor1.params[param_idx]
                    v2 = factor2.params[param_idx]
                    proportion = self.params['term_param_proportion']
                    new_v1 = v1 + proportion * (v2 - v1)
                    new_v2 = v1 + (1 - proportion) * (v2 - v1)
                    try:
                        # A gridded parameter (TokenFamily param_grids) is
                        # put back on its grid; any other passes unchanged.
                        factor1.set_param(factor1.grid_snap(new_v1, param_idx), idx=param_idx)
                        factor2.set_param(factor2.grid_snap(new_v2, param_idx), idx=param_idx)
                    except KeyError:
                        print([(token.label, token.params) for token in objective[0].structure], [(token.label, token.params) for token in objective[1].structure])
                        raise Exception('Wrong set of parameters:', factor1.params_description, factor2.params_description)
        objective[0].reset_occupied_tokens(); objective[1].reset_occupied_tokens()
        return objective[0], objective[1]

    def use_default_tags(self):
        self._tags = {'crossover', 'term level', 'exploitation', 'no suboperators', 'standard'}

class TermCrossover(CompoundOperator):
    """
    The crossover exchange between parent terms, done by complete exchange of terms. 

    Noteable attributes:
    -----------
    params : dict
        Inhereted from the Specific_Operator class. 
        Main key - 'crossover_probability', value - probabilty of the term exchange.
        
    Methods:
    -----------
    apply(population)
        return the offspring terms, which are the same parents' ones, but in different order, if the crossover occured.
        .        
    """    
    key = 'TermCrossover'

    def apply(self, objective : tuple, arguments : dict):
        """
        Get the offspring terms, which are the same parents' ones, but in different order, if the crossover occured.
        
        Attributes:
        ------------
        term_1, term_2 : Term objects
            The parent terms.
            
        Returns:
        ------------
        offspring_1, offspring_2 : Term objects
            The offspring terms.
        
        """
        self_args, subop_args = self.parse_suboperator_args(arguments = arguments)
        
        if (np.random.uniform(0, 1) <= self.params['crossover_probability'] and
            objective[1].descr_variable_marker == objective[0].descr_variable_marker):
                return objective[1], objective[0]
        else:
                return objective[0], objective[1]
        
    def use_default_tags(self):
        self._tags = {'crossover', 'term level', 'exploration', 'no suboperators', 'standard'}


def get_basic_variation(variation_params : dict = {}, *, operator_defaults=None):
    # TODO: generalize initiation with test runs and simultaneous parameter and object initiation.
    add_kwarg_to_operator = partial(
        add_base_param_to_operator, target_dict=variation_params, operator_defaults=operator_defaults)

    term_param_crossover = TermParamCrossover(['term_param_proportion'])
    add_kwarg_to_operator(operator = term_param_crossover)
    term_crossover = TermCrossover(['crossover_probability'])
    add_kwarg_to_operator(operator = term_crossover)

    equation_crossover = EquationCrossover(['crossover_probability'])
    add_kwarg_to_operator(operator=equation_crossover)
    metaparameter_crossover = MetaparamerCrossover(['metaparam_proportion'])
    add_kwarg_to_operator(operator = metaparameter_crossover)

    chromosome_crossover = ChromosomeCrossover(['equation_exchange_prob'])
    add_kwarg_to_operator(operator = chromosome_crossover)

    pl_cross = ParetoLevelsCrossover([])

    equation_crossover.set_suboperators(operators = {'term_param_crossover' : term_param_crossover,
                                                     'term_crossover' : term_crossover})
    chromosome_crossover.set_suboperators(operators = {'equation_crossover' : equation_crossover,
                                                       'param_crossover' : metaparameter_crossover})
    pl_cross.set_suboperators(operators = {'chromosome_crossover' : chromosome_crossover})
    return pl_cross
