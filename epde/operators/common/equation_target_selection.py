"""Target selection, fitting and structural repair for one equation."""

from collections import defaultdict
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple
import warnings

import numpy as np

from epde import _loop_stats
import epde.globals as global_var
from epde.decorators import HistoryExtender
from epde.interface.search_config import active_config
from epde.operators.common.fit_rules import _LIN_DEP_RTOL, _mark_unassignable, _related_to_target
from epde.operators.common.stability import GramSetup, VaryingCoefSetup
from epde.operators.utils.template import CompoundOperator, dictApplyUFunc
from epde.structure.evaluation_rows import (
    call_with_context, fit_context_entry, resolve_context, search_fit_identity, slot_of,
    stamp_fit, term_columns, validate_fit_identity,
)
from epde.structure.factor import Factor
from epde.structure.main_structures import Equation, Term

#: Outer-pass cap of ``EqRightPartSelector.apply``. A pass that does not
#: converge shrinks the structure -- a term dropped, a factor power lowered --
#: so a candidate runs out of rewrites long before this. The cap is the
#: backstop for a form still being rewritten, and such a form is declined
#: with the structure the entry validator left: the one it came in with,
#: unless it had no derivative term of its variable and the validator drew
#: one. That drawn term is kept. Put back without it, the label would come
#: back to the validator, which would draw anew on every visit, and one of
#: the draws could be placed; with it, the label comes back to the same
#: passes and is declined at the cap again.
RPS_OUTER_MAX_ITER = 50

#: ``simplify_equation``'s third verdict, beside True (rewritten: select
#: again) and False (nothing left to rewrite): the candidate has no valid
#: reduced form without drawing new terms, so ``EqRightPartSelector.apply``
#: declines it.
DECLINED = 'declined'


def loDs_to_DoLs(arg: List[Dict[int, Any]]) -> Dict[int, list]:
    res = defaultdict(list)
    for feature in arg:
        for samp_key, samp_item in feature.items():
            res[samp_key].append(samp_item)
    return res

class EqRightPartSelector(CompoundOperator):
    '''

    Operator for selection of the right part of the equation to emulate approximation of non-trivial function.
    Works in the following manner: in a loop each term is considered as the right part, for this division the
    fitness function value is calculated. The term, corresponding to the separation with the highest FF value is
    saved as the correct right part.

    THIS OPERATOR OWNS THE FIT. Each candidate target is sparsified, given
    coefficients and only then scored (``_fit_and_score``) -- the fitness
    hosts are pure scorers that neither fit nor prune. It is also the single
    place that prunes: the one ``remove_zero_terms`` at the end of ``apply``,
    after the sweep has chosen a winner. (That prune cannot move into the
    sparsity operator, which runs per candidate and must keep every
    candidate term.)

    Noteable attributes:
    -----------
    suboperators : dict
        Inhereted from the CompoundOperator class
        key - str, value - instance of a class, inhereted from the CompoundOperator.
        Suboperators, performing tasks of equation processing. Three are
        present, applied in this order per candidate target: ``sparsity``
        (support selection), ``coeff_calc`` (physical magnitudes) and
        ``fitness_calculation`` (the discrepancy candidates are ranked by).

    Methods:
    -----------
    apply(equation)
        return None
        Inplace detection of index of the best separation into right part, saved into ``equation.target_idx``


    '''
    key = 'FitnessCheckingRightPartSelector'

    @staticmethod
    @fit_context_entry
    @_loop_stats.timed('EqRPS.gram_super')
    def _precompute_super_gram(objective: Equation, *, context=None) -> None:
        """Build a per-equation super-Gram over all structure terms and
        attach it to ``objective._gram_super`` for the upcoming term-sweep.

        Each candidate target_idx in the sweep then derives its
        ``GramSetup`` view via :meth:`GramSetup.from_full` (pure slicing,
        no recompute). On any failure (e.g. non-finite term evaluations,
        non-grid-shaped weights) clear the slot and let downstream
        ``VWSRSparsity.apply`` fall back to its legacy per-target path.
        """
        try:
            context = resolve_context(context)
            rows = context if context is not None else getattr(global_var, 'samples_manager', None)
            if rows is None:
                objective._gram_super = None
                return
            slot = slot_of(objective, context)
            sample_weights = rows.row_weights(slot, 'dm')
            grid_shapes = rows.row_shapes(slot)
            feats = [term_columns(term, slot, context)
                     for term in objective.structure]
            feats = loDs_to_DoLs(feats)

            Z = dictApplyUFunc(lambda x: np.vstack(x).T, feats)
            if not all([np.all(np.isfinite(z)) for z in Z.values()]):
                objective._gram_super = None
                _loop_stats.record('EqRPS.gram_super_skip', 1, 1)
                return
            gram_mode = active_config().objectives.gram_mode
            if gram_mode == 'vcoef':
                objective._gram_super = call_with_context(
                    VaryingCoefSetup.precompute_super, context, Z, sample_weights, grid_shapes,
                    main_var=objective.main_var_to_explain)
            elif gram_mode == 'axis':  # backup
                objective._gram_super = GramSetup.precompute_super(Z, sample_weights, grid_shapes)
            else:
                # Basis-free instability metric: no Gram is needed, but the
                # cached Z still earns its keep -- it is what lets the sweep
                # slice out each candidate's target/features without
                # re-evaluating the terms.
                objective._gram_super = {'mode': None, 'Z': Z}
            objective._gram_super['generation'] = getattr(context, 'generation', None)
            _loop_stats.record('EqRPS.gram_super_built', 1, 1)
        except Exception as exc:
            objective._gram_super = None
            _loop_stats.record('EqRPS.gram_super_skip', 1, 1)
            if not getattr(context, 'super_gram_failure_reported', False):
                if context is not None:
                    context.super_gram_failure_reported = True
                warnings.warn(
                    f'Super-Gram precomputation failed ({type(exc).__name__}: {exc}). '
                    'Using per-target evaluation for this equation.')

    def set_suboperators(self, operators: dict, probas: dict = {}):
        """Wire the suboperators, then tell ``coeff_calc`` what scale the
        support decision it will be handed was fitted on.

        The sparsity operator declares this about itself
        (``fits_physical_scale``); pushing it across here once per run keeps the
        two strategy builders -- which already hand this operator both
        suboperators together -- unaware of the coupling, and keeps
        ``coeff_calc`` from having to reach back into the equation for a marker.
        """
        super().set_suboperators(operators, probas)
        sparsity = operators.get('sparsity')
        coeff_calc = operators.get('coeff_calc')
        if sparsity is not None and coeff_calc is not None:
            coeff_calc.sparsity_fits_physical = bool(
                getattr(sparsity, 'fits_physical_scale', False))

    @fit_context_entry
    def _fit_and_score(self, objective: Equation, subop_args: dict, *, context=None):
        """Fit ``objective`` for its CURRENT ``target_idx``, then score it.

        This operator owns the fit. ``sparsity`` decides the support and
        ``coeff_calc`` puts physical magnitudes on it; only then is the
        fitness host -- a pure scorer that neither fits nor prunes -- asked
        for the candidate's discrepancy. ``None`` comes back for a candidate
        the host declines (all-zero support, a discrepancy over the degeneracy
        threshold, or an amplified near-null fit).
        """
        call_with_context(self.suboperators['sparsity'].apply, context, objective, subop_args['sparsity'])
        call_with_context(self.suboperators['coeff_calc'].apply, context, objective, subop_args['coeff_calc'])
        return call_with_context(
            self.suboperators['fitness_calculation'].apply, context, objective,
            arguments=subop_args['fitness_calculation'], force_out_of_place=True)

    @fit_context_entry
    @_loop_stats.timed('EqRPS.apply')
    @HistoryExtender('\n -> The equation structure was detected: ', 'a')
    def apply(self, objective : Equation, arguments : dict, *, context=None):
        """Select a right-part term for ``objective`` in-place.

        THE RESULT IS A FUNCTION OF THE CANDIDATE. Nothing is drawn here
        after entry: the term sweep fits every derivative-carrying target, and
        ``simplify_equation`` only drops terms or lowers factor powers of the
        winner, so the equation that leaves is built from the terms that came
        in. A candidate with no valid fitted form of that kind leaves DECLINED
        (:meth:`_decline`): every eligible target declined by the host, a
        reduction that would leave no term with a derivative of the variable,
        leave the target with no meaningful factor or leave fewer than two
        terms, or a form still being rewritten at ``RPS_OUTER_MAX_ITER``.
        Every decline is decided before the pass that makes it rewrites
        anything; at the cap, where earlier passes did rewrite, the structure
        the first pass received is put back (:func:`_restore_structure`).
        Redrawing it is the population operators' job:
        ``regenerate_degenerate_equations`` redraws a declined equation up to
        ``moeadd_specific.RESAMPLE_BUDGET`` times, as many as this operator's
        outer cap once allowed, and then the initial sort retries or the
        offspring updater drops the system. This operator used to reroll such
        a candidate itself (``objective.randomize()``, ``term.randomize()``)
        until a form was accepted, so its output did not depend on its input,
        and under a strict keep rule the population collapsed onto the few
        forms the rerolls reached.
        """
        context = resolve_context(context)
        validate_fit_identity((objective,), search_fit_identity(mode='repair'))
        self_args, subop_args = self.parse_suboperator_args(arguments = arguments)

        # Duplicate-term detection: a frozenset of per-term factor signatures
        # has the same length as ``structure`` iff every term is distinct.
        # Comparing against ``terms_labels`` here would be dimensionally wrong
        # (see the same family of bugs fixed in ``enforce_rps_uniqueness`` and
        # ``simplify_equation``).
        signatures = {term.factors_labels for term in objective.structure}
        assert len(signatures) == len(objective.structure), \
            'Equation has duplicate terms; randomize before right-part selection.'

        # The one validity repair left, on ENTRY only: a candidate with no
        # derivative of its variable has no admissible right part at all, and
        # ``Equation.__init__`` and the crossover leave that guarantee to this
        # point. ``restore_property`` is a validator -- it installs a
        # derivative-carrying term or raises on a pool that cannot make one --
        # so one call suffices. Every later pass keeps a term with such a
        # derivative in the structure (``_cancellation_leaves_no_derivative``)
        # and draws nothing.
        restored = not any(term.contains_deriv(objective.main_var_to_explain)
                           for term in objective.structure)
        if restored:
            objective.restore_property(mandatory_family=False, deriv=True)
        _loop_stats.record('EqRPS.inner_derivative', int(restored), 1)
        # What the cap puts back. Read after the validator, which draws: a
        # label declined at the cap comes back to these same passes, not to
        # a new draw.
        entry = _structure_snapshot(objective)

        outer_attempts = 0
        # Loop control is LOCAL: an offspring must not inherit "already
        # simplified" from its parent and skip the ``reset_state(True)`` below,
        # so the body always runs at least once and the equation is always
        # refitted for a target this invocation chose.
        while True:
            outer_attempts += 1
            if outer_attempts > RPS_OUTER_MAX_ITER:
                # Every pass that did not converge shrank the structure, so a
                # form still being rewritten here is declined. Accepting it, as
                # this used to, let a derivative-free target and forms
                # ``simplify_equation`` would still rewrite leave RPS. Declined
                # as the first pass received it (see ``RPS_OUTER_MAX_ITER``):
                # left rewritten, it came back with a fresh pass budget and
                # could be placed.
                warnings.warn(
                    'EqRightPartSelector.apply: outer loop did not converge '
                    f'after {RPS_OUTER_MAX_ITER} iterations; declining the candidate.')
                _restore_structure(objective, entry)
                return self._decline(objective, 'outer_cap', outer_attempts - 1)
            objective.reset_state(True)
            min_fitness = np.inf
            # One slot per non-target term plus the trailing intercept.
            weights_internal = np.zeros(len(objective.structure))
            min_idx = 0

            # Tier 3: precompute the super-Gram over all terms ONCE per
            # outer iter so the term-sweep below derives per-target
            # GramSetup views via pure slicing instead of rebuilding the
            # windowed XTWX matmul for every candidate.
            call_with_context(self._precompute_super_gram, context, objective)

            try:
                with _loop_stats.timer('EqRPS.term_sweep'):
                    for target_idx, target_term in enumerate(objective.structure):
                        if not target_term.contains_deriv(objective.main_var_to_explain):
                            continue
                        objective.target_idx = target_idx
                        fitness = call_with_context(self._fit_and_score, context, objective, subop_args)
                        if fitness is not None and fitness < min_fitness:
                            min_fitness = fitness
                            min_idx = target_idx
                            weights_internal = objective.weights_internal
                            weights_final = objective.weights_final
                            sw_weights = objective._cached_sw_weights
                            vc_score = objective._cached_vc_score

                        objective.weights_internal_evald = False
                        objective.weights_final_evald = False
            finally:
                objective._gram_super = None

            if np.isinf(min_fitness):
                # Every eligible target declined by the host (all-zero
                # support, a discrepancy over the degeneracy threshold, an
                # amplified fit): the candidate has no right part. Declined,
                # not rerolled -- see the docstring.
                return self._decline(objective, 'all_targets_declined', outer_attempts)

            objective.weights_internal = weights_internal
            objective.weights_final = weights_final
            objective._cached_sw_weights = sw_weights
            objective._cached_vc_score = vc_score
            objective.weights_internal_evald = True
            objective.weights_final_evald = True
            objective.target_idx = min_idx

            outcome = call_with_context(self.simplify_equation, context, objective)
            if outcome == DECLINED:
                return self._decline(objective, 'simplify', outer_attempts)
            if not outcome:
                break

        _loop_stats.record('EqRPS.outer', outer_attempts, RPS_OUTER_MAX_ITER)
        objective.right_part_selected = True
        # EXIT CONTRACT: the loop leaves only by converging -- the sweep's
        # winner installed with its fit, and ``simplify_equation`` changing
        # nothing -- so the equation is FITTED for the target it carries, and
        # that target holds a derivative of the explained variable. The exit
        # guarantee and the refit that used to stand here served the cap break
        # and the rerolls, which now decline instead.
        objective.remove_zero_terms()
        objective.assert_state_invariants('EqRightPartSelector.apply exit')
        # Hard invariant: no duplicate terms may leave RPS. simplify and
        # scrub drop rather than redraw, so a surviving duplicate is a
        # logic error to surface HERE -- not one generation later at the
        # crossover/mutation assert (the crash site that "lies").
        _final_sigs = {term.factors_labels for term in objective.structure}
        assert len(_final_sigs) == len(objective.structure), \
            'EqRightPartSelector.apply: duplicate terms survived RPS.'
        stamp_fit(objective, mode='repair', context=context)

    def _decline(self, objective: Equation, reason: str, passes: int) -> None:
        """Leave ``objective`` DECLINED: fitted-but-degenerate, its objectives
        stamped ``LOSS_NAN_VAL`` (:func:`_mark_unassignable`, the verdict the
        assignment mode gives an equation it cannot fit). It is the stamp the
        fitness host gives a degenerate fit, which the population operators
        read (``moeadd_specific._equation_is_degenerate``) to redraw or drop
        the equation and the single-objective sort reads to rank it last.

        The stamp stands through the chromosome fitness. Alone in its system,
        the equation is not scored at all: the raised ``fitness_calculated``
        fails the chromosome condition. Beside an unscored equation, the
        solver-free host re-scores it in place and stamps it again (all-zero
        term weights are degenerate, ``is_degenerate``), and the solver host
        does not solve the system (``SolverBasedFitness.apply``). Zero weights
        for an installed target keep the fitted-state contract, and
        ``right_part_selected`` keeps the chromosome-level condition (some
        equation unselected) from re-running selection for it alone.

        The structure stays as the declining pass received it, unpruned: no
        pass rewrites anything before it declines (``simplify_equation``
        decides each of its declines before it reduces or drops). So the label
        left behind is the one that pass declined, and as RPS is a function of
        the candidate, that label is declined again whenever it comes back.
        At the outer cap the earlier passes did rewrite it, so ``apply`` first
        puts back the structure the first pass received
        (:func:`_restore_structure`): that label comes back to the same
        passes and is declined at the cap again, where the rewritten one came
        back with a fresh pass budget and could be placed."""
        _loop_stats.record('EqRPS.outer', passes, RPS_OUTER_MAX_ITER)
        _loop_stats.record('EqRPS.declined.' + reason, 1, 1)
        _mark_unassignable([objective], self.suboperators['fitness_calculation'], mode='repair')

    @fit_context_entry
    def simplify_equation(self, objective: Equation, *, context=None):
        """Rewrite the fitted winner into its canonical form, in place.

        Returns True when the structure changed (the caller selects again),
        False when there is nothing left to rewrite, and ``DECLINED`` when the
        candidate has no valid reduced form: a cancellation that would leave no
        term with a derivative of the variable, one that leaves the target with
        no meaningful factor, or a reduction that would leave fewer than two
        terms. Every rewrite drops terms or lowers factor powers; none draws a
        term. Each decline is decided before anything is rewritten, so a
        declined candidate keeps the structure it came in with."""
        # Get nonzero terms
        tgt = objective.target_idx
        # ``[:-1]`` drops the trailing intercept slot explicitly. Without it the
        # mask is one longer than ``nonrs_terms`` and only the ``zip`` below
        # hides the mismatch.
        nonzero_terms_mask = np.array([False if weight == 0 else True
                                       for weight in objective.weights_internal[:-1]], dtype=np.int32)
        nonrs_terms = [term for i, term in enumerate(objective.structure) if i != tgt]
        nonzero_terms = [item for item, keep in zip(nonrs_terms, nonzero_terms_mask) if keep]
        nonzero_terms.append(objective.target)
        equation_terms = [term.factors_labels_without_power for term in nonzero_terms]

        if len(equation_terms) <= 1:
            return False

        # Ratio-fit scrub: a nonzero feature term related to the target by
        # DIVISION in either direction (see ``_term_divides``) makes the
        # ``Lambda * g * (true identity)`` FD-error soak representable:
        #
        # * a COMPONENT (term divides target) -- the wave composite trap
        #   ``u*u_tt = 3.75*u_tt - 0.15*u_xx + 0.04*u*u_xx`` (g = 1), whose
        #   padded pair cancels exactly under the true relation;
        # * a MULTIPLE (target divides term) -- the hitchhiker shape
        #   ``0.687*u_t*u_tt - 0.0275*u_t*u_xx`` riding on the canonical
        #   target ``u_tt`` (g = u_t; the coefficient ratio is again
        #   exactly the true 0.04).
        #
        # Dropping the target-side member breaks every such family (the
        # partner alone cannot cancel and dies at the refit -- measured
        # under both the chi2 and vcoef keep-rules). Component padding
        # also BLOCKS the common-factor cancellation below; dropping it
        # first lets the surviving reduced identity (which DOES share the
        # factor) collapse to its canonical form on a later pass. The term is
        # dropped, not redrawn: a redraw put a random term in its place.
        divisors = [term for term in nonzero_terms[:-1]
                    if _related_to_target(term, objective.target)]
        if divisors:
            # Two terms cannot lose one: a candidate the drops would take
            # below two terms is the soak alone, its target and related
            # terms. Decided before anything is dropped, so the declined
            # candidate keeps the structure it came in with.
            if len(divisors) > len(objective.structure) - 2:
                return DECLINED
            for term in divisors:
                _loop_stats.record('simplify_equation.divisor_scrub', 1, 1)
                status = _drop_term(objective, term)
                assert status == 'dropped', status
            objective.reset_for_structure_change()
            return True

        # Degree reduction: when a SINGLE non-target term remains, the
        # equation is ``coef * f = g`` with f, g products of powered
        # factors. If every factor power in BOTH f and g shares a common
        # divisor p >= 2, the whole equation is a p-th power -- take the
        # p-th root (divide every power by p; the coefficient is recomputed
        # downstream). E.g. ``c*(u_xx)^2 = (u_tt)^2`` -> ``sqrt(c)*u_xx = u_tt``.
        # Keeps the lowest-degree equivalent form so it is not penalised /
        # mistaken for a distinct higher-order structure.
        if len(nonzero_terms) == 2:
            powers, integral = [], True
            for term in nonzero_terms:
                for factor in term.structure:
                    for i in factor.params_description:
                        if factor.params_description[i]["name"] == "power":
                            p = factor.params[i]
                            if float(p) != int(p) or int(p) < 1:
                                integral = False
                            powers.append(int(p))
            if integral and powers:
                root = int(np.gcd.reduce(np.array(powers, dtype=int)))
                if root >= 2:
                    # p-th root: divide every factor power by the gcd,
                    # collapsing the equation to its lowest equivalent
                    # degree (c*(u_xx)^2=(u_tt)^2 -> sqrt(c)*u_xx=u_tt).
                    for term in nonzero_terms:
                        for factor in term.structure:
                            for i in factor.params_description:
                                if factor.params_description[i]["name"] == "power":
                                    factor.set_param(int(factor.params[i]) // root, idx=i)
                        term.resetSavedState()
                    # The reduction can collapse a survivor onto a zero-weight
                    # candidate already in the structure (u^2 -> u when a u
                    # term exists). Such a colliding copy is ALWAYS a
                    # zero-weight non-survivor -- two genuinely nonzero terms
                    # cannot collide via a p-th root unless they were already
                    # equal, which the entry assert forbids -- so drop the
                    # redundant copies outright (drop-immediately). The reduced
                    # low-degree form survives on the kept terms; no revert.
                    keep_ids = {id(t) for t in nonzero_terms}
                    kept_labels = {t.factors_labels for t in nonzero_terms}
                    redundant = [t for t in objective.structure
                                 if id(t) not in keep_ids
                                 and t.factors_labels in kept_labels]
                    for t in redundant:
                        _regen_or_drop_term(
                            objective, t, max_iter=0,
                            stats_name='simplify_equation.degree_reduction')
                    objective.reset_for_structure_change()
                    return True
        # String hashes vary between interpreters. Use the written factor order
        # when more than one cancellation is possible at a restart boundary.
        common = frozenset.intersection(*equation_terms)
        common_factors = [f.structural_label_without_power for f in nonzero_terms[0].structure
                          if f.structural_label_without_power in common]
        if not common_factors:
            # No symbolic reduction applies -- run the numeric completion of
            # the duplicate-term invariant: exactly linearly dependent
            # nonzero feature columns (the generalization of a duplicate
            # term the label test cannot see, e.g. two symbolically distinct
            # products evaluating to proportional fields) make the active-
            # support OLS refit rank-deficient ("infinite solutions"), so
            # such terms are dropped like duplicates. The target is
            # never touched: a target in the SPAN of independent features is
            # a perfect fit (a valid identity), not a degeneracy.
            return call_with_context(self._drop_dependent_terms, context, objective, nonzero_terms[:-1])

        for common_factor in common_factors:
            # Min power across the matching factor in every nonzero term.
            min_order = np.inf
            for term in nonzero_terms:
                for factor in term.structure:
                    if factor.structural_label_without_power == common_factor:
                        if factor.cache_label[1][0] < min_order:
                            min_order = factor.cache_label[1][0]

            # A reduction that would leave NO term with a derivative of the
            # variable leaves no right part to select: the candidate is a
            # factored identity (``x^2*u' = c*u'`` is ``(x^2 - c)*u' = 0``).
            # Declined before anything is reduced, rather than reduced and
            # handed to ``restore_property`` for a random derivative term on
            # the next pass, as it used to be. A target that sheds its
            # derivative while another term keeps one is no such case: the
            # next pass re-selects among the reduced terms
            # (``f*u' = c*u'*u''`` becomes ``u'' = f/c``) -- provided the
            # clean-up below accepts what the reduction leaves.
            if _cancellation_leaves_no_derivative(objective, nonzero_terms,
                                                  common_factor, min_order):
                return DECLINED
            # The clean-up after the reduction declines as well: a target
            # left with no meaningful factor (``sin*u'`` sheds ``u'`` into
            # ``sin``, a term the grammar does not allow), or a feature left
            # with none that cannot be dropped above the two-term floor. The
            # reduction runs in place and cannot be undone, so both verdicts
            # are read off the structure here, before it runs: a declined
            # candidate keeps the structure it came in with, and that label
            # is declined again when it comes back.
            if _cancellation_leaves_no_valid_form(objective, nonzero_terms,
                                                  common_factor, min_order):
                return DECLINED

            # Reduce order of common factor in every term; drop zero-power factors.
            for term in nonzero_terms:
                factors_simplified = []
                for factor in term.structure:
                    if factor.structural_label_without_power == common_factor:
                        for i, value in enumerate(factor.params_description):
                            if factor.params_description[i]["name"] == "power":
                                factor.set_param(factor.params[i] - min_order, idx=i)
                                if factor.params[i] == 0:
                                    factors_simplified.append(factor)
                            else:
                                continue
                term.structure = [factor for factor in term.structure if factor not in factors_simplified]
                term.resetSavedState()

            # Reduction collisions are ALWAYS against zero-weight
            # non-survivors: two NONZERO terms cannot collide by shedding a
            # factor they both carried (they would have been duplicates
            # before), so a colliding copy is dead structure -- drop the
            # copy, keep the reduced carrier (the degree-reduction policy
            # above). Regenerating the CARRIER instead -- the old policy --
            # scattered exact identities into random terms and broke the
            # canonical collapse (the wave ratio-fit chain).
            keep_ids = {id(t) for t in nonzero_terms}
            kept_labels = {t.factors_labels for t in nonzero_terms}
            redundant = [t for t in objective.structure
                         if id(t) not in keep_ids
                         and t.factors_labels in kept_labels]
            for t in redundant:
                _regen_or_drop_term(
                    objective, t, max_iter=0,
                    stats_name='simplify_equation.cancel_collision')

            # A term that consisted of nothing but the common factor is now
            # empty / non-meaningful: DROP it (``max_iter=0``). An empty term
            # is the constant the intercept already fits, and a term with no
            # meaningful factor is one the term grammar does not allow;
            # redrawing it, as this used to, put a random term in its place.
            # A duplicate must never ride out of RPS -- see the exit assert in
            # ``apply``.
            for term in nonzero_terms:
                status = _regen_or_drop_term(
                    objective, term, max_iter=0,
                    stats_name='simplify_equation.replace_term')
                # A target left with no meaningful factor and a drop below
                # the two-term floor were declined before the reduction
                # (``_cancellation_leaves_no_valid_form``).
                assert status in ('ok', 'dropped'), \
                    f'simplify_equation: cancellation clean-up returned {status!r}'

            # Structure changed: invalidate stale fitness /
            # weights / AIC caches while leaving RPS to the
            # caller's outer loop.
            objective.reset_for_structure_change()
            return True
        # Unreachable: the loop body above returns on every path.
        raise AssertionError('simplify_equation: common-factor loop fell through')

    @fit_context_entry
    def _drop_dependent_terms(self, objective: Equation, feature_terms, *, context=None):
        """Drop exactly dependent non-target columns, including the intercept in the basis.

        Mean fitting checks each record and drops columns flagged on any of
        them. Joint fitting checks the stacked columns. Both check dependence
        to machine precision on unit columns.

        Return True when a term is dropped, False when no term is flagged,
        or ``DECLINED`` when dropping a flagged term would leave fewer than two terms.
        """
        if not feature_terms:
            return False

        slot = slot_of(objective, context)
        cols = loDs_to_DoLs([term_columns(term, slot, context) for term in feature_terms])
        cols: Dict[int, List[np.ndarray]] = dictApplyUFunc(lambda x: [np.asarray(elem, dtype=float).reshape(-1) for elem in x],
                                                           cols)

        from epde.operators.common.multisample import joint_enabled
        if joint_enabled(len(cols)):
            # Positive row weights preserve exact dependence, so stack the unweighted columns.
            keys = sorted(cols, key=repr)
            cols = {-1: [np.concatenate([cols[key][i] for key in keys])
                              for i in range(len(feature_terms))]}
        scan: Dict[int, Tuple[List[int], List[np.ndarray]]] = dictApplyUFunc(_flag_dependent_columns, cols)
        if any([sc is None for sc in scan.values()]):
            # Non-finite column: dependence undecidable, mirror the
            # super-Gram skip rather than dropping on a data problem.
            _loop_stats.record('simplify_equation.lin_dep_skip', 1, 1)
            return False

        # Per-sample flagged column indices. They address ``feature_terms``,
        # which is sample-independent, so they are directly unionisable.
        flagged_union = sorted({idx for elem in scan.values() for idx in elem[0]})

        if not flagged_union:
            return False

        # Two terms cannot lose one: with two terms the only feature is a
        # constant or zero column, which the intercept already is. Decided
        # before anything is dropped, so the declined candidate keeps the
        # structure it came in with.
        if len(flagged_union) > len(objective.structure) - 2:
            return DECLINED
        for i in flagged_union:
            _loop_stats.record('simplify_equation.lin_dep', 1, 1)
            status = _drop_term(objective, feature_terms[i])
            assert status == 'dropped', status
        objective.reset_for_structure_change()
        return True

    def use_default_tags(self):
        self._tags = {'equation right part selection', 'gene level', 'contains suboperators', 'inplace'}


class RandomRHPSelector(CompoundOperator):
    '''

    Operator for selection of the right part of the equation to emulate approximation of non-trivial function.
    Works in the following manner: in a loop each term is considered as the right part, for this division the
    fitness function value is calculated. The term, corresponding to the separation with the highest FF value is
    saved as the correct right part.

    THIS OPERATOR OWNS THE FIT. Each candidate target is sparsified, given
    coefficients and only then scored (``_fit_and_score``) -- the fitness
    hosts are pure scorers that neither fit nor prune. It is also the single
    place that prunes: the one ``remove_zero_terms`` at the end of ``apply``,
    after the sweep has chosen a winner. (That prune cannot move into the
    sparsity operator, which runs per candidate and must keep every
    candidate term.)

    Noteable attributes:
    -----------
    suboperators : dict
        Inhereted from the CompoundOperator class
        key - str, value - instance of a class, inhereted from the CompoundOperator.
        Suboperators, performing tasks of equation processing. Three are
        present, applied in this order per candidate target: ``sparsity``
        (support selection), ``coeff_calc`` (physical magnitudes) and
        ``fitness_calculation`` (the discrepancy candidates are ranked by).

    Methods:
    -----------
    apply(equation)
        return None
        Inplace detection of index of the best separation into right part, saved into ``equation.target_idx``


    '''
    key = 'RandomRightPartSelector'

    @HistoryExtender('\n -> The equation structure was detected: ', 'a')
    def apply(self, objective : Equation, arguments : dict):
        self_args, subop_args = self.parse_suboperator_args(arguments = arguments)

        if not objective.right_part_selected:
            term_selection = [term_idx for term_idx, term in enumerate(objective.structure)
                              if term.contains_deriv(variable = objective.main_var_to_explain)]

            if len(term_selection) == 0:
                idx = np.random.choice([term_idx for term_idx, _ in enumerate(objective.structure)])
                prev_term = objective.structure[idx]
                # Bounded retry + dedup check: never spin against a finite
                # token pool, never introduce a duplicate term (see
                # feedback-structure-dedup memory).
                max_iter = 100
                candidate_term = None
                attempts = 0
                for _ in range(max_iter):
                    attempts += 1
                    candidate_term = Term(pool = prev_term.pool, mandatory_family = objective.main_var_to_explain,
                                          max_factors_in_term = len(prev_term.structure),
                                          create_derivs = True)
                    if not candidate_term.contains_deriv(variable = objective.main_var_to_explain):
                        continue
                    sig = candidate_term.factors_labels
                    if any(j != idx and t.factors_labels == sig
                           for j, t in enumerate(objective.structure)):
                        continue
                    break
                else:
                    warnings.warn(
                        f'RandomRHPSelector: could not produce a unique deriv term '
                        f'for {objective.main_var_to_explain!r} after {max_iter} '
                        f'attempts; keeping last candidate (may duplicate).'
                    )
                _loop_stats.record('RandomRHPSelector.candidate_gen', attempts, max_iter)

                objective.structure[idx] = candidate_term
            else:
                idx = np.random.choice(term_selection)

            objective.target_idx = idx
            objective.reset_explaining_term(idx)
            objective.right_part_selected = True


    def use_default_tags(self):
        self._tags = {'equation right part selection', 'gene level', 'contains suboperators', 'inplace'}


def _flag_dependent_columns(cols, rtol: float = _LIN_DEP_RTOL) -> Tuple[List[int], List[np.ndarray]]:
    """Greedy exact-dependence scan over evaluated feature columns.

    Seeds the kept basis with the intercept column (the coefficient fits
    include one, so an exactly-constant term column is redundant with it),
    then walks ``cols`` in order: a column whose unit-normalized projection
    residual on the kept basis falls below ``rtol`` -- or an all-zero
    column -- is flagged as dependent; otherwise it joins the basis.
    Dependence is weight-invariant (a diagonal sample weighting preserves
    exact linear dependence), so the unweighted columns are checked.

    Returns ``(flagged_indices, basis)`` where ``basis`` is the list of
    kept unit columns (intercept first), or ``None`` when any column is
    non-finite -- the check is not applicable then (mirrors the
    ``_precompute_super_gram`` skip).
    """
    n = cols[0].size
    basis = [np.full(n, 1.0 / np.sqrt(n))]
    flagged = []
    for i, col in enumerate(cols):
        if not np.all(np.isfinite(col)):
            return None
        nrm = np.linalg.norm(col)
        if nrm == 0.0:
            flagged.append(i)
            continue
        u = col / nrm
        K = np.stack(basis, axis=1)
        coef, *_ = np.linalg.lstsq(K, u, rcond=None)
        if np.linalg.norm(u - K @ coef) < rtol:
            flagged.append(i)
        else:
            basis.append(u)
    return flagged, basis


def _cancellation_remainder(term, common_factor, min_order) -> list:
    """What cancelling ``common_factor`` leaves of the fitted ``term``,
    read-only: ``(factor, params)`` for every factor that stays, ``params``
    being its param vector after the reduction. The reduction is the one
    ``simplify_equation`` performs in this pass: the factor's power drops by
    ``min_order`` (its lowest power across the fitted terms), and the factor
    goes where that leaves 0; the other factors are untouched."""
    remainder = []
    for factor in term.structure:
        params = factor.params
        if factor.structural_label_without_power == common_factor:
            params = np.array(params, copy=True)
            powers = [i for i in factor.params_description
                      if factor.params_description[i]["name"] == "power"]
            for i in powers:
                params[i] = params[i] - min_order
            if any(params[i] == 0 for i in powers):
                continue
        remainder.append((factor, params))
    return remainder


def _remainder_labels(remainder) -> frozenset:
    """The ``Term.factors_labels`` a reduced term will carry: each factor's
    ``Factor.structural_label``, read on a stand-in holding its reduced
    params."""
    return frozenset(
        (factor.cache_label[0],
         Factor._quantized_params(SimpleNamespace(
             label=factor.label, params=params,
             params_description=factor.params_description,
             equality_ranges=factor.equality_ranges)))
        for factor, params in remainder)


def _cancellation_leaves_no_derivative(objective: Equation, nonzero_terms,
                                       common_factor, min_order) -> bool:
    """True when cancelling ``common_factor`` out of ``nonzero_terms`` (the
    fitted terms, target last) would leave NO term of ``objective.structure``
    with a derivative of the equation's variable -- the state in which the
    next pass used to call ``restore_property`` for a random derivative term.

    The reduction is :func:`_cancellation_remainder`'s; the zero-weight terms
    are untouched. The derivative test is ``Term.contains_deriv`` itself --
    the term sweep's eligibility test and the entry restore's -- read on the
    factors that would remain, so a cancellation can also make a term
    eligible (``u'*u''`` sheds ``u'`` into ``u''``). Whether the TARGET keeps
    its derivative does not matter: the next pass selects among the terms
    that carry one."""
    variable = objective.main_var_to_explain
    remainders = {id(term): _cancellation_remainder(term, common_factor, min_order)
                  for term in nonzero_terms}

    for term in objective.structure:
        if id(term) in remainders:
            term = SimpleNamespace(structure=[factor for factor, _ in remainders[id(term)]])
        if Term.contains_deriv(term, variable):
            return False
    return True


def _cancellation_leaves_no_valid_form(objective: Equation, nonzero_terms,
                                       common_factor, min_order) -> bool:
    """True when the clean-up after cancelling ``common_factor`` out of
    ``nonzero_terms`` (the fitted terms, target last) would decline the
    candidate. Read-only: ``simplify_equation`` asks before it reduces, as the
    reduction runs in place and cannot be undone.

    The clean-up is ``simplify_equation``'s, in its order. The zero-weight
    terms a reduced term now duplicates go first; that never reaches the
    floor, as the fitted terms alone make two. Each fitted feature left with
    no meaningful factor goes next, and a drop below two terms is the
    decline. A target left with no meaningful factor (or none at all) is the
    decline too, as the target cannot be dropped. Nothing else is dropped: no
    two fitted terms can duplicate each other after the reduction, as they
    would have before it. The tests are the clean-up's own,
    ``Term.contains_meaningful`` and ``Term.factors_labels``, read on what the
    reduction would leave (:func:`_cancellation_remainder`)."""
    remainders = [_cancellation_remainder(term, common_factor, min_order)
                  for term in nonzero_terms]
    reduced_labels = {_remainder_labels(remainder) for remainder in remainders}
    nonzero_ids = {id(term) for term in nonzero_terms}
    left = len(objective.structure) - sum(
        1 for term in objective.structure
        if id(term) not in nonzero_ids and term.factors_labels in reduced_labels)

    def meaningful(remainder) -> bool:
        return Term.contains_meaningful(
            SimpleNamespace(structure=[factor for factor, _ in remainder]))

    *features, target = remainders
    for remainder in features:
        if not meaningful(remainder):
            if left <= 2:
                return True
            left -= 1
    return not meaningful(target)


def _structure_snapshot(equation: Equation):
    """What the rewrites of ``simplify_equation`` can change in ``equation``,
    for :func:`_restore_structure`. The scrubs and the collision clean-up
    replace the term list; the cancellation and the degree reduction rewrite
    a term in place, its factor list and its factors' powers (``set_param``
    writes the params array in place). Nothing else of a Term or a Factor is
    written and nothing is drawn, so copies of the two lists and of each
    params array hold it all: a few small copies, and no draw."""
    return (list(equation.structure),
            [(term, list(term.structure),
              [(factor, factor.params.copy()) for factor in term.structure])
             for term in equation.structure])


def _restore_structure(equation: Equation, snapshot) -> None:
    """Put ``equation`` back as :func:`_structure_snapshot` read it: the same
    Term and Factor objects in their places, with their params. Written
    through the paths the rewrites use, so the memoized labels and saved
    evaluations go with them (the ``Factor.params`` setter,
    ``Term.resetSavedState``, ``Equation.reset_for_structure_change``)."""
    structure, terms = snapshot
    for term, factors, params in terms:
        changed = (len(term.structure) != len(factors)
                   or any(now is not then for now, then in zip(term.structure, factors)))
        for factor, values in params:
            if not np.array_equal(factor.params, values):
                factor.params = values
                changed = True
        if changed:
            term.structure = factors
            term.resetSavedState()
    equation.structure = structure
    equation.reset_for_structure_change()


def _drop_term(equation: Equation, term, *, min_terms: int = 2) -> str:
    """Remove the NON-target ``term`` from ``equation.structure`` together
    with its weight slot -- the drop half of ``_regen_or_drop_term``, which
    the scrubs of ``simplify_equation`` use on their own: they never redraw.

    Refuses to go below ``min_terms`` (``'floor'``, nothing removed) and to
    remove the RPS target (``'target'``); ``'dropped'`` otherwise. No manual
    ``target_idx`` decrement: the identity-tracked target follows its Term.
    Both weight vectors that are up lose the matching slot, so they keep
    describing the structure they are indexed against
    (``Equation._validate_weight_layout``).
    """
    target_term = equation.target
    if target_term is not None and term is target_term:
        equation._invalidate_label_cache()
        return 'target'
    if len(equation.structure) <= min_terms:
        equation._invalidate_label_cache()
        return 'floor'
    # Capture the dropped term's weight slot BEFORE mutating the structure.
    drop_idx = next((j for j, t in enumerate(equation.structure) if t is term), None)
    tgt_idx = equation.target_idx
    equation.structure = [t for t in equation.structure if t is not term]
    # Kept in step even though every caller drops the fit right after: a
    # vector one slot too long would be off by one for every term past the
    # dropped one if it ever reached ``remove_zero_terms``.
    if drop_idx is not None and tgt_idx is not None and drop_idx != tgt_idx:
        if getattr(equation, 'weights_internal_evald', False):
            wpos = equation.weight_index(drop_idx, tgt_idx)
            equation.weights_internal = np.delete(np.asarray(equation.weights_internal), wpos)
        if getattr(equation, 'weights_final_evald', False):
            wpos = equation.weight_index(drop_idx, tgt_idx)
            equation.weights_final = np.delete(np.asarray(equation.weights_final), wpos)
    equation._invalidate_label_cache()
    return 'dropped'


def _regen_or_drop_term(equation: Equation, term, *, max_iter: int = 100,
                        min_terms: int = 2,
                        stats_name: str = 'simplify_equation.regen_or_drop') -> str:
    """Make ``equation.structure`` unique w.r.t. ``term`` by regenerating
    ``term`` up to ``max_iter`` times; if it is still empty / non-meaningful
    / a duplicate, DROP it from the structure (:func:`_drop_term`).

    This is the *regenerate-n-then-drop* policy, deliberately distinct from
    the *keep-or-revert* ``retry_until_unique`` policy used by
    ``Equation.__init__`` and the mutation operators. ``max_iter == 0`` means
    "drop immediately if unacceptable" (no regeneration) -- the only form
    ``simplify_equation`` uses, since right-part selection draws no terms. The
    regenerating form serves the system rule's dedup (``_reroll_term``).

    The acceptability predicate ranges over the FULL structure, so a
    duplicate against a zero-weight candidate elsewhere is caught too. The
    RPS target is never dropped: if ``term`` is the target AND a duplicate,
    the OTHER member of its duplicate group is dropped instead; if the
    target is merely empty/non-meaningful, ``'target'`` is returned for the
    caller to handle. Refuses to drop below ``min_terms`` (returns
    ``'floor'``). On a drop, ``target_idx`` is reindexed exactly as in
    ``Equation.remove_zero_terms``.

    Returns one of ``'ok'`` (already acceptable), ``'regenerated'``,
    ``'dropped'``, ``'target'``, ``'floor'``.
    """
    idx = next((j for j, t in enumerate(equation.structure) if t is term), None)
    if idx is None:
        return 'ok'  # already dropped earlier in this pass

    def _acceptable():
        if len(term.structure) == 0 or not term.contains_meaningful():
            return False
        signatures = {t.factors_labels for t in equation.structure}
        return len(signatures) == len(equation.structure)

    cap = max_iter if max_iter > 0 else 1
    if _acceptable():
        _loop_stats.record(stats_name, 1, cap)
        return 'ok'

    attempts = 0
    for _ in range(max_iter):
        attempts += 1
        term.randomize()
        term.resetSavedState()
        if _acceptable():
            _loop_stats.record(stats_name, attempts, cap)
            equation._invalidate_label_cache()
            return 'regenerated'
    _loop_stats.record(stats_name, max(attempts, 1), cap)

    # Exhausted (or max_iter == 0): drop the offending term, if legal.
    target_term = equation.target          # the Term, or None
    drop_term = term
    if target_term is not None and term is target_term:
        # Can't drop the RPS target. If it duplicates another term, drop
        # that other (non-target) member; if it is merely empty/non-
        # meaningful, leave it for the caller to resolve.
        my_label = term.factors_labels
        other = next((t for t in equation.structure
                      if t is not term and t.factors_labels == my_label), None)
        if other is None:
            equation._invalidate_label_cache()
            return 'target'
        drop_term = other
    # ``drop_term`` is never the target: the branch above reroutes a target
    # collision to the other duplicate.
    return _drop_term(equation, drop_term, min_terms=min_terms)
