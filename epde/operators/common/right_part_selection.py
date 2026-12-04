"""Original import paths for EPDE target selectors and research diagnostics."""

from epde.operators.common import system_target_selection
from epde.structure.evaluation_rows import resolve_context
from epde.operators.common.equation_target_selection import (
    DECLINED, RPS_OUTER_MAX_ITER, EqRightPartSelector, RandomRHPSelector, loDs_to_DoLs,
    _cancellation_leaves_no_derivative, _cancellation_leaves_no_valid_form, _cancellation_remainder,
    _drop_term, _flag_dependent_columns, _regen_or_drop_term, _remainder_labels,
    _restore_structure, _structure_snapshot,
)
from epde.operators.common.fit_rules import (
    _LIN_DEP_RTOL, _ensure_own_derivative, _mark_unassignable, _pruned_to_reducible, _related_to_target,
    _rps_declined, _subset_rank_deficient, _subset_reducible, _term_divides,
)
from epde.operators.common.objectives import amplification_ratio
from epde.operators.common.system_target_selection import (
    MAX_ASSIGNMENT_COLUMNS, MAX_ASSIGNMENT_SUBSETS, MAX_SYSTEM_VARIANTS, SoEqRightPartSelector,
    _Candidate, _ScreenCallState, _admissible_front, _apply_assignment, _break_equation_duplication,
    _break_target_leak, _capped_masks, _carries_target_of, _equation_variants,
    _equations_share_active_structure, _nondominated_systems, _pareto_mask_2d, _reroll_term,
    _reserved_target_signature, _sector_pick, _use_dyad_memo,
)


def __getattr__(name):
    if name == '_DYAD_MEMO':
        return getattr(system_target_selection, name)
    if name == '_SUPER_GRAM_FAILURE_REPORTED':
        return getattr(resolve_context(), 'super_gram_failure_reported', False)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
