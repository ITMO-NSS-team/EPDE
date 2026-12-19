"""Portable observations of native search decisions, scoped to one discovery."""
from copy import deepcopy
from hashlib import sha256
import json
import weakref

import numpy as np

from epde.interface.results import _front_positions, _json_value, _system, _term
from epde.operators.common.fit_rules import _rps_declined


def _key(record):
    # Hash the portable spelling, including concrete floating point parameters,
    # objective coordinates and ordering. Never round a fitted identity.
    return sha256(json.dumps(record, sort_keys=True, separators=(',', ':')).encode()).digest()


class CandidateHistory:
    def __init__(self, objectives):
        self.single = not objectives.multiobjective_mode
        metric = objectives.single_objective_metric if self.single else objectives.second_objective
        self.needs_stability = metric == 'instability'
        self.epoch = 0
        self.supports = []
        self.proposals = []
        self.systems = []
        self.events = []
        self._support_ids = {}
        self._system_ids = {}
        self._family_ids = {}
        self._bindings = {}
        self._active_ids = None
        self.analysis = None
        self.intersection = None

    def _bind(self, system, proposal_id, system_id=None, fit_id=None):
        # Native objects can be mutated, copied and collected within one retry
        # loop. Their structural equality and id alone cannot identify a fit.
        key = id(system)
        bindings = self._bindings
        ref = weakref.ref(system, lambda _: bindings.pop(key, None))
        bindings[key] = (ref, proposal_id, system_id, fit_id)

    def _bound(self, system):
        entry = self._bindings.get(id(system))
        if entry is not None and entry[0]() is system:
            return entry[1:]
        return None, None, None

    def __getstate__(self):
        # The checkpoint's pickler preserves shared references to population
        # members. Rebuild weak identity bindings in the destination process.
        state = vars(self).copy()
        state['_bindings'] = [(system, *entry[1:]) for entry in self._bindings.values()
                              if (system := entry[0]()) is not None]
        return state

    def __setstate__(self, state):
        bindings = state.pop('_bindings')
        vars(self).update(state)
        self._bindings = {}
        for system, proposal_id, system_id, fit_id in bindings:
            self._bind(system, proposal_id, system_id, fit_id)

    def _event(self, action, source, proposal_id, system_id=None, fit_id=None):
        self.events.append(dict(epoch=self.epoch, action=action, source=source,
                                proposal_id=proposal_id, system_id=system_id, fit_id=fit_id))

    def offer(self, system, source):
        equations = []
        for eq in system.vals:
            proposal = dict(variable=eq.main_var_to_explain, target_index=eq.target_idx,
                            terms=[_term(term) for term in eq.structure])
            gene = getattr(eq, '_plain_genes', None)
            if gene:
                # The inherited target gene can survive a cleared target pointer.
                proposal['target_gene'] = _json_value(sorted(gene['target']))
            equations.append(proposal)
        key = _key(equations)
        support_id = self._support_ids.get(key)
        if support_id is None:
            support_id = self._support_ids[key] = len(self.supports)
            self.supports.append(dict(id=support_id, equations=equations))
        proposal_id = len(self.proposals)
        self.proposals.append(dict(id=proposal_id, support_id=support_id))
        self._bind(system, proposal_id)
        self._event('offered', source, proposal_id)

    def link(self, parent, variant, same_fit):
        proposal_id, system_id, fit_id = self._bound(parent)
        self._bind(variant, proposal_id, system_id if same_fit else None,
                   fit_id if same_fit else None)

    def _record(self, system, record=None):
        record = _system(system) if record is None else record
        family = system.equations_labels
        family_id = self._family_ids.setdefault(family, len(self._family_ids))
        record = dict(record, family_id=family_id, stamped=any(_rps_declined(eq) for eq in system.vals))
        key = _key(record)
        system_id = self._system_ids.get(key)
        if system_id is None:
            system_id = self._system_ids[key] = len(self.systems)
            self.systems.append(dict(id=system_id, **record))
            if getattr(self, 'analysis', None) is not None and not record['stamped']:
                self.analysis.record(system_id, system)
        return system_id

    def fitted(self, system, source):
        # Selectors can return a partial fit or a failure stamp. Reading some
        # objective functions before the corresponding filler ran would raise.
        if not all(eq.weights_final_evald and eq.target_idx is not None and eq.fitness_calculated
                   and eq.fitness_value is not None and not _rps_declined(eq)
                   and (not self.needs_stability or eq.stability_calculated) for eq in system.vals):
            proposal_id, previous_id, _ = self._bound(system)
            if previous_id is not None:
                self._bind(system, proposal_id)
            return
        system_id = self._record(system)
        proposal_id, previous_id, fit_id = self._bound(system)
        if fit_id is None or system_id != previous_id:
            fit_id = len(self.events)
            self._event('fitted', source, proposal_id, system_id, fit_id)
            self._bind(system, proposal_id, system_id, fit_id)

    def outcome(self, system, action, source):
        self._event(action, source, *self._bound(system))

    def set_active_population(self, systems):
        # NSGA-II expands its public result to include its archive after the
        # final truncation. Preserve the actual survivors before that happens.
        self._active_ids = [self._record(system) for system in systems]

    def export(self, terminal, records, active):
        terminal_ids = [self._record(system, record) for system, record in zip(terminal, records)]
        active_ids = self._active_ids
        if active_ids is None:
            active_ids = [self._record(system) for system in active]
        if self.single:
            # Use the native single-objective aggregate among measured fits.
            eligible = [(float(np.sum(s['objectives'])), s['id']) for s in self.systems
                        if not s['stamped'] and np.isfinite(s['objectives']).all()]
            best = min((score for score, _ in eligible), default=None)
            cumulative = [sid for score, sid in eligible if score == best]
            terminal_front, active_front = terminal_ids[:1], active_ids[:1]
        else:
            measured = [s for s in self.systems if not s['stamped']]
            cumulative = [measured[i]['id'] for i in _front_positions(measured)]
            terminal_front = [terminal_ids[i] for i in _front_positions(records)]
            active_records = [self.systems[i] for i in active_ids]
            active_front = [active_ids[i] for i in _front_positions(active_records)]
        if getattr(self, 'analysis', None) is not None:
            self.intersection = self.analysis.report()
        extra = {} if getattr(self, 'intersection', None) is None else {'intersection': self.intersection}
        return deepcopy(dict(**extra, supports=self.supports, proposals=self.proposals, systems=self.systems,
                             events=self.events, cumulative_front_ids=cumulative,
                             terminal_ids=terminal_ids, terminal_front_ids=terminal_front,
                             active_ids=active_ids, active_front_ids=active_front))
