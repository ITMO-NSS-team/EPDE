"""Shared structures, inclusion minima and full vector comparisons."""
from collections import Counter
from itertools import combinations
import math

import numpy as np

from epde.optimizers.pareto import nondominated_mask
from .fit import _scalar


class StructuralIntersector:
    """Intersect observed supports before minimizing, separately in each chart.

    A chart has one physical target, units, admissible library and objective layout.
    Each record maps frozensets of hashable term IDs to status and objectives.
    A missing support is unknown. A failed optimizer does not certify exclusion.
    """

    @staticmethod
    def intersect(records, *, aggregation="full", include_size=True):
        """Return both the inclusion-minimal front and the full witness front.

        For complexity-free objectives pass include_size=False and read
        full_front. Use the same objective layout for every record.
        """
        if not isinstance(include_size, bool):
            raise TypeError("include_size must be boolean")
        if aggregation not in ("full", "worst_record"):
            raise ValueError("Choose full or worst_record for objective reporting")
        if not records:
            raise ValueError("Provide at least one record")
        supports = dict.fromkeys(h for rows in records.values() for h in rows)
        states, objectives, diagnostics = {}, {}, {}
        width = None
        for support in supports:
            if not isinstance(support, frozenset):
                raise TypeError("Supports must be frozensets of term identities")
            labels, scores = {}, []
            for key, rows in records.items():
                entry = rows.get(support)
                if entry is None:
                    labels[key] = "unresolved"
                    continue
                status = entry["status"]
                if status not in ("witness", "excluded", "unresolved"):
                    raise ValueError("Unknown compatibility status")
                labels[key] = status
                if status == "witness":
                    values = tuple(_scalar(v) for v in entry["objectives"])
                    if not values or not all(map(math.isfinite, values)):
                        raise ValueError("Witnesses require finite objective vectors")
                    if width is None:
                        width = len(values)
                    if len(values) != width:
                        raise ValueError("Incompatible objective dimensions in one chart")
                    scores.append(values)
            counts = Counter(labels.values())
            diagnostics[support] = dict(labels=labels, witnesses=counts["witness"],
                                        missing=tuple(k for k, r in records.items() if support not in r))
            if counts["excluded"]:
                states[support] = "excluded"
            elif counts["unresolved"]:
                states[support] = "unresolved"
            else:
                states[support] = "witness"
                values = (tuple(max(col) for col in zip(*scores)) if aggregation == "worst_record"
                          else tuple(v for entry in scores for v in entry))
                objectives[support] = (len(support), *values) if include_size else values

        # Minimality among witnesses differs from a proof over all subsets.
        # Traverse the smaller of observed sets and the strict power set.
        def below(h, pool):
            if (1 << len(h)) > len(pool):
                yield from (g for g in pool if g < h)
            else:
                for n in range(len(h)):
                    for subset in combinations(h, n):
                        g = frozenset(subset)
                        if g in pool:
                            yield g

        minimal, provisional, conflicts = [], [], []
        excluded = {h for h, s in states.items() if s == 'excluded'}
        # A nonminimal witness contains a minimal one. Visit by cardinality
        # only for this set operation, then restore the input order.
        antichain = set()
        for h in sorted(objectives, key=len):
            if next(below(h, antichain), None) is not None:
                continue
            antichain.add(h)
        for h in objectives:
            if h not in antichain:
                continue
            minimal.append(h)
            if sum(1 for _ in below(h, excluded)) != (1 << len(h)) - 1:
                provisional.append(h)
        for h, state in states.items():
            if state == "excluded":
                conflicts.extend((g, h) for g in below(h, objectives))
        record_conflicts = {}
        for key, rows in records.items():
            accepted = {h for h, row in rows.items() if row['status'] == 'witness'}
            record_conflicts[key] = tuple((g, h) for h, row in rows.items()
                                          if row['status'] == 'excluded' for g in below(h, accepted))
        def pareto(keys):
            if not keys:
                return ()
            mask = nondominated_mask(np.asarray([objectives[h] for h in keys], dtype=float))
            return tuple(h for h, keep in zip(keys, mask) if keep)

        return dict(states=states, diagnostics=diagnostics, objectives=objectives,
                    minimal=tuple(minimal), provisional=tuple(provisional),
                    front=pareto(minimal), full_front=pareto(objectives),
                    nesting_conflicts=tuple(conflicts),
                    record_nesting_conflicts=record_conflicts)
