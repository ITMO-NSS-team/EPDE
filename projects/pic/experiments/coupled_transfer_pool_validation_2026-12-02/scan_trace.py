"""Keep clocked, label-blind decisions from the cross-slot search observer."""

from collections import Counter
import json


class ScanTrace:
    def __init__(self, clock):
        self.clock = clock
        self.scans = 0
        self.events = []
        self.counts = Counter()
        self._detail_ids = {}
        self.details = []

    def record(self, phase, scan_id, source_slot, destination_slot, distinct_pool_wrappers, target):
        if phase == 'exact_duplicate':
            if scan_id is not None:
                raise ValueError('An exact duplicate starts a new scan')
            self.scans += 1
            scan_id = self.scans
        elif scan_id is None or not 1 <= scan_id <= self.scans:
            raise ValueError('A scan stage has no exact duplicate provenance')
        details = dict(source_slot=source_slot, destination_slot=destination_slot,
                       distinct_pool_wrappers=distinct_pool_wrappers, target=target)
        encoded = json.dumps(details, sort_keys=True, separators=(',', ':'), allow_nan=False)
        detail_id = self._detail_ids.get(encoded)
        if detail_id is None:
            detail_id = len(self.details)
            self.details.append(details)
            self._detail_ids[encoded] = detail_id
        self.counts[phase] += 1
        if phase == 'compatible_support' and distinct_pool_wrappers:
            self.counts['distinct_compatible_support'] += 1
        if phase == 'offered' and distinct_pool_wrappers:
            self.counts['distinct_wrapper_offer'] += 1
        self.events.append((scan_id, phase, *self.clock(), detail_id))
        return scan_id

    def snapshot(self):
        return dict(
            schema=1, scans=self.scans, counts=dict(self.counts), details=self.details, events=self.events,
            event_columns=['scan_id', 'phase', 'after_epoch', 'logical_calls', 'handover_events', 'detail_id'],
        )
