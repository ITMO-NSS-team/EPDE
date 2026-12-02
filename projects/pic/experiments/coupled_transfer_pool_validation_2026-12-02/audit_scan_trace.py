"""Verify the clocked opportunity trace and actual first-fit linkage."""

from collections import Counter


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(trace, first_events):
    telemetry = trace['clocked_reorientation_scans']
    details = telemetry['details']
    events = telemetry['events']
    checkpoints = trace['checkpoints']
    counts = Counter()
    offers = {}
    legal = set()
    first_distinct_offer = None
    ordered_scans = 0
    clocks = (0, 0, 0)

    for scan_id, phase, after_epoch, logical_calls, handovers, detail_id in events:
        current = (after_epoch, logical_calls, handovers)
        require(all(a <= b for a, b in zip(clocks, current, strict=True)), 'Scan clocks moved backward')
        require(after_epoch < len(checkpoints) and logical_calls <= checkpoints[-1]['calls']
                and handovers <= checkpoints[-1]['system_events'], 'Scan lies beyond the recorded search')
        require(0 <= detail_id < len(details), 'Invalid scan detail ID')
        detail = details[detail_id]
        counts[phase] += 1
        if phase == 'exact_duplicate':
            ordered_scans += 1
            require(scan_id == ordered_scans, 'Exact duplicate IDs are not monotonic')
        else:
            require(1 <= scan_id <= ordered_scans, 'Scan stage lacks its exact duplicate')
            require(detail['source_slot'] != detail['destination_slot'], 'Scan did not cross equation slots')
        if phase == 'compatible_support' and detail['distinct_pool_wrappers']:
            counts['distinct_compatible_support'] += 1
        if phase == 'legal_target':
            legal.add((scan_id, detail_id))
        if phase == 'offered':
            require((scan_id, detail_id) in legal and scan_id not in offers,
                    'Scan offered a target with no corresponding legal decision')
            offers[scan_id] = (current, detail)
            if detail['distinct_pool_wrappers']:
                counts['distinct_wrapper_offer'] += 1
                if first_distinct_offer is None:
                    first_distinct_offer = dict(scan_id=scan_id, clock=current, **detail)
        clocks = current

    require(ordered_scans == telemetry['scans'] and dict(counts) == telemetry['counts'],
            'Clocked scan counts do not match events')
    attempt_scans = set()
    first_distinct_fit = None
    end_work = checkpoints[-1]['calls']
    for attempt in trace['attempts']:
        origin = attempt['provenance']
        scan_id = origin['scan_id']
        require(scan_id in offers and scan_id not in attempt_scans,
                'First-fit attempt does not identify one recorded offer')
        clock, detail = offers[scan_id]
        require(all(detail[name] == origin[name] for name in detail),
                'Actual fitting changed the recorded offer metadata')
        require(attempt['after_epoch'] >= clock[0] and clock[1] <= attempt['start_call']
                <= attempt['end_call'] <= end_work and attempt['start_system_events'] >= clock[2],
                'Fitting precedes its scan or extends beyond the search')
        attempt_scans.add(scan_id)
        if origin['distinct_pool_wrappers'] and first_distinct_fit is None:
            first_distinct_fit = dict(scan_id=scan_id, attempt=attempt['index'],
                                     calls=attempt['start_call'], after_epoch=attempt['after_epoch'],
                                     handover_events=attempt['start_system_events'])
    require(attempt_scans == set(offers), 'Some offered scans have no completed fitting attempt')

    by_equation = {}
    for name, outcome in first_events['equations'].items():
        cutoff = outcome['first_fit']['calls']
        scoped = Counter(phase for _, phase, _, calls, _, _ in events if calls < cutoff)
        by_equation[name] = dict(first_fit_call=cutoff, stages_before_fit=dict(scoped))
    return dict(
        counts=dict(counts), first_distinct_wrapper_offer=first_distinct_offer,
        first_distinct_wrapper_fit=first_distinct_fit, equation_fit_cutoffs=by_equation,
    )
