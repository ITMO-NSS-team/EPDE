"""Index fitted equation variants and actual handed systems from an EPDE archive."""

import argparse
from collections import defaultdict
import gzip
import io
import json
import math
from pathlib import Path
import tempfile

import numpy as np


# Archive rejection sentinels from EPDE's fit observer.
LOSS_NAN_VAL = 1e7
TRIG_FREQUENCY = {('sin', 'freq'), ('cos', 'freq')}
COLLECTIONS = {'equation': 'equations', 'family': 'families', 'system': 'systems'}


def term_family(term):
    """Ignore continuous trig frequency while keeping discrete factor semantics."""
    return tuple(sorted(
        (label, tuple(sorted(
            (parameter, value) for parameter, value in parameters
            if (label, parameter) not in TRIG_FREQUENCY
        )))
        for label, parameters in term
    ))


def family_key(slot, terms):
    """An equation slot and its unordered effective term multiset."""
    return slot, tuple(sorted(map(term_family, terms)))


def point_family_keys(archive):
    """Return hashable family keys in the archive's original point ID order."""
    return _point_keys(archive['points'], list(map(term_family, archive['labels'])))


def _point_keys(points, terms):
    return [
        (slot, tuple(sorted(terms[term] for term, coefficient in pairs if coefficient != 0)))
        for slot, _, pairs, _, _, _ in points
    ]


def pareto_witnesses(values):
    """Return a front mask and one strict front witness index per excluded row."""
    rows = np.asarray(values, dtype=float)
    if rows.ndim != 2 or not rows.shape[1] or not np.isfinite(rows).all():
        raise ValueError('Pareto comparison requires a finite objective matrix')
    unique, inverse = np.unique(rows, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    ranks = np.arange(len(unique))
    witness = np.full(len(unique), -1, dtype=int)
    if unique.shape[1] == 1:
        witness[1:] = 0
    elif unique.shape[1] == 2 and len(unique):
        minimum = np.minimum.accumulate(unique[:, 1])
        new_minimum = np.r_[True, minimum[1:] < minimum[:-1]]
        predecessors = np.maximum.accumulate(np.where(new_minimum, ranks, -1))
        witness[~new_minimum] = predecessors[~new_minimum]
    else:
        # np.unique sorts lexicographically. Only an earlier front row can
        # dominate a later row, and every pair of unique vectors differs.
        pending = ranks
        while len(pending):
            rank, pending = pending[0], pending[1:]
            dominated = pending
            for coordinate in range(1, unique.shape[1]):
                dominated = dominated[unique[dominated, coordinate] >= unique[rank, coordinate]]
                if not len(dominated):
                    break
            if len(dominated):
                witness[dominated] = rank
                pending = pending[witness[pending] < 0]
    first_id = np.full(len(unique), len(rows), dtype=int)
    np.minimum.at(first_id, inverse, np.arange(len(rows)))
    witnesses = witness[inverse]
    excluded = witnesses >= 0
    witnesses[excluded] = first_id[witnesses[excluded]]
    return ~excluded, witnesses


def clock_stamp(event):
    """Keep enough coordinates to locate and order a captured event."""
    return {field: event[field] for field in (
        'kind', 'index', 'proposal', 'calls', 'extra_fits', 'elapsed_seconds', 'phase'
    ) if field in event}


def first_stamp(stamps):
    return min((stamp for stamp in stamps if stamp is not None), key=lambda stamp: (
        stamp.get('index', math.inf), stamp.get('work', math.inf),
        stamp.get('elapsed_seconds', math.inf), stamp.get('calls', math.inf),
    ), default=None)


def stage_stamps(archive, provenance, keys, system_ids):
    """Read clocks with source IDs, using null for unavailable first stamps."""
    fits, handovers, proposals, attempts, system_proposals = {}, {}, {}, {}, {}
    if provenance is not None:
        if provenance.get('schema') != 1:
            raise ValueError('Unsupported capture schema')
        for capture_key, archive_key in (
            ('dataset', 'system'), ('seed', 'seed'), ('noise_percent', 'noise_percent')
        ):
            if provenance.get(capture_key) != archive.get(archive_key):
                raise ValueError(f'Capture does not match archive {archive_key}')
        labels = list(map(term_family, provenance['proposal_labels']))
        observed_keys = set(key for key in keys if key is not None)
        for event in provenance['events']:
            kind = event['kind']
            if kind == 'fit' and event.get('first'):
                point = event['point']
                native = archive['points'][point]
                if native[0] != event['slot'] or native[5] != event['calls'] or point in fits:
                    raise ValueError('Captured first fit differs from archive')
                fits[point] = clock_stamp(event)
            elif kind == 'handover' and event.get('first'):
                system = system_ids[tuple(event['combo'])]
                if system in handovers:
                    raise ValueError('Captured first handover is repeated')
                handovers[system] = clock_stamp(event)
            elif kind == 'proposal':
                offered = tuple(
                    (eq['slot'], tuple(sorted(labels[term] for term in eq['terms'])))
                    for eq in event['equations']
                )
                for key in offered:
                    if key in observed_keys and key not in proposals:
                        proposals[key] = clock_stamp(event)
                if offered not in system_proposals and all(key in observed_keys for key in offered):
                    system_proposals[offered] = clock_stamp(event)
            elif kind == 'linear_attempt':
                key = event['slot'], tuple(sorted(labels[term] for term in event['terms']))
                if key in observed_keys and key not in attempts:
                    attempts[key] = dict(clock_stamp(event), cached=event.get('cached'))
        if len(fits) != len(archive['points']) or len(handovers) != len(system_ids):
            raise ValueError('Capture omits archived first fits or handovers')

    op = archive.get('operator', {})
    fit_work = op.get('full_cost', [])
    fit_seconds = op.get('fit_elapsed', [])
    for point, row in enumerate(archive['points']):
        call = row[5]
        stamp = fits.setdefault(point, {'kind': 'archive_fit', 'calls': call})
        if 1 <= call <= len(fit_work):
            stamp['work'] = fit_work[call - 1]
        if 1 <= call <= len(fit_seconds):
            stamp.setdefault('elapsed_seconds', fit_seconds[call - 1])
    system_work = op.get('system_cost', [])
    system_seconds = op.get('system_elapsed', [])
    for system in system_ids.values():
        if system < len(system_work) or system < len(system_seconds):
            stamp = handovers.setdefault(system, {'kind': 'archive_handover'})
            if system < len(system_work):
                stamp['work'] = system_work[system]
            if system < len(system_seconds):
                stamp.setdefault('elapsed_seconds', system_seconds[system])
    return fits, handovers, proposals, attempts, system_proposals


def _score_rows(archive, scored, systems, valid):
    if scored is None:
        names = [f'training_{metric}_{slot}' for slot in archive['variables'] for metric in ('wape', 'dyad')]
        objectives = [
            [value for point in combo for value in archive['points'][point][3:5]]
            if all(valid[point] for point in combo) else None
            for combo in systems
        ]
        return names, objectives, set()

    for scored_key, archive_key in (('dataset', 'system'), ('seed', 'seed'), ('arm', 'arm')):
        if scored_key in scored and scored[scored_key] != archive.get(archive_key):
            raise ValueError(f'Scores do not match archive {archive_key}')
    names = scored['objective_names']
    objectives = [None] * len(systems)
    registered = set()
    for row in scored['systems']:
        source_id = row['id']
        if (not 0 <= source_id < len(systems) or objectives[source_id] is not None
                or tuple(row['points']) != systems[source_id]
                or not all(valid[point] for point in systems[source_id])):
            raise ValueError(f'Invalid or inconsistent scored system ID {source_id}')
        if len(row['objectives']) != len(names):
            raise ValueError(f'Wrong number of objectives on system {source_id}')
        objectives[source_id] = row['objectives']
        if row.get('registered'):
            registered.add(source_id)
    return names, objectives, registered


def build_catalog(archive, scored=None, *, source=None, score_source=None, provenance=None,
                  provenance_source=None):
    """Build a browseable source-ID index with a full exact numerical Pareto front."""
    points = archive['points']
    term_keys = list(map(term_family, archive['labels']))
    terms = list(dict.fromkeys(term_keys))
    term_ids = {term: index for index, term in enumerate(terms)}
    valid = [
        all(math.isfinite(value) and value < LOSS_NAN_VAL for value in point[3:5])
        and all(math.isfinite(coefficient) for _, coefficient in point[2])
        for point in points
    ]
    keys = [key if ok else None for key, ok in zip(_point_keys(points, term_keys), valid)]
    combos = list(map(tuple, archive['systems']))
    system_ids = {combo: system for system, combo in enumerate(combos)}
    if len(system_ids) != len(combos):
        raise ValueError('Archived handover IDs must represent distinct equation tuples')
    fits, handovers, proposals, attempts, system_proposals = stage_stamps(
        archive, provenance, keys, system_ids
    )

    families, family_ids = [], {}
    deletions = defaultdict(list)
    equations = []
    for point, (slot, target, pairs, wape, dyad, _) in enumerate(points):
        key = keys[point]
        family = None
        if key is not None:
            if key not in family_ids:
                family_ids[key] = len(families)
                support = sorted(term_ids[term] for term in key[1])
                families.append(dict(slot=slot, terms=support, equation_ids=[],
                                     first_proposal=proposals.get(key),
                                     first_linear_attempt=attempts.get(key)))
                reduced = {tuple(support[:i] + support[i + 1:]) for i in range(len(support))}
                for signature in sorted(reduced):
                    deletions[slot, signature].append(family_ids[key])
            family = family_ids[key]
            families[family]['equation_ids'].append(point)
        equations.append(dict(slot=slot, family_id=family, target=target, coefficients=pairs,
                              training_wape=wape, training_dyad=dyad, first_fit=fits[point],
                              handover_system_ids=[]))

    names, objectives, registered = _score_rows(archive, scored, combos, valid)
    eligible = [system for system, row in enumerate(objectives) if row is not None]
    mask, witnesses = pareto_witnesses(
        np.asarray([objectives[system] for system in eligible]).reshape(len(eligible), len(names))
    )
    front = [system for system, keep in zip(eligible, mask) if keep]
    if scored is not None and 'front_ids' in scored and sorted(scored['front_ids']) != front:
        raise ValueError('Recomputed numerical front differs from supplied score export')
    excluded = {system: eligible[other] for system, other in zip(eligible, witnesses) if other >= 0}
    systems = []
    for system, combo in enumerate(combos):
        if [points[point][0] for point in combo] != archive['variables']:
            raise ValueError(f'Incorrect dimensions or slot order on archived system {system}')
        for point in combo:
            equations[point]['handover_system_ids'].append(system)
        systems.append(dict(
            equation_ids=combo,
            objectives=objectives[system],
            registered=(system in registered) if scored is not None and objectives[system] is not None else None,
            front_witness_id=excluded.get(system),
            first_proposal=system_proposals.get(tuple(keys[point] for point in combo)),
            first_handover=handovers.get(system),
        ))
    for equation in equations:
        equation['first_handover'] = first_stamp(
            handovers.get(system) for system in equation['handover_system_ids']
        )
    for family in families:
        for stage in ('first_fit', 'first_handover'):
            family[stage] = first_stamp(equations[point][stage] for point in family['equation_ids'])

    return dict(
        schema=1, dataset=archive['system'], seed=archive.get('seed'), arm=archive.get('arm'),
        noise_percent=archive.get('noise_percent'), slots=archive['variables'],
        archive_source=str(source) if source is not None else None,
        score_source=str(score_source) if score_source is not None else None,
        provenance_source=str(provenance_source) if provenance_source is not None else None,
        provenance_hashes=None if provenance is None else {
            key: provenance.get(key) for key in ('capture_sha256', 'source_sha256')
        },
        stamp_semantics={
            'null': 'unknown timing or no matching stage observed',
            'first_proposal': 'first presented matching family support; fitted variants can have different origins',
            'first_linear_attempt': 'first linear request with matching family support',
            'first_fit': 'first explicit fit of this point ID or archive first-fit call',
            'first_handover': 'first recorded handover of the exact equation or system variant',
        },
        labels=archive['labels'], term_families=terms, families=families, equations=equations, systems=systems,
        deletion_index=[[slot, support, ids] for (slot, support), ids in deletions.items()],
        endpoint=scored.get('endpoint') if scored is not None else 'full',
        objective_names=names, front_ids=front,
        counts=dict(valid_fits=sum(valid), fit_variants=len(points), families=len(families),
                    handovers=len(systems), eligible_systems=len(eligible), front=len(front)),
    )


def neighbor_families(catalog, family_id):
    """Find single-term additions, deletions and substitutions in the same slot."""
    family = catalog['families'][family_id]
    slot, terms = family['slot'], tuple(family['terms'])
    by_support = {
        tuple(row['terms']): index for index, row in enumerate(catalog['families'])
        if row['slot'] == slot
    }
    by_deletion = {tuple(key): ids for current, key, ids in catalog['deletion_index'] if current == slot}
    reduced = {terms[:i] + terms[i + 1:] for i in range(len(terms))}
    substitutions = {index for key in reduced for index in by_deletion.get(key, ())}
    return dict(
        add=sorted(by_deletion.get(terms, ())),
        drop=sorted(by_support[key] for key in reduced if key in by_support),
        substitute=sorted(substitutions - {family_id}),
    )


def front_dominators(catalog, system_id):
    """Return every strict front witness of an eligible system on all coordinates."""
    row = catalog['systems'][system_id]['objectives']
    if row is None:
        return None
    result = []
    for witness in catalog['front_ids']:
        vector = catalog['systems'][witness]['objectives']
        if all(a <= b for a, b in zip(vector, row)) and any(a < b for a, b in zip(vector, row)):
            result.append(witness)
    return result


def read_json(path):
    path = Path(path)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf8') as stream:
        return json.load(stream)


def write_catalog(catalog, destination):
    """Atomically publish a gzip-compressed catalog using the requested path."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        stage = Path(temporary.name)
    try:
        with stage.open('wb') as compressed:
            with gzip.GzipFile(filename='', mode='wb', fileobj=compressed, mtime=0, compresslevel=3) as gzip_stream:
                with io.TextIOWrapper(gzip_stream, encoding='utf8') as stream:
                    json.dump(catalog, stream, allow_nan=False, separators=(',', ':'))
        stage.replace(destination)
    finally:
        stage.unlink(missing_ok=True)


def lookup(catalog, kind, source_id):
    collection = COLLECTIONS[kind]
    if not 0 <= source_id < len(catalog[collection]):
        raise ValueError(f'Unknown {kind} ID {source_id}')
    row = dict(id=source_id, **catalog[collection][source_id])
    if kind == 'system':
        row['family_ids'] = [catalog['equations'][point]['family_id'] for point in row['equation_ids']]
        row['on_front'] = source_id in catalog['front_ids']
        row['dominating_front_ids'] = front_dominators(catalog, source_id)
    elif kind == 'family':
        row['terms'] = [catalog['term_families'][term] for term in row['terms']]
        row['neighbors'] = neighbor_families(catalog, source_id)
    else:
        row['target_term'] = catalog['labels'][row['target']]
        row['coefficient_terms'] = [
            [catalog['labels'][term], coefficient] for term, coefficient in row['coefficients']
        ]
    return row


def browse(catalog, kind, *, slot=None, offset=0, limit=25):
    """List historical candidates without sorting on any individual objective."""
    if slot is not None and (kind == 'system' or slot not in catalog['slots']):
        raise ValueError('Slot filtering requires an archived equation or family slot')
    if offset < 0 or limit < 1:
        raise ValueError('Offset must be nonnegative and limit positive')
    matching = [
        index for index, row in enumerate(catalog[COLLECTIONS[kind]])
        if (slot is None or row['slot'] == slot) and (kind != 'equation' or row['family_id'] is not None)
    ]
    rows = []
    for index in matching[offset:offset + limit]:
        entry = catalog[COLLECTIONS[kind]][index]
        if kind == 'family':
            row = dict(slot=entry['slot'], fit_count=len(entry['equation_ids']),
                       terms=[catalog['term_families'][term] for term in entry['terms']])
        elif kind == 'equation':
            row = dict(slot=entry['slot'], family_id=entry['family_id'],
                       handover_count=len(entry['handover_system_ids']))
        else:
            row = {field: entry[field] for field in ('equation_ids', 'objectives', 'front_witness_id')}
        rows.append(dict(id=index, **row))
    return dict(total=len(matching), offset=offset, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    build = commands.add_parser('build')
    build.add_argument('archive', type=Path)
    build.add_argument('destination', type=Path)
    build.add_argument('--scored', type=Path)
    build.add_argument('--provenance', type=Path)
    summary = commands.add_parser('summary')
    summary.add_argument('catalog', type=Path)
    query = commands.add_parser('lookup')
    query.add_argument('catalog', type=Path)
    query.add_argument('kind', choices=COLLECTIONS)
    query.add_argument('id', type=int)
    listing = commands.add_parser('list')
    listing.add_argument('catalog', type=Path)
    listing.add_argument('kind', choices=COLLECTIONS)
    listing.add_argument('--slot')
    listing.add_argument('--offset', type=int, default=0)
    listing.add_argument('--limit', type=int, default=25)
    args = parser.parse_args()

    if args.command == 'build':
        result = build_catalog(
            read_json(args.archive), read_json(args.scored) if args.scored else None,
            source=args.archive, score_source=args.scored,
            provenance=read_json(args.provenance) if args.provenance else None,
            provenance_source=args.provenance,
        )
        write_catalog(result, args.destination)
        output = result['counts']
    else:
        result = read_json(args.catalog)
        if args.command == 'lookup':
            output = lookup(result, args.kind, args.id)
        elif args.command == 'list':
            output = browse(result, args.kind, slot=args.slot, offset=args.offset, limit=args.limit)
        else:
            output = {key: result[key] for key in (
                'dataset', 'seed', 'arm', 'endpoint', 'counts', 'objective_names', 'front_ids'
            )}
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
