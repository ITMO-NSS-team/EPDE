"""Cache the historical Lorenz identity test without changing its acceptance rule."""

from collections import Counter
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np


REPLAY_SOURCES = {
    'identity_hits.py': '8e5b3aa608da93b7209ec9f06b0b8e189f1f766cbeb46c831146c078642d4ad8',
    'identity_info.py': '23a80a7cdfc3847cd6c2e067d66a7e23c02d4f6013e5f495e89f76513c84284d',
    'rescore.py': '6cba9e5df67c5e3b01f040f6d15a81d87ca68665a42d5a77e67d3688a89ab144',
    'run_auto.py': '92ebd5ac8ffabb72d5b32dc3043db933299b7e039bb5f4c1b32656696dbb4bc0',
}
PORTABLE_SOURCES = {
    'identity_hits.py': '0fd3f003aadc198064400b628332b0bfbf938d4722a0d847d834eff8be729c11',
    'identity_info.py': '23a80a7cdfc3847cd6c2e067d66a7e23c02d4f6013e5f495e89f76513c84284d',
    'lorenz_context.py': '78cd1abbcff39372c10ed6fb3b9c4389fb37f69f0550708a94773d414244986e',
    'rescore.py': 'da558e94fb0e12b9630ed9b1aecdedbb14dbb27fa6833d22cdc17a47599b4fdd',
}


class LorenzRegistry:
    """Evaluate the historical registry on frozen archive support keys.

    The legacy classifier performs several least-squares fits for any candidate
    that passes its initial relation test. The cached path uses the same
    normalized sampled columns and the same fits to reject a failed test or
    an unneeded term. Possible acceptances and unfamiliar inputs go through
    the legacy classifier, which retains its law vectors and provenance rules.
    """

    def __init__(self, classifier):
        from identity_hits import II

        self.legacy = classifier
        self.identity = II()
        self.context = self.identity._ctx('lorenz')
        source_dir = Path(self.identity.__file__).resolve().parent
        if (source_dir / 'lorenz_context.py').is_file():
            self.replay_enabled = all(
                hashlib.sha256((source_dir / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest() == value
                for name, value in PORTABLE_SOURCES.items()
            )
            if not self.replay_enabled:
                raise ValueError('Portable Lorenz scorer source does not match its registered hashes')
        else:
            try:
                self.replay_enabled = all(hashlib.sha256((source_dir / name).read_bytes()).hexdigest() == value
                                          for name, value in REPLAY_SOURCES.items())
            except OSError:
                self.replay_enabled = False
        self.counts = Counter()
        self.results = {}
        self.rejected_supports = set()
        self.parsed_term = lru_cache(maxsize=None)(self.parsed_term)
        self.samples = lru_cache(maxsize=256)(self.samples)
        self.sample_column = lru_cache(maxsize=8192)(self.sample_column)
        self.relation_basis = lru_cache(maxsize=1024)(self.relation_basis)

    def parsed_term(self, label):
        factors = self.identity.parse_term(label)
        if factors is None:
            return None
        space = self.context.space
        return (self.identity.S.term_key(factors), space.term(factors),
                frozenset(space.factor(*factor) for factor in factors))

    def samples(self, symbols, count):
        """The exact sequence and symbol order used by the legacy evaluator."""
        rng = np.random.default_rng(12345)
        out = {}
        for symbol in symbols:
            limits = self.context.coord_ranges.get(symbol)
            if limits is None:
                out[symbol] = rng.uniform(0.5, 1.5, count) * rng.choice([-1.0, 1.0], count)
            else:
                out[symbol] = rng.uniform(*limits, count)
        return out

    def sample_column(self, expression, symbols, count):
        values = self.samples(symbols, count)
        evaluate, args = self.context._fn(expression)
        return np.broadcast_to(np.asarray(evaluate(*[values[s] for s in args]), dtype=float), (count,)).copy()

    def relation_basis(self, factors):
        multipliers = tuple(dict.fromkeys([self.identity.sp.Integer(1), *self.context.space.funcs.values(),
                                          *sorted(factors, key=str)]))
        basis, _ = self.context.basis(multipliers)
        return multipliers, basis

    def initial_relation(self, key):
        """True if a candidate needs legacy evaluation, false on an exact replay rejection."""
        target, raw_terms, constant = key
        if self.legacy.memo.get(key) is not None or self.legacy.cached.get(key) is not None:
            return True
        target_key, target_expr, target_factors = self.parsed_term(target)
        terms = {}
        for label in raw_terms:
            parsed = self.parsed_term(label)
            if parsed is None:
                constant = True
            elif parsed[0] != target_key:
                terms.setdefault(parsed[0], (label, *parsed[1:]))
        support = target_key, frozenset(terms), bool(constant)
        if support in self.context.memo:
            return True
        if support in self.rejected_supports:
            return False
        keys = {target_key, *terms}
        # A listed form is always credited. A strict listed superset is always
        # rejected. Evaluate its core to preserve the legacy context effects.
        if frozenset(keys) in self.context.listed:
            return True
        listed_cores = [listed for listed in self.context.listed if target_key in listed and listed < keys]
        if listed_cores:
            core = min(listed_cores, key=lambda row: (len(row), sorted(row)))
            core_labels = tuple(terms[label][0] for label in sorted(core - {target_key}))
            self.legacy.classify((target, core_labels, constant))
            self.counts['listed_extras'] += 1
            self.rejected_supports.add(support)
            return False

        term_exprs, factors = [], set(target_factors)
        for label in sorted(terms):
            _, expression, group = terms[label]
            term_exprs.append(expression)
            factors.update(group)
        multipliers, basis = self.relation_basis(frozenset(factors))
        expressions = [target_expr, *term_exprs, *basis, *multipliers]
        # Calling _fn in this order also preserves the historical assignment of
        # names to newly encountered derivative atoms.
        entries = [self.context._fn(expression) for expression in expressions]
        symbols = tuple(sorted({s for _, needed in entries for s in needed}, key=str))
        count = 4 * (1 + len(term_exprs) + len(basis)) + 30
        y = self.sample_column(target_expr, symbols, count)
        columns = [self.sample_column(expr, symbols, count) for expr in term_exprs]
        if constant:
            columns.append(np.ones(count))
        columns.extend(self.sample_column(expr, symbols, count) for expr in basis)
        raw = np.column_stack(columns)
        if not np.isfinite(raw).all() or not np.isfinite(y).all():
            return True
        norms = np.linalg.norm(raw, axis=0)
        norms[norms == 0] = 1.
        design = raw / norms

        def residual(matrix):
            coef, *_ = np.linalg.lstsq(matrix, y, rcond=None)
            return np.linalg.norm(y - matrix @ coef)

        full_residual = residual(design)
        self.counts['initial_fits'] += 1
        tolerance = self.identity.TOL * np.linalg.norm(y)
        if full_residual > tolerance:
            self.rejected_supports.add(support)
            return False
        floor = max(tolerance, self.identity.NEEDED_RES_FACTOR * full_residual)
        for i in range(len(term_exprs)):
            if not residual(np.delete(design, i, axis=1)) > floor:
                # The historical path can only return identity+extra or reject
                # the support after this point. All later expressions use atoms
                # already seen by the initial relation.
                self.counts['unneeded_term_rejections'] += 1
                self.rejected_supports.add(support)
                return False
        return True

    def verdict(self, key):
        """Return the legacy acceptance and whether the accepted equation is a tautology."""
        if key not in self.results:
            try:
                needs_legacy = not self.replay_enabled or self.initial_relation(key)
            except Exception:
                # The legacy path handles and records unsupported syntax.
                needs_legacy = True
                self.counts['precheck_exceptions'] += 1
            if needs_legacy:
                row = self.legacy.classify(key)
                accepted = row['kind'] in self.identity.TRUE_KINDS
                tautology = accepted and (row.get('note') or '').startswith('TAUTOLOGY')
                self.counts['legacy_verdicts'] += 1
            else:
                accepted = tautology = False
                self.counts['initial_rejections'] += 1
            self.results[key] = accepted, tautology
        return self.results[key]

    def governing(self, key):
        accepted, tautology = self.verdict(key)
        return accepted and not tautology

    def full(self, keys):
        keys = tuple(keys)
        return all(self.verdict(key)[0] for key in keys) and self.legacy.full(keys)['full']
