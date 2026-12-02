"""Historical identity classifier API for scoring finished Lorenz archives."""

import json
import os
import sys
import time
import warnings


_II = None


RES_FIELDS = ('kind', 'laws', 'usage', 'needs', 'foreign_for', 'core', 'note', 'listed')


def II():
    """identity_info, imported lazily (it loads rescore / run_auto / the data); warnings silenced."""
    global _II
    if _II is None:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            import identity_info
        _II = identity_info
    return _II


class Classifier:
    """Memoised identity_info verdicts per distinct (target, term set, constant) of one system."""

    def __init__(self, system, use_cache=False, progress=False):
        self.system = system
        self.memo = {}
        self.cached = {}
        self.cache_path = None
        if use_cache:
            raise ValueError('The portable scorer uses in-memory memoization')
        self.cache_fh = None
        self.fresh = 0
        self.from_cache = 0
        self.seconds = 0.0
        self.progress = progress
        self.full_memo = {}

    def classify(self, key):
        res = self.memo.get(key)
        if res is not None:
            return res
        res = self.cached.get(key)
        if res is not None:
            self.from_cache += 1
        else:
            tkey, terms, const = key
            t0 = time.perf_counter()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    full = II().classify(self.system, tkey, list(terms), const)
            except Exception as exc:            # never guessed, never raised
                full = dict(kind='unparsed', note='classify raised %s: %s' % (type(exc).__name__, str(exc)[:120]))
            self.seconds += time.perf_counter() - t0
            res = {f: full.get(f) for f in RES_FIELDS}
            self.fresh += 1
            if self.cache_path:
                try:
                    if self.cache_fh is None:
                        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
                        self.cache_fh = open(self.cache_path, 'a', encoding='utf-8')
                    self.cache_fh.write(json.dumps([[tkey, list(terms), const], res]) + '\n')
                except (OSError, TypeError, ValueError):
                    pass
            if self.progress and self.fresh % 1000 == 0:
                sys.stderr.write('  [%s] %d classified, %.1f s (%.1f ms each)\n' % (
                    self.system, self.fresh, self.seconds, 1e3 * self.seconds / self.fresh))
                sys.stderr.flush()
        self.memo[key] = res
        return res

    def full(self, keys):
        """system_full over the per-variable verdicts of one system (memoised on the key tuple)."""
        out = self.full_memo.get(keys)
        if out is None:
            out = II().system_full(self.system, [self.memo[k] for k in keys])
            self.full_memo[keys] = out
        return out

    def close(self):
        if self.cache_fh is not None:
            self.cache_fh.close()
            self.cache_fh = None
