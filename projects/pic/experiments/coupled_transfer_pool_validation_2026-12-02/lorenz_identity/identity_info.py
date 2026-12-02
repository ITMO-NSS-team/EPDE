"""Identity information for result reports (USER Oct 28: "add identites info in results as well").

USER RULE (Oct 21): identities and continuity forms COUNT AS TRUE recoveries. This module answers, for one equation
(target + set of terms + constant flag) of one system, WHICH kind of relation it is, with rescore.py's test:

  'law'             the term set (target included, constant ignored as in rescore) is a listed true form of
                    run_auto.TRUTH for that system -- any variable, any written form (laws, NS continuity rewrites,
                    ode solution identities)
  'identity'        not listed, but an algebraic identity of the true laws: target = sum(terms) [+ c] + a combination
                    of the laws, each times {1, every field, every factor of the equation}, and of their first
                    derivatives along every axis, holding identically at random independent values of every field,
                    derivative and coordinate; and every term NEEDED (dropping it breaks the identity; constant exempt)
  'law+extra'       a relation holds but some terms are not needed; ``core`` = the minimal needed subset (unneeded terms
  'identity+extra'  dropped one at a time, first unneeded first) and the suffix says what the core is
  'other'           no relation
  'unparsed'        a label outside the symbolic vocabulary (an unknown token, a field the system does not have, an
                    unreadable parameter) -- never guessed. A trig frequency only known rounded in a key
                    ('sin~0.0372@0') is used as rounded and flagged in the note (see ROUNDED_TRIG: the value cannot
                    change the verdict); set ROUNDED_TRIG = 'unparsed' to refuse such keys instead.

The identity test is rescore.decomposition's (same basis, same point count, same 1e-9 relative tolerance, same unit
column normalisation, same law-vector bookkeeping) with three differences that do not change what it decides:
lambdified expressions are cached per system, every call draws its random points from a fresh fixed-seed generator
(deterministic whatever the call order), and the "needed" flags are returned instead of a None, so a relation with
hitchhikers is told apart from no relation. The laws are fitted on the data as in rescore.law_expressions, with one
fix: a first-derivative key with a power ('du/dx1^2', pde_compound's law) is the derivative SQUARED here (rescore's
split_piece reads it as the plain derivative; rescore.py itself is left unchanged).

API
  classify(system, target_label, term_labels, has_constant=False) -> dict(kind, laws, law_names, core, note, listed)
      labels: run_auto / premise term keys ('u', 'u*w', 'd^2u/dx0^2', 'du/dx2*u', 'u^2', 'du/dx0^2', 'x@1',
      'sin~1@0'), or EPDE factor names joined by ' * ' ('u{power: 2.0} * v{power: 1.0}'), or a list/tuple/frozenset
      of either kind of factor label (Term.factors_labels-style). A term label '1' or 'C' is the constant.
  classify_text(system, equation_line, const=None) -> the same dict, for one EPDE text_form line
      ('c1 * f * g + ... [+ c0] = target'); has_constant = the parsed constant or ``const`` non-zero.
  system_full(system, results) -> dict(full, reason, rank, n_laws): rescore's FULL rule -- every equation 'law' or
      'identity' and, with several equations, their law vectors span all laws.
  law_names(system) -> the law order of the 'laws' vectors.
Everything is memoised per (system, target key, term-key set, constant flag).
"""
import os
import re
import sys
import time

import numpy as np
import sympy as sp
from sympy.core.function import AppliedUndef

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
_saved_argv = sys.argv
sys.argv = ['rescore.py']           # rescore reads sys.argv at import (as rescore_any.py does)
try:
    import rescore as S             # noqa: E402  (imports run_auto: TRUTH, truth_forms, load)
finally:
    sys.argv = _saved_argv
R = S.R

TRUE_KINDS = ('law', 'identity')
KINDS = ('law', 'identity', 'law+extra', 'identity+extra', 'other', 'unparsed')
TOL = 1e-9                          # rescore.decomposition's relative residual tolerance
NEEDED_RES_FACTOR = 1e3             # a term is needed only if dropping it costs > this x the full fit's residual
# A trig factor whose frequency is only known rounded in a key ('sin~15.04@0', premise candidate keys): 'accept' uses
# the rounded value and says so in the note. The verdict cannot depend on the value: the test never differentiates a
# trig factor (the basis is multiplier * law and multiplier * d(law)/dx, and the laws hold no trig), so a relation
# among the columns holds at one frequency iff it holds at any (sin^2 + cos^2 = 1 and the like are frequency-free).
# The one exposure: two different frequencies that round to the same key would be read as one factor.
# 'unparsed' refuses such keys instead.
ROUNDED_TRIG = 'accept'


class Unparsed(Exception):
    pass


# --------------------------------------------------------------------------------------------- label parsing
_DERIV_HEAD = re.compile(r'^d(\^(\d+))?([a-z])/dx(\d+)(.*)$')


def _key_piece(piece):
    """One factor key (run_auto.factor_key format) -> (label, params). Raises Unparsed."""
    piece = piece.strip()
    if not piece:
        raise Unparsed('empty factor')
    params = {}
    if '@' in piece:
        piece, d = piece.rsplit('@', 1)
        try:
            params['dim'] = float(int(d))
        except ValueError:
            raise Unparsed('bad dim in %r' % piece)
    if '~' in piece:
        piece, f = piece.split('~', 1)
        if f == '1':
            params['freq'] = 1.0
        elif ROUNDED_TRIG == 'accept':
            try:
                params['freq'] = float(f)
            except ValueError:
                raise Unparsed('trig frequency %r' % f)
            params['_rounded'] = True
        else:
            raise Unparsed('trig frequency %s is only known rounded in the key' % f)
    m = _DERIV_HEAD.match(piece)
    if m:
        order = int(m.group(2) or 1)
        rest = m.group(5)
        label = piece[:len(piece) - len(rest)]
        if m.group(1):                                  # 'd^2u/dx0^2[^p]': the first '^2' is the order
            suffix = '^%d' % order
            if not rest.startswith(suffix):
                raise Unparsed('derivative label %r' % piece)
            label += suffix
            rest = rest[len(suffix):]
        if rest:
            if not rest.startswith('^'):
                raise Unparsed('derivative label %r' % piece)
            try:
                params['power'] = float(rest[1:])
            except ValueError:
                raise Unparsed('derivative power in %r' % piece)
        return label, params
    if '^' in piece:
        base, p = piece.rsplit('^', 1)
        try:
            params['power'] = float(p)
            piece = base
        except ValueError:
            raise Unparsed('power in %r' % piece)
    return piece, params


def _factor_label(text):
    text = text.strip()
    if '{' in text:
        return S.parse_factor(text)
    return _key_piece(text)


def parse_term(label):
    """A term label -> list of (label, params) factors; None for the constant. Raises Unparsed."""
    if isinstance(label, (list, tuple, set, frozenset)):
        return [_factor_label(f) for f in sorted(label, key=str)]
    label = str(label).strip()
    if label in ('1', 'C', 'const'):
        return None
    if '{' in label:
        return [S.parse_factor(f) for f in label.split(' * ')]
    return [_key_piece(p) for p in label.split('*')]


# --------------------------------------------------------------------------------------------- per-system context
class _Ctx:
    def __init__(self, system):
        t0 = time.perf_counter()
        self.system = system
        forms = R.truth_forms(system)
        self.variables = list(forms)
        axes, fields = R.load(system)
        self.space = S.Space(len(axes), self.variables)
        self.coord_ranges = {c: (float(np.min(a)), float(np.max(a))) for c, a in zip(self.space.coords, axes)}
        listed = {}
        for var, fl in forms.items():
            for kind, target, keys in fl:
                sig = frozenset([target] + [k for k in keys if k != '1'])
                listed.setdefault(sig, []).append('%s:%s' % (var, kind))
        self.listed = {sig: '/'.join(names) for sig, names in listed.items()}   # e.g. 'u:continuity/v:continuity'
        self.laws, self.law_names = self._laws(forms, axes, fields)
        # variables whose own equation a law is: every owner in the listing of that law's signature ('u:x_mom/p:x_mom')
        self.law_owners = [set(n.split(':')[0] for n in self.listed.get(sig, name).split('/'))
                           for sig, name in zip(self.law_sigs, self.law_names)]
        self.atom_sym, self.fn_cache, self.basis_cache, self.dlaw = {}, {}, {}, {}
        self.memo = {}
        self.seconds_build = time.perf_counter() - t0

    # the laws, fitted on the data (rescore.law_expressions with the corrected key parser)
    def _laws(self, forms, axes, fields):
        grids = np.meshgrid(*axes, indexing='ij') if len(axes) > 1 else [np.asarray(axes[0])]
        shape = fields[next(iter(fields))].shape
        interior = tuple(slice(max(1, n // 10), n - max(1, n // 10)) for n in shape)

        def values(key):
            out = np.ones(shape)
            for label, params in parse_term(key):
                power = params.get('power', 1.0)
                m = S._DERIV.match(label)
                if m:
                    order, var, axis = int(m.group(2) or 1), m.group(3), int(m.group(4))
                    val = fields[var]
                    for _ in range(order):
                        val = np.gradient(val, axes[axis], axis=axis)
                elif label in fields:
                    val = fields[label]
                else:
                    dim = int(params['dim']) if 'dim' in params else S.GRID_LABELS.get(label, 0)
                    val = grids[dim]
                out = out * val ** power
            return out[interior].ravel()

        laws, names, seen = [], [], set()
        self.law_sigs = []
        for var, fl in forms.items():
            for kind, target, keys in fl:
                if kind not in S.LAW_KINDS:
                    continue
                signature = frozenset([target] + list(keys))
                if signature in seen:
                    continue
                seen.add(signature)
                features = [k for k in keys if k != '1']
                y = values(target)
                X = np.column_stack([values(k) for k in features] + ([np.ones(y.size)] if '1' in keys else []))
                coef, *_ = np.linalg.lstsq(X, y, rcond=None)
                expr = self.space.term(parse_term(target)) - sum(
                    float(c) * self.space.term(parse_term(k)) for c, k in zip(coef, features))
                if '1' in keys:
                    expr = expr - float(coef[-1])
                laws.append(expr)
                names.append('%s:%s' % (var, kind))
                self.law_sigs.append(frozenset([target] + features))
        return laws, names

    # cached evaluation at random points (rescore.evaluate's distribution)
    def _fn(self, expr):
        ent = self.fn_cache.get(expr)
        if ent is None:
            atoms = expr.atoms(sp.Derivative) | expr.atoms(AppliedUndef)
            for a in sorted(atoms, key=str):
                if a not in self.atom_sym:
                    self.atom_sym[a] = sp.Symbol('_a%d' % len(self.atom_sym))
            e2 = expr.xreplace({a: self.atom_sym[a] for a in atoms})
            syms = sorted(e2.free_symbols, key=str)
            ent = (sp.lambdify(syms, e2, 'numpy'), syms)
            self.fn_cache[expr] = ent
        return ent

    def evaluate(self, exprs, n, rng):
        ents = [self._fn(e) for e in exprs]
        needed = sorted({s for _, syms in ents for s in syms}, key=str)
        vals = {}
        for s in needed:
            if s in self.coord_ranges:
                lo, hi = self.coord_ranges[s]
                vals[s] = rng.uniform(lo, hi, n)
            else:
                vals[s] = rng.uniform(0.5, 1.5, n) * rng.choice([-1.0, 1.0], n)
        return [np.broadcast_to(np.asarray(fn(*[vals[s] for s in syms]), dtype=float), (n,)).copy()
                for fn, syms in ents]

    def basis(self, multipliers, exclude=frozenset()):
        out, owner = [], []
        for i, law in enumerate(self.laws):
            if i in exclude:
                continue
            if i not in self.dlaw:
                self.dlaw[i] = [law] + [sp.diff(law, c) for c in self.space.coords]
            for j, m in enumerate(multipliers):
                key = (i, m)
                if key not in self.basis_cache:
                    self.basis_cache[key] = [m * e for e in self.dlaw[i]]
                for e in self.basis_cache[key]:
                    out.append(e)
                    owner.append((i, j))
        return out, owner

    def relation(self, target_expr, term_exprs, has_constant, multipliers, exclude=frozenset()):
        """None when no combination of the laws (those not in ``exclude``) closes target - terms [- c]; else (needed
        flags per term, signed law vector, absolute usage vector)."""
        basis, owner = self.basis(multipliers, exclude)
        exprs = [target_expr] + term_exprs + basis + list(multipliers)
        n = 4 * (1 + len(term_exprs) + len(basis)) + 30
        cols = self.evaluate(exprs, n, np.random.default_rng(12345))
        y = cols[0]
        nt = len(term_exprs)
        terms = cols[1:1 + nt]
        base = cols[1 + nt:1 + nt + len(basis)]
        mvals = [col[0] for col in cols[1 + nt + len(basis):]]
        raw = np.column_stack(terms + ([np.ones(n)] if has_constant else []) + base)
        norms = np.linalg.norm(raw, axis=0)
        norms[norms == 0] = 1.0
        A = raw / norms
        scale = np.linalg.norm(y)

        def residual(matrix):
            coef, *_ = np.linalg.lstsq(matrix, y, rcond=None)
            return np.linalg.norm(y - matrix @ coef), coef

        res, theta = residual(A)
        if res > TOL * scale:
            return None
        # A term is needed when dropping it leaves a residual above TOL*scale AND well above the full fit's own
        # round-off (review Oct 28: on an ill-conditioned system, heat_solar, the law's own residual sits within
        # 1e3 of TOL*scale and a dropped hitchhiker would otherwise look needed). Where res ~ 1e-13*scale (lv,
        # Lorenz, NS) the second term is below the first and nothing changes.
        floor = max(TOL * scale, NEEDED_RES_FACTOR * res)
        needed = [residual(np.delete(A, k, axis=1))[0] > floor for k in range(nt)]
        theta = theta / norms
        offset = nt + (1 if has_constant else 0)
        vector = np.zeros(len(self.laws))
        usage = np.zeros(len(self.laws))
        for theta_b, (i, j) in zip(theta[offset:], owner):
            vector[i] += theta_b * mvals[j]
            usage[i] += abs(theta_b * mvals[j])
        return needed, vector, usage

    def provenance(self, texpr, texprs, has_constant, mult):
        """Which laws does a true relation REST ON? ('needs': laws without which it fails, one at a time; 'foreign_for':
        variables whose own laws, all of them removed together, still leave the relation holding). Unlike the min-norm
        coefficients of the fit, both are properties of the relation (the basis is linearly dependent: the same identity
        has several representations)."""
        needs = [self.law_names[i] for i in range(len(self.laws))
                 if self.relation(texpr, texprs, has_constant, mult, exclude=frozenset([i])) is None]
        foreign = []
        for var in self.variables:
            ex = frozenset(i for i, owners in enumerate(self.law_owners) if var in owners)
            if self.relation(texpr, texprs, has_constant, mult, exclude=ex) is not None:
                foreign.append(var)
        return needs, foreign

    def multipliers(self, factor_lists):
        factors = {self.space.factor(*f) for fs in factor_lists for f in fs}
        return list(dict.fromkeys([sp.Integer(1)] + list(self.space.funcs.values()) + sorted(factors, key=str)))


_CTX = {}


def _ctx(system):
    if system not in _CTX:
        _CTX[system] = _Ctx(system)
    return _CTX[system]


def law_names(system):
    return list(_ctx(system).law_names)


def _round(vec):
    return None if vec is None else [float(v) for v in vec]


# --------------------------------------------------------------------------------------------- classification
def _empty(ctx, tkey, uniq, has_constant, kind=None, note=''):
    return dict(kind=kind, laws=None, usage=None, needs=None, foreign_for=None, law_names=ctx.law_names, core=None,
                note=note, listed=None,
                target=tkey, terms=sorted(uniq), constant=bool(has_constant))


def _classify_body(ctx, target, terms, uniq, tkey, has_constant, out):
    """Fill ``out`` for one equation; terms/uniq are sorted by key (call-order independent: review Oct 28)."""
    texpr = ctx.space.term(target)
    texprs = [ctx.space.term(f) for f in terms]
    listed = ctx.listed.get(frozenset([tkey] + uniq))
    out['listed'] = listed
    if listed is not None:
        mult = ctx.multipliers([target] + terms)
        rel = ctx.relation(texpr, texprs, has_constant, mult)
        out['kind'] = 'law'
        out['core'] = [tkey] + uniq
        owners = set(n.split(':')[0] for n in listed.split('/'))
        out['needs'] = None
        out['foreign_for'] = [v for v in ctx.variables if v not in owners]
        if rel is None:
            out['note'] = 'listed true form %s; not a derivative-combination of the fitted laws (no law vector)' % listed
        else:
            out['laws'], out['usage'] = _round(rel[1]), _round(rel[2])
            out['note'] = 'listed true form %s' % listed
            if not all(rel[0]):
                out['note'] += '; NOTE some terms not needed in the identity test'
        return
    # a listed form inside the term set: truth + hitchhikers (law+extra), core = that form. Decided on the listing, not
    # on the relation test, so it neither depends on drop order nor on the round-off of an ill-conditioned fit.
    inside = sorted((sig for sig in ctx.listed if tkey in sig and (sig - {tkey}) <= set(uniq)),
                    key=lambda sig: (len(sig), sorted(sig)))
    if inside:
        core_keys = sorted(inside[0] - {tkey})
        core_res = _classify_factors(ctx, target, [terms[uniq.index(k)] for k in core_keys], has_constant)
        extra = sorted(set(uniq) - set(core_keys))
        out.update(kind='law+extra', core=[tkey] + core_keys, laws=core_res['laws'], usage=core_res['usage'],
                   listed=core_res['listed'], needs=core_res['needs'], foreign_for=core_res['foreign_for'],
                   note='core %s (listed %s); not needed: %s' % (' + '.join(core_keys), core_res['listed'],
                                                                 ', '.join(extra)))
        return
    mult = ctx.multipliers([target] + terms)
    rel = ctx.relation(texpr, texprs, has_constant, mult)
    if rel is None:
        out['kind'] = 'other'
        return
    if all(rel[0]):
        out['kind'] = 'identity'
        out['core'] = [tkey] + uniq
        out['laws'], out['usage'] = _round(rel[1]), _round(rel[2])
        out['needs'], out['foreign_for'] = ctx.provenance(texpr, texprs, has_constant, mult)
        if np.allclose(rel[1], 0.0, atol=1e-8):
            out['note'] = 'TAUTOLOGY: holds without any law (zero law vector)'
        return
    keep = list(range(len(terms)))
    needed, vec, use = rel
    while not all(needed):
        drop = keep[needed.index(False)]          # first unneeded term in sorted order
        keep = [k for k in keep if k != drop]
        r2 = ctx.relation(texpr, [texprs[k] for k in keep], has_constant,
                          ctx.multipliers([target] + [terms[k] for k in keep]))
        if r2 is None:          # cannot happen for an unneeded column with the same multipliers; be safe
            break
        needed, vec, use = r2
    core_keys = [uniq[k] for k in keep]
    out['kind'] = 'identity+extra'
    out['core'] = [tkey] + core_keys
    out['laws'], out['usage'] = _round(vec), _round(use)
    out['needs'], out['foreign_for'] = ctx.provenance(texpr, [texprs[k] for k in keep], has_constant,
                                                      ctx.multipliers([target] + [terms[k] for k in keep]))
    extra = sorted(set(uniq) - set(core_keys))
    out['note'] = 'core %s; not needed: %s' % (' + '.join(core_keys), ', '.join(extra))


def _classify_factors(ctx, target, terms, has_constant):
    """target: factor list; terms: list of factor lists (the constant excluded)."""
    tkey = S.term_key(target)
    tkeys = [S.term_key(f) for f in terms]
    uniq = sorted(dict.fromkeys(k for k in tkeys if k != tkey))
    terms = [terms[tkeys.index(k)] for k in uniq]
    memo_key = (tkey, frozenset(uniq), bool(has_constant))
    if memo_key in ctx.memo:
        return dict(ctx.memo[memo_key])
    t0 = time.perf_counter()
    out = _empty(ctx, tkey, uniq, has_constant)
    try:
        _classify_body(ctx, target, terms, uniq, tkey, has_constant, out)
    except KeyError as exc:
        out = _empty(ctx, tkey, uniq, has_constant, 'unparsed', 'label outside the symbolic vocabulary: %s' % exc)
    except Exception as exc:        # IndexError (axis outside the system), LinAlgError, ... : never guessed, never raised
        out = _empty(ctx, tkey, uniq, has_constant, 'unparsed', 'classification failed: %s: %s' % (
            type(exc).__name__, str(exc)[:120]))
    if out['kind'] != 'unparsed' and any(p.get('_rounded') for fs in [target] + terms for _, p in fs):
        out['note'] = (out['note'] + '; ' if out['note'] else '') + \
            'trig frequency read from a rounded key (the value cannot change the verdict)'
    out['seconds'] = round(time.perf_counter() - t0, 4)
    ctx.memo[memo_key] = out
    return dict(out)


def own_status(res, var):
    """Does a true-kind equation of variable ``var`` rest on that variable's own law(s)?
    'own' | 'foreign' | None (not a true/extra kind, no variable, or provenance not computed).
    'foreign' = the relation still holds with EVERY law owned by ``var`` removed from the basis (law/law+extra: ``var``
    is not among the owners of the listed form): it is a true relation, but it does not recover ``var``'s own equation
    (Lorenz v_t = u_tt/10 + u_t is the u law's derivative)."""
    if var is None or res.get('kind') not in ('law', 'identity', 'law+extra', 'identity+extra'):
        return None
    foreign = res.get('foreign_for')
    if foreign is None:
        return None
    return 'foreign' if var in foreign else 'own'


def classify(system, target_label, term_labels, has_constant=False):
    ctx = _ctx(system)
    try:
        target = parse_term(target_label)
        if target is None:
            raise Unparsed('constant as target')
        terms = []
        for lab in term_labels:
            f = parse_term(lab)
            if f is None:
                has_constant = True
            else:
                terms.append(f)
    except Exception as exc:        # Unparsed, or anything a malformed label can raise: never guessed
        res = _empty(ctx, str(target_label), [str(t) for t in term_labels], has_constant, 'unparsed', str(exc))
        res['target'], res['terms'] = str(target_label), [str(t) for t in term_labels]
        return res
    return _classify_factors(ctx, target, terms, has_constant)


def clean_line(line):
    line = re.sub(r'^\s*[/\\|]\s*', '', line)
    return re.sub(r"\s*,\s*\('sparsity'.*$", '', line).strip()


def classify_text(system, equation_line, const=None):
    ctx = _ctx(system)
    try:
        target, terms, constant = S.parse_equation(clean_line(equation_line))
    except Exception as exc:
        return dict(kind='unparsed', laws=None, law_names=ctx.law_names, core=None,
                    note='line not parsed: %s' % exc, listed=None, target=None, terms=None, constant=None)
    live = [f for c, f in terms if c != 0.0]
    has_c = (constant != 0.0) or (const is not None and float(const) != 0.0)
    return _classify_factors(ctx, target, live, has_c)


def system_lines(text):
    """The equation lines of a member's text (rescore.parse_system's filter), in order."""
    return [clean_line(l) for l in text.split('\n') if l.strip() and not l.lstrip().startswith('{')]


def system_full(system, results):
    """rescore's FULL rule over one system's per-equation classify results."""
    ctx = _ctx(system)
    n_laws = len(ctx.laws)
    kinds = [r['kind'] for r in results]
    if not results:
        return dict(full=False, reason='no equations', rank=0, n_laws=n_laws)
    if any(k not in TRUE_KINDS for k in kinds):
        return dict(full=False, reason='not every equation true: %s' % kinds, rank=None, n_laws=n_laws)
    if len(results) == 1:
        return dict(full=True, reason='single true equation', rank=None, n_laws=n_laws)
    vectors = [r['laws'] for r in results]
    if any(v is None for v in vectors):
        return dict(full=False, reason='a law vector unavailable', rank=None, n_laws=n_laws)
    V = np.array(vectors, dtype=float)
    rank = int(np.linalg.matrix_rank(V, tol=1e-6 * max(1.0, np.abs(V).max())))
    return dict(full=rank >= n_laws, reason='laws span rank %d of %d' % (rank, n_laws), rank=rank, n_laws=n_laws)


def describe(res, var=None):
    """One short line for logs. With ``var`` it says whether the equation rests on that variable's own law(s) ('own law')
    or only on other variables' ('FOREIGN laws only'); 'needs[...]' = the laws without which the relation fails (each
    one removed alone, with its derivatives). The min-norm fit shares are not shown: they are not unique."""
    s = res['kind']
    st = own_status(res, var)
    if st:
        s += ' [%s]' % ('own law' if st == 'own' else 'FOREIGN laws only')
    if res.get('needs'):
        s += ' needs[%s]' % ', '.join(res['needs'])
    if res.get('note'):
        s += ' | ' + res['note']
    return s
