"""Symbolic parsing and space extracted from the historical identity scorer."""

import re
import sympy as sp

import lorenz_context as R


LAW_KINDS = ('exact', 'x_mom', 'y_mom', 'continuity')


GRID_LABELS = {'t': 0, 'x': 1, 'y': 2}


_DERIV = re.compile(r'^d(\^(\d+))?([a-z])/dx(\d+)(\^\d+)?$')


def parse_factor(text):
    """'label{power: 1.0, freq: 2.0, dim: 0.0}' -> (label, {param: value})."""
    text = text.strip()
    if '{' not in text:
        return text, {}
    label, rest = text.split('{', 1)
    params = {}
    for item in rest.rstrip('}').split(','):
        if ':' in item:
            key, value = item.split(':', 1)
            params[key.strip()] = float(value)
    return label.strip(), params


def parse_equation(line):
    """'c * f * g + ... [+ c0] = f * g' -> (target factors, [(coef, factors)], constant)."""
    left, right = line.rsplit(' = ', 1)
    target = [parse_factor(f) for f in right.split(' * ')]
    terms, constant = [], 0.0
    for chunk in left.split(' + '):
        parts = chunk.split(' * ')
        try:
            coef = float(parts[0])
        except ValueError:
            terms.append((1.0, [parse_factor(f) for f in parts]))
            continue
        if len(parts) == 1:
            constant = coef
        else:
            terms.append((coef, [parse_factor(f) for f in parts[1:]]))
    return target, terms, constant


def factor_key(label, params):
    key = label
    power = params.get('power', 1.0)
    if power != 1.0:
        key += '^%g' % power
    if 'freq' in params:
        key += '~1' if abs(params['freq'] - 1.0) < 0.01 else '~%.4g' % params['freq']
    if 'dim' in params:
        key += '@%d' % int(round(params['dim']))
    return key


def term_key(factors):
    return '*'.join(sorted(factor_key(*f) for f in factors))


def split_piece(piece):
    """A factor key -> (label, power, dim): 'u^3' -> ('u', 3, None); 'x@1' -> ('x', 1, 1);
    'd^2u/dx1^2' -> itself, power 1; 'd^2u/dx1^2^2' -> ('d^2u/dx1^2', 2, None)."""
    dim = None
    if '@' in piece:
        piece, d = piece.split('@')
        dim = int(d)
    piece = piece.split('~')[0]
    power = 1.0
    if not _DERIV.match(piece) and '^' in piece:
        base, p = piece.rsplit('^', 1)
        try:
            power, piece = float(p), base
        except ValueError:
            pass
    return piece, power, dim


class Space:
    def __init__(self, dims, fields):
        self.coords = sp.symbols('x0:%d' % dims)
        self.funcs = {name: sp.Function(name)(*self.coords) for name in fields}

    def factor(self, label, params):
        power = params.get('power', 1.0)
        power = int(power) if float(power).is_integer() else power
        match = _DERIV.match(label)
        if match:
            order = int(match.group(2) or 1)
            base = sp.Derivative(self.funcs[match.group(3)], (self.coords[int(match.group(4))], order))
        elif label in self.funcs:
            base = self.funcs[label]
        elif label in ('sin', 'cos'):
            arg = params.get('freq', 1.0) * self.coords[int(round(params.get('dim', 0)))]
            base = sp.sin(arg) if label == 'sin' else sp.cos(arg)
        elif label in GRID_LABELS or label.startswith('x_'):
            if 'dim' in params:
                dim = int(round(params['dim']))
            else:
                dim = GRID_LABELS.get(label, int(label[2:]) if label.startswith('x_') else 0)
            base = self.coords[dim]
        else:
            raise KeyError(label)
        return base ** power

    def term(self, factors):
        expr = sp.Integer(1)
        for label, params in factors:
            expr = expr * self.factor(label, params)
        return expr

    def key_term(self, key):
        factors = []
        for piece in key.split('*'):
            label, power, dim = split_piece(piece)
            params = {'power': power}
            if dim is not None:
                params['dim'] = float(dim)
            factors.append((label, params))
        return self.term(factors)
