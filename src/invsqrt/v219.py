"""Whole-program inverse-square-root optimization by lifted Boolean identities.

Track a linear representation of 1, every wire value, and every pair product.
A fresh coordinate represents an arbitrary function. Giving a nonlinear image
a fresh coordinate loses information but cannot introduce an invalid equality.
All substitutions therefore hold pointwise, including every measurement branch.
"""
from collections import Counter
from itertools import combinations
from pathlib import Path
import hashlib
import re
import sys
import tempfile


class QuadraticState:
    def __init__(self, width, inputs):
        self.width = width
        self.next = 1
        self.linear = [self.atom() if i in inputs else 0 for i in range(width)]
        self.pairs = {(i, j): self.atom() if i in inputs and j in inputs else 0
                      for i, j in combinations(range(width), 2)}

    def atom(self):
        result = 1 << self.next
        self.next += 1
        return result

    def product(self, i, j):
        if i == j:
            return self.linear[i]
        return self.pairs[min(i, j), max(i, j)]

    def image(self, t, new, products):
        for j, value in products.items():
            self.pairs[min(t, j), max(t, j)] = value
        self.linear[t] = new

    def affine(self, t, mask):
        # The top-level bit zero denotes one, and bit i+1 denotes wire i.
        offset = mask & 1
        sources = [i for i in range(self.width) if mask & (2 << i)]
        v = self.linear[t] ^ offset
        for i in sources:
            v ^= self.linear[i]
        terms = {}
        for j in range(self.width):
            if j != t:
                term = self.product(j, t) ^ (self.linear[j] if offset else 0)
                for i in sources:
                    term ^= self.product(j, i)
                terms[j] = term
        self.image(t, v, terms)

    def reset(self, t, known_zero):
        v = 0 if known_zero else self.atom()
        self.image(t, v, {j: (0 if known_zero or self.linear[j] == 0 else
                               v if self.linear[j] == 1 else self.atom())
                          for j in range(self.width) if j != t})

    def substitute(self, value, exclude=()):
        basis = {}
        for coeff, vector in [(1, 1)] + [(2 << i, v) for i, v in enumerate(self.linear) if i not in exclude]:
            while vector:
                lead = vector.bit_length()
                if lead not in basis:
                    basis[lead] = vector, coeff
                    break
                old, key = basis[lead]
                vector ^= old
                coeff ^= key
        coeff = 0
        while value:
            entry = basis.get(value.bit_length())
            if entry is None:
                return None
            vector, used = entry
            value ^= vector
            coeff ^= used
        return coeff

    def ccx(self, a, b, t):
        ab = self.product(a, b)
        terms = {}
        for j, v in enumerate(self.linear):
            if j == t:
                continue
            if j in (a, b) or v == 1:
                cubic = ab
            elif not v or not ab:
                cubic = 0
            else:
                cubic = self.atom()
            terms[j] = self.product(t, j) ^ cubic
        self.image(t, self.linear[t] ^ ab, terms)

    def compress(self):
        # Replace coordinate vectors by coordinates in their (much smaller)
        # joint row span, via a linear injective map on all current rows.
        if self.next < self.width**2 * 2:
            return
        basis = {}
        def reduced(vector):
            result = 0
            while vector:
                lead = vector.bit_length()
                if lead not in basis:
                    basis[lead] = vector, 1 << len(basis)
                row, coord = basis[lead]
                result ^= coord
                vector ^= row
            return result
        assert reduced(1) == 1
        self.linear = [reduced(v) for v in self.linear]
        self.pairs = {key: reduced(v) for key, v in self.pairs.items()}
        self.next = len(basis)


def _affine_ops(mask, t, width):
    gates = [f'X q{t}'] if mask & 1 else []
    return gates + [f'CX q{i} q{t}' for i in range(width) if mask & (2 << i)]


def optimize(text):
    wires = re.compile(r'\bq(\d+)\b')
    lines = text.splitlines()
    width = 1 + max(map(int, wires.findall(text)))
    inputs = {int(q) for line in lines if line.startswith('APPEND_TO_REGISTER ')
              for q in wires.findall(line)}
    if not inputs:
        raise ValueError('No public register')
    state = QuadraticState(width, inputs)
    output = []
    saved = Counter()
    depth = 0
    next_bit = 1 + max((int(b) for b in re.findall(r'\bb(\d+)\b', text)), default=-1)
    for line in lines:
        words = line.split()
        op = words[0] if words else ''
        q = list(map(int, wires.findall(line)))
        suffix = (' if ' + line.split(' if ', 1)[1]) if ' if ' in line else ''
        guarded = bool(depth or suffix)
        new = [line]
        if op == 'PUSH_CONDITION':
            depth += 1
        elif op == 'POP_CONDITION':
            depth -= 1
        elif op in ('X', 'CX', 'SWAP', 'CSWAP', 'CCX'):
            if op == 'X':
                mask = 1
            elif op == 'CX':
                mask = 2 << q[0]
            else:
                mask = None
            if op == 'CSWAP':
                c, a, b = q
                # CX(a,b); CCX(c,b,a); CX(a,b) realizes a Fredkin.
                if not guarded:
                    state.affine(b, 2 << a)
                    mask = state.substitute(state.product(c, b), (a,))
                    if mask is None:
                        state.ccx(c, b, a)
                    else:
                        new = [f'CX q{a} q{b}', *_affine_ops(mask, a, width), f'CX q{a} q{b}']
                        state.affine(a, mask)
                        saved[op] += 1
                    state.affine(b, 2 << a)
                else:
                    state.reset(a, False)
                    state.reset(b, False)
            elif op == 'SWAP':
                a, b = q
                if guarded:
                    state.reset(a, False)
                    state.reset(b, False)
                else:
                    for c, t in [(a,b),(b,a),(a,b)]:
                        state.affine(t, 2 << c)
            else:
                t = q[-1]
                if op == 'CCX':
                    a, b = q[:2]
                    mask = state.substitute(state.product(a, b), (t,))
                    if mask is not None:
                        new = [s + suffix for s in _affine_ops(mask, t, width)]
                        saved[op] += 1
                    elif not guarded:
                        # If t XOR ab is an available affine word, erase its
                        # predecessor by X-basis measurement. Pay the phase of
                        # the old value (restored affine word XOR ab).
                        restored = state.substitute(state.linear[t] ^ state.product(a,b), (t,))
                        if restored is not None:
                            bit = f'b{next_bit}'
                            next_bit += 1
                            new = [f'HMR q{t} {bit}', *_affine_ops(restored,t,width),
                                   f'Z q{t} if {bit}', f'CZ q{a} q{b} if {bit}']
                            state.reset(t, True)
                            state.affine(t, restored)
                            saved['affine_erasure'] += 1
                            output.extend(new)
                            state.compress()
                            continue
                if guarded and mask != 0:
                    state.reset(t, False)
                elif mask is not None:
                    state.affine(t, mask)
                else:
                    state.ccx(*q)
        elif op == 'CCZ':
            for i, t in enumerate(q):
                a, b = (q[(i+1)%3], q[(i+2)%3])
                mask = state.substitute(state.product(a, b))
                if mask is not None:
                    new = [f'Z q{t}'+suffix] if mask & 1 else []
                    for j in range(width):
                        if mask & (2 << j):
                            new.append((f'Z q{t}' if j == t else f'CZ q{j} q{t}')+suffix)
                    saved[op] += 1
                    break
        elif op in ('HMR', 'R'):
            state.reset(q[0], not guarded)
        elif op not in ('','Z','CZ','Z_POW','NEG','BIT_INVERT','BIT_STORE0','BIT_STORE1',
                        'BIT_XOR','REGISTER','APPEND_TO_REGISTER'):
            raise ValueError('Unsupported inverse-square-root instruction '+op)
        output.extend(new)
        state.compress()
    return '\n'.join(output)+'\n', {'qubits':width,'removed_charged':dict(saved),
                                  'input_ops':len(lines),'output_ops':len(output)}


def compile_candidate(official, source_kmb, target_kmb):
    """Write a complete hash-identified KMB only after a structural reduction."""
    official, source_kmb, target_kmb = map(Path, (official, source_kmb, target_kmb))
    sys.path.insert(0, str(official/'kickmix'))
    import kickmix as km
    if Path(km.__file__).resolve().parent != (official/'kickmix').resolve():
        raise ValueError('Unexpected Kickmix runtime')
    with tempfile.TemporaryDirectory(dir=target_kmb.parent) as tmp:
        path = Path(tmp)/'program.kmx'
        circ = km.Circuit.from_file(str(source_kmb), format='kmb')
        circ.to_file(str(path), format='kmx')
        from .v219_phase import fold
        folded, phase_report = fold(path.read_text())
        code, report = optimize(folded)
        report['removed_charged'].update(phase_report)
        report['source_sha256'] = hashlib.sha256(source_kmb.read_bytes()).hexdigest()
        report['candidate_created'] = False
        if report['removed_charged']:
            path.write_text(code)
            compiled = km.Circuit.from_file(str(path), format='kmx')
            compiled.to_file(str(target_kmb), format='kmb')
            report.update(candidate_created=True,
                          candidate_sha256=hashlib.sha256(target_kmb.read_bytes()).hexdigest())
        return report
