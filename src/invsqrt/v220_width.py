"""Affine compression certificates for the 36-wire inverter and a reversible parity frame."""
import random
import re

def coordinates(columns, target):
    pivots = {}
    for i, v in enumerate(columns):
        mask = 1 << i
        while v:
            k = v.bit_length()
            if k not in pivots:
                pivots[k] = v, mask
                break
            w, row = pivots[k]
            v ^= w
            mask ^= row
    mask = 0
    while target:
        k = target.bit_length()
        if k not in pivots:
            return None
        w, row = pivots[k]
        target ^= w
        mask ^= row
    return mask


def erase_affine(wires, target, ones):
    """Find a reversible basis change clearing target on the supplied exact domain.

    Reversing these gates restores the target while the supporting parities are
    preserved. This emitter requires exact truth columns, never sampled columns.
    """
    columns = wires.copy()
    columns[target] = 0
    mask = coordinates([*columns, ones],wires[target])
    if mask is None:
        return None
    return [f'CX q{i} q{target}' for i in range(len(wires)) if mask>>i & 1] + (
        [f'X q{target}'] if mask >> len(wires) else [])


def witness(assembly):
    rows = assembly.splitlines()
    register = [int(row.split()[1][1:]) for row in rows if row.startswith('APPEND_TO_REGISTER ')]
    assert register == list(range(22))
    inputs = random.Random(220008).sample(range(1,3133453),1024)
    ones = (1<<len(inputs))-1
    q = [sum(((x>>i)&1)<<j for j,x in enumerate(inputs)) for i in register] + [0]*14
    bits,stack = {},[True]
    for line, row in enumerate(rows,1):
        w = row.split()
        op = w[0]
        a = [int(i) for i in re.findall(r'\bq(\d+)\b',row)]
        active = stack[-1] and ('if' not in w or bits.get(w[-1],False))
        if op == 'PUSH_CONDITION':
            stack.append(active)
        elif op == 'POP_CONDITION':
            stack.pop()
        elif not active:
            continue
        elif op == 'X':
            q[a[0]] ^= ones
        elif op == 'CX':
            q[a[1]] ^= q[a[0]]
        elif op == 'CCX':
            q[a[2]] ^= q[a[0]] & q[a[1]]
        elif op in ('SWAP','CSWAP'):
            i,j = a[-2:]
            diff = q[i]^q[j]
            if op == 'CSWAP':
                diff &= q[a[0]]
            q[i] ^= diff
            q[j] ^= diff
        elif op == 'HMR':
            q[a[0]] = 0
            bits[w[2]] = False
        elif op == 'BIT_INVERT':
            bits[w[1]] = not bits.get(w[1],False)
        elif op not in {'APPEND_TO_REGISTER','REGISTER','NEG','Z','CZ','CCZ','Z_POW'}:
            raise ValueError(op)
        if op not in {'CCX','CSWAP'}:
            continue
        # An affinely independent subset proves independence on the whole domain.
        cols = [ones,*q]
        if all(coordinates(cols[:i],v) is None for i,v in enumerate(cols)):
            first_use = {}
            for after,cmd in enumerate(rows[line:],line+1):
                for wire in re.findall(r'\bq(\d+)\b',cmd):
                    first_use.setdefault(wire,[after,cmd.split()[0]])
                if len(first_use)==len(q):
                    break
            return dict(cut=line,width=len(q),affine_rank=36,legal_inputs=len(inputs),
                        branch='all HMR outcomes zero',next_wire_use=first_use)
    return dict(affine_rank=None)
