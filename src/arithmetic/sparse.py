"""Sparse interpolation of the fifth power. GF(16) basis x^4+x+1."""
from . import v213 as field
from .v213 import bits, mul, par, power, quadratic4, xor


def interpolation():
    degrees = sorted({4*i+j for i in range(3) for j in range(3)})
    # Reduce evaluation rows with their transformation vectors. At full
    # rank, each pivot row gives one coefficient as a sum of evaluations.
    rows = {}
    for p in range(16):
        row = [field.power(p, d, 4, 0x13) for d in degrees]
        row += [int(i == p) for i in range(16)]
        for i, pivot in sorted(rows.items()):
            row = add_multiple(row, pivot, row[i])
        pivot_index = next((i for i in range(len(degrees)) if row[i]), None)
        if pivot_index is None:
            continue
        inv = field.power(row[pivot_index], 14, 4, 0x13)
        row = [field.mul(x, inv, 4, 0x13) for x in row]
        rows = {i: add_multiple(v, row, v[pivot_index]) for i, v in rows.items()}
        rows[pivot_index] = row
        if len(rows) == len(degrees):
            break
    assert len(rows) == len(degrees)
    polynomials = {}
    for point in range(16):
        coeff = [0]*11
        for index, degree in enumerate(degrees):
            coeff[degree] = rows[index][len(degrees)+point]
        if any(coeff):
            polynomials[point] = coeff
    return list(polynomials), list(polynomials.values())


def add_multiple(row, pivot, scalar):
    return [x ^ field.mul(y, scalar, 4, 0x13) for x, y in zip(row, pivot)]

def compile_fifth(poly=0x1053):
    exponent = 5
    # Polynomial degree two over GF(16), raised to exponent 3 or 5.
    # At each interpolation point the map is quadratic over GF(2).
    root=next(x for x in range(2,4096) if power(x,4,12,poly)^x^1==0)
    embed=[xor(power(root,j,12,poly) for j in bits(x)) for x in range(16)]
    theta=next(x for x in range(2,4096) if x not in embed)
    cols=[mul(embed[1<<i],power(theta,j,12,poly),12,poly) for j in range(3) for i in range(4)]
    coords={xor(cols[i] for i in bits(x)):x for x in range(4096)}
    assert len(coords)==4096
    points,L=interpolation()
    local,linear=quadratic4(exponent)
    terms={};lin=[0]*12
    for p,lc in zip(points,L):
        def ev(x):
            return xor(mul((coords[x]>>(4*j))&15,power(p,j,4,0x13),4,0x13) for j in range(3))
        E=[ev(1<<i) for i in range(12)]
        def compose(mask):return sum(par(x&mask)<<i for i,x in enumerate(E))
        weight=xor(mul(embed[v],power(theta,j,12,poly),12,poly) for j,v in enumerate(lc))
        def output(v):return mul(weight,embed[v],12,poly)
        for a,b,c in local:
            a,b=compose(a),compose(b);c=output(c)
            if not a or not b or not c:continue
            if a==b:
                for i in bits(a):lin[i]^=c
            else:
                key=tuple(sorted((a,b)));terms[key]=terms.get(key,0)^c
        for i,y in enumerate(E):
            lin[i]^=output(xor(linear[j] for j in bits(y)))
    terms=[(a,b,c) for (a,b),c in sorted(terms.items()) if c]
    return terms,lin,len(local)
