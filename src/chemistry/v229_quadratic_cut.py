"""V229 exact quadratic cut screen for the protected chemistry loaders.

This is a mathematically exact *window-boundary* screen, NOT a native
circuit rewrite or an official verifier run. It considers GF(2)-quadratic
expressions across three or more independent CCX products and prices a
constructive, separately factored basis of the output quadratic space.
All 1,219 legal forward/reverse input transitions are included by the
V228 window extractor. Original incoming dirty words are live functions.
The basis cost does NOT include preparation, routing, cleanup or phases.
"""
import json
import sys
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from .v228_product_space import windows
from .v228_exact_loader import bits
from .v228_verify import ROOT, digest, require


class Span:
    def __init__(self):
        self.pivots = {}
        self.vectors = []

    def coord(self, x):
        mask = 0
        for k in sorted(self.pivots, reverse=True):
            if (x >> k) & 1:
                row, label = self.pivots[k]
                x ^= row
                mask ^= label
        return (x, mask)

    def add(self, x):
        r, c = self.coord(x)
        if not r:
            return False
        i = len(self.vectors)
        self.vectors.append(x)
        self.pivots[r.bit_length() - 1] = (r, c ^ (1 << i))
        return True

    def exact(self, x):
        rem, mask = self.coord(x)
        if rem:
            raise ValueError("value outside entry span")
        return mask


def quadratic(u, v):
    """Boolean product of two affine forms, bit 0 = constant coordinate.

    Return constant, linear mask, and the set of unique quadratic pairs.
    Diagonal products x_i^2=x_i are charged as linear, not AND gates.
    """
    uc, vc = u & 1, v & 1
    a, b = u >> 1, v >> 1
    const = uc & vc
    linear = (b if uc else 0) ^ (a if vc else 0) ^ (a & b)
    quad = set()
    for i in bits(a):
        for j in bits(b):
            if i == j:
                continue
            pair = (min(i, j), max(i, j))
            if pair in quad:
                quad.remove(pair)
            else:
                quad.add(pair)
    return const, linear, frozenset(quad)


def qxor(a, b):
    return (a[0] ^ b[0], a[1] ^ b[1], a[2] ^ b[2])


def zero():
    return (0, 0, frozenset())


def qpairs_xor(a, b):
    return a.symmetric_difference(b)


def factor(q):
    """Construct a rank-optimal XOR/AND decomposition of one quadratic form.

    The alternating polar matrix has rank 2r, so r ANDs are necessary
    for any circuit computing this *single scalar quadratic* with affine
    forms as AND inputs. For multiple outputs, shared ANDs can lower
    costs relative to separately factoring each scalar function.
    """
    const, linear, edges = q
    edges = set(edges)
    products = []
    while edges:
        p, r = min(edges)
        # Symplectic elimination, columns of the polar matrix.
        u = sum(1 << i for x, y in edges for i in
                ((x if y == r else y if x == r else -1),) if i >= 0)
        v = sum(1 << i for x, y in edges for i in
                ((x if y == p else y if x == p else -1),) if i >= 0)
        if not ((u >> p) & 1 and (v >> r) & 1):
            raise AssertionError("bad polar pivot")
        products.append((u, v))
        linear ^= u & v
        for i in bits(u):
            for j in bits(v):
                if i == j:
                    continue
                edge = (min(i, j), max(i, j))
                if edge in edges:
                    edges.remove(edge)
                else:
                    edges.add(edge)
        if any(p in x or r in x for x in edges):
            raise AssertionError("polar elimination did not clear pivot")
    return (const, linear, tuple(products))


def value(q, x):
    z = q[0] ^ ((q[1] & x).bit_count() & 1)
    for i, j in q[2]:
        z ^= ((x >> i) & 1) & ((x >> j) & 1)
    return z


def factor_value(f, x):
    z = f[0] ^ ((f[1] & x).bit_count() & 1)
    for a, b in f[2]:
        z ^= ((a & x).bit_count() & 1) & ((b & x).bit_count() & 1)
    return z


def signature(edges, n):
    return sum(1 << (i * n + j) for i, j in edges)


def quad_from_signature(sig, n):
    return (0, 0, frozenset((i, j) for i in range(n)
                            for j in range(i + 1, n)
                            if (sig >> (i * n + j)) & 1))


def screen(entry, ops, output, max_products=14, max_dimension=8):
    if not 3 <= len(ops) <= max_products:
        return None
    if len(output) != 128 or len(entry) != 129:
        raise ValueError("unexpected protected loader boundary shape")
    s = Span()
    s.add(entry[-1])  # constant first; the caller supplies full legal mask
    for x in entry[:-1]:
        s.add(x)
    n = len(s.vectors) - 1
    forms = [quadratic(s.exact(a), s.exact(b)) for a, b in ops]
    quantities = []
    sigs = []
    for outmask in output:
        if not outmask:
            continue
        q = zero()
        for i in bits(outmask):
            if i >= len(forms):
                raise ValueError("out-of-range product dependency")
            q = qxor(q, forms[i])
        if q[2]:
            quantities.append(q)
            sigs.append(signature(q[2], n))
    if not quantities:
        return dict(ops=len(ops), output_dimension=0,
                    status="no_quadratic_output")
    span = Span()
    original_basis = []
    for sig in sigs:
        if span.add(sig):
            original_basis.append(sig)
    d = len(original_basis)
    if d > max_dimension:
        return dict(ops=len(ops), output_dimension=d,
                    status="basis_dimension_limit")
    qmask = []
    old = 0
    # Original basis functions provide a coordinate frame for the output.
    for i in range(1, 1 << d):
        sig = 0
        for j in bits(i):
            sig ^= original_basis[j]
        f = factor(quad_from_signature(sig, n))
        qmask.append((len(f[2]), i, sig, f))
    chosen = Span()
    plan = []
    for charge, mask, sig, f in sorted(qmask, key=lambda x:(x[0],x[1])):
        if chosen.add(mask):
            plan.append((charge, mask, sig, f))
            if len(plan) == d:
                break
    if len(plan) != d:
        raise AssertionError("missing quadratic basis")
    for q, sig in zip(quantities, sigs):
        om = span.exact(sig)
        choicemask = chosen.exact(om)
        recovered = 0
        for i in bits(choicemask):
            recovered ^= plan[i][2]
        if recovered != sig:
            raise AssertionError("quadratic basis replay failed")
    cost = sum(z[0] for z in plan)
    return dict(ops=len(ops), output_dimension=d, independent_entry=n,
                scalar_lower_bound=max(len(factor(q)[2]) for q in quantities),
                separated_basis_upper_bound=cost,
                theoretical_saving=max(0,len(ops)-cost),
                status="mathematical_candidate" if cost<len(ops)
                else "no_separated_basis_gain",
                excluded=["original input routing","new affine-function preparation",
                          "dirty-target controls","fanout","temporary AND erasure",
                          "measurement outcomes and relative phase",
                          "width cap and complete native verification"])


def campaign(kmx, npz):
    pins=json.loads((ROOT/'receipts/v228-audit.json').read_text())['loaders']
    manifest=json.loads((ROOT/'receipts/v222-verified.json').read_text())['archive']['members']
    require(digest(npz)==manifest['dfthcsos/submission.npz'], "protected factorization")
    with np.load(npz,allow_pickle=False) as z:
        words=z['angle_words']
    previous=[0]*1219
    summary=[]
    for k,pin in enumerate(pins):
        p=kmx/f"angle_k_{k}.kmx"
        require(digest(p)==pin['kmx'], "protected loader export")
        current=[sum(int(x)<<(7*j) for j,x in enumerate(row))
                 for row in words[:,5*k:5*k+5]]
        cells=[]
        total=0
        for i,cut in enumerate(windows(p.read_text(),previous,current)):
            result=screen(*cut)
            if result:
                cells.append(dict(window=i,**result))
                total+=result.get("theoretical_saving",0)
        summary.append(dict(slot=k,windows_screened=len(cells),
                            hypothetical_upper_savings=total,
                            mathematical_candidates=[r for r in cells
                                if r.get('status')=='mathematical_candidate']))
        previous=current
    return dict(status="MATHEMATICAL_CUT_SCREEN_ONLY",
                scope="Three-plus-gate quadratic output bases on exact V228 windows",
                full_native_candidate=None, new_score=None,
                note="No candidate may be promoted without coherent replacement, phase and scratch proofs, width and official verifier.",
                slots=summary)


if __name__=="__main__":
    print(json.dumps(campaign(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
