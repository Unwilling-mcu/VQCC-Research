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
from collections import Counter
from pathlib import Path

import numpy as np

from .v228_product_space import windows
from .v228_exact_loader import bits, xor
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
    full = entry[-1]
    if full <= 0 or full & (full + 1) or any(x & ~full for x in entry):
        raise ValueError("invalid truth table or constant")
    s.add(full)
    wires = []
    for i, x in enumerate(entry[:-1]):
        if s.add(x):
            wires.append(i)
    n = len(s.vectors) - 1
    forms = [quadratic(s.exact(a), s.exact(b)) for a, b in ops]
    quantities = []
    sigs = []
    for outmask in output:
        q = zero()
        for i in bits(outmask):
            if i >= len(forms):
                raise ValueError("out-of-range product dependency")
            q = qxor(q, forms[i])
        quantities.append(q)
        sigs.append(signature(q[2], n))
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
    # Record the nonlinear contribution only. Linear transport by the
    # original X/CX backbone is unchanged and must be added by an emitter.
    def physical(mask):
        return sum(1 << wires[i] for i in bits(mask))

    def table(mask):
        return xor(entry[j] for j in bits(mask))

    products = []
    for _, _, _, (_, _, pairs) in plan:
        products.extend((physical(a), physical(b)) for a, b in pairs)
    corrections = []
    for row, q, sig in zip(output, quantities, sigs):
        om = span.exact(sig)
        choicemask = chosen.exact(om)
        const, linear, _ = q
        actual = zero()
        flags = 0
        offset = 0
        for i, (_, _, _, (fc, fl, pairs)) in enumerate(plan):
            if choicemask >> i & 1:
                const ^= fc
                linear ^= fl
                for j, (a, b) in enumerate(pairs):
                    flags |= 1 << (offset+j)
                    actual = qxor(actual, quadratic(a << 1, b << 1))
            offset += len(pairs)
        if qxor(actual, (const, linear, frozenset())) != q:
            raise AssertionError("formal affine/quadratic replay")
        correction = physical(linear) | (const << 128)
        got = table(correction) ^ xor(table(products[j][0]) & table(products[j][1])
                                      for j in bits(flags))
        if got != xor(ops[j][0] & ops[j][1] for j in bits(row)):
            raise AssertionError("physical truth-table replay")
        corrections.append((correction, flags))
    cost = sum(z[0] for z in plan)
    return dict(ops=len(ops), output_dimension=d, independent_entry=n,
                formal_scalar_lower_bound=max(t[0] for t in qmask) if qmask else 0,
                products=products, output_corrections=corrections,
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
    counts = Counter()
    slots = []
    for k in [0, 1, 5, 7, 11, 2, 3, 4, 6, 8, 9, 10, 12, 13, 14]:
        p = kmx/f"angle_k_{k}.kmx"
        require(digest(p) == pins[k]["kmx"], "protected loader export")

        def packed(slot):
            return [sum(int(x) << (7*j) for j, x in enumerate(row))
                    for row in words[:, 5*slot:5*slot+5]]

        tally = Counter()
        candidates = []
        for i, cut in enumerate(windows(p.read_text(), packed(k-1) if k else [0]*1219, packed(k))):
            size = len(cut[1])
            tally["windows"] += 1
            tally["ccx"] += size
            if size < 3 or size > 14:
                tally["under_three" if size < 3 else "over_fourteen"] += 1
                continue
            tally["bounded"] += 1
            result = screen(*cut)
            tally[result["status"]] += 1
            if result["status"] == "basis_dimension_limit":
                continue
            tally["factored_ccx"] += size
            tally["basis_cost"] += result["separated_basis_upper_bound"]
            tally["coupled_rows_present"] += int(any(m.bit_count() >= 3 for m in cut[2]))
            tally["saving"] += result["theoretical_saving"]
            if result["theoretical_saving"]:
                candidates.append(dict(window=i, **result))
        require(tally["ccx"] == pins[k]["before"], "incomplete partition")
        slots.append(dict(slot=k, counts=dict(tally), candidates=candidates))
        counts.update(tally)
    return dict(scope="Paired legal product contributions only. No phase or routing claim.",
                totals=dict(counts), slots=slots, native_candidate=None, score=None)


if __name__ == "__main__":
    print(json.dumps(campaign(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
