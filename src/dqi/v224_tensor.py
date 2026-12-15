"""V224: exact bilinear-map compression and small-subfield interpolation.

Independent implementation of standard field interpolation. Related rank
constructions: Khoruzhii, Gelss, Pokutta, arXiv:2602.15285v2 (Polytof,
MIT; pinned 0dcac107d15adc34dc646242d222f21ae7d32699). No code copied.
This is a research compiler, not a native verifier or a submission generator.
"""
from functools import lru_cache
from random import Random
from operator import index
from copy import deepcopy


class Reject(ValueError):
    pass


def bits(x):
    if x < 0:
        raise Reject("Negative mask")
    while x:
        lo = x & -x
        yield lo.bit_length() - 1
        x ^= lo


def linear(cols, x):
    v = 0
    for i in bits(x):
        v ^= cols[i]
    return v


class Span:
    """Independent columns with exact GF(2) coordinate recovery."""
    def __init__(self, cols):
        self.pivots = {}
        self.basis = []
        self.indices = []
        for i, v in enumerate(cols):
            w, mask = self.reduce(v)
            if w:
                k = w.bit_length() - 1
                self.pivots[k] = (w, mask ^ (1 << len(self.basis)))
                self.basis.append(v)
                self.indices.append(i)

    def reduce(self, v):
        mask = 0
        for k in sorted(self.pivots, reverse=True):
            if (v >> k) & 1:
                w, m = self.pivots[k]
                v ^= w
                mask ^= m
        return v, mask

    def coord(self, v):
        remainder, mask = self.reduce(v)
        if remainder:
            raise Reject("Not in linear span")
        return mask


def table_of(terms, n, m, k):
    tab = [[0] * m for _ in range(n)]
    for a, b, c in terms:
        if not (0 < a < 1 << n and 0 < b < 1 << m and 0 < c < 1 << k):
            raise Reject("Invalid tensor term")
        for i in bits(a):
            for j in bits(b):
                tab[i][j] ^= c
    return tab


class Algebra:
    def __init__(self, table, one):
        self.t = table
        self.n = len(table)
        self.one = one

    def mul(self, a, b):
        return linear([linear(self.t[i], b) for i in bits(a)],
                      (1 << a.bit_count()) - 1)

    def pow(self, a, k):
        r = self.one
        while k:
            if k & 1:
                r = self.mul(r, a)
            a = self.mul(a, a)
            k >>= 1
        return r

    def inv(self, a):
        if not a:
            raise Reject("Zero denominator")
        r = self.pow(a, (1 << self.n) - 2)
        if self.mul(a, r) != self.one:
            raise Reject("Not a field inverse")
        return r

    def powers(self, a, n):
        r = [self.one]
        for _ in range(1, n):
            r.append(self.mul(r[-1], a))
        return r


def candidate_elements(n):
    yield from range(1, min(1 << n, 256))
    yield from (1 << i for i in range(n))
    rng = Random(224019 + n)
    for _ in range(512):
        yield rng.randrange(1, 1 << n)


def pullback(mask, cols):
    return sum(((mask & c).bit_count() & 1) << i
               for i, c in enumerate(cols))


def field_terms(f):
    """Construct symmetric rank 3/6/9/15/42/99 schemes in f's basis."""
    n = f.n
    if n in (2, 3):
        if any(f.t[i][j] != f.t[j][i] for i in range(n) for j in range(n)):
            raise Reject("Noncommutative")
        terms = []
        for i in range(n):
            d = 0
            for j in range(n):
                d ^= f.t[i][j]
                if i < j and f.t[i][j]:
                    p = (1 << i) | (1 << j)
                    terms.append((p, p, f.t[i][j]))
            if d:
                terms.append((1 << i, 1 << i, d))
        return tuple(terms)
    s = {4: 2, 6: 2, 12: 3, 24: 4}.get(n)
    if s is None:
        raise Reject("Unsupported field dimension")
    m, q = n // s, 1 << s
    sub = None
    for a in candidate_elements(n):
        g = f.pow(a, ((1 << n) - 1) // (q - 1))
        cols = f.powers(g, s)
        span = Span(cols)
        if len(span.basis) == s and f.pow(g, q) == g:
            try:
                t = [[span.coord(f.mul(x, y)) for y in cols] for x in cols]
                sub = Algebra(t, span.coord(f.one))
                subcols = cols
                break
            except Reject:
                pass
    if sub is None:
        raise Reject("Subfield not found")
    for z in candidate_elements(n):
        zp = f.powers(z, m)
        tower = Span([f.mul(c, p) for p in zp for c in subcols])
        if len(tower.basis) == n:
            break
    else:
        raise Reject("Tower basis not found")
    inner = field_terms(sub)
    # Polynomial products have degree <= 2m-2. A point at infinity
    # captures their leading coefficient when q finite points are one short.
    points = list(range(min(q, 2 * m - 1)))
    infinity = len(points) == 2 * m - 2
    if len(points) + int(infinity) != 2 * m - 1:
        raise Reject("Insufficient interpolation points")
    embedded = [linear(subcols, p) for p in points]
    eval_points = points + ([None] if infinity else [])
    weights = []
    for p in embedded:
        num, den = f.one, f.one
        for u in embedded:
            if u != p:
                num = f.mul(num, z ^ u)
                den = f.mul(den, p ^ u)
        weights.append(f.mul(num, f.inv(den)))
    if infinity:
        prod = f.one
        for p in embedded:
            prod = f.mul(prod, z ^ p)
        weights.append(prod)

    def evaluate(x, p):
        c = tower.coord(x)
        if p is None:
            return c >> ((m - 1) * s)
        r = 0
        for j in reversed(range(m)):
            r = sub.mul(r, p) ^ ((c >> (j * s)) & (q - 1))
        return r

    terms = []
    for p, w in zip(eval_points, weights):
        ec = [evaluate(1 << i, p) for i in range(n)]
        for a, b, c in inner:
            aa, bb = pullback(a, ec), pullback(b, ec)
            cc = f.mul(w, linear(subcols, c))
            if aa and bb and cc:
                terms.append((aa, bb, cc))
    return tuple(terms)


def certify(f):
    """Commutative associative unital algebra with bijective Frobenius
    and only GF(2) fixed points is a field (no nilpotents or idempotents)."""
    e = [1 << i for i in range(f.n)]
    if any(f.mul(f.one,x) != x for x in e):
        raise Reject("Identity")
    squares = [f.mul(x,x) for x in e]
    if len(Span(squares).basis)!=f.n or len(Span([x^s for x,s in zip(e,squares)]).basis)!=f.n-1:
        raise Reject("Frobenius test")
    for i,x in enumerate(e):
        for j,y in enumerate(e):
            if f.t[i][j] != f.t[j][i]:
                raise Reject("Noncommutative")
            for k,z in enumerate(e):
                if linear(f.t[k],f.t[i][j]) != linear(f.t[i],f.t[j][k]):
                    raise Reject("Nonassociative")


def synthesize(terms,n,m,k):
    rows = tuple(tuple(map(index,row)) for row in terms)
    if min(n,m,k)<1 or any(len(row)!=3 for row in rows):
        raise Reject("Invalid tensor dimensions")
    candidate, audit = _cached(rows,n,m,k)
    return candidate, deepcopy(audit)


@lru_cache(maxsize=512)
def _cached(terms, n, m, k):
    """Return (candidate, audit). Never return an inequivalent tensor.

    The exact bilinear identity on all original basis pairs is sufficient
    for every input, even when the output basis is not the field basis.
    No field assumption about an upstream tensor is taken on trust.
    """
    terms = tuple(tuple(map(int, row)) for row in terms)
    original = table_of(terms, n, m, k)
    # Compress left/right radicals and the output image independently.
    left_cols = [sum(v << (k*j) for j, v in enumerate(row))
                 for row in original]
    right_cols = [sum(original[i][j] << (k*i) for i in range(n))
                  for j in range(m)]
    left, right = Span(left_cols), Span(right_cols)
    output = Span([v for row in original for v in row])
    dims = (len(left.basis), len(right.basis), len(output.basis))
    audit = {"shape": [n,m,k], "effective": list(dims),
             "original_terms": len(terms), "selected_terms": len(terms)}
    if not dims[0] == dims[1] == dims[2] or dims[0] not in (2,3,4,6,12,24):
        return terms, dict(audit, status="unsupported_effective_shape")
    d = dims[0]
    expected = {2:3, 3:6, 4:9, 6:15, 12:42, 24:99}[d]
    try:
        tab = [[output.coord(original[i][j]) for j in right.indices]
               for i in left.indices]
        # Normalize different left/right coordinate frames. For a field
        # multiplication isotopy, x -> B(x,b), y -> B(a,y) are bijective.
        raw = Algebra(tab, 0)
        L = [tab[i][0] for i in range(d)]
        R = tab[0][:]
        ls, rs = Span(L), Span(R)
        if len(ls.basis) != d or len(rs.basis) != d:
            raise Reject("Singular normalization")
        t = [[raw.mul(ls.coord(1 << i), rs.coord(1 << j))
              for j in range(d)] for i in range(d)]
        f = Algebra(t, tab[0][0])
        if not f.one or any(f.mul(f.one, 1 << i) != 1 << i or
                            f.mul(1 << i, f.one) != 1 << i for i in range(d)):
            raise Reject("Invalid identity")
        if any(t[i][j] != t[j][i] for i in range(d) for j in range(i)):
            raise Reject("Not a commutative field isotope")
        certify(f)
        audit["field_degree"] = d
        if expected >= len(terms):
            return terms, dict(audit, status="already_at_or_below_target")
        local = field_terms(f)
        lc = [linear(L, left.coord(v)) for v in left_cols]
        rc = [linear(R, right.coord(v)) for v in right_cols]
        candidate = tuple((pullback(a, lc), pullback(b, rc), linear(output.basis, c))
                          for a,b,c in local)
        if table_of(candidate, n, m, k) != original:
            raise Reject("Exact basis-pair comparison failed")
        if len(candidate) >= len(terms):
            raise Reject("No rank reduction")
        return candidate, dict(audit, status="exact_reduction",
                               selected_terms=len(candidate), basis_pairs=n*m)
    except Reject as exc:
        return terms, dict(audit, status="rejected", reason=str(exc))


def screen(terms, left, right, target):
    """Use at the field_tensor call boundary; count every actual emission.

    The caller must use the existing exact parity-controlled CCX emitter,
    preserve disjoint register checks, and verify the complete native circuit.
    No native generator has been patched automatically by this module.
    """
    return synthesize(terms,
                      len(left), len(right), len(target))
