"""V225: block polynomial products and partial half-GCD resource screen.

Classical exact reference, not an organizer verifier or a quantum decoder.
The half-GCD recurrence is standard (Moenck; Brent-Gustavson-Yun;
https://flintlib.org/doc/algorithms/polynomials/half-gcd.html).
Independent implementation; no FLINT source copied.
Only compile_product_terms is a reversible gate-ready kernel.
"""
from collections import Counter
from functools import lru_cache
from random import Random


class GF:
    def __init__(self, bits=12, modulus=0x1053):
        self.bits, self.modulus = bits, modulus
        self.q = 1 << bits

    def mul(self, a, b):
        if not (0<=a<self.q and 0<=b<self.q):
            raise ValueError("out-of-field operand")
        z = 0
        while b:
            if b & 1:
                z ^= a
            b >>= 1
            a <<= 1
            if a & self.q:
                a ^= self.modulus
        return z

    def pow(self, a, n):
        if n<0:
            raise ValueError("negative exponent")
        z = 1
        while n:
            if n & 1:
                z = self.mul(z, a)
            a = self.mul(a, a)
            n >>= 1
        return z

    def inv(self, a):
        if not a:
            raise ZeroDivisionError("field inverse of zero")
        return self.pow(a, self.q - 2)


def trim(a):
    a = list(a)
    while a and a[-1] == 0:
        a.pop()
    return tuple(a)


def add(*args):
    n = max(map(len, args), default=0)
    z = [0] * n
    for a in args:
        for i, x in enumerate(a):
            z[i] ^= x
    return trim(z)


def shift(a, k):
    return (0,) * k + a if a else ()


def school(f, a, b):
    if not a or not b:
        return ()
    out = [0] * (len(a)+len(b)-1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i+j] ^= f.mul(x, y)
    return trim(out)


def evaluate(f, a, x):
    z = 0
    for c in reversed(a):
        z = f.mul(z,x) ^ c
    return z


@lru_cache(maxsize=32)
def lagrange(bits, modulus, n):
    f = GF(bits, modulus)
    if not 1 <= n <= f.q:
        raise ValueError("not enough distinct field points")
    # Columns of the inverse evaluation transform. All constants are public.
    result = []
    for x in range(n):
        p, den = (1,), 1
        for y in range(n):
            if y != x:
                p = school(f,p,(y,1))
                den = f.mul(den,x^y)
        inv = f.inv(den)
        result.append(tuple(f.mul(a,inv) for a in p))
    # Independent exact Vandermonde identity, including point zero.
    if any(evaluate(f,p,x) != int(i==x)
           for i,p in enumerate(result) for x in range(n)):
        raise AssertionError("interpolation certificate")
    return tuple(result)


@lru_cache(maxsize=1)
def field42():
    from src.dqi.v224_tensor import synthesize
    f = GF()
    dense = tuple((1<<i,1<<j,f.mul(1<<i,1<<j))
                  for i in range(12) for j in range(12))
    terms, audit = synthesize(dense,12,12,12)
    if len(terms) != 42 or audit["status"] != "exact_reduction":
        raise ValueError("expected exact rank-42 multiplication")
    return tuple(tuple(map(int,t)) for t in terms)


def pack(words):
    return sum(x << (12*i) for i,x in enumerate(words))


def unpack(x,n):
    return tuple((x >> (12*i)) & 4095 for i in range(n))


def pull(f, mask, x):
    return sum(((mask & f.mul(x,1<<i)).bit_count() & 1)<<i
               for i in range(12))


@lru_cache(maxsize=32)
def compile_product_terms(a,b,c=None):
    """Exact dirty-target XOR of polynomial product, truncated to c words.

    Inputs and target must occupy disjoint registers. The public evaluation,
    interpolation, and linear forms can be realized by CNOT basis changes.
    Every returned triple corresponds to one parity-controlled CCX and
    needs no extra clean qubit. The count does NOT include CX/runtime.
    """
    if not isinstance(a,int) or not isinstance(b,int) or a<1 or b<1:
        raise ValueError("positive public operand lengths required")
    n = a+b-1
    c = n if c is None else c
    if not isinstance(c,int) or not 1<=c<=n or n>4096:
        raise ValueError("invalid public target length")
    return compile_window(a,b,0,c)


@lru_cache(maxsize=64)
def compile_window(a,b,start,c):
    """XOR c consecutive product words, evaluating the two shortest axes.

    For output reversed in its window, the scalar tensor is i+j+k=H.
    Interpolate along the longest axis, pushing field constants through
    the multiplication before expanding to binary forms.
    """
    if any(type(v) is not int for v in (a,b,start,c)) or min(a,b,c)<1 or start<0 or start+c>a+b-1:
        raise ValueError("invalid product window")
    H=start+c-1
    sizes=(a,b,c)
    lo=[max(0,H-sum(sizes)+s+2) for s in sizes]
    axes=[range(low,min(H+1,size)) for low,size in zip(lo,sizes)]
    order=sorted(range(3),key=lambda i:len(axes[i]))
    i,j,k=order
    n=len(axes[i])+len(axes[j])-1
    f, terms = GF(), field42()
    out = {}
    def emit(x,y,z):
        if x and y and z:
            out[x,y] = out.get((x,y),0)^z
    if n>4096:
        raise ValueError("too many evaluation points")
    for x,wts in enumerate(lagrange(12,0x1053,n)):
        forms=[[0]*s for s in sizes]
        for d in (i,j):
            for r in axes[d]:
                forms[d][r]=f.pow(x,r-lo[d])
        for r in axes[k]:
            t=H-r-lo[i]-lo[j]
            if 0<=t<n:
                forms[k][r]=wts[t]
        forms[2].reverse()
        for u,v,w in terms:
            emit(pack([pull(f,u,p) for p in forms[0]]),
                 pack([pull(f,v,p) for p in forms[1]]),
                 pack([f.mul(w,t) for t in forms[2]]))
    return tuple((u,v,w) for (u,v),w in sorted(out.items()) if w)


def replay(terms, a,b,z=0):
    for u,v,w in terms:
        if ((u&a).bit_count() & 1) and ((v&b).bit_count() & 1):
            z ^= w
    return z


def emit_product(builder,left,right,target):
    """Native emitter adapter; integration requires a real source call site."""
    if any(len(x)%12 for x in (left,right,target)):
        raise ValueError("field-word alignment")
    from src.dqi.v218_arithmetic import accumulate
    terms = compile_product_terms(len(left)//12,len(right)//12,len(target)//12)
    accumulate(builder,left,right,target,terms=terms)


I = (((1,),()),((),(1,)))


class Screen:
    """Classical operation-count screen with adaptive degree lengths.

    Counters are NOT coherent resources: degree decisions, literal vs live
    zeros, history, inversions, scratch, branch routing, and restoration
    need a separate reversible implementation. No score is predicted.
    """
    def __init__(self,f,cutoff=4):
        self.f, self.cutoff = f,cutoff
        self.work = Counter()

    def prod(self,a,b):
        if not a or not b:
            return ()
        # Price each nonempty dense block, including scalar blocks.
        self.work["schoolbook"] += len(a)*len(b)
        self.work["eval_products"] += min(len(a)*len(b),len(a)+len(b)-1)
        self.work["poly_products"] += 1
        return school(self.f,a,b)

    def div(self,a,b):
        if not b or len(a)<len(b):
            raise ValueError("expected Euclidean division")
        r, q = list(a), [0]*(len(a)-len(b)+1)
        inv = self.f.inv(b[-1])
        self.work["inversions"] += 1
        while r and len(r)>=len(b):
            k = len(r)-len(b)
            q[k] = s = self.f.mul(r[-1],inv)
            self.work["schoolbook"] += len(b)
            self.work["eval_products"] += len(b)
            for i,x in enumerate(b[:-1]):
                r[i+k] ^= self.f.mul(s,x)
            r.pop()
            while r and not r[-1]:
                r.pop()
        return trim(q), tuple(r)

    def apply(self,M,a,b):
        return tuple(add(self.prod(row[0],a),self.prod(row[1],b))
                     for row in M)

    def mat(self,S,R):
        self.work["matrix_products"] += 1
        # Direct and Strassen options. Compare public shape costs only
        # approximately: this classical screen uses observed lengths.
        a,b=S[0]; c,d=S[1]; e,f=R[0]; g,h=R[1]
        direct = [(a,e),(b,g),(a,f),(b,h),(c,e),(d,g),(c,f),(d,h)]
        seven = [(add(a,d),add(e,h)),(add(c,d),e),
                 (a,add(f,h)),(d,add(g,e)),(add(a,b),h),
                 (add(c,a),add(e,f)),(add(b,d),add(g,h))]
        cost=lambda pairs: sum(min(len(x)*len(y),len(x)+len(y)-1)
                               for x,y in pairs if x and y)
        if cost(seven)<cost(direct):
            self.work["strassen"] += 1
            p1,p2,p3,p4,p5,p6,p7 = [self.prod(x,y) for x,y in seven]
            return ((add(p1,p4,p5,p7),add(p3,p5)),
                    (add(p2,p4),add(p1,p2,p3,p6)))
        p=[self.prod(x,y) for x,y in direct]
        return ((add(p[0],p[1]),add(p[2],p[3])),
                (add(p[4],p[5]),add(p[6],p[7])))

    def qmat(self,M,q):
        # Left multiply by the characteristic-two Euclidean step.
        return (M[1],tuple(add(M[0][i],self.prod(q,M[1][i]))
                           for i in range(2)))

    def seq(self,a,b,m):
        M=I
        while len(b)-1>=m:
            q,r=self.div(a,b)
            a,b=b,r
            M=self.qmat(M,q)
        return M,a,b

    def lift(self,M,A,B,a,b,k):
        # Reuse the high remainders, instead of multiplying M by the
        # original full operands. This is the important block distinction.
        if M==I:
            return a,b
        x,y=self.apply(M,trim(a[:k]),trim(b[:k]))
        return add(shift(A,k),x), add(shift(B,k),y)

    def half(self,a,b):
        d=len(a)-1
        if d<0 or len(b)>=len(a):
            raise ValueError("half-GCD requires deg(a)>deg(b)")
        m=(d+1)//2
        if len(b)-1<m:
            return I,a,b
        if d<=max(1,self.cutoff):
            return self.seq(a,b,m)
        self.work["recursive_nodes"]+=1
        R,A,B=self.half(trim(a[m:]),trim(b[m:]))
        A,B=self.lift(R,A,B,a,b,m)
        if len(B)-1<m:
            return R,A,B
        q,D=self.div(A,B)
        R=self.qmat(R,q)
        if len(D)-1<m:
            return R,B,D
        k=2*m-(len(B)-1)
        if not 0<k<=m:
            raise AssertionError("half-GCD degree invariant")
        S,C,E=self.half(trim(B[k:]),trim(D[k:]))
        C,E=self.lift(S,C,E,B,D,k)
        M=self.mat(S,R)
        if not len(C)-1>=m>len(E)-1:
            raise AssertionError("half-GCD stopping condition")
        return M,C,E


def apply_reference(f,M,a,b):
    return tuple(add(school(f,row[0],a),school(f,row[1],b))
                 for row in M)


def syndromes(f,errors,n):
    s=[0]*n
    for x,e in errors.items():
        v=e
        for i in range(n):
            v=f.mul(v,x)
            s[i]^=v
    return trim(s)


def decode_model(f,errors,t,cutoff):
    """Check locator, Forney magnitude and algebraic inverse, classically."""
    a=(0,)*(2*t)+(1,)
    b=syndromes(f,errors,2*t)
    engine=Screen(f,cutoff)
    M,A,B=engine.half(a,b)
    if apply_reference(f,M,a,b)!=(A,B):
        raise AssertionError("forward matrix contract")
    det=add(school(f,M[0][0],M[1][1]),school(f,M[0][1],M[1][0]))
    if det!=(1,):
        raise AssertionError("determinant")
    inverse=((M[1][1],M[0][1]),(M[1][0],M[0][0]))
    if apply_reference(f,inverse,A,B)!=(a,b):
        raise AssertionError("inverse matrix contract")
    locator=M[1][1]
    if len(locator)-1!=len(errors):
        raise AssertionError("locator degree")
    # S(z) = sum e*x/(1+x*z), so at z=1/x,
    # Omega(z)/Lambda'(z) = e in characteristic two.
    derivative=trim([locator[i] if i%2 else 0 for i in range(1,len(locator))])
    if not errors:
        # With zero syndrome, the unchanged second row is the identity.
        if B or locator!=(1,):
            raise AssertionError("zero syndrome")
    else:
        for x,e in errors.items():
            z=f.inv(x)
            if evaluate(f,locator,z):
                raise AssertionError("locator root")
            if f.mul(evaluate(f,derivative,z),e)!=evaluate(f,B,z):
                raise AssertionError("Forney magnitude")
    return dict(engine.work, matrix_words=sum(len(p) for row in M for p in row),
                remainder_words=len(A)+len(B))


def campaign(seed=225019):
    f=GF()
    rng=Random(seed)
    rows=[]
    # Do not treat this synthetic distribution as the organizer's.
    cases=[]
    for w in list(range(36))+[35]*16:
        cases.append(dict(zip(rng.sample(range(1,f.q),w),
                              [rng.randrange(1,f.q) for _ in range(w)])))
    for cutoff in (2,4,8,16,70):
        records=[decode_model(f,e,35,cutoff) for e in cases]
        full=[r for r,e in zip(records,cases) if len(e)==35]
        avg=lambda k:sum(r.get(k,0) for r in full)/len(full)
        rows.append(dict(cutoff=cutoff,cases=len(records),
                         full_weight_cases=len(full),
                         mean_forward_products=avg("eval_products"),
                         mean_schoolbook_products=avg("schoolbook"),
                         mean_inversions=avg("inversions"),
                         max_matrix_words=max(r["matrix_words"] for r in records),
                         optimistic_double_pass_ccx=84*avg("eval_products")))
    return {"status":"CLASSICAL_SCREEN_ONLY","seed":seed,
            "rows":rows,"native_verified":False,"score":None,
            "warning":"Adaptive trimmed lengths; inverse costs, phase scan, coherent routing and storage not included."}


if __name__=="__main__":
    import json
    print(json.dumps(campaign(),indent=2))
