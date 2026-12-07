"""V213 independently implemented quadratic kernels for GF(2^12).
SPDX-License-Identifier: Apache-2.0
Inspired by Syed Asad Ali's Apache-2.0 field_tensor.py and
quantum_reciprocal.py (Rithvik Redrouthu team milestone generators).
Prior art: interpolation over a subfield and quadratic Boolean synthesis.
No external source copied. Local arithmetic and gate proof, not a full decoder.
"""
import itertools, json, hashlib
from pathlib import Path

def mul(a,b,k=12,poly=0x1053):
    r=0
    while b:
        if b&1:r^=a
        b>>=1;a<<=1
        if a>>k:a^=poly
    return r
def power(a,n,k=12,poly=0x1053):
    r=1
    while n:
        if n&1:r=mul(r,a,k,poly)
        a=mul(a,a,k,poly);n>>=1
    return r
def xor(xs):
    z=0
    for x in xs:z^=x
    return z
def par(x):return x.bit_count()&1
def bits(x):return [i for i in range(x.bit_length()) if x>>i&1]
def lagrange(points,k,poly):
    L=[]
    for i,p in enumerate(points):
        c=[1];den=1
        for j,q in enumerate(points):
            if i==j:continue
            den=mul(den,p^q,k,poly)
            out=[0]*(len(c)+1)
            for h,v in enumerate(c):out[h]^=mul(v,q,k,poly);out[h+1]^=v
            c=out
        inv=power(den,(1<<k)-2,k,poly)
        assert mul(inv,den,k,poly)==1
        L.append([mul(v,inv,k,poly) for v in c])
    for i,c in enumerate(L):
        for j,q in enumerate(points):
            assert xor(mul(v,power(q,h,k,poly),k,poly) for h,v in enumerate(c))==int(i==j)
    return L
def quadratic4(exponent):
    """Exact cover of the nonlinear output span by decomposable forms.
    GF(16), polynomial x^4+x+1. Search all 35 distinct 2-plane forms.
    """
    ij=list(itertools.combinations(range(4),2))
    values=[power(x,exponent,4,0x13) for x in range(16)]
    coeff=[values[(1<<i)|(1<<j)]^values[1<<i]^values[1<<j] for i,j in ij]
    outputs=[sum(((c>>k)&1)<<i for i,c in enumerate(coeff)) for k in range(4)]
    choices={}
    for a,b in itertools.combinations(range(1,16),2):
        q=sum((((a>>i&1)*(b>>j&1))^((a>>j&1)*(b>>i&1)))<<k for k,(i,j) in enumerate(ij))
        if q:choices.setdefault(q,(a,b))
    def combinations_of(qs):
        return {xor(q for i,q in enumerate(qs) if mask>>i&1):mask for mask in range(1<<len(qs))}
    for r in range(7):
        for qs in itertools.combinations(choices,r):
            S=combinations_of(qs)
            if all(x in S for x in outputs):
                terms=[(*choices[q],sum(((S[o]>>j)&1)<<b for b,o in enumerate(outputs))) for j,q in enumerate(qs)]
                terms=[t for t in terms if t[2]]
                lin=[values[1<<i]^xor(c for a,b,c in terms if par(a&(1<<i)) and par(b&(1<<i))) for i in range(4)]
                for x,v in enumerate(values):
                    assert xor(c for a,b,c in terms if par(a&x) and par(b&x))^xor(lin[i] for i in bits(x))==v
                return terms,lin
    raise AssertionError("no quadratic decomposition")
def compile_kernel(exponent,poly=0x1053):
    assert exponent in (3,5)
    # Polynomial degree two over GF(16), raised to exponent 3 or 5.
    # At each interpolation point the map is quadratic over GF(2).
    root=next(x for x in range(2,4096) if power(x,4,12,poly)^x^1==0)
    embed=[xor(power(root,j,12,poly) for j in bits(x)) for x in range(16)]
    theta=next(x for x in range(2,4096) if x not in embed)
    cols=[mul(embed[1<<i],power(theta,j,12,poly),12,poly) for j in range(3) for i in range(4)]
    coords={xor(cols[i] for i in bits(x)):x for x in range(4096)}
    assert len(coords)==4096
    points=list(range(2*exponent+1))
    L=lagrange(points,4,0x13)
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
def emit(terms,lin):
    """Reversible CX/CCX schedule on source q0..11, target q12..23.
    Source and arbitrary initial target preserved/additive; no scratch."""
    for i,c in enumerate(lin):
        for j in bits(c):yield ('CX',i,12+j)
    for a,b,c in terms:
        # Pick pivot i in a, adjust b to coordinates after first exposure.
        i=bits(a)[0]
        b2=b^((a^(1<<i)) if b>>i&1 else 0)
        j=bits(b2&~(1<<i))[0]
        k=12+bits(c)[0]
        prep=[(u,i) for u in bits(a) if u!=i]+[(u,j) for u in bits(b2) if u!=j]+[(k,12+u) for u in bits(c) if 12+u!=k]
        for u,v in prep:yield ('CX',u,v)
        yield ('CCX',i,j,k)
        for u,v in reversed(prep):yield ('CX',u,v)

def gf16_product_terms():
    # GF(16) over GF(4), quadratic Karatsuba with three rank-3 GF(4) products.
    smallroot=next(x for x in range(2,16) if power(x,2,4,0x13)^x^1==0)
    E=[xor(power(smallroot,j,4,0x13) for j in bits(x)) for x in range(4)]
    theta=next(x for x in range(2,16) if x not in E)
    cols=[mul(E[1<<i],power(theta,j,4,0x13),4,0x13) for j in range(2) for i in range(2)]
    inv={xor(cols[i] for i in bits(x)):x for x in range(16)}
    assert len(inv)==16
    # A0B0*(1+theta), A1B1*(theta^2+theta),
    # (A0+A1)(B0+B1)*theta.
    result=[]
    for block,w in ((0,1^theta),(1,power(theta,2,4,0x13)^theta),(2,theta)):
        ev=[]
        for i in range(4):
            x=inv[1<<i];u=x&3;v=x>>2;ev.append((u,v,u^v)[block])
        for mask,output in [(1,3),(2,1),(3,2)]:
            a=sum(par(x&mask)<<i for i,x in enumerate(ev))
            result.append((a,mul(w,E[output],4,0x13)))
    assert len(result)==9
    for x in range(16):
        for y in range(16):
            assert xor(c for a,c in result if par(a&x) and par(a&y))==mul(x,y,4,0x13)
    return result

def compile_power17(poly=0x1053):
    root=next(x for x in range(2,4096) if power(x,4,12,poly)^x^1==0)
    embed=[xor(power(root,j,12,poly) for j in bits(x)) for x in range(16)]
    theta=next(x for x in range(2,4096) if x not in embed)
    cols=[mul(embed[1<<i],power(theta,j,12,poly),12,poly) for j in range(3) for i in range(4)]
    coords={xor(cols[i] for i in bits(x)):x for x in range(4096)}
    assert len(coords)==4096
    # Frobenius16 fixes all GF16 coefficients. Diagonal terms are linear
    # squaring maps; three off-diagonal products need only 27 CCX.
    linear=[]
    for k in range(12):
        x=coords[1<<k]
        linear.append(xor(mul(embed[power((x>>(4*i))&15,2,4,0x13)],power(theta,17*i,12,poly),12,poly) for i in range(3)))
    terms=[]
    for i,j in itertools.combinations(range(3),2):
        w=power(theta,i+16*j,12,poly)^power(theta,j+16*i,12,poly)
        for a,c in gf16_product_terms():
            A=sum(par(((coords[1<<k]>>(4*i))&15)&a)<<k for k in range(12))
            B=sum(par(((coords[1<<k]>>(4*j))&15)&a)<<k for k in range(12))
            C=mul(w,embed[c],12,poly)
            if C:terms.append((A,B,C))
    return terms,linear,9

def run_tests(poly=0x1053):
    from random import Random
    rng=Random(213)
    result={'status':'COMPONENT_TESTS_ONLY','field_polynomial':hex(poly),'full_organizer_verification':False,'kernels':[]}
    for exponent in (3,5,17):
        terms,lin,r=compile_power17(poly) if exponent==17 else compile_kernel(exponent,poly)
        gates=list(emit(terms,lin))
        expected=[power(x,exponent,12,poly) for x in range(4096)]
        for x,v in enumerate(expected):
            assert xor(c for a,b,c in terms if par(x&a) and par(x&b))^xor(lin[i] for i in bits(x))==v
        # All source values in parallel, with dirty target. A symbolic
        # additive proof for all target words follows from the conjugations.
        data=[x|(rng.randrange(4096)<<12) for x in range(4096)]
        F=[sum(((x>>j)&1)<<i for i,x in enumerate(data)) for j in range(24)]
        old=F[:]
        def replay(seq):
            for op,*q in seq:
                if op=='CX':F[q[1]]^=F[q[0]]
                else:F[q[2]]^=F[q[0]]&F[q[1]]
        replay(gates)
        assert F[:12]==old[:12]
        assert F[12:]==[old[12+j]^sum(((v>>j)&1)<<i for i,v in enumerate(expected)) for j in range(12)]
        replay(reversed(gates));assert F==old
        n=sum(g[0]=='CCX' for g in gates)
        result['kernels'].append({'power':exponent,'local_GF16_products':r,'interpolation_points':None if exponent==17 else 2*exponent+1,'CCX':n,'CX':len(gates)-n,'Q':24,'scratch':0,'all_input_values':4096,'dirty_target_and_reverse_pass':True,'gate_sha256':hashlib.sha256(repr(gates).encode()).hexdigest()})
    return result

def emit_into_builder(builder, source, target, frobenius_power, poly=0x1053):
    """Drop-in emission for source == left == right, 12-bit disjoint target.
    frobenius_power is 2, 4 or 16 (not the exponent of the final product).
    The caller must check the official field modulus and its own alias contract.
    """
    source,target=tuple(source),tuple(target)
    if len(source)!=12 or len(target)!=12 or len(set(source+target))!=24:
        raise ValueError('expected 24 distinct wires')
    e=1+frobenius_power
    terms,lin,_=compile_power17(poly) if e==17 else compile_kernel(e,poly)
    wires=source+target
    for op,*idx in emit(terms,lin):
        getattr(builder,op.lower())(*(wires[i] for i in idx))

if __name__=='__main__':
    print(json.dumps(run_tests(),indent=2))
