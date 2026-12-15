"""V227: exact blocked Frobenius updates and short quotient blocks.

Research implementation, not a verified DQI circuit. The in-place Frobenius
plan acts on a normalized unit series in GF(4096). Block Mobius reference
is classical and materializes intermediates; it has no claimed qubit budget.
Uses the V225 polynomial-window compiler and V226 ratio convention.
"""
from collections import Counter
from functools import lru_cache
from .v225_block_key import GF, I, add, shift, school, pack, unpack, replay, field42, compile_window
from .v224_tensor import bits
from .v226_stream import invert

F = GF()


def ceildiv(a,b):
    return -(-a//b)


@lru_cache(maxsize=65536)
def frob_pull(mask,s):
    return sum(((mask & F.pow(1<<k,s)).bit_count()&1)<<k for k in range(12))


def embed(mask,words,s=1):
    return sum((frob_pull((mask>>(12*i))&4095,s) if s!=1 else
                (mask>>(12*i))&4095)<<(12*j)
               for i,j in enumerate(words))


def merge(out,u,v,w):
    if u and v and w:
        key=tuple(sorted((u,v)))
        out[key]=out.get(key,0)^w


def terms_of(out):
    return tuple((u,v,w) for (u,v),w in sorted(out.items()) if w)


def charge(terms):
    return sum(u!=v for u,v,w in terms)


def rectangle(ilo,ihi,jlo,jhi,lo,hi,s):
    """Only i+s*j in [lo,hi); both operands must precede lo."""
    if type(s)!=int or s<2 or s&(s-1) or min(ilo,jlo)<1 or hi<lo:
        raise ValueError("positive nonlinear axes and Frobenius stride required")
    if ilo>=ihi or jlo>=jhi:
        return ()
    if max(ihi,jhi)>lo:
        raise ValueError("source must precede targets")
    direct={}
    for i in range(ilo,ihi):
        for j in range(max(jlo,ceildiv(lo-i,s)),min(jhi,ceildiv(hi-i,s))):
            for a,b,c in field42():
                merge(direct,a<<(12*i),frob_pull(b,s)<<(12*j),c<<(12*(i+s*j)))
    d=terms_of(direct)
    if not d:
        return ()
    block={}
    # Decimate the first operand by residue mod s. Each output residue
    # is an ordinary convolution rather than a sparse inflated product.
    J=list(range(jlo,jhi))
    for i0 in range(ilo,min(ilo+s,ihi)):
        A=list(range(i0,ihi,s))
        base=i0+s*jlo
        start=max(0,ceildiv(lo-base,s))
        end=min(len(A)+len(J)-1,ceildiv(hi-base,s))
        if start>=end:
            continue
        C=[base+s*k for k in range(start,end)]
        for a,b,c in compile_window(len(A),len(J),start,end-start):
            merge(block,embed(a,A),embed(b,J,s),embed(c,C))
    b=terms_of(block)
    # Compare actual term counts after merging shared-input parities.
    return min((d,b),key=lambda t:(charge(t),len(t)))


@lru_cache(maxsize=96)
def power_plan(n,s):
    """Schedule A -> A * A^s mod z^n, A[0]=1, s a power of two.

    A pair (i,j) has target i+s*j strictly above both inputs for j>0.
    Assign it to the unique binary split separating max(i,j) from
    its target. Descending traversal ensures the sources are original.
    Each stage is a self-inverse XOR into a disjoint upper interval.
    No long second register is required by this schedule.
    """
    if type(n)!=int or n<1 or type(s)!=int or s<2 or s&(s-1):
        raise ValueError("positive precision and Frobenius exponent required")
    stages=[]
    def visit(lo,hi):
        if hi-lo<=1:
            return
        mid=(lo+hi)//2
        visit(mid,hi)
        out={}
        for rect in ((lo,mid,1,mid),(1,lo,lo,mid)):
            for u,v,w in rectangle(*rect,mid,hi,s):
                merge(out,u,v,w)
        # i=0 is linear because the constant coefficient is fixed to one.
        for j in range(lo,mid):
            k=s*j
            if mid<=k<hi:
                for bit in range(12):
                    u=1<<(12*j+bit)
                    merge(out,u,u,F.pow(1<<bit,s)<<(12*k))
        t=terms_of(out)
        if t:
            assert all((u|v).bit_length()<=12*mid and
                       w&((1<<(12*mid))-1)==0 and
                       w.bit_length()<=12*hi for u,v,w in t)
            stages.append(t)
        visit(lo,mid)
    visit(1,n)
    return tuple(stages)


def run_plan(words,stages,reverse=False):
    if not words or words[0]!=1 or any(not 0<=x<4096 for x in words):
        raise ValueError("normalized unit series required")
    stages=tuple(stages)
    for stage in stages:
        src=dst=0
        for u,v,w in stage:
            if min(u,v,w)<=0:
                raise ValueError("invalid mask")
            src|=u|v
            dst|=w
        if src&dst or dst&4095 or (src|dst).bit_length()>12*len(words):
            raise ValueError("invalid stage partition")
    x=pack(words)
    for terms in reversed(stages) if reverse else stages:
        x^=replay(terms,x,x)
    return unpack(x,len(words))


def reciprocal_plan(n):
    if type(n)!=int or n<1:
        raise ValueError("positive precision required")
    stages=[]
    s=2
    while s<n:
        stages.extend(power_plan(n,s))
        s*=s
    return tuple(stages)


def emit_stage(builder,register,terms):
    """Emit shared-input quadratic parities with existing wires only.
    Equal masks are linear; distinct nonzero masks have rank two.
    Caller must provide the complete disjoint-target stage contract.
    See V227 native phase and restoration diagnostics.
    """
    if len(register)!=len(set(register)):
        raise ValueError("physical wire alias")
    terms=tuple(terms)
    if any(type(x)!=int or x<=0 for t in terms for x in t):
        raise ValueError("positive masks required")
    src=dst=0
    for u,v,w in terms:
        src|=u|v
        dst|=w
    if src&dst or (src|dst).bit_length()>len(register):
        raise ValueError("invalid stage register partition")
    for u,v,w in terms:
        p=next(bits(u))
        a=[i for i in bits(u) if i!=p]
        for i in a:
            builder.cx(register[i],register[p])
        # Express v in the coordinate system after exposing u.
        if u!=v:
            vp=(v>>p)&1
            z=v^u if vp else v
            q=next(bits(z))
            b=[i for i in bits(z) if i!=q]+([p] if vp else [])
            for i in b:
                builder.cx(register[i],register[q])
        r=next(bits(w))
        c=[i for i in bits(w) if i!=r]
        for i in c:
            builder.cx(register[r],register[i])
        if u==v:
            builder.cx(register[p],register[r])
        else:
            builder.ccx(register[p],register[q],register[r])
        for i in reversed(c):
            builder.cx(register[r],register[i])
        if u!=v:
            for i in reversed(b):
                builder.cx(register[i],register[q])
        for i in reversed(a):
            builder.cx(register[i],register[p])


def divide(f,a,b,n):
    """Independent classical series division; not a reversible schedule."""
    if not b or not b[0]:
        raise ValueError("nonunit series")
    inv=f.inv(b[0])
    q=[]
    for k in range(n):
        x=a[k] if k<len(a) else 0
        for j in range(1,min(k+1,len(b))):
            x^=f.mul(b[j],q[k-j])
        q.append(f.mul(x,inv))
    return tuple(q)


def prefix_tape(f,head,delta=-1,label=0,stick=True):
    x=list(head)
    flags=[]
    work=Counter()
    for i in range(len(x)):
        flip=bool(x[i] and (delta<0 or (delta==0 and not label and not stick)))
        flags.append(flip)
        if flip:
            invert(f,x,i,work)
            delta=-delta
            label^=1
        delta-=1
    return tuple(x),tuple(flags),delta,label


def block_matrix(f,tape,flags,head):
    """Return matrix (a,u;c,v) for the suffix, det=1 and c(0)=0."""
    if len(tape)!=len(flags) or len(head)!=len(tape):
        raise ValueError("inconsistent tape lengths")
    M=I
    for q,flip in zip(tape,flags):
        top,bottom=M[::-1] if flip else M
        M=(tuple(add(x,school(f,(q,),y)) for x,y in zip(top,bottom)),
           tuple(shift(y,1) for y in bottom))
    a,b=M[0]; c,d=M[1]
    n=len(tape)
    U=add(school(f,a,tuple(head)),b)
    V=add(school(f,c,tuple(head)),d)
    if any(U[:n]) or any(V[:n]):
        raise AssertionError("block divisibility")
    u,v=U[n:],V[n:]
    if add(school(f,a,v),school(f,c,u))!=(1,) or (c and c[0]) or not v or not v[0]:
        raise AssertionError("unit determinant suffix contract")
    return a,u,c,v


def block_forward(f,words,size,delta=-1,label=0,stick=True):
    if type(size)!=int or not 1<=size<=len(words):
        raise ValueError("invalid block")
    head=tuple(words[:size])
    tail=tuple(words[size:])
    q,flags,newdelta,newlabel=prefix_tape(f,head,delta,label,stick)
    a,u,c,v=block_matrix(f,q,flags,head)
    y=divide(f,add(school(f,a,tail),u),add(school(f,c,tail),v),len(tail))
    return q+y,(flags,newdelta,newlabel)


def block_inverse(f,words,flags):
    n=len(flags)
    if not 1<=n<=len(words) or any(flag not in (0,1) for flag in flags):
        raise ValueError("invalid inverse block")
    q=tuple(words[:n])
    head=list(q)
    work=Counter()
    for i in reversed(range(n)):
        if flags[i]:
            invert(f,head,i,work)
    a,u,c,v=block_matrix(f,q,flags,head)
    y=tuple(words[n:])
    tail=divide(f,add(school(f,v,y),u),add(school(f,c,y),a),len(y))
    return tuple(head)+tail


def screen():
    rows=[]
    for n in (8,16,24,35,48,70):
        plan=reciprocal_plan(n)
        distinct=diagonal=0
        s=2
        while s<n:
            for j in range(1,(n-1)//s+1):
                for i in range(1,n-s*j):
                    if i==j: diagonal+=1
                    else: distinct+=1
            s*=s
        rows.append(dict(words=n,stages=len(plan),
                         old_distinct_only_42=42*distinct,
                         old_same_source_products=diagonal,
                         planned_ccx=sum(charge(t) for t in plan),
                         linear_terms=sum(len(t)-charge(t) for t in plan)))
    return dict(status="STATIC_NORMALIZED_RECIPROCAL_SCREEN_ONLY",rows=rows,
                exclusions=["nonunit scale","block matrix production",
                            "coherent pivots","controlled emission","full decoder",
                            "CX/runtime","official verification"],new_score=None)


if __name__=="__main__":
    import json
    print(json.dumps(screen(),indent=2))
