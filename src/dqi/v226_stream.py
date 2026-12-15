"""Reversible field-word experiments, characteristic two. No quantum cost inferred from Python."""
from collections import Counter
from .v225_block_key import GF, school, trim, add, compile_window, pack, unpack, replay, evaluate


def solve(f, a, x, split=True, reverse=False, binary=False):
    """x <- x/a or x*a mod z^len(x). Unit diagonal. a and x must be disjoint."""
    if a is x or not a or a[0]!=1:
        raise ValueError("need a separate unit series with constant one")
    work=Counter()
    def visit(lo,hi):
        if hi-lo<2:
            return
        mid=(lo+hi)//2 if split else hi-1
        l,r=mid-lo,hi-mid
        def shear():
            left=tuple(x[lo:mid])
            factors=tuple(a[1:hi-lo])
            if not factors:
                return
            count=min(r,len(factors))
            start=l-1
            if binary:
                if (f.bits,f.modulus)!=(12,0x1053):
                    raise ValueError('binary kernel field')
                terms=compile_window(len(factors),l,start,count)
                v=unpack(replay(terms,pack(factors),pack(left)),count)
                work['ccx']+=len(terms)
            else:
                v=school(f,factors,left)[start:start+count]
            for j,t in enumerate(v):
                x[mid+j]^=t
            work['windows']+=1
        if reverse:
            visit(mid,hi)
            shear()
            visit(lo,mid)
        else:
            visit(lo,mid)
            shear()
            visit(mid,hi)
    visit(0,len(x))
    return work


def invert(f,x,start,cost):
    """Invert nonzero-constant tail in place. No coefficient overwritten before last read."""
    c=x[start]
    ci=f.inv(c)
    n=len(x)-start
    cost['constant_inversions']+=1
    for i in range(start+1,len(x)):
        x[i]=f.mul(x[i],ci)
    # Product of (1+2^k), k=1,2,4,... gives 2^(2k)-1 at each step.
    # Normalized constant is implicit. Each strictly lower source survives the shear.
    step=1
    while (stride:=1<<step)<n:
        for i in range(n-1,stride-1,-1):
            for j in range(1,i//stride+1):
                t=i-stride*j
                u=f.pow(x[start+j],stride)
                if not t:
                    x[start+i]^=u
                else:
                    x[start+i]^=f.mul(x[start+t],u)
                    cost['distinct' if t!=j else 'diagonal']+=1
        step*=2
    for i in range(start+1,len(x)):
        x[i]=f.mul(x[i],ci)
    x[start]=ci
    cost['scales']+=2*(n-1)


def encode(f,x,limit=None,stick=False):
    # First residual divided by second. Denominator always a unit.
    # Label is the identity of the numerator row, resolving equal shifted weights.
    flags=[]
    cost=Counter()
    delta,label=-1,0
    for i in range(len(x) if limit is None else limit):
        flip=bool(x[i] and (delta<0 or (delta==0 and not label and not stick)))
        flags.append(flip)
        if flip:
            invert(f,x,i,cost)
            delta=-delta
            label^=1
        # Drop the discrepancy by advancing the public cursor. Its old cell is q.
        delta-=1
    if stick:
        cost["stick"]=1
    return flags,delta,label,cost


def restore(f,x,state):
    flags,delta,label,settings=state
    cost=Counter()
    stick=settings["stick"]
    if stick:
        cost["stick"]=1
    for i in reversed(range(len(flags))):
        delta+=1
        if flags[i]:
            delta=-delta
            label^=1
            invert(f,x,i,cost)
        bit=bool(x[i] and (delta<0 or (delta==0 and not label and not stick)))
        flags[i]^=bit
    assert not any(flags) and (delta,label)==(-1,0)
    return cost


def pull_row(f,x,state,second=False):
    # Replay only a covector. The elementary matrix in the reordered coordinates
    # is [[1,q],[0,z]] P. A cyclic shift with a clean top word realizes z.
    flags,delta,label,settings=state
    bottom=(delta>0 or (delta==0 and label)) ^ second
    u,v=((),(1,)) if bottom else ((1,),())
    for i in reversed(range(len(flags))):
        v=add(school(f,(x[i],),u),(0,)+v)
        if flags[i]:
            u,v=v,u
    return u,v


def streamed_pair(f,s,n):
    """Reference only. Advance two residuals by elementary factors, never form M."""
    x=list(s)
    state=encode(f,x,n)
    u,v=trim(s),(1,)
    for i,flip in enumerate(state[0]):
        if flip:
            u,v=v,u
        u=add(u,school(f,(x[i],),v))
        assert not u or u[0]==0
        u=u[1:]
    size=len(s)-n
    assert not any(add(u,school(f,tuple(x[n:]),v))[:size])
    return u,v,x,state


def derivative_root(f,a):
    # sqrt(a') in GF(2^m)[z]
    return tuple(f.pow(c,f.q//2) for c in a[1::2])


def phase(f,row,masks):
    a,b=row
    root=derivative_root(f,a)
    sign=0
    for y,mask in masks:
        if not evaluate(f,a,y):
            d=evaluate(f,root,y)
            if d:
                sign^=(mask&f.mul(evaluate(f,b,y),f.inv(f.mul(d,d)))).bit_count()&1
    return sign


def covector(f,x,state):
    """Compute and uncompute both polynomial outputs on fixed cyclic buffers."""
    flags,delta,label,_=state
    n=len(x)
    bottom=bool(delta>0 or (delta==0 and label))
    u,v=[0]*(n+1),[0]*(n+1)
    (v if bottom else u)[0]=1
    def shear(q):
        for j in range(n+1):
            v[j]^=f.mul(q,u[j])
    for i in reversed(range(n)):
        assert not v[-1]
        v.insert(0,v.pop())
        shear(x[i])
        if flags[i]:
            u,v=v,u
    yield trim(u),trim(v)
    for i in range(n):
        if flags[i]:
            u,v=v,u
        shear(x[i])
        v.append(v.pop(0))
    (v if bottom else u)[0]^=1
    assert not any(u+v)


def missing(f,x,state,g):
    """Apply the second row to (g,0) modulo z^m by streaming factors."""
    w=len(g)
    lhs,rhs=tuple(g),()
    for i,flip in enumerate(state[0]):
        if flip:
            lhs,rhs=rhs,lhs
        lhs,rhs=add(lhs,school(f,(x[i],),rhs)),((0,)+rhs)[:w]
    return trim(rhs)
