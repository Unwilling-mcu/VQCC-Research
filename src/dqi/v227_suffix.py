"""In-place suffix conjugation given a clean classical matrix description.

Only the suffix map is in-place. The matrix is quantum data in a real decoder.
"""
from .v226_stream import solve
from .v227_frobenius import (block_matrix,prefix_tape,F,reciprocal_plan,run_plan,
                             invert,Counter,divide,school,add)


def suffix(f,x,matrix,back=False,compiled=False):
    a,u,c,v=matrix
    if back:
        a,v=v,a
    if not x:
        return 0
    if not c:
        # Block without exchange. Its transition is the identity on the suffix.
        if (a,u,v)!=((1,),(),(1,)):
            raise ValueError("not a no-pivot block")
        return 0
    r=next(i for i,z in enumerate(c) if z)
    if not r or not a[0] or not v[0]:
        raise ValueError("invalid valuation")
    if add(school(f,a,v),school(f,c,u))!=(1,):
        raise ValueError("bad determinant")
    # D=(v+cX)/v0. Keep the r low coefficients as a separate prefix.
    # Its high words are obtained by a unit triangular multiply and scale.
    C=tuple(f.mul(z,f.inv(c[r])) for z in c[r:])
    solve(f,C,x,reverse=True)
    scale=f.mul(c[r],f.inv(v[0]))
    for i in range(len(x)):
        x[i]=f.mul(scale,x[i])^(f.mul(v[r+i],a[0]) if r+i<len(v) else 0)
    prefix=[f.mul(z,a[0]) for z in v[:r]]+[0]*max(0,r-len(v))
    buf=prefix+x  # logical view of r transient words and the overwritten suffix
    if compiled:
        if (f.bits,f.modulus)!=(12,0x1053):
            raise ValueError("wrong field")
        buf=run_plan(buf,reciprocal_plan(len(buf)),reverse=back)
    else:
        invert(f,buf,0,Counter())
    # D^-1=v0*(a+cY). The first r words equal v0*a mod z^r.
    for i in range(r):
        prefix[i]=buf[i]^(f.mul(a[i],v[0]) if i<len(a) else 0)
    assert not any(prefix)
    outscale=f.inv(f.mul(v[0],c[r]))
    for i in range(len(x)):
        z=buf[r+i]^(f.mul(a[r+i],v[0]) if r+i<len(a) else 0)
        x[i]=f.mul(z,outscale)
    solve(f,C,x)
    return r


def chain(f,source,k,stick,compiled=False):
    x=list(source)
    d,l=-1,0
    history=[]
    stats=[]
    for pos in range(0,len(x),k):
        end=min(pos+k,len(x))
        head=tuple(x[pos:end])
        tape,flags,d,l=prefix_tape(f,head,d,l,stick)
        M=block_matrix(f,tape,flags,head)
        tail=x[end:]
        r=suffix(f,tail,M,compiled=compiled)
        x[pos:]=tape+tuple(tail)
        history.append((pos,end,flags))
        stats.append((end-pos,len(tail),r,len(M[2])-r,sum(flags)))
    result=tuple(x),tuple(bit for _,_,fs in history for bit in fs),d,l
    for pos,end,flags in reversed(history):
        tape=tuple(x[pos:end])
        head=list(tape)
        for j in reversed(range(len(flags))):
            if flags[j]:
                invert(f,head,j,Counter())
        tail=x[end:]
        suffix(f,tail,block_matrix(f,tape,flags,head),True,compiled)
        x[pos:]=head+tail
    assert tuple(x)==tuple(source)
    return result,stats
