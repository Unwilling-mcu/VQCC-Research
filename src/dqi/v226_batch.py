"""Delayed normalization. Keep the residual denominator across all pivots."""
from .v226_stream import GF,encode,restore,covector,solve
import json


def delayed(f,x,observe=None):
    """Yield a quotient tape then restore x. Popped cells are live wires, never discarded."""
    n=len(x)
    y=[1]+[0]*(n-1)
    u,v=x,y
    tape=[]
    flags=[]
    high=[]
    delta,label=-1,0
    for i in range(n):
        flip=bool(u[0] and delta<0)
        flags.append(flip)
        if flip:
            u,v=v,u
            label^=1
            delta=-delta
        delta-=1
        # Scale the head reversibly. Swap the clean product into place then
        # XOR the old head away with q*v[0]. Other cells are dirty XOR targets.
        u[0]=f.mul(u[0],f.inv(v[0]))
        tape.append(u.pop(0))
        high.append(v.pop())
        for j in range(len(u)):
            u[j]^=f.mul(tape[-1],v[j+1] if j+1<len(v) else high[-1])
        if observe and i+1==observe:
            # Read-only reference projection. No normalization needed by this schedule.
            inv=f.inv(v[0])
            a=tuple(f.mul(t,inv) for t in v)
            z=[f.mul(t,inv) for t in u]
            solve(f,a,z)
            yield tape.copy(),z
    yield tape.copy(),(flags.copy(),delta,label,{})
    for _ in range(n):
        v.append(high.pop())
        q=tape.pop()
        for j in range(len(u)):
            u[j]^=f.mul(q,v[j+1])
        u.insert(0,f.mul(q,v[0]))
        delta+=1
        if flags[-1]:
            u,v=v,u
            label^=1
            delta=-delta
        assert flags.pop()==bool(u[0] and delta<0)
    assert u is x and v==[1]+[0]*(n-1) and not tape and not high and (delta,label)==(-1,0)


def campaign():
    import kickmix as km
    import numpy as np
    from dqi.verify_submission_dqi import FieldTables,ProblemSpecDQI,sample_shots
    f=GF()
    samples=sample_shots(ProblemSpecDQI.benchmark_instance(),FieldTables(km.GF2Field(12)),
                         np.random.default_rng(226001),64)[0]
    for s in samples:
        x=list(map(int,s))
        reader=delayed(f,x,35)
        for limit in (35,70):
            words,info=next(reader)
            b=list(map(int,s))
            st=encode(f,b,limit,stick=True)
            assert words==b[:limit]
            if limit==35:
                assert info==b[limit:]
            else:
                assert info[:3]==st[:3]
                assert list(covector(f,words,info))==list(covector(f,b,st))
        assert list(reader)==[] and x==list(s)
    n=70
    q=2*n*12+n+9
    charged=2*42*n*(n-1)//2
    return dict(seed=226001,shots=64,midpoint=35,restored=True,payload_and_controls=q,
                forward_inverse_lower_shear_schedule=charged,partial_Q2T=q*q*charged,
                swaps_and_head_scaling_included=False,status='REJECT_DELAYED')
if __name__=='__main__':
    print(json.dumps(campaign(),indent=2))
