"""Deterministic official-sampler mathematical and reversible word diagnostics."""
import json
from statistics import mean
from pathlib import Path
import numpy as np
from .v226_stream import (GF,encode,restore,solve,streamed_pair,missing,add,school,
                          trim,phase,covector,derivative_root)
from .v225_checkpoint import division
from .v225_projective import Basis
from .v225_block_key import syndromes
from collections import Counter


def padded(a,n):
    return list(a[:n])+[0]*max(0,n-len(a))


def checkpoint(f,s):
    g,h,x,st=streamed_pair(f,s,35)
    engine=Basis(f,8,False)
    M,_=engine.solve((trim(s[:35]),(1,)),35)
    (a,b),(c,d)=M[::(-1 if st[2] else 1)]
    assert add(school(f,a,s),b)[35:]==g and add(school(f,c,s),d)[35:]==h
    assert a[0] and add(school(f,a,h),school(f,c,g))==(1,)
    q,c0=division(f,c,a,Counter())
    def norm(p):
        return tuple(f.mul(v,f.inv(a[0])) for v in p)
    unit=norm(a)
    cg=missing(f,x,st,padded(g,35))
    assert cg==trim(school(f,c,g)[:35])
    for split in (False,True):
        y=padded(norm(add((1,),cg)),35)
        solve(f,unit,y,split)
        assert y==padded(h,35)
        solve(f,unit,y,split,True)
        assert y==padded(norm(add((1,),cg)),35)
        z=padded(norm(add((1,),school(f,c0,g))),35)
        solve(f,unit,z,split)
        assert padded(add(z,school(f,q,g)),35)==padded(h,35)
    restore(f,x,st)
    assert x==list(s)


def reversible_scan(tabs,view,a,b,m):
    """Vectorize the 4095 serial point visits. All ancillas are XOR-cleared."""
    def product(x,y):
        log=tabs.log
        return np.where((x!=0)&(y!=0),tabs.antilog[(log[x]+log[y])%4095],0).astype(np.int64)
    loc=view(a)
    num=view(b)
    deriv=view(tuple(v if i&1 else 0 for i,v in enumerate(a) if i))
    def step(v):
        return product(product(v,v),deriv)
    chain=[deriv]
    for _ in range(10):
        chain.append(step(chain[-1]))
    def value():
        return product(num,product(chain[-1],chain[-1]))
    result=value()
    flag=loc==0
    sign=sum(int(x).bit_count() for x in np.where(flag,result&m,0))%2
    flag^=loc==0
    result^=value()
    for _ in range(10):
        last=chain.pop()
        last^=step(chain[-1])
        assert not last.any()
    loc^=view(a)
    num^=view(b)
    deriv^=view(tuple(v if i&1 else 0 for i,v in enumerate(a) if i))
    assert not (loc|num|deriv|flag|result).any()
    return sign


def campaign():
    import kickmix as km
    from dqi.verify_submission_dqi import FieldTables,ProblemSpecDQI,sample_shots
    tabs=FieldTables(km.GF2Field(12))
    seed=226001
    data=sample_shots(ProblemSpecDQI.benchmark_instance(),tabs,np.random.default_rng(seed),64)
    class Cached(GF):
        # Cache public field operations for classical tests only.
        from functools import lru_cache
        pow=lru_cache(65536)(GF.pow)
    f=Cached()
    def view(a):
        out=np.zeros(4095,dtype=np.int64)
        for j,v in enumerate(a):
            if v:
                out^=tabs.antilog[(int(tabs.log[v])-np.arange(4095)*j)%4095]
        return out
    records=[[],[]]
    for s,m,p in zip(*data):
        s=tuple(map(int,s))
        checkpoint(f,s)
        ref=Basis(f,8,False).key(trim(s),70)
        for sticky in (False,True):
            x=list(s)
            st=encode(f,x,stick=sticky)
            for a,b in covector(f,x,st):
                if not sticky:
                    assert (a,b)==ref
                assert reversible_scan(tabs,view,a,b,m)==int(p)
                roots=np.flatnonzero(view(a)==0)
                assert len(roots)==len(a)-1
                deriv=view(derivative_root(f,a))
                val=view(b)
                errors={int(tabs.antilog[i]):f.mul(int(val[i]),f.inv(f.pow(int(deriv[i]),2))) for i in roots}
                assert syndromes(f,errors,70)==trim(s)
                assert bool(sum((int(m[i])&errors[int(tabs.antilog[i])]).bit_count() for i in roots)%2)==bool(p)
            cost=st[3]
            assert restore(f,x,st)==cost and tuple(x)==s
            records[sticky].append(cost)
    for w in (0,1,17,35):
        errors={i+1:i+2 for i in range(w)}
        s=padded(syndromes(f,errors,70),70)
        checkpoint(f,tuple(s))
        for stick in (True,False):
            x=s.copy()
            st=encode(f,x,stick=stick)
            for row in covector(f,x,st):
                assert len(row[0])==w+1
                for j in range(12):
                    assert phase(f,row,[(f.inv(k),1<<j) for k in errors])==sum((v>>j)&1 for v in errors.values())%2
            restore(f,x,st)
            assert x==s
    metrics=[]
    for panel in records:
        av={k:mean(p[k] for p in panel) for k in ('constant_inversions','distinct','diagonal','scales')}
        metrics.append(dict(means=av,distinct_only_42_forward_reverse=84*av['distinct'],
                            all_scale_forward_reverse_two_products=168*av['scales']))
    base=json.loads(Path('receipts/v225-baseline.json').read_text())
    caps={str(q):{key:{str(t):base['costs']['dqi']*(base['local']/t)**3/q**2/r
          for t in (base['local']+.1,34,35,35.20360,36.40106)}
          for key,r in [('optimistic',1)]+[(k,v['R']) for k,v in base['parent_only'].items()]}
          for q in (889,919,2623,2792)}
    return dict(seed=seed,cases=64,synthetic_weights=[0,1,17,35],panels=['original','retain_denominator_on_tie'],
        diagnostics=metrics,all_positions_per_case=4095,restoration=True,conditional_caps=caps,
        official_verification=None,new_score=None,status='REJECT_RATIO_RECIPROCALS')

if __name__=='__main__':
    print(json.dumps(campaign(),indent=2))
