"""Fixed schedules and a deliberately optimistic offline segmentation oracle."""
import json
from pathlib import Path
from functools import lru_cache
from collections import Counter
import numpy as np
from .v226_stream import encode,covector,derivative_root
from .v226_campaign import reversible_scan
from .v227_suffix import chain
from .v227_frobenius import GF,school,add,shift
from .v225_block_key import syndromes


@lru_cache(None)
def triangular(n,d):
    if n<2 or d<1:
        return 0
    l=n//2
    r=n-l
    # V226 cross window. The shortest two axes have this combined length.
    return triangular(l,d)+triangular(r,d)+42*(l+min(r,d)-1 if d>=l else
                                            min(l+min(r,d),d+min(r,d))-1)


def price(t,flags,pos,k,ranks,d):
    m=len(t)-pos-k
    xs=flags[pos:pos+k]
    flips=[i for i,v in enumerate(xs) if v]
    costs=Counter()
    costs['head_recip']=sum(ranks[k-i] for i in flips)
    costs['head_scale']=sum(168*(k-i-1) for i in flips)
    costs['inversions']=len(flips)
    if m and flips:
        r=k-flips[-1]
        costs['suffix_recip']=ranks[m+r]
        costs['suffix_scale']=168*m
        costs['triangular']=2*triangular(m,d)
        # Fixed-size pair of columns (1,0) and (head,1). Each update has
        # k+1 and k targets. Undo the two columns after consuming the suffix.
        costs['columns']=2*42*k*(2*k+1)
        costs['routing']=2*12*k*(2*k+1)
        costs['inversions']+=1
    return costs


def partial(c):
    return 2*sum(c.get(k,0) for k in ('head_recip','head_scale','suffix_recip','suffix_scale','triangular'))


def oracle(f,t,flags,ranks):
    # No charge for deciding a partition or accessing its controls.
    dp=[0]*(len(t)+1)
    for i in reversed(range(len(t))):
        choices=[]
        for k in set(min(len(t)-i,j) for j in (2,4,8,16)):
            a,c=(1,),()
            for q,flip in zip(t[i:i+k],flags[i:i+k]):
                if flip:
                    a,c=c,a
                a,c=add(a,school(f,(q,),c)),shift(c,1)
            d=len(c)-1-next((j for j,v in enumerate(c) if v),0)
            costs=price(t,flags,i,k,ranks,d)
            choices.append(partial(costs)+dp[i+k])
        dp[i]=min(choices)
    return dp[0]


def run():
    import kickmix as km
    from dqi.verify_submission_dqi import FieldTables,ProblemSpecDQI,sample_shots
    ranks={int(k):v for k,v in json.loads(Path('receipts/v227-plans.json').read_text())['one_way_ccx'].items()}
    tabs=FieldTables(km.GF2Field(12))
    seed=227061
    data=sample_shots(ProblemSpecDQI.benchmark_instance(),tabs,np.random.default_rng(seed),32)
    log=list(map(int,tabs.log))
    exp=list(map(int,tabs.antilog))
    class Fast(GF):
        def mul(self,a,b):
            return exp[(log[a]+log[b])%4095] if a and b else 0
        pow=lru_cache(65536)(GF.pow)
    f=Fast()
    def view(a):
        out=np.zeros(4095,dtype=np.int64)
        for j,v in enumerate(a):
            if v:
                out^=tabs.antilog[(log[v]-np.arange(4095)*j)%4095]
        return out
    result=[]
    for stick in (False,True):
        records={k:Counter() for k in (2,4,8,16)}
        best=[]
        for s,m,p in zip(*data):
            x=list(map(int,s))
            flags,d,l,_=encode(f,x,stick=stick)
            for a,b in covector(f,x,(flags,d,l,{})):
                assert reversible_scan(tabs,view,a,b,m)==int(p)
                roots=np.flatnonzero(view(a)==0)
                der=view(derivative_root(f,a))
                num=view(b)
                errors={exp[i]:f.mul(int(num[i]),f.inv(f.pow(int(der[i]),2))) for i in roots}
                assert list(syndromes(f,errors,70))+[0]*(70-len(syndromes(f,errors,70)))==list(s)
            best.append(oracle(f,x,flags,ranks))
            for k,cost in records.items():
                output,stats=chain(f,tuple(map(int,s)),k,stick)
                assert output==(tuple(x),tuple(flags),d,l)
                for j,(size,tail,r,width,flips) in enumerate(stats):
                    cost.update(price(x,flags,j*k,size,ranks,width-1))
        rows=[]
        for k,c in records.items():
            av={key:v/len(best) for key,v in c.items()}
            estimate=partial(av)
            fixed=estimate+2*(av['columns']+av['routing'])
            rows.append(dict(block=k,mean_one_way=av,partial_roundtrip=estimate,
                        with_columns_routing_roundtrip=fixed,
                        resident_words_layout_bits=919+12*(4*k+2+k),
                        optimistic_889_parent_scan_convert_Q2T=889**2*(136950+estimate)))
        result.append(dict(sticky=stick,rows=rows,offline_segmentation_partial=float(np.mean(best))))
    return dict(seed=seed,samples=32,all_positions=4095,outputs_and_restoration=True,
                schedules=result,measured_candidate_R=None,new_score=None)

if __name__=='__main__':
    print(json.dumps(run(),indent=2))
