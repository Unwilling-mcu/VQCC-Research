"""Reciprocal-coordinate half-GCD to V218 mathematical converter.

Run with the pinned Apache-2.0 V218 dqi_math/model.py, never arbitrary files.
Uses actual sample_shots. All matrix costs are adaptive classical diagnostics.
"""
import hashlib, importlib.util, json,sys
from collections import Counter
from pathlib import Path
from statistics import mean
import numpy as np
from .v225_block_key import Screen,trim,apply_reference,add,school


class Measured(Screen):
    def __init__(self,f,cutoff,direct=False):
        super().__init__(f,cutoff)
        self.direct=direct
        self.quotients=[]
        self.depth=0
        self.live=0
        self.peak=0

    def div(self,a,b):
        q,r=super().div(a,b)
        self.quotients.append(q)
        return q,r

    def mat(self,S,R):
        before=self.work['eval_products']
        if self.direct:
            M=tuple(tuple(add(self.prod(S[i][0],R[0][j]),self.prod(S[i][1],R[1][j]))
                          for j in range(2)) for i in range(2))
        else:
            M=super().mat(S,R)
        if self.depth==1:
            # Only lambda=M[1][1] remains observable at the top level.
            spent=self.work['eval_products']-before
            need=sum(len(x)+len(y)-1 for x,y in zip(S[1],(R[0][1],R[1][1])) if x and y)
            self.work['omit']=max(0,spent-need)
        return M

    def half(self,a,b):
        self.depth+=1
        M,A,B=super().half(a,b)
        self.depth-=1
        return M,A,B


def model(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!='8689487af8e58ab8bb4e3a933c6f363b54f81f317c2b19f5f9d90bca00010aa4':
        raise ValueError('V218 model hash')
    spec=importlib.util.spec_from_file_location('v218_reference',path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def check(m,s,masks,phase,ref):
    M,A,B=ref
    a=(0,)*70+(1,)
    P,Q=M[0];R,L=M[1]
    assert add(school(m,P,L),school(m,Q,R))==(1,)
    assert apply_reference(m,((L,Q),(R,P)),A,B)==(a,s)
    w=len(L)-1
    pad=m.padding(w)
    D=m.pmul(list(L),pad)
    N=(m.pmul(list(B),pad)+[0]*35)[:35]
    assert len(D)==36
    # No U factor and no X factor. Work at inverse locations, not physical X.
    z=m.conversion(D,N,m.Euclid())
    K=m.finish(D,m.horner_R(D,z))[:35]
    assert not m.trim(m.pmod(m.padd(m.pmul(K,[v if i%2 else 0 for i,v in enumerate(D) if i]),
                                      m.pmul(m.M,N)),D))
    recovered=[0]*70
    sign=roots=0
    for i in range(4095):
        x=m.EXP[-i%4095]
        if m.peval(D,x):continue
        roots+=1
        e=m.div(m.peval(K,x),m.peval(m.M,x))
        sign^=(e&int(masks[i])).bit_count()&1
        for j in range(70):
            recovered[j]^=m.mul(e,m.EXP[(j+1)*i%4095])
    assert roots==w and trim(recovered)==s and bool(sign)==bool(phase)
    return w


def campaign(path):
    import kickmix as km
    from dqi.verify_submission_dqi import FieldTables,ProblemSpecDQI,sample_shots
    m=model(path)
    class Field:
        mul=staticmethod(m.mul)
        inv=staticmethod(m.inv)
    f=Field()
    shots=sample_shots(ProblemSpecDQI.benchmark_instance(),FieldTables(km.GF2Field(12)),
                       np.random.default_rng(225064),64)
    cases=[trim(map(int,s)) for s in shots[0]]
    refs=[Screen(f,70).half((0,)*70+(1,),s) for s in cases]
    weights=Counter(check(m,s,mask,phase,r) for s,mask,phase,r in zip(cases,shots[1],shots[2],refs,strict=True))
    rows=[]
    for cutoff in (2,4,8,12,16,18,24,35,70):
        for direct in (True,False):
            runs=[]
            for s,ref in zip(cases,refs):
                g=Measured(f,cutoff,direct)
                M,A,B=g.half((0,)*70+(1,),s)
                assert (M,A,B)==ref
                # Full rematerialization of quotient shears on the two
                # low remainder buffers needs a retained history.
                qwords=sum(map(len,g.quotients))
                matwords=sum(len(v) for row in M for v in row)
                runs.append(dict(products=g.work['eval_products'],inversions=g.work['inversions'],
                    strassen=g.work['strassen'],pruned=g.work['eval_products']-g.work['omit'],
                    quotient_words=qwords,materialized_words=matwords+len(A)+len(B)))
            av={k:mean(r[k] for r in runs) for k in runs[0]}
            peak=max(r['materialized_words'] for r in runs)
            rows.append(dict(cutoff=cutoff,direct_only=direct,means=av,
                 explicit_peak_at_least=12*peak,history_and_scan_words=max(r['quotient_words'] for r in runs)+71,
                 optimistic_graft=84*av['pruned']+92664+44286))
    return dict(status='CLASSICAL_BRIDGE_ONLY',seed=225064,cases=len(refs),weights=dict(weights),
        verified_identities=['matrix inverse','locator and complete converted root phase','recovered syndromes'],
        rows=rows,native_verification=None,score=None)

if __name__=='__main__':
    print(json.dumps(campaign(Path(sys.argv[1])),indent=2))
