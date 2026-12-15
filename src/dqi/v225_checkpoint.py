"""Store one primitive approximant row and recover its companion from det=z^n."""
from collections import Counter
from statistics import mean
import json
from .v225_block_key import GF,add,trim,school,shift
from .v225_projective import Basis


def division(f,a,b,w):
    if not b:
        raise ZeroDivisionError
    r=list(a)
    q=[0]*max(0,len(a)-len(b)+1)
    if q:
        inv=f.inv(b[-1])
        w['inversions']+=1
    while len(r)>=len(b):
        k=len(r)-len(b)
        q[k]=f.mul(r[-1],inv)
        w['products']+=len(b)
        for i,x in enumerate(b[:-1]):
            r[i+k]^=f.mul(x,q[k])
        r.pop()
        while r and not r[-1]:
            r.pop()
    return trim(q),tuple(r)


def recover(f,a,b,quotient,n,w):
    """B*C = z^n (mod A); take C of the original quotient, then solve for D."""
    def mul(x,y):
        if x and y and x!=(1,) and y!=(1,):
            w['products']+=len(x)+len(y)-1
        return school(f,x,y)
    s,t=(),(1,)
    x,y=a,b
    while y:
        q,r=division(f,x,y,w)
        x,y=y,r
        s,t=t,add(s,mul(q,t))
    if len(x)!=1:
        raise ValueError("row must be primitive")
    w['inversions']+=1
    h=shift((1,),n)
    c=division(f,shift(mul(s,(f.inv(x[0]),)),n),a,w)[1]
    c=add(c,mul(a,quotient))
    d,r=division(f,add(h,mul(b,c)),a,w)
    if r: raise ValueError("inconsistent determinant")
    return c,d


def check(f,mat,n):
    i=next(i for i,r in enumerate(mat) if r[0] and r[0][0])
    a,b=mat[i]
    c,d=mat[1-i]
    encode=Counter()
    q,_=division(f,c,a,encode)
    w=Counter()
    assert recover(f,a,b,q,n,w)==(c,d)
    return dict(words=len(a)+len(b)+len(q),quotient=len(q),recover_products=w['products'],
                recover_inversions=w['inversions'],encode_products=encode['products'])


def campaign():
    import kickmix as km
    import numpy as np
    from dqi.verify_submission_dqi import FieldTables,ProblemSpecDQI,sample_shots
    cases=sample_shots(ProblemSpecDQI.benchmark_instance(),FieldTables(km.GF2Field(12)),
                       np.random.default_rng(225103),64)[0]
    f=GF()
    rows=[]
    for order in (29,31,33,34,35,36,37,39,41):
        records=[]
        for S in cases:
            mat,_=Basis(f,16,False).solve((trim(map(int,S[:order])),(1,)),order)
            records.append(check(f,mat,order))
        avg={k:mean(r[k] for r in records) for k in records[0]}
        rows.append(dict(order=order,mean=avg,
            peak_payload_bits_including_suffix=12*(70-order+max(r['words'] for r in records)),
            single_recovery_ccx=42*avg['recover_products']))
    return dict(seed=225103,cases=len(cases),rows=rows,
                status='ALGEBRAIC_ONLY',official_verification=None)

if __name__=='__main__':
    print(json.dumps(campaign(),indent=2))
