"""Projective divide-and-conquer approximant basis for the VQCC key equation.
Original classical reference. Adaptive field operations are not native gates.
"""
from collections import Counter
from itertools import combinations, product
from random import Random
import json
from .v225_block_key import GF, I, add, trim, school, evaluate, syndromes, shift


def degree(row, weights):
    return max(len(p)-1+w for p,w in zip(row,weights) if p)


class Basis:
    def __init__(self, field, cutoff, projective):
        self.f = field
        self.cutoff = cutoff
        self.projective = projective
        self.cost = Counter()
        self.history = []

    def scale(self, p, c, stage):
        if not c or not p:
            return ()
        if c == 1:
            return p
        self.cost[stage] += len(p)
        return tuple(self.f.mul(c,x) for x in p)

    def leaf(self, vector, n, weights):
        M = list(I)
        rows = list(vector)
        delta = list(weights)
        for i in range(n):
            discrepancy = [r[0] if r else 0 for r in rows]
            p = min((j for j in (0,1) if discrepancy[j]),key=delta.__getitem__)
            other = 1-p
            a,b = discrepancy[p],discrepancy[other]
            if not b:
                a=1
            elif not self.projective:
                self.cost['inversions']+=1
                self.cost['quotient']+=1
                b=self.f.mul(b,self.f.inv(a))
                a=1
            self.history.append((p,a,b))
            # Work modulo the remaining precision. The pivot row is shifted
            # by z before dropping one common factor z.
            rows[other]=add(self.scale(rows[other],a,'series'),
                            self.scale(rows[p],b,'series'))
            assert not rows[other] or not rows[other][0]
            rows[other]=rows[other][1:]
            rows[p]=trim(rows[p][:n-i-1])
            M[other]=tuple(add(self.scale(x,a,'basis'),self.scale(y,b,'basis'))
                           for x,y in zip(M[other],M[p]))
            M[p]=tuple(shift(x,1) for x in M[p])
            delta[p]+=1
        return tuple(M),tuple(delta)

    def middle(self, a, b, lo, count):
        # a has degree <= lo. Coefficient lo+j pairs a_i with b_(lo+j-i).
        # The trilinear form is transpose of reverse(a)*test, length len(a)+count-1.
        if not a or len(b)<=lo-len(a)+1:
            return ()
        if a!=(1,) and b!=(1,):
            self.cost['middle']+=len(a)+count-1
        return trim(school(self.f,a,b)[lo:lo+count])

    def compose(self,L,R):
        a,b=L[0]; c,d=L[1]; e,f=R[0]; g,h=R[1]
        eight=[(a,e),(b,g),(a,f),(b,h),(c,e),(d,g),(c,f),(d,h)]
        seven=[(add(a,d),add(e,h)),(add(c,d),e),(a,add(f,h)),(d,add(g,e)),
               (add(a,b),h),(add(a,c),add(e,f)),(add(b,d),add(g,h))]
        ranks=lambda seq:sum(len(x)+len(y)-1 for x,y in seq if x and y and x!=(1,) and y!=(1,))
        direct, fast = ranks(eight), ranks(seven)
        self.cost['composition']+=min(direct,fast)
        self.cost['strassen_saved']+=max(0,direct-fast)
        rows=tuple(tuple(add(school(self.f,x[0],R[0][j]),school(self.f,x[1],R[1][j]))
                         for j in (0,1)) for x in L)
        if fast<direct:
            v,w,x,y,z,u,t=(school(self.f,*pair) for pair in seven)
            assert rows==((add(v,y,z,t),add(x,z)),(add(w,y),add(v,w,x,u)))
        return rows

    def solve(self,F,n,w=(0,1)):
        if n<=self.cutoff:
            return self.leaf(F,n,w)
        l=n//2
        R,mid=self.solve(tuple(trim(x[:l]) for x in F),l,w)
        G=tuple(add(*(self.middle(p,b,l,n-l) for p,b in zip(row,F))) for row in R)
        L,last=self.solve(G,n-l,mid)
        return self.compose(L,R),last

    def key(self,S,n):
        M,w=self.solve((S,(1,)),n)
        assert tuple(degree(row,(0,1)) for row in M)==w
        for a,b in M:
            assert not any(add(school(self.f,a,S),b)[:n])
        # Replay inverses of the elementary steps using classical history.
        # Determinant in characteristic two is (product of a)*z^n.
        D=1
        for _,a,_ in self.history:
            D=self.f.mul(D,a)
        assert add(school(self.f,M[0][0],M[1][1]),school(self.f,M[0][1],M[1][0]))==shift((D,),n)
        inverse=list(M)
        for p,a,b in reversed(self.history):
            assert all(not v or v[0]==0 for v in inverse[p])
            inverse[p]=tuple(v[1:] for v in inverse[p])
            inv=self.f.inv(a)
            inverse[1-p]=tuple(tuple(self.f.mul(x,inv) for x in add(u,school(self.f,(b,),v)))
                              for u,v in zip(inverse[1-p],inverse[p]))
        assert tuple(inverse)==I
        total=sum(self.cost[k] for k in ('series','quotient','basis','middle','composition'))
        self.cost.update(products=total,words=sum(len(p) for row in M for p in row))
        return M[int(w[1]<w[0])]


def check_case(f,errors,t,c,mode):
    s=syndromes(f,errors,2*t)
    engine=Basis(f,c,mode)
    loc,omega=engine.key(s,2*t)
    assert len(loc)==len(errors)+1
    deriv=tuple(x if i%2 else 0 for i,x in enumerate(loc) if i)
    for x,e in errors.items():
        y=f.inv(x)
        assert not evaluate(f,loc,y)
        d=evaluate(f,deriv,y)
        assert d and evaluate(f,omega,y)==f.mul(d,e)
    return engine.cost


def full_samples(cutoff=8,ncases=64):
    import kickmix as km
    import numpy as np
    from dqi.verify_submission_dqi import FieldTables,ProblemSpecDQI,sample_shots
    tabs=FieldTables(km.GF2Field(12))
    data=sample_shots(ProblemSpecDQI.benchmark_instance(),tabs,np.random.default_rng(225103),ncases)
    def view(poly):
        values=np.zeros(tabs.order,dtype=np.int64)
        for j,a in enumerate(poly):
            if a: values^=tabs.antilog[(int(tabs.log[a])-np.arange(tabs.order)*j)%tabs.order]
        return values
    f=GF()
    results={}
    for mode in (True,False):
        records=[]
        for s,m,p in zip(*data):
            b=Basis(f,cutoff,mode)
            loc,omega=b.key(trim(map(int,s)),70)
            roots=np.flatnonzero(view(loc)==0)
            assert len(roots)==len(loc)-1
            derivative=tuple(a if i%2 else 0 for i,a in enumerate(loc) if i)
            d=view(derivative)[roots]
            assert np.all(d)
            vals=[f.mul(int(a),f.inv(int(z))) for a,z in zip(view(omega)[roots],d)]
            assert bool(sum((v&int(m[r])).bit_count() for v,r in zip(vals,roots))%2)==p
            # Independent check reconstruct every syndrome coefficient
            assert syndromes(f,{int(tabs.antilog[r]):v for r,v in zip(roots,vals)},70)==trim(map(int,s))
            records.append(b.cost)
        results['projective' if mode else 'normalized']=summarize(records)
    return results


def summarize(records):
    avg={k:sum(r[k] for r in records)/len(records) for k in sorted(set().union(*records))}
    return dict(cases=len(records),mean=avg,peak_final_matrix_words=max(r['words'] for r in records),
                optimistic_key_double=84*avg['products'],
                optimistic_graft=84*avg['products']+92664+44286)


def campaign():
    g=GF(3,0xb)
    reduced=0
    for w in (0,1,2):
        for xs in combinations(range(1,8),w):
            for es in product(range(1,8),repeat=w):
                for mode in (True,False):
                    check_case(g,dict(zip(xs,es)),2,1,mode)
                reduced+=1
    f=GF()
    rng=Random(225019)
    cases=[dict(zip(rng.sample(range(1,f.q),w),[rng.randrange(1,f.q) for _ in range(w)]))
           for w in list(range(36))+[35]*16]
    rows=[]
    for proj in (True,False):
        for cutoff in (1,4,8,16,70):
            all_records=[check_case(f,e,35,cutoff,proj) for e in cases]
            rows.append(dict(projective=proj,cutoff=cutoff,checked=len(cases),
                             full_weight=summarize(all_records[-17:])))
    return dict(status='REJECTED_CLASSICAL_SCREEN',reduced_patterns_per_mode=reduced,synthetic_seed=225019,
                full_weight_grid=rows,sample_seed=225103,official_sampler_cutoff_8=full_samples(),
                official_sampler_cutoff_16=full_samples(16),
                official_verification=None,score=None)

if __name__=='__main__':
    print(json.dumps(campaign(),indent=2))
