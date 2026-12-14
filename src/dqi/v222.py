"""Projective half-EEA with one reverse quotient replay and batched Forney phase.

Executable classical specification. Branches on polynomial degrees and roots
are oracle operations here. No coherent cost is attributed to them as free.
"""
from collections import Counter
import numpy as np


class Decoder:
    def __init__(self,tables,normalized=False):
        self.normalized=normalized
        self.order=tables.order
        self.log=tables.log.tolist()
        self.exp=tables.antilog.tolist()
        self.work=Counter()

    def mul(self,a,b):
        return self.exp[(self.log[a]+self.log[b])%self.order] if a and b else 0

    def product(self,a,b,stage):
        self.work[stage]+=1
        return self.mul(a,b)

    def inverse(self,a):
        if not a:
            raise ValueError('Zero pivot')
        self.work['inv']+=1
        return self.exp[-self.log[a]%self.order]

    def eliminate(self,syndrome):
        # Each recorded determinant is b != 0. The inverse shear uses the
        # saved pivot a, shift d, and the unchanged leading coefficient b.
        left=[0]*len(syndrome)+[1]
        right=list(map(int,syndrome))
        trace=[]
        while right and not right[-1]:
            right.pop()
        if not right:
            return [],[],[]
        while len(right)>len(syndrome)//2:
            a,b=left[-1],right[-1]
            d=len(left)-len(right)
            if self.normalized:
                a=self.product(a,self.inverse(b),'quotient')
                b=1
                left.pop()
            else:
                left=[self.product(x,b,'pseudodiv') for x in left[:-1]]
            for i,x in enumerate(right[:-1]):
                left[i+d]^=self.product(a,x,'pseudodiv')
            while left and not left[-1]:
                left.pop()
            swap=len(left)<len(right)
            if swap:
                left,right=right,left
            trace.append((a,b,d,swap))
        return left,right,trace

    def locator(self,trace):
        # Pull the final selector (0,1) backwards through the shears.
        # Only the S-coordinate survives when applied to (z^n,S) mod z^n.
        u,v=[],[1]
        for a,b,d,swap in reversed(trace):
            if swap:
                u,v=v,u
            if not u:
                continue
            v.extend([0]*max(0,len(u)+d-len(v)))
            for i,x in enumerate(u):
                v[i+d]^=self.product(a,x,'transpose')
            if not self.normalized:
                u=[self.product(b,x,'transpose') for x in u]
        return v

    def restore(self,left,right,trace,n):
        for a,b,d,swap in reversed(trace):
            if swap:
                left,right=right,left
            if not self.normalized and b!=right[-1]:
                raise ValueError('Damaged pivot record')
            left=left+[0]*(len(right)+d-len(left))
            for i,x in enumerate(right):
                left[i+d]^=self.product(a,x,'restore')
            if not self.normalized:
                inv=self.inverse(b)
                left=[self.product(x,inv,'restore') for x in left]
        if left!=[0]*n+[1]:
            raise ValueError('Modulus not restored')
        return right+[0]*(n-len(right))

    def values(self,poly):
        # Constant evaluation points give a GF(2)-linear transform.
        result=np.zeros(self.order,dtype=np.int64)
        index=np.arange(self.order)
        exp=np.asarray(self.exp)
        for i,a in enumerate(poly):
            if a:
                result ^= exp[(self.log[a]-index*i)%self.order]
        return result

    def decode(self,syndrome,masks):
        self.work.clear()
        left,omega,trace=self.eliminate(syndrome)
        if not left:
            return False,{},list(map(int,syndrome))
        sigma=self.locator(trace)
        roots=np.flatnonzero(self.values(sigma)==0)
        if len(roots)!=len(sigma)-1:
            raise ValueError('Non-splitting locator')
        derivative=[a if i%2 else 0 for i,a in enumerate(sigma) if i]
        denom=self.values(derivative)[roots].tolist()
        numer=self.values(omega)[roots].tolist()
        prefix=[1]
        for d in denom:
            prefix.append(self.product(prefix[-1],d,'batch'))
        reciprocal=self.inverse(prefix[-1])
        errors={}
        for k in reversed(range(len(roots))):
            inv=self.product(reciprocal,prefix[k],'batch')
            errors[int(roots[k])]=self.product(numer[k],inv,'batch')
            reciprocal=self.product(reciprocal,denom[k],'batch')
        phase=sum((value & int(masks[pos])).bit_count() for pos,value in errors.items())%2
        restored=self.restore(left,omega,trace,len(syndrome))
        self.work['record_count']=len(trace)
        return bool(phase),errors,restored


def screen(normalized=False):
    import kickmix as km
    from dqi.verify_submission_dqi import FieldTables
    from itertools import combinations,product
    rng=np.random.default_rng(222112)
    results=[]
    for degree,t in [(3,2),(12,35)]:
        field=km.GF2Field(degree)
        decoder=Decoder(FieldTables(field),normalized)
        m=decoder.order
        def cases():
            if degree==3:
                for w in range(t+1):
                    for positions in combinations(range(m),w):
                        for values in product(range(1,m+1),repeat=w):
                            yield dict(zip(positions,values))
            else:
                for w in [*range(36),*([35]*16)]:
                    yield dict(zip(map(int,rng.choice(m,w,replace=False)),map(int,rng.integers(1,m+1,w))))
                yield {0:1,1:field.pow(field.primitive_element,m-1)}
        costs=[]
        for count,errors in enumerate(cases(),1):
            syndrome=[0]*(2*t)
            masks=rng.integers(0,m+1,m)
            for j,val in errors.items():
                for k in range(2*t):
                    syndrome[k]^=field.mul(val,field.pow(field.primitive_element,(k+1)*j))
            phase,out,restored=decoder.decode(syndrome,masks)
            reference=sum((val&int(masks[j])).bit_count() for j,val in errors.items())%2
            if out!=errors or phase!=reference or restored!=syndrome:
                raise ValueError('Failed phase, error or restoration check')
            if len(errors)==t:
                ops=dict(decoder.work)
                # Fixed dense 42-CCX field multiplier model. Excludes inversions,
                # mask routing, branch controls, root discovery and cleanup.
                ops['dense_mul_ccx']=42*sum(v for k,v in ops.items() if k not in ('record_count','inv'))
                costs.append(ops)
        results.append(dict(degree=degree,cases=count,full_weight_min_mul_ccx=min(x["dense_mul_ccx"] for x in costs),full_weight_max={k:max(x[k] for x in costs) for k in costs[0]}))
    return results
