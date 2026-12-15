"""Single-output approximant tree and explicit space/time barriers.

No intermediate row of the right spine is built unless required by the caller.
Widths concern the indicated materialization schedules only.
"""
import json
from statistics import mean
import numpy as np
from .v225_projective import Basis
from .v225_block_key import GF,trim,school,add


class SingleRow(Basis):
    def row(self,F,n,w=(0,1)):
        if n<=self.cutoff:
            M,weights=self.leaf(F,n,w)
            return M[int(weights[1]<weights[0])],weights
        half=n//2
        R,mid=self.solve(tuple(trim(x[:half]) for x in F),half,w)
        if n==70:
            self.left_words=sum(len(p) for r in R for p in r)
            self.suffix_words=len(F[0][half:])
        G=tuple(add(*(self.middle(p,b,half,n-half) for p,b in zip(row,F))) for row in R)
        row,weights=self.row(G,n-half,mid)
        # A single row times the two columns replaces full matrix composition.
        result=[]
        for j in range(2):
            value=()
            for i in range(2):
                a,b=row[i],R[i][j]
                if a and b and a!=(1,) and b!=(1,):
                    self.cost['composition']+=len(a)+len(b)-1
                value=add(value,school(self.f,a,b))
            result.append(value)
        if n==70:
            self.root_join=sum(map(len,row))+self.left_words
        return tuple(result),weights


def campaign():
    import kickmix as km
    from dqi.verify_submission_dqi import FieldTables,ProblemSpecDQI,sample_shots
    f=GF()
    seed=225103
    samples=sample_shots(ProblemSpecDQI.benchmark_instance(),FieldTables(km.GF2Field(12)),
                         np.random.default_rng(seed),64)[0]
    output=[]
    for mode in (False,True):
        for cutoff in (8,16):
            rows=[]
            for s in samples:
                source=trim(map(int,s))
                b=SingleRow(f,cutoff,mode)
                row,_=b.row((source,(1,)),70)
                ref=Basis(f,cutoff,mode)
                assert row==ref.key(source,70)
                work=sum(b.cost[k] for k in ('series','quotient','basis','middle','composition'))
                rows.append(dict(products=work,inversions=b.cost['inversions'],
                            saved=ref.cost['products']-work,
                            left_with_suffix=b.left_words+b.suffix_words,
                            join_inputs=b.root_join))
            avg={k:mean(r[k] for r in rows) for k in rows[0]}
            explicit_peak=12*max(max(r['left_with_suffix'],r['join_inputs']) for r in rows)
            optimistic=84*avg['products']+92664+44286
            output.append(dict(projective=mode,cutoff=cutoff,mean=avg,
                minimum_peak_for_stored_children=explicit_peak,
                optimistic_charged=optimistic,screen_Q2T=explicit_peak**2*optimistic,
                budget_at_R_one=306423123329.58777/explicit_peak**2))
    return dict(seed=seed,cases=len(samples),results=output,
                status='REJECT_STORED_CHILDREN',official_verification=None,score=None)


if __name__=='__main__':
    print(json.dumps(campaign(),indent=2))
