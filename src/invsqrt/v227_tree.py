"""Cost certificate for prefix-selected nonlinear phase polynomials."""
import json
import numpy as np


def run():
    from invsqrt.verify_submission_invsqrt import ProblemSpecInvSqrt,reference_values
    spec=ProblemSpecInvSqrt.for_n_p(10)
    # Full legal dyadic intervals. Dropping the last partial interval favors the tree.
    phase,tol=reference_values(spec,np.arange(1,1<<21,dtype=np.int64))
    rows=[]
    for degree in range(1,7):
        leaves=forced=rotations=0
        for e in range(21):
            stack=[(1<<e,e)]
            while stack:
                x,n=stack.pop()
                if n>degree:
                    # Alternating sum on the highest degree+1 free bits.
                    step=1<<(n-degree-1)
                    z=phase[x-1:x-1+(1<<n):step]
                    budget=int(tol[x-1:x-1+(1<<n):step].sum())
                    while z.size>1:
                        z=z[1::2]-z[::2]
                    d=int(z[0])
                    if min(d,(1<<64)-d)>budget:
                        stack.extend(((x,n-1),(x+(1<<(n-1)),n-1)))
                        forced+=1
                        continue
                leaves+=1
                # On a leaf, a singleton coefficient cannot be supplied by
                # higher monomials at the origin. Test distance to T multiples.
                for bit in range(n):
                    y=x+(1<<bit)
                    diff=(int(phase[y-1])-int(phase[x-1]))%(1<<61)
                    rotations+=min(diff,(1<<61)-diff)>int(tol[y-1]+tol[x-1])
        rows.append(dict(degree=degree,mandatory_splits=forced,first_admissible_leaves=leaves,
                         singleton_rotations_for_stopping_tree=rotations,
                         and_only_cost_at_22=22*forced))
    # Optimize ALL splits, even allowing unlimited leaf degree. For each node
    # count coefficients individually forced off the Clifford+T lattice.
    dp=0
    mask=np.uint64((1<<61)-1)
    for e in range(21):
        lo=(1<<e)-1
        for n in range(e+1):
            z=phase[lo:lo+(1<<e)].copy()
            b=tol[lo:lo+(1<<e)].copy()
            for j in range(n):
                v=z.reshape(-1,2,1<<j)
                v[:,1]-=v[:,0]
                t=b.reshape(-1,2,1<<j)
                t[:,1]+=t[:,0]
            dist=np.minimum(z&mask,(-z)&mask)
            leaf=(dist>b).reshape(-1,1<<n)[:,1:].sum(axis=1)
            best=leaf if n==0 else np.minimum(leaf,1+best.reshape(-1,2).sum(axis=1))
        dp+=int(best[0])
    return dict(minimum_partial_toffoli_equivalents=dp,minimum_22_wire_cost=22*dp,
                checked_through=(1<<21)-1,rows=rows,
        model='Shared unary prefix flags with monomial phase leaves, one AND per internal split, free cleanup')
if __name__=='__main__':
    print(json.dumps(run(),indent=2))
