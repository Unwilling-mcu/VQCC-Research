"""Align only a proper Givens subtree. Fit each group's factor and identity shift."""
import json,sys
from pathlib import Path
from dataclasses import replace
import numpy as np
from .v228_verify import digest,require,ROOT
from .v228_givens import branches


def run(path):
    from dfthcsos import verify as v
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors as unpack
    from scipy.optimize import linear_sum_assignment
    pin=json.loads((ROOT/'receipts/v222-verified.json').read_text())['archive']['members']
    require(digest(path)==pin['dfthcsos/submission.npz'],'factorization pin')
    a=v.load_inputs(path)
    with np.load(path,allow_pickle=False) as z:
        w=z['angle_words'].astype(np.int64)
        e=z['tree_edges']
    n=a.num_orbitals
    r,b,c=a.w.shape
    u=unpack(w[n:]/64,e).reshape(r,b,n)
    _,children,_=branches(w,e)
    def subtree(k):
        return [k]+[v for t in children[k] for v in subtree(t)]
    energy=np.sum(a.w**2,axis=-1)
    trials=[]
    for h in range(len(e)):
        ids=subtree(h)
        if not 5<=len(ids)<=15:
            continue
        # A destination keeps its incoming signed amplitude and all external coordinates.
        dv=unpack(w[n:,ids]/64,renumber(e[ids]))
        cols=[e[h,0]]+list(e[ids,1])
        frozen=u[:,:,cols]
        dv=dv.reshape(r,b,-1)
        amp=(dv*frozen).sum(axis=2)
        assert np.max(abs(frozen-dv*amp[:,:,None]))<1e-12
        for anchor in range(r):
            pairs=[]
            for g in range(r):
                if g==anchor:
                    continue
                sim=dv[g]@dv[anchor].T
                dot=1-amp[g,:,None]**2*(1-sim)
                price=2*np.maximum(0,1-dot**2)*energy[g,:,None]
                ii,jj=linear_sum_assignment(price)
                pairs.extend((float(price[i,j]),g,int(i),int(j)) for i,j in zip(ii,jj))
            trials.append((sum(p[0] for p in pairs),h,anchor,ids,sorted(pairs)))
    score,h,anchor,ids,pairs=min(trials)
    rows=[]
    # Preserve address order when refitting. A later exact permutation could
    # expose matching subtrees at common offsets, but only after physical acceptance.
    for count in [127,508,1016]:
        words=w.copy()
        for _,g,i,j in pairs[:count]:
            words[n+g*b+i,ids]=w[n+anchor*b+j,ids]
        new=unpack(words[n:]/64,e).reshape(r,b,n)
        require(np.unique(new.reshape(-1,n),axis=0).shape[0]==r*b,'duplicate directions')
        # Unrestricted symmetric reweighting of every atom gives an optimistic
        # two-body residual floor. Same fixed symmetry shift as the organizer.
        i,j=np.tril_indices(n)
        rw=np.sqrt(1.0+(i!=j))
        dest=new.reshape(-1,n)
        D=dest[:,i]*dest[:,j]*rw
        T=a.ref['tei'][i[:,None],j[:,None],i[None,:],j[None,:]]
        eye=np.eye(n)[i,j]
        T+=(np.outer(eye,a.S[i,j])+np.outer(a.S[i,j],eye))/2
        T*=np.outer(rw,rw)
        Q,R=np.linalg.qr(D.T,mode='reduced')
        floor=float(np.linalg.norm(T-Q@(Q.T@T@Q)@Q.T))
        require(np.min(abs(R.diagonal()))>1e-9,'lost dictionary rank')
        fits=[]
        for rho in (1e-6,1e-3):
            # Solve a regularized Frobenius projection in every group, fitting
            # the identity coefficient simultaneously as the last column.
            unit=np.eye(b+1)
            factors=[]
            for g in range(r):
                gram=np.ones((b+1,b+1))
                gram[-1,-1]=n
                gram[:b,:b]=(new[g]@new[g].T)**2
                cross=gram.copy()
                cross[:b,:b]=(new[g]@u[g].T)**2
                orig=np.vstack((a.w[g],a.W[g]))
                factors.append(np.linalg.solve(gram+rho*unit,(cross+rho*unit)@orig))
            factors=np.array(factors)
            wt=factors[:,:b]
            shift=factors[:,b]
            params=dict(a.params,U=new,W=wt,H2_I=shift+wt.sum(axis=1))
            cand=replace(a,params=params,w=wt,W=shift,factorization_file=None)
            m=v.evaluate_words(cand,words,e,7)
            fits.append(dict(ridge=rho,accepted=bool(v.passes_accuracy(m)),**{
                k:float(m[k]) if np.isfinite(m[k]) else None for k in
                ('error_1','error_2','lambda_eff','Lambda','E_gap')}))
        rows.append(dict(matches=count,changed=int(np.count_nonzero(words!=w)),
                         relaxed_floor=floor,independent_directions=len(D),fits=fits))
    return dict(screened=len(trials),subtree=ids,anchor_group=anchor,objective=score,panels=rows,
                physical_limit=v.ERROR_2_THRESHOLD)


def renumber(edges):
    m={int(edges[0,0]):0}
    return np.array([(m[int(i)],m.setdefault(int(j),len(m))) for i,j in edges])


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
