"""Three-column orthogonal reflections for chemistry normalization."""
import numpy as np

def objective(a):
    return float(np.sum(np.abs(a).sum(axis=0)**2))

def matched_rotations(group):
    # Score disjoint moves on one frozen Gram factor. Infinitesimal skew
    # derivatives rank pairs, then actual nonsmooth costs select the angles.
    norms=np.abs(group).sum(axis=0)
    slope=(np.sign(group)*norms).T @ group
    estimate=np.abs(slope-slope.T)
    a,b=np.triu_indices(len(norms),1)
    order=np.argsort(-estimate[a,b],kind='stable')[:min(128,len(a))]
    proposals=[]
    for index in order:
        i,j=a[index],b[index]
        x,y=group[:,i],group[:,j]
        angles=(np.arctan2(y,x)+np.pi/4)%(np.pi/2)-np.pi/4
        # Sample the first kinks on either side of the current coordinate.
        pos=np.sort(angles[angles>0])[:8]
        neg=np.sort(angles[angles<0])[-8:]
        trials=np.unique(np.r_[pos,neg])
        if not len(trials):
            continue
        c=np.cos(trials)[:,None]
        s=np.sin(trials)[:,None]
        costs=np.abs(c*x+s*y).sum(axis=1)**2+np.abs(c*y-s*x).sum(axis=1)**2
        k=int(np.argmin(costs))
        gain=norms[i]**2+norms[j]**2-costs[k]
        if gain>1e-12:
            proposals.append((float(gain),int(i),int(j),float(trials[k])))
    used=set()
    for gain,i,j,angle in sorted(proposals,reverse=True):
        if i in used or j in used:
            continue
        x,y=group[:,i].copy(),group[:,j].copy()
        c,s=np.cos(angle),np.sin(angle)
        group[:,i],group[:,j]=c*x+s*y,c*y-s*x
        used.update((i,j))
    return len(used)//2


def improve(weights,identity,sweeps=4):
    stacked=np.concatenate((weights,identity[:,None,:]),axis=1)
    table=stacked.copy()
    moves=0
    for group in table:
        for sweep in range(sweeps):
            matching=matched_rotations(group)
            moves+=matching
            changed=bool(matching)
            # Large row entries select local triples, including overlapping triples.
            for row in np.argsort(-np.linalg.norm(group,axis=1),kind='stable'):
                columns=np.argsort(-np.abs(group[row]),kind='stable')[:3]
                if len(columns)<2:
                    continue
                block=group[:,columns]
                v=block[row].copy()
                v[0]+=np.copysign(np.linalg.norm(v),v[0])
                length=np.linalg.norm(v)
                if length==0:
                    continue
                v/=length
                rotated=block-2*np.outer(block@v,v)
                if objective(rotated) < objective(block)-1e-12:
                    group[:,columns]=rotated
                    moves+=1
                    changed=True
            if not changed:
                break
    drift=float(np.max(np.abs(table@table.swapaxes(1,2)-stacked@stacked.swapaxes(1,2))))
    if not np.isfinite(drift) or drift>1e-8:
        raise ValueError('Gram invariant failed')
    return table[:,:-1],table[:,-1],dict(moves=moves,max_gram_drift=drift,
        before=sum(map(objective,stacked)),after=sum(map(objective,table)))

def generate(source,target):
    with np.load(source,allow_pickle=False) as z:
        arrays={k:z[k] for k in z.files}
    arrays['W'],arrays['H2_I'],receipt=improve(arrays['W'],arrays['H2_I'])
    if receipt['moves']:
        np.savez(target,**arrays)
    return receipt
