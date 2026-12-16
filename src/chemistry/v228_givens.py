"""Track C. Lossless Givens gauges and bounds for repeated angle or XOR batches."""
from itertools import combinations
from pathlib import Path
import hashlib
import json
import sys

import numpy as np


def branches(words, edges):
    # Every split consumes an existing branch and introduces a new zero wire.
    live={0:np.ones(len(words),bool)}
    active=np.zeros(words.shape,bool)
    children=[[] for _ in edges]
    latest={}
    level=[]
    for i,(a,b) in enumerate(edges):
        if a not in live or b in live:
            raise ValueError("not a splitting tree")
        if a in latest:
            children[latest[a]].append(i)
            level.append(level[latest[a]]+1)
        else:
            level.append(0)
        latest[a]=latest[b]=i
        active[:,i]=live[a]
        live[b]=live[a] & (words[:,i]%64!=0)
        live[a]=live[a] & (words[:,i]%64!=32)
    return active,children,np.argsort(level,kind='stable')


def canonical(words,edges):
    """Clear the high Gray bit on each non-root angle by an incoming sign."""
    flip=np.zeros((len(words),len(edges)+1),bool)
    out=words.copy()
    for i in reversed(range(len(edges))):
        a,b=edges[i]
        left,right=flip[:,a].copy(),flip[:,b].copy()
        base=(np.where(left^right,-words[:,i],words[:,i])+64*left)%128
        # Incoming sign is fixed only at the root.
        incoming=(((base>>5)^(base>>6))&1).astype(bool) if i else np.zeros(len(base),bool)
        out[:,i]=(base+64*incoming)%128
        flip[:,a]=incoming
        flip[:,b]=False
    assert not flip.any()
    return out


def possible(words,active,delta):
    """Relax the sign constraints by allowing both reflections at every angle.
    Half turns do not affect the six low bits. Inactive words are free.
    """
    signs=[words%64,(-words)%64]
    masks=np.zeros(words.shape,dtype=np.uint64)
    for x in signs:
        for y in signs if delta else [np.zeros_like(words)]:
            prev=np.zeros_like(words)
            prev[:,5:]=y[:,:-5]
            masks|=np.uint64(1)<<(x^prev).astype(np.uint64)
    wildcard=~active
    if delta:
        wildcard[:,5:]|=~active[:,:-5]
    masks[wildcard]=np.iinfo(np.uint64).max
    return masks


def match(groups,blocks):
    """Even allowing different bijections per pair and per block, count feasible matches."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching
    n,g,_=groups.shape
    totals=[]
    for block in blocks:
        total=0
        peak=0
        for i,j in combinations(range(n),2):
            candidates=np.ones((g,g),bool)
            for k in block:
                candidates &= (groups[i,:,None,k]&groups[j,None,:,k])!=0
                if not candidates.any():
                    break
            if candidates.any():
                m=int(np.sum(maximum_bipartite_matching(csr_matrix(candidates))>=0))
                total+=m
                peak=max(peak,m)
        totals.append(dict(columns=list(map(int,block)),max_pair=peak,total_upper=total))
    return dict(matches_possible_per_block=g*n*(n-1)//2,blocks=totals)


def run(source):
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
    from .v228_exact_loader import rows_rank
    pin=json.loads(Path('receipts/v222-verified.json').read_text())['archive']['members']['dfthcsos/submission.npz']
    if hashlib.sha256(source.read_bytes()).hexdigest()!=pin:
        raise ValueError("V222 factorization mismatch")
    with np.load(source,allow_pickle=False) as z:
        w=z['angle_words'].astype(np.int64)
        e=z['tree_edges']
    active,children,order=branches(w,e)
    c=canonical(w,e)
    c[~active]=0
    u=reconstruct_u_vectors(w/64,e)
    alt=reconstruct_u_vectors(c[:,order]/64,e[order])
    drift=float(np.max(np.abs(u-alt)))
    if drift>1e-12:
        raise ValueError("orbital changed")
    def descendants(i):
        return [i]+[k for j in children[i] for k in descendants(j)]
    def profile(words):
        # Inputs to a pure XOR loader feeding a 5-word register.
        prev=np.zeros_like(words)
        prev[:,5:]=words[:,:-5]
        delta=(words^prev).reshape(len(words),15,5)
        pack=(delta<<(7*np.arange(5))).sum(axis=2)
        gray=((words>>5)^(words>>6))&1
        return dict(delta_ranks=[rows_rank(list(map(int,row))) for row in pack.T],
                    unique_deltas=[len(np.unique(row)) for row in pack.T],
                    distinct_gray_columns=len(np.unique(gray,axis=1).T))
    blocks=np.arange(75).reshape(15,5)
    trees=[descendants(i) for i in range(75) if len(descendants(i))>=5]
    m=possible(w,active,False)[76:].reshape(9,127,75)
    out=dict(npz_sha256=pin,rows=len(w),inactive=int((~active).sum()),total_angles=w.size,
             vector_max_abs_drift=drift,original=profile(w),canonical=profile(c),
             canonical_commuted=profile(c[:,order]),subtrees=match(m,trees),
             angles=match(m,blocks),commuted_angles=match(m,order.reshape(15,5)))
    for name,idx in [('delta',np.arange(75)),('commuted_delta',order)]:
        md=possible(w[:,idx],active[:,idx],True)[76:].reshape(9,127,75)
        out[name]=match(md,blocks)
    return out


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2))
