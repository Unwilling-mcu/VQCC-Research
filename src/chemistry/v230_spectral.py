"""Independent 10-address-bit spectral DF-THC and batched tree feasibility."""
import json
import sys
from pathlib import Path
import numpy as np
from .v228_verify import ROOT, digest, require


def balanced(n):
    edges = []
    step = 1
    while step < n:
        edges.extend((i,i+step) for i in range(min(step,n-step)))
        step *= 2
    return np.asarray(edges)


def invert(vectors, edges):
    x = vectors.copy()
    theta = np.empty((len(x),len(edges)))
    for i in reversed(range(len(edges))):
        a,b = edges[i]
        theta[:,i] = np.arctan2(x[:,b],x[:,a])/np.pi
        x[:,a] = np.hypot(x[:,a],x[:,b])
        x[:,b] = 0
    return theta


def span_floor(T,U,i,j,scale):
    # Any reweighting of these projectors lives in this column space.
    # An SVD handles redundant projectors without assuming full rank.
    D = U[:,i]*U[:,j]*scale
    q,s,_ = np.linalg.svd(D.T,full_matrices=False)
    # Keep even the null directions as a relaxation.
    return dict(residual=float(np.linalg.norm(T-q@(q.T@T@q)@q.T)),
                singular_min=float(s.min()))


def directions(eigenvalues, modes, i,j,w,n,b):
    # Allocate b atoms from the spectral decompositions of one group
    # according to squared Frobenius contribution.
    A = np.zeros((len(eigenvalues),n,n))
    A[:,i,j] = A[:,j,i] = modes.T/w
    vals,vec = np.linalg.eigh(A)
    priority = eigenvalues[:,None]*vals**2
    ids = np.argsort(-priority.ravel(),kind='stable')[:b]
    return vec[ids//n,:,ids%n]


def run(official, path):
    for name,h in json.loads((ROOT/'configs/official-pins.json').read_text()).items():
        require(digest(official/name)==h,name)
    from dfthcsos import verify as v
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
    require(Path(v.__file__).resolve()==(official/'verifiers/dfthcsos/verify.py').resolve(),'verifier path')
    pins = json.loads((ROOT/'receipts/v222-verified.json').read_text())['archive']['members']
    require(digest(path)==pins['dfthcsos/submission.npz'],'factorization')
    a = v.load_inputs(path)
    n = a.num_orbitals
    i,j = np.tril_indices(n)
    w = np.sqrt(1.0+(i!=j))
    T = a.ref['tei'][i[:,None],j[:,None],i[None,:],j[None,:]]
    unit = np.eye(n)[i,j]
    T += (np.outer(unit,a.S[i,j])+np.outer(a.S[i,j],unit))/2
    T *= np.outer(w,w)
    require(np.allclose(T,T.T,atol=1e-12,rtol=0),'asymmetry')
    eig,V = np.linalg.eigh(T)
    eig,V = eig[::-1],V[:,::-1]
    r,b,c = 7,127,42
    require(eig[r*c-1]>0,'PSD truncation')
    U = np.vstack([directions(eig[t:r*c:r],V[:,t:r*c:r],i,j,w,n,b)
                   for t in range(r)])
    edges = balanced(n)
    theta = invert(U,edges)
    require(np.max(abs(reconstruct_u_vectors(theta,edges)-U))<1e-12,'tree inversion')
    quantized = reconstruct_u_vectors(np.rint(theta*64)%128/64,edges)
    costs = []
    for channels in (40,42):
        h = v.heuristic_costs(n,r,b,channels,7)
        for batch in (5,8):
            q = h['persistent_qubits']+7*batch+max(h['temporary_qubits'],128-10-7*batch)
            t = h['toffoli']+2*3220
            budget = int((405*12862*(33.63194/34)**3/q-h['toffoli'])/2)
            costs.append(dict(channels=channels,batch=batch,loaders=(75+batch-1)//batch,
                Q=q,nonloader=h['toffoli'],at_inherited_loader_count=dict(T=t,Q2T=q*q*t,
                cost_at_inherited_lambda=q*t*46.86237833613459),conditional_34_max_per_pass=budget,
                PSD_rank_floor=float(np.linalg.norm(eig[r*channels:]))))
    return dict(model='fixed S, 7 groups, 127 atoms each, spectral interleaving, balanced tree',
                addresses=n+r*b,selection_bits=(n+r*b-1).bit_length(),resources=costs,
                channels42_continuous=span_floor(T,U,i,j,w),
                channels42_seven_bit=span_floor(T,quantized,i,j,w),
                tolerance=0.020,verified_score=None)


if __name__ == '__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
