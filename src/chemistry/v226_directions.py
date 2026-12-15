"""Target residual orbital directions at the 10-bit loader boundary."""
import hashlib,json,sys
from pathlib import Path
import numpy as np


def angles(v,tree):
    z=v.copy()
    out=np.empty((len(z),len(tree)),dtype=int)
    for k in reversed(range(len(tree))):
        i,j=tree[k]
        out[:,k]=np.rint(64*np.arctan2(z[:,j],z[:,i])/np.pi).astype(int)%128
        z[:,i]=np.hypot(z[:,i],z[:,j])
        z[:,j]=0
    return out


def run(path):
    from dfthcsos import verify as v
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors as unpack
    pin=json.loads(Path('receipts/v222-verified.json').read_text())['archive']['members']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==pin['dfthcsos/submission.npz']
    a=v.load_inputs(path)
    n=a.num_orbitals
    with np.load(path,allow_pickle=False) as p:
        tree=p['tree_edges']
        u=unpack(p['angle_words']/64,tree)[n:]
    i,j=np.tril_indices(n)
    w=np.sqrt(1.+(i!=j))
    def features(o):
        return o[:,i]*o[:,j]*w
    t=a.ref['tei'][i[:,None],j[:,None],i[None,:],j[None,:]]
    h=np.eye(n)[i,j]
    t+=(np.outer(h,a.S[i,j])+np.outer(a.S[i,j],h))/2
    t*=np.outer(w,w)
    d=features(u)
    q,r=np.linalg.qr(d.T,mode='reduced')
    dual=np.linalg.inv(r)
    dual/=np.linalg.norm(dual,axis=1,keepdims=True)
    order=np.argsort(-np.linalg.norm(dual@(q.T@t@q),axis=1))
    # Fix 852 high-response atoms. Grow 8 groups of 118 by adding 92 new atoms.
    q=np.linalg.qr(d[order[:852]].T,mode='reduced')[0]
    results=[]
    for step in range(5):
        residual=t-q@(q.T@t@q)@q.T
        err=float(np.linalg.norm(residual))
        results.append(dict(atoms=q.shape[1],address_bits=int(n+q.shape[1]-1).bit_length(),
                            unconstrained_error=err))
        if step==4:
            break
        # Leading symmetric residual modes give rank-one orbital candidates.
        vals,vecs=np.linalg.eigh(residual)
        modes=vecs[:,np.argsort(-abs(vals))[:24]].T
        bank=[]
        for mode in modes:
            mat=np.zeros((n,n))
            mat[i,j]=mat[j,i]=mode/w
            e,b=np.linalg.eigh(mat)
            bank.extend(b[:,np.argsort(-abs(e))[:10]].T)
        words=np.unique(angles(np.array(bank),tree),axis=0)
        z=features(unpack(words/64,tree)).T
        z-=q@(q.T@z)
        std=np.linalg.norm(z,axis=0)
        z=z[:,std>1e-8]/std[std>1e-8]
        # Greedy marginal increase in squared norm of projected Hamiltonian.
        cross=q.T@t@z
        gram=z.T@t@z
        for k in range(23):
            score=2*np.sum(cross**2,axis=0)+np.diag(gram)**2
            idx=np.argmax(score)
            assert score[idx]>0
            new=z[:,idx].copy()
            q=np.column_stack((q,new))
            z-=np.outer(new,new@z)
            std=np.linalg.norm(z,axis=0)
            z=z[:,std>1e-8]/std[std>1e-8]
            tz=t@z
            cross=q.T@tz
            gram=z.T@tz
        assert np.linalg.norm(q.T@q-np.eye(q.shape[1]))<1e-7
    assert results[-1]['unconstrained_error']>v.ERROR_2_THRESHOLD
    return dict(status='REJECT_THIS_BANK',layout=[8,118],new_quantized_atoms=92,
                threshold=v.ERROR_2_THRESHOLD,history=results)

if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2))
