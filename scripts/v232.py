"""Two-body screen only. Requires organizer verifiers in PYTHONPATH."""
import sys, hashlib, json
import numpy as np
from dfthcsos.scoreinfra import reference as ref, dfthc_math as math
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

def budget(c,r=9,bases=127):
    m=SpinFreeData_V1(R=r,B=bases,C=c,N=76,chi=10,beta=7)
    a,b=m.outer_state_prep_qubit_cost(),m.inner_state_prep_qubit_cost()
    q=35+a['persistent']+b['persistent']+max(82,a['temporary'],b['temporary'])
    t=6440+m.outer_state_prep()+m.inner_state_prep()+m.givens_rotations()
    return [int(q),int(t),33.6449261883*(405*12862/(q*t))**(1/3)]

def truncate(M,c):
    e,V=np.linalg.eigh((M+M.T)/2)
    F=V[:,-c:]*np.sqrt(np.maximum(e[-c:],0))
    return F@F.T

def fit(T,D,w,c,steps):
    Q,R=np.linalg.qr(D)
    A=R@w
    K=np.array([truncate(x@x.T,c) for x in A])
    G=np.einsum('ria,sib->rsab',Q,Q,optimize=True)
    H=Q.transpose(0,2,1)@T@Q
    def residual():
        E=T.copy()
        for q,k in zip(Q,K): E-=q@k@q.T
        return float(np.linalg.norm(E))
    start=residual()
    for _ in range(steps):
        for r in range(len(K)):
            g=G[r]
            M=H[r]-(g@K@g.transpose(0,2,1)).sum(0)+K[r]
            K[r]=truncate(M,c)
    return start,residual()

def run(path):
    a=np.load(path,allow_pickle=False)
    w=a['W'].astype(float)
    assert w.shape[:2]==(9,127)
    U=math.reconstruct_u_vectors(a['angle_words']/64,a['tree_edges'])[76:]
    U/=np.linalg.norm(U,axis=1,keepdims=True)
    i,j=np.tril_indices(76)
    z=np.sqrt(1.+(i!=j))
    D=(U[:,i]*U[:,j]*z).reshape(9,127,-1).transpose(0,2,1)
    S=math.symmetric_from_lower(ref.load_fixed_shifts()['Hsym_lower'],76).astype(float)
    I=np.eye(76)[i,j]
    tei=ref.load_reference(ref.check_fcidump())['tei']
    T=tei[i[:,None],j[:,None],i[None,:],j[None,:]]
    T+=(np.outer(I,S[i,j])+np.outer(S[i,j],I))/2
    T*=np.outer(z,z)
    X=np.hstack(D@w)
    print(json.dumps(dict(sha256=hashlib.sha256(open(path,'rb').read()).hexdigest(),original=float(np.linalg.norm(T-X@X.T)))))
    if '--split' in sys.argv:
        for parts,c in [(2,23),(3,15)]:
            ds,ws=[],[]
            for d,x in zip(D,w):
                # Normalized spectral partition of absolute coefficient covariance.
                affinity=np.abs(x@x.T)
                scale=affinity.sum(0)**-.5
                _,V=np.linalg.eigh(scale[:,None]*affinity*scale)
                order=np.argsort(scale*V[:,-2])
                for ids in np.array_split(order,parts):
                    # Duplicate the strongest external coupling in short blocks.
                    if len(ids)<int(np.ceil(len(x)/parts)):
                        a=affinity[ids].sum(0)
                        a[ids]=-1
                        ids=np.append(ids,a.argmax())
                    ds.append(d[:,ids])
                    ws.append(x[ids])
            before,after=fit(T,np.array(ds),np.array(ws),c,12)
            print(json.dumps(dict(groups=len(ds),bases=len(ws[0]),channels=c,initial=before,refit=after,conditional_Q_T_score=budget(c,len(ds),len(ws[0])))))
        return
    for c in (46,45,44,42,40,36,33):
        before,after=fit(T,D,w,c,12)
        print(json.dumps(dict(channels=c,initial=before,refit=after,conditional_Q_T_score=budget(c))))
if __name__=='__main__': run(sys.argv[1])
