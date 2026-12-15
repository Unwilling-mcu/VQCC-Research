"""Lower screens for address compression in the fixed V222 orbital dictionary."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np


def symmetric_witness(z,m,residual):
    """Bound the cost of deleting any k rows using weighted symmetric functionals.

    z columns are normalized dual vectors. m rows equal z.T @ B.
    This relaxation allows arbitrary symmetric coefficients on the remaining rows.
    """
    tau=np.sum(m*m,axis=1)
    if np.any(tau<=0):
        raise ValueError("witness requires nonzero responses")
    u=m/np.sqrt(tau[:,None])
    scale=(tau.min()/tau)**0.75
    cross=u@z
    gram=((z.T@z)*(u@u.T)+cross*cross.T)*0.5
    gram*=np.sqrt(scale[:,None]*scale[None,:])
    value=np.linalg.eigvalsh(gram)[-1]
    # A Cholesky check with a guard validates the numerical spectral cap.
    cap=float(value+1e-8)
    np.linalg.cholesky(cap*np.eye(len(gram))-gram)
    floors=np.sqrt(residual**2+np.cumsum(np.sort(scale*tau))/cap)
    return cap,floors


def screen(target, dictionary, groups, bases, threshold):
    """Relax the chemistry problem to any matrix in the retained pair span."""
    q, r = np.linalg.qr(dictionary.T, mode='reduced')
    b = q.T @ target @ q
    residual = np.linalg.norm(target - q @ b @ q.T)
    l = np.linalg.inv(r).T
    z = l / np.linalg.norm(l, axis=0)
    m = z.T @ b
    tau = np.einsum('ij,ij->i', m, m)
    one = np.sqrt(residual**2 + 2*tau - np.sum(m*z.T, axis=1)**2)
    # For Z columns removed, any replacement must annihilate Z.
    # Dual witness sum_i z_i m_i with squared norm <= lambda sum_i tau_i.
    eligible = np.flatnonzero(one <= threshold + 1e-9)
    zz = z[:, eligible]
    mm = m[eligible]/np.sqrt(tau[eligible,None])
    gram = (zz.T @ zz)*(mm @ mm.T)
    lam = float(np.linalg.eigvalsh(gram)[-1])
    cap,floors=symmetric_witness(z,m,residual)
    def bound(k):
        if k>len(eligible):
            return float(np.sort(one)[k-1])
        return float(np.sqrt(residual**2+np.sort(tau[eligible])[:k].sum()/lam))

    def delete(ix):
        w, _ = np.linalg.qr(z[:,ix],mode='reduced')
        loss = 2*np.linalg.norm(w.T@b)**2-np.linalg.norm(w.T@b@w)**2
        return float(np.sqrt(residual**2+loss))

    deleted = [delete(slice(i*bases,(i+1)*bases)) for i in range(groups)]
    # Independent check via refactoring the retained vectors from scratch.
    j = int(np.argmin(deleted))
    keep = np.arange(groups*bases)//bases != j
    w,_ = np.linalg.qr(dictionary[keep].T,mode='reduced')
    direct = np.linalg.norm(target-w@(w.T@target@w)@w.T)
    assert abs(direct-min(deleted))<1e-9
    paths = {}
    for k in (1,2,4,8,16,22):
        ix = np.argsort(one.reshape(groups,bases))[:,:k]+bases*np.arange(groups)[:,None]
        paths[str(k)] = delete(ix.ravel())
    result = dict(dictionary_condition=float(np.linalg.cond(r)),full_span_residual=float(residual),
                  group_deletion_error_floors=deleted,best_deletion_crosscheck=float(direct),
                  single_row_eligible=len(eligible),dual_witness_norm_bound=lam,
                  selected_equal_deletions_per_group=paths,
                  any_k_deletion_relaxed_floor={str(k):bound(k) for k in (36,72,127,195,198)})
    result.update(symmetric_cap=cap,
                  first_infeasible_count=int(np.searchsorted(floors,threshold,side='right'))+1,
                  symmetric_all_rows_floors={str(k):float(floors[k-1]) for k in (127,195,198)},
                  any_195_floor=float(floors[194]))
    return result


def run(source):
    from dfthcsos import verify as v
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
    from dfthcsos.scoreinfra.circuits import load_circuits,recover_words_from_circuits
    pins = json.loads(Path('receipts/v222-verified.json').read_text())['archive']['members']
    for path in source.iterdir():
        if hashlib.sha256(path.read_bytes()).hexdigest()!=pins['dfthcsos/'+path.name]:
            raise ValueError('Wrong source')
    f = source/'submission.npz'
    a = v.load_inputs(f)
    n = a.num_orbitals
    r,b,c = a.w.shape
    with np.load(f,allow_pickle=False) as p:
        words,tree = p['angle_words'],p['tree_edges']
    got,layout,charge = recover_words_from_circuits(load_circuits(source),num_vectors=len(words),
        num_angles=n-1,shots_per_address=1,seed=225077)
    assert np.array_equal(got,words) and layout.brot==7
    base=v.evaluate_words(a,words,tree,layout.brot)
    u=reconstruct_u_vectors(words/64,tree)[n:]
    u=u/np.linalg.norm(u,axis=1,keepdims=True)
    i,j=np.tril_indices(n)
    weights=np.sqrt(1+(i!=j).astype('f8'))
    t=a.ref['tei'][i[:,None],j[:,None],i[None,:],j[None,:]]
    identity=np.eye(n)[i,j]
    t+=(np.outer(identity,a.S[i,j])+np.outer(a.S[i,j],identity))/2
    t*=np.outer(weights,weights)
    d=u[:,i]*u[:,j]*weights
    x=(a.w.transpose(0,2,1) @ d.reshape(r,b,-1)).reshape(r*c,-1)
    e=float(np.linalg.norm(t-x.T@x))
    assert abs(e-base['error_2']) < 1e-9 and v.passes_accuracy(base)
    result=screen(t,d,r,b,v.ERROR_2_THRESHOLD)
    eig=np.linalg.eigvalsh(t)[::-1]
    tail=np.cumsum(np.maximum(eig,0)[::-1]**2)[::-1]+np.sum(np.minimum(eig,0)**2)
    result.update(min_psd_rank=int(np.flatnonzero(tail<=v.ERROR_2_THRESHOLD**2)[0]),
                  threshold=v.ERROR_2_THRESHOLD,decoded_error=e,official_metric=float(base['error_2']),
                  address_count=len(words),diagnostic_shots_per_address=1,
                  baseline_loader_per_pass=float(charge)/2)
    layouts=[]
    for g,h in ((9,127),(8,127),(7,127),(9,105),(8,118)):
        cost=v.heuristic_costs(n,g,h,c,layout.brot)
        q=cost['qubits']+35
        target=244111283.61454204*0.97
        layouts.append(dict(groups=g,bases=h,selection_bits=(n+g*h-1).bit_length(),min_qubits_at_J5=q,
                            prep_plus_givens=cost['toffoli'],
                            max_loader_per_pass_if_lambda_unchanged=int((target/base['lambda_eff']/q-cost['toffoli'])//2)))
    result.update(layouts=layouts,status='RELAXED_NUMERICAL_SCREEN',new_score=None)
    return result


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2))
