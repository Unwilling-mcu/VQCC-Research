"""Constrained rank deletion and refitting at fixed discrete orbital words."""
from dataclasses import replace
import numpy as np


def compress_one(w, shift, vectors):
    """Drop a channel orthogonal to the native identity weights, preserving w @ shift."""
    rank = len(shift)
    identity = np.eye(rank)
    null = np.linalg.qr(shift[:,None], mode='complete')[0][:,1:] if np.any(shift) else identity
    gram = w.T @ ((vectors @ vectors.T)**2) @ w
    _, directions = np.linalg.eigh(null.T @ gram @ null)
    h = null @ directions[:,0]
    # Eliminate the largest-magnitude coordinate to limit mixing of sparse channels.
    drop = int(np.argmax(abs(h)))
    h = h.copy()
    h[drop] += np.copysign(1., h[drop])
    h /= np.linalg.norm(h)
    q = np.delete(identity - 2*np.outer(h,h),drop,axis=1)
    return w @ q, shift @ q


def tangent(delta, shift):
    """Orthogonal projection preserving each group's w @ shift."""
    norm = np.einsum('rc,rc->r',shift,shift)
    coeff = np.einsum('rbc,rc->rb',delta,shift) / np.where(norm>0,norm,1)[:,None]
    return delta - coeff[:,:,None]*shift[:,None,:]


class ErrorModel:
    """Quadratic Hamiltonian residual in per-group Gram coordinates."""
    def __init__(self,vectors,w,tei,symmetry,error):
        r,b,n = vectors.shape
        self.blocks = np.einsum('rbi,sji->rsbj',vectors,vectors,optimize=True)**2
        self.base = w @ w.swapaxes(1,2)
        self.e0sq = error**2
        self.reference_gradient = self.couple(self.base)
        for i,u in enumerate(vectors):
            y = (u[:,:,None]*u[:,None,:]).reshape(b,n*n)
            proj = (y @ tei.reshape(n*n,n*n)) @ y.T
            sym = y @ symmetry.ravel()
            trace = np.einsum('bi,bi->b',u,u)
            self.reference_gradient[i] -= proj + (np.outer(sym,trace)+np.outer(trace,sym))/2
    def couple(self,delta):
        return (self.blocks @ delta[None,:,:,:] @ self.blocks.swapaxes(2,3)).sum(axis=1)
    def evaluate(self,w):
        delta=w@w.swapaxes(1,2)-self.base
        normal=self.couple(delta)
        value=self.e0sq+np.sum(delta*(2*self.reference_gradient+normal))
        return float(value),4*(self.reference_gradient+normal)@w


def normalization(w,s):
    last = w.sum(axis=1)+s
    norms = np.abs(w).sum(axis=1)+np.abs(last)
    return np.sum(norms**2)/4, norms[:,None,:]*(np.sign(w)+np.sign(last[:,None,:]))/2


def select_table(official,source,circuits,charged_per_pass):
    from dfthcsos import verify as verifier
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
    from scipy.optimize import minimize
    with np.load(source,allow_pickle=False) as z:
        data={k:z[k] for k in z.files}
    inputs=verifier.load_inputs(data)
    layout=verifier.register_layout(circuits)
    bits=layout.brot
    words=data['angle_words']
    edges=data['tree_edges']
    base=verifier.evaluate_words(inputs,words,edges,bits)
    if not verifier.passes_accuracy(base):
        raise ValueError('Starting table is physically infeasible')
    w=inputs.w
    v=inputs.W
    r,b,c=w.shape
    n=inputs.num_orbitals
    u=reconstruct_u_vectors(words/(1<<(bits-1)),edges)[n:].reshape(r,b,n)
    u=u/np.linalg.norm(u,axis=-1,keepdims=True)
    model=ErrorModel(u,w,inputs.ref['tei'],inputs.S,base['error_2'])
    pairs=[compress_one(group,shift,orbitals) for group,shift,orbitals in zip(w,v,u)]
    start,shift=(np.stack(items) for items in zip(*pairs))
    unit=max(1e-8,np.std(start))
    shape=start.shape
    def fit(z,penalty):
        trial=start+tangent(z.reshape(shape),shift)*unit
        err,grad=model.evaluate(trial)
        lam,dlam=normalization(trial,shift)
        # First recover feasibility; then minimize the normalization subject to a
        # hinge at the physical error target with a safety margin for rounding.
        excess=max(0.,err-0.019995**2)
        if penalty is None:
            value=err
        else:
            value=lam/1000 + penalty*excess**2
            grad=dlam/1000+(2*penalty*excess)*grad
        return value,(tangent(grad,shift)*unit).ravel()
    before_resource=verifier.resource_costs(inputs,circuits,bits,2*charged_per_pass)
    best_cost=verifier.score_from_metrics(base,before_resource)
    receipt=dict(original_cost=best_cost,attempts=[],generated=False)
    best=None
    z=np.zeros(start.size)
    for stage,penalty in [('rank_deletion',None),('feasibility',None),('normalization',2e7)]:
        if stage!='rank_deletion':
            res=minimize(fit,z,args=(penalty,),jac=True,method='L-BFGS-B',
                         options=dict(maxiter=100 if penalty is None else 65,ftol=1e-16,gtol=1e-11,maxcor=6))
            z=res.x
        trial=start+tangent(z.reshape(shape),shift)*unit
        params={**data,'W':trial,'H2_I':shift+trial.sum(axis=1)}
        cand=replace(inputs,params=params,w=trial,W=shift,factorization_file=None)
        metrics=verifier.evaluate_words(cand,words,edges,bits)
        drift=float(np.max(np.abs((trial@shift[:,:,None])-(w@v[:,:,None]))))
        errsq,_=model.evaluate(trial)
        if drift>1e-8 or abs(errsq-metrics['error_2']**2)>1e-7:
            raise ValueError('Independent rank-reduction physical model disagrees with reference')
        resources=verifier.resource_costs(cand,circuits,bits,2*charged_per_pass)
        score=verifier.score_from_metrics(metrics,resources)
        ok=verifier.passes_accuracy(metrics)
        receipt['attempts'].append(dict(stage=stage,rank=c-1,error_1=float(metrics['error_1']),
            error_2=float(metrics['error_2']),one_body_coefficient_drift=drift,
            E_gap=float(metrics['E_gap']),lambda_eff=float(metrics['lambda_eff']),
            charged=resources['toffoli'],qubits=resources['qubits'],feasible=bool(ok),
            screening_cost=float(score) if np.isfinite(score) else None))
        if ok and score<best_cost:
            best_cost=score
            best=params
    receipt['generated']=best is not None
    return best,receipt
