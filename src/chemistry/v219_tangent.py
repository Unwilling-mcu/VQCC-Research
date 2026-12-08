"""Fixed-rank DFTHC refit with one-body invariance and an explicit residual bound."""
from dataclasses import replace
import numpy as np

from .v219_rank import ErrorModel, normalization, tangent


def refit(official, source, circuits, per_pass, iterations=12):
    from dfthcsos import verify
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
    with np.load(source,allow_pickle=False) as z:
        params={k:z[k] for k in z.files}
    inputs=verify.load_inputs(params)
    bits=verify.register_layout(circuits).brot
    words=params['angle_words']
    edges=params['tree_edges']
    u=reconstruct_u_vectors(words/(1<<(bits-1)),edges)[inputs.num_orbitals:].reshape(params['U'].shape)
    u/=np.linalg.norm(u,axis=-1,keepdims=True)
    base=verify.evaluate_words(inputs,words,edges,bits)
    w=inputs.w.copy()
    shift=inputs.W
    model=ErrorModel(u,w,inputs.ref['tei'],inputs.S,base['error_2'])
    history=[]
    # Keep native W fixed and preserve each contraction w @ W. This fixes
    # the one-body Hamiltonian and E_gap while allowing the two-body Gram
    # matrix to change within its physical Frobenius bound.
    start,_=normalization(w,shift)
    for _ in range(iterations):
        err,grad=model.evaluate(w)
        obj,loss=normalization(w,shift)
        normal=tangent(grad,shift)
        descent=-tangent(loss,shift)
        norm=np.linalg.norm(normal)
        if norm<1e-18:
            break
        normal/=norm
        # Slide along the current residual surface. Add a small inward
        # component to permit a finite step on the curved constraint.
        descent-=np.sum(normal*descent)*normal
        size=np.linalg.norm(descent)
        if size<1e-12:
            break
        direction=descent/size-0.05*normal
        # For w+a*d the model residual is an exact quartic. Build it once
        # per line search instead of reconstructing a 76^4 Hamiltonian.
        linear=direction@w.swapaxes(1,2)+w@direction.swapaxes(1,2)
        quad=direction@direction.swapaxes(1,2)
        base_delta=w@w.swapaxes(1,2)-model.base
        g=model.reference_gradient+model.couple(base_delta)
        l=model.couple(linear);q=model.couple(quad)
        poly=[err,2*np.sum(g*linear),2*np.sum(g*quad)+np.sum(l*linear),
              2*np.sum(l*quad),np.sum(q*quad)]
        best=(obj,0.)
        for step in np.geomspace(2e-9,0.05,36):
            e2=np.polynomial.polynomial.polyval(step,poly)
            if e2>0.02**2-1e-13:
                continue
            trial=w+step*direction
            val=normalization(trial,shift)[0]
            if val<best[0]:
                best=(val,step)
        if best[1]==0:
            break
        w+=best[1]*direction
        history.append(dict(step=float(best[1]),normalization=float(best[0])))
    trial=replace(inputs,w=w,W=shift)
    final=verify.evaluate_words(trial,words,edges,bits)
    resource=verify.resource_costs(inputs,circuits,bits,2*per_pass)
    before=verify.score_from_metrics(base,resource)
    after=verify.score_from_metrics(final,resource)
    drift=float(np.max(np.abs((w-inputs.w)@shift[:,:,None])))
    residual,_=model.evaluate(w)
    if drift>1e-8 or abs(residual-final['error_2']**2)>1e-7:
        raise ValueError('Fixed-rank model failed independent reconstruction')
    use=bool(history and verify.passes_accuracy(final) and after<before*(1-1e-10))
    report=dict(generated=use,baseline_cost=float(before),screening_cost=float(after) if np.isfinite(after) else None,
                initial_normalization=float(start),history=history,error_1=float(final['error_1']),
                error_2=float(final['error_2']),one_body_drift=drift)
    return (dict(params,W=w,H2_I=shift+w.sum(axis=1)) if use else None),report
