"""Compress DFTHC ensemble channels in the metric of decoded orbital pairs."""
import dataclasses
import shutil
from pathlib import Path

import numpy as np


def project(weights, identity, vectors, drop):
    """Discard the least energetic channels orthogonal to the one-body contraction.

    Each outer product |u_b><u_b| has inner product (u_b . u_d)^2
    with the d-th one. The restricted eigensystem therefore minimizes the
    discarded sum of squared matrix norms in the one-body-preserving subspace.
    """
    reduced_w = []
    reduced_id = []
    discarded = []
    for w, h, u in zip(weights, identity, vectors, strict=True):
        u = u / np.linalg.norm(u, axis=1, keepdims=True)
        metric = w.T @ ((u @ u.T)**2) @ w
        moment = h - w.sum(axis=0)
        basis = np.linalg.svd(moment[None, :], full_matrices=True)[2][1:].T if np.any(moment) else np.eye(len(h))
        _, eig = np.linalg.eigh(basis.T @ metric @ basis)
        directions = basis @ eig[:, :drop]
        # Use Householder elimination to preserve the original sparse column
        # basis as much as possible. A dense rotation raises the LCU one-norm.
        rotation = np.eye(len(h))
        keep = list(range(len(h)))
        for direction in directions.T:
            v = (rotation.T @ direction)[keep]
            j = int(np.argmax(np.abs(v)))
            v[j] += np.copysign(np.linalg.norm(v), v[j])
            v /= np.linalg.norm(v)
            block = rotation[:, keep]
            rotation[:, keep] = block - 2*np.outer(block @ v, v)
            keep.pop(j)
        transform = rotation[:, keep]
        reduced_w.append(w @ transform)
        reduced_id.append(h @ transform)
        discarded.append(float(np.trace(directions.T @ metric @ directions)))
    return np.array(reduced_w), np.array(reduced_id), discarded


def compile_candidate(official, family, target):
    from dfthcsos import verify
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
    from dfthcsos.scoreinfra.circuits import load_circuits, recover_words_from_circuits
    inputs = verify.load_inputs(family/'submission.npz')
    with np.load(family/'submission.npz', allow_pickle=False) as z:
        arrays = {k:z[k] for k in z.files}
    edges = arrays['tree_edges']
    circuits = load_circuits(family)
    words, layout, charged = recover_words_from_circuits(circuits, num_vectors=inputs.num_vectors,
        num_angles=inputs.num_orbitals-1, shots_per_address=64, seed=219001)
    angles = reconstruct_u_vectors(words/(1 << (layout.brot-1)), edges)
    vectors = angles[inputs.num_orbitals:].reshape(arrays['U'].shape)
    def evaluate(instance):
        metrics = verify.evaluate_words(instance, words, edges, layout.brot)
        resources = verify.resource_costs(instance,circuits,layout.brot,charged)
        score = verify.score_from_metrics(metrics, resources)
        return dict(error_1=float(metrics['error_1']), error_2=float(metrics['error_2']),
                    lambda_eff=float(metrics['lambda_eff']) if np.isfinite(metrics['lambda_eff']) else None,
                    cost=float(score) if np.isfinite(score) else None,
                    qubits=int(resources['qubits']), charged=float(resources['toffoli']))
    baseline = evaluate(inputs)
    best = baseline['cost']
    selected = None
    report = dict(generated=False,baseline=baseline,trials=[])
    for drop in (1, 2, 4):
        w, h, lost = project(arrays['W'], arrays['H2_I'], vectors, drop)
        trial = dataclasses.replace(inputs, w=w, W=h-w.sum(axis=1))
        row = evaluate(trial)
        row.update(removed_channels=drop,discarded_frobenius_mass=lost)
        report['trials'].append(row)
        if row['cost'] is not None and row['cost'] < best:
            best = row['cost']
            selected = dict(arrays,W=w,H2_I=h)
    if selected is not None:
        shutil.copytree(family,target)
        np.savez(target/'submission.npz',**selected)
        report['generated'] = True
    return report
