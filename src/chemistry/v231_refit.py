"""Roman M, Apache-2.0. See research/public_frontier/v231 for credits and checkpoints.
Adapted for V231 to use the identical V222 fixed arrays and replay the fit.
"""
import json
import time
import zipfile
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from dfthcsos import verify as official
from dfthcsos.scoreinfra import dfthc_math as mathq
from src.verification.official_runner_v164 import sha

TARGET = "0d58cb083ec2e127086342f6b1c52ba21736542b6c7341684944ada9e307afaa"


def generate(source, DATA):
    checkpoint = Path(__file__).resolve().parents[2]/'research/public_frontier/v231/weights.json'
    weights = json.loads(checkpoint.read_bytes())
    START, FIT_XOR = weights['START'], weights['FIT_XOR']
    from base64 import b64decode
    from lzma import decompress


    def unpack64(text):
        return np.frombuffer(decompress(b64decode(text)), dtype="<u8").reshape(9, 128, 45)


    start = unpack64(START)
    fit = (start ^ unpack64(FIT_XOR)).view("<f8")
    start = start.view("<f8")
    with np.load(source, allow_pickle=False) as data:
        d = dict(data)
    d.update(W=start[:, :-1], H2_I=start[:, -1])
    print("Change in the largest coordinate", np.max(abs(fit - start)))
    assert np.all(np.isfinite(fit)) and np.all(fit[start == 0] == 0)
    lo, hi = np.tril_indices(76)
    off = np.where(lo != hi, 2.0**0.5, 1.0)
    eye = np.eye(76)


    def pack(a):
        return a[..., lo, hi] * off


    def unpack(v):
        a = np.empty(v.shape[:-1] + (76, 76))
        a[..., lo, hi] = a[..., hi, lo] = v / off
        return a


    def project():
        t = time.monotonic()
        inputs = official.load_inputs(d)
        ref = inputs.ref
        H = (
            ref["oei"]
            - 0.5 * np.einsum("prrq->pq", ref["tei"])
            - 0.5 * ref["electrons"] * inputs.S
            + inputs.beta_1 * eye
        )
        gap0 = inputs.energy_upper - ref["ecore"] + ref["electrons"] * inputs.beta_1
        R = ref["tei"][lo[:, None], hi[:, None], lo[None, :], hi[None, :]]
        R *= off[:, None] * off[None, :]
        R += 0.5 * (np.outer(pack(inputs.S), pack(eye)) + np.outer(pack(eye), pack(inputs.S)))
        assert np.abs(R.T - R).max() < 2e-14

        return H, R, gap0


    def vectors(d):
        u = mathq.reconstruct_u_vectors(d["angle_words"] / 64, d["tree_edges"])
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        return u[:76], u[76:].reshape(d["W"].shape[:2] + (76,))


    def rows(u):
        return u[..., lo] * u[..., hi] * off


    def normalize(d, W=None, H2=None):
        if W is None:
            W = d["W"]
        if H2 is None:
            H2 = d["H2_I"]
        return np.concatenate([W, H2[:, None, :]], axis=1)


    class Ref:
        def __init__(self, d, refs):
            self.H, self.R, self.gap0 = refs
            self.u1, self.u = vectors(d)
            self.A = rows(self.u)
            self.V = rows(self.u1)
            self.w0 = normalize(d)
            r, n, c = d["W"].shape
            self.r, self.n, self.c = r, n, c
            self.G = (self.u.reshape(-1, 76) @ self.u.reshape(-1, 76).T) ** 2
            self.g = self.G.reshape(r, n, r, n).transpose(0, 2, 1, 3).copy()
            self.target = (self.A.reshape(-1, len(off)) @ self.R).reshape(
                self.A.shape
            ) @ self.A.transpose(0, 2, 1)
            self.r2 = float(np.sum(self.R**2))
            self.diag = np.arange(r)
            self.T = self.A.reshape(-1, len(off))
            self.prepare(self.w0)

        def prepare(self, w):
            w = w[:, :-1]
            gl = self.g @ w[None]
            s = w.transpose(0, 2, 1)[:, None] @ gl
            self.E0 = gl @ gl.transpose(0, 1, 3, 2)
            self.E0 = self.E0.sum(1) - self.target
            self.base_w = w.copy()
            self.base_err = self.r2 + float(np.sum(s * s)) - 2 * float(np.sum(w * (self.target @ w)))
            return self.base_err

        def first(self, W, grad=True, assignment=False):
            w = W[:, :-1]
            b = W[:, -1]
            h = b - w.sum(1)
            t = (w @ h[:, :, None]).reshape(-1)
            mat = self.H - unpack(t @ self.T)
            lam, U = np.linalg.eigh(mat)
            ind = linear_sum_assignment(-np.abs(self.u1 @ U))[1]
            Hdiff = unpack(lam[ind] @ self.V) - mat
            e1 = float(np.linalg.norm(Hdiff))
            l1 = abs(lam).sum()
            norm = abs(W).sum(axis=1)
            L = l1 + 0.25 * (norm**2).sum()
            gap = self.gap0 + l1 - lam.sum() + 0.5 * np.sum(h * h)
            if assignment:
                return ind, lam, mat, Hdiff
            if not grad:
                return np.array([L, e1, gap])
            dlam = np.empty(76)
            dlam[ind] = self.V @ pack(Hdiff)
            dm1 = (U * dlam) @ U.T - Hdiff
            dmL = (U * np.sign(lam)) @ U.T
            dmE = dmL - eye
            P = -(pack(np.stack([dmL, dm1 / e1, dmE])) @ self.T.T).reshape(3, self.r, self.n)
            db = (P[:, :, None, :] @ w[None]).squeeze(2)
            db[2] += h
            grad = np.empty((3,) + W.shape)
            grad[:, :, :-1] = P[:, :, :, None] * h[None, :, None, :] - db[:, :, None, :]
            grad[:, :, -1] = db
            grad[0] += 0.5 * norm[:, None, :] * np.sign(W)
            return np.array([L, e1, gap]), grad

        def second(self, w, grad=True):
            w = w[:, :-1]
            gl = self.g @ w[None]
            s = w.transpose(0, 2, 1)[:, None] @ gl
            tw = self.target @ w
            err = self.r2 + float(np.sum(s * s)) - 2 * float(np.sum(w * tw))
            if not grad:
                return np.sqrt(max(err, 0))
            v = (gl @ gl.transpose(0, 1, 3, 2)).sum(1) - self.target
            return err, 4 * (v @ w)

        def direct(self, W):
            w = W[:, :-1]
            X = (w.transpose(0, 2, 1) @ self.A).reshape(-1, len(off))
            return np.linalg.norm(X.T @ X - self.R)
    CYCLES = [(51, 73), (10, 35), (7, 23), (7, 14, 23)]
    EPS = 2e-8
    GAP = 3.914898


    def margin_grad(r, w, ind):
        h = w[:, -1] - w[:, :-1].sum(1)
        mat = r.H - unpack((w[:, :-1] @ h[:, :, None]).reshape(-1) @ r.T)
        lam, U = np.linalg.eigh(mat)
        ov = r.u1 @ U
        vals = []
        grad = []
        den = lam[None, :] - lam[:, None]
        np.fill_diagonal(den, np.inf)
        for cycle in CYCLES:
            rows_ = np.array(cycle)
            cols = ind[rows_]
            alt = np.roll(cols, -1)
            vals.append(np.abs(ov[rows_, cols]).sum() - np.abs(ov[rows_, alt]).sum())
            scatter = np.zeros_like(ov)
            scatter[rows_, cols] = np.sign(ov[rows_, cols])
            scatter[rows_, alt] = -np.sign(ov[rows_, alt])
            M = U @ ((ov.T @ scatter) / den) @ U.T
            grad.append((M + M.T) / 2)
        P = -(pack(np.stack(grad)) @ r.T.T).reshape(len(grad), r.r, r.n)
        db = (P[:, :, None, :] @ w[None, :, :-1]).squeeze(2)
        dw = P[:, :, :, None] * h[None, :, None, :] - db[:, :, None, :]
        return np.array(vals), np.concatenate((dw, db[:, :, None, :]), axis=2)


    def jac(r, w, ind):
        f, g = r.first(w)
        m, d = margin_grad(r, w, ind)
        e2, ge2 = r.second(w)
        e2 = e2**0.5
        b = np.zeros_like(w)
        b[:, :-1] = ge2 / (2 * e2)
        return np.r_[f[1:], e2, m], np.concatenate([g[1:], b[None], d]), g[0]


    def margins(r, w, ind):
        y, G, lg = jac(r, w, ind)
        return np.r_[0.02 - y[0], y[1] - GAP, 0.02 - r.direct(w), y[3:]]


    def project_w(r, w, ind, eps=EPS, assignment=5e-5, steps=6, show=False):
        goal = np.array([0.02 - eps, GAP + eps, 0.02 - eps] + [assignment] * 4)
        mask = w.ravel() != 0
        f = w.copy()
        for i in range(steps):
            if not np.array_equal(ind, r.first(f, assignment=True)[0]):
                raise ValueError("assignment changed")
            y, G, lg = jac(r, f, ind)
            G = G.reshape(len(y), -1)[:, mask]
            GG = G @ G.T
            scale = 1 / np.sqrt(np.diag(GG))
            G *= scale[:, None]
            step = np.linalg.solve(G @ G.T, (goal - y) * scale) @ G
            f.ravel()[mask] += step
            if show:
                print(i, "norm", np.linalg.norm(step), "f", y, flush=True)
            if np.max(np.abs(y - goal)) < 2e-10:
                break
        return f


    ref = Ref(d, project())
    idx = ref.first(ref.w0, assignment=True)[0]
    estimate = project_w(ref, ref.w0, idx, eps=2e-7, assignment=5e-4)
    for label, w in [("Start", start), ("Refitted", estimate), ("Saved", fit)]:
        print(label, np.array2string(margins(ref, w, idx), precision=4))
    print("Maximum difference after replay", np.max(abs(estimate - fit)))
    assert np.max(abs(estimate - fit)) < 2e-8
    assert np.min(margins(ref, fit, idx)[:3]) > 1.99e-7
    d.update(W=fit[:, :-1], H2_I=fit[:, -1])
    with zipfile.ZipFile(DATA, "w") as archive_np:
        for key in ["U", "W", "H2_I", "H1_I", "Hsym_lower", "tree_edges", "angle_words"]:
            entry = zipfile.ZipInfo(key + ".npy")
            entry.create_system = 0
            with archive_np.open(entry, "w", force_zip64=True) as f:
                np.lib.format.write_array(
                    f, np.ascontiguousarray(d[key]) if d[key].ndim else d[key], allow_pickle=False
                )

    if sha(DATA) != TARGET:
        raise ValueError("Roman M chemistry hash mismatch")
    return dict(max_fit_difference=float(np.max(abs(estimate-fit))), output=TARGET)
