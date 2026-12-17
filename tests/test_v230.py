import unittest
from itertools import combinations
from importlib.util import find_spec

import numpy as np

from src.chemistry.v228_exact_loader import header
from src.chemistry.v230_ssa import Loader
from src.chemistry.v230_joint import compressed, deficit, mix, smt_rank
from src.chemistry.v230_spectral import balanced, invert, span_floor


class Instruments(unittest.TestCase):
    def test_branch_rebinding_and_liveness(self):
        text = '\n'.join(header()+[
            'CCX q0 q11 q46','CX q46 q47','CCX q47 q1 q48',
            'HMR q48 b0','CZ q47 q1 if b0','CX q46 q47',
            'HMR q46 b0','CZ q0 q11 if b0'])
        s = Loader(text)
        self.assertEqual(s.fanout,[{1},set()])
        self.assertEqual(s.last[s.events[0].dest],6)
        self.assertEqual([s.events[i].outcome for i in (3,4,6,7)],[1,1,2,2])
        self.assertEqual(s.phase,[{}, {}, {}])
        s.audit(text,[0]*8,[0]*8,111)
        bad = Loader(text.replace('CZ q47 q1 if b0','Z q1 if b0'))
        self.assertTrue(bad.phase[1])
        self.assertFalse(bad.phase[2])
        self.assertEqual(bad.outputs,s.outputs)

    def test_reject_unknown(self):
        for gate in ['CZ q0 q1 if b8','R q6','CX q7 q7','CCX q1 q2 q128']:
            with self.assertRaises(ValueError):
                Loader('\n'.join(header()+[gate]))

    def test_cache_families(self):
        for n in (2,3,4):
            candidates = list(compressed([1<<i for i in range(n)],[(3,5)]*n))
            self.assertEqual(len(candidates),2**n-1+4*len(list(combinations(range(n),2))))
            subspaces = {tuple(sorted(mix(row,i) for i in range(1<<(n-1))))
                         for kind,row in candidates if kind=='linear'}
            self.assertEqual(len(subspaces),2**n-1)
            self.assertTrue(all(len(set(s))==1<<(n-1) for s in subspaces))

    @unittest.skipUnless(find_spec('z3'),'optional Z3 backend')
    def test_smt_vs_enumeration(self):
        rng = np.random.default_rng(230)
        for _ in range(20):
            free = [int(x) for x in rng.integers(0,256,4)]
            rows = [int(x) for x in rng.integers(0,256,4)]
            span = {mix(free,i) for i in range(16)}
            dep = any(mix(rows,i) in span for i in range(1,16))
            self.assertEqual(smt_rank(free,rows)[0]=='dependent',dep)
            self.assertEqual(deficit(free,rows)<4,dep)


class Spectral(unittest.TestCase):
    def test_inverse(self):
        for n in (3,8,76):
            edges = balanced(n)
            x = np.random.default_rng(n).normal(size=(12,n))
            x /= np.linalg.norm(x,axis=1)[:,None]
            angles = invert(x,edges)
            y = np.zeros_like(x)
            y[:,0] = 1
            for t,(a,b) in zip(angles.T,edges):
                self.assertTrue(np.all(y[:,b]==0))
                y[:,b] = y[:,a]*np.sin(np.pi*t)
                y[:,a] *= np.cos(np.pi*t)
            np.testing.assert_allclose(y,x,atol=1e-14)

    def test_projection_vs_explicit_least_squares(self):
        rng = np.random.default_rng(230)
        i,j = np.tril_indices(4)
        scale = np.sqrt(1.+(i!=j))
        u = rng.normal(size=(4,4))
        T = rng.normal(size=(10,10))
        D = u[:,i]*u[:,j]*scale
        A = np.kron(D.T,D.T)
        fit = np.linalg.lstsq(A,T.ravel(),rcond=None)[0]
        self.assertAlmostEqual(span_floor(T,u,i,j,scale)['residual'],
                               np.linalg.norm(A@fit-T.ravel()))
