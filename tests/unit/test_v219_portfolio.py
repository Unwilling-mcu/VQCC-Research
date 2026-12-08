import itertools
import json
import unittest

import numpy as np

from scripts.v219_notebook import ROOT, NAME, MODULES
from src.chemistry.v219 import parity_representation, resynthesize
from src.chemistry.v219_channels import project
from src.invsqrt.v219 import optimize
from src.invsqrt.v219_phase import fold
from src.verification.v219_campaign import dominates


def simulate(code, state, bit):
    phase=0
    m={}
    for line in code.splitlines():
        words=line.split()
        op=words[0]
        if op in ('APPEND_TO_REGISTER','REGISTER'):
            continue
        if 'if' in words and not m[words[-1]]:
            continue
        q=[int(w[1:]) for w in words if w.startswith('q')]
        if op in ('X','CX','CCX'):
            if all(state>>i&1 for i in q[:-1]):
                state ^= 1<<q[-1]
        elif op in ('Z','CZ','CCZ'):
            phase ^= int(all(state>>i&1 for i in q))
        elif op=='HMR':
            m[words[2]]=bit
            phase ^= bit*(state>>q[0]&1)
            state &= ~(1<<q[0])
        else:
            raise ValueError(op)
    return state,phase


class PortfolioCompiler(unittest.TestCase):
    def test_phase_kickback_and_affine_erasure(self):
        prefix='APPEND_TO_REGISTER q0 r0\nAPPEND_TO_REGISTER q1 r0\nREGISTER r0 "x"\n'
        for transform,body in [(fold,'CCX q0 q1 q2\nZ q2\nHMR q2 b0\nCZ q0 q1 if b0\n'),
                               (optimize,'CCX q0 q1 q2\nCX q0 q2\nCCX q0 q1 q2\n')]:
            s=prefix+body
            after,_=transform(s)
            self.assertLess(after.count('CCX'),s.count('CCX'))
            for state,bit in itertools.product(range(4),range(2)):
                self.assertEqual(simulate(s,state,bit),simulate(after,state,bit))

    def test_chemistry_metric(self):
        rng=np.random.default_rng(219)
        w=rng.normal(size=(3,8,5));h=rng.normal(size=(3,5));u=rng.normal(size=(3,8,4))
        y,i,_=project(w,h,u,2)
        np.testing.assert_allclose(w@(h-w.sum(axis=1))[:,:,None],y@(i-y.sum(axis=1))[:,:,None],atol=1e-12)

    def test_dirty_loader(self):
        s='APPEND_TO_REGISTER q0 r0\nAPPEND_TO_REGISTER q1 r0\nREGISTER r0 "selection"\nAPPEND_TO_REGISTER q2 r1\nREGISTER r1 "word_0"\nCCX q0 q1 q3\nCCX q0 q1 q2\n'
        after,report=resynthesize(s)
        self.assertEqual(report['substitutions'],1)
        for state in range(8):
            self.assertEqual(simulate(s,state,0),simulate(after,state,0))

    def test_gain_requires_paired_resources(self):
        def raw(cost,q,t):
            return dict(score=cost,num_qubits=q,toffoli_count=t)
        a=raw(10,2,3);b=raw(9,2,2)
        self.assertTrue(dominates('dqi',a,b,a,b))
        self.assertFalse(dominates('dqi',a,b,a,a))
        self.assertFalse(dominates('dqi',a,b,a,raw(9,3,2)))

    def test_notebook_unpacks_exact_modules(self):
        p=ROOT/'notebooks'/NAME
        self.assertLess(p.stat().st_size,1_000_000)
        ns={}
        for cell in json.loads(p.read_text())['cells']:
            if cell['cell_type']=='code':
                exec(''.join(cell['source']),ns)
        try:
            for name in MODULES:
                self.assertEqual((ns['project']/name).read_bytes(),(ROOT/name).read_bytes())
        finally:
            ns['scratch'].cleanup()
