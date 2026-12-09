import json
from pathlib import Path
import random
import subprocess
import tempfile
import unittest

from src.chemistry.v220_factor import synthesize
from src.invsqrt.v220_width import erase_affine,witness

ROOT=Path(__file__).resolve().parents[2]


class V220Tests(unittest.TestCase):
    def test_affine_erasure_and_restoration(self):
        a,b=0b1100,0b1010
        values=[a,b,15^a^b]
        gates=erase_affine(values,2,15)
        self.assertIsNotNone(gates)
        def apply(gates):
            for gate in gates:
                words=gate.split()
                values[2]^=15 if words[0]=='X' else values[int(words[1][1:])]
        apply(gates)
        self.assertEqual(values,[a,b,0])
        apply(reversed(gates))
        self.assertEqual(values,[a,b,15^a^b])
        self.assertIsNone(erase_affine([a,b,a&b],2,15))

    def test_quadratic_reconstruction(self):
        n=5
        rng=random.Random(221)
        for _ in range(32):
            products=[(rng.randrange(64),rng.randrange(64)) for _ in range(10)]
            rem,pairs=synthesize(products,n)
            for x in range(32,64):
                value=lambda m:(x&m).bit_count()%2
                f=lambda ps:sum(value(a)*value(b) for a,b in ps)%2
                self.assertEqual(f(products), value(rem)^f(pairs))

    def test_packed_notebook(self):
        nb=json.loads((ROOT/'notebooks/V220_Rank_Recovery_Compiler.ipynb').read_text())
        ns={}
        exec(''.join(nb['cells'][1]['source']),ns)
        for name,text in ns['sources'].items():
            self.assertEqual(text,(ROOT/name).read_text())
        self.assertLess((ROOT/'notebooks/V220_Rank_Recovery_Compiler.ipynb').stat().st_size,1000000)
        self.assertEqual(witness((ROOT/'research/public_frontier/v219_invsqrt/invsqrt.kmx').read_text())['affine_rank'],36)

    def test_stage_fusion(self):
        def execute(rows,x):
            for row in rows.splitlines():
                op,*q=row.split()
                ids=[int(i[1:]) for i in q]
                if all(x>>i&1 for i in ids[:-1]):
                    x ^= 1<<ids[-1]
            return x
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            subprocess.run(['g++','-std=c++17',ROOT/'src/dqi/v220_fuse.cpp','-o',p/'fuse'],check=True)
            for assembly in ['CCX q0 q1 q3\nCX q4 q5\nCCX q0 q2 q3\n',
                             'CCX q0 q1 q3\nCX q3 q5\nCCX q0 q2 q3\n']:
                (p/'input').write_text(assembly)
                stats=json.loads(subprocess.check_output([p/'fuse',p/'input',p/'output']))
                self.assertEqual(stats['saved_static_ccx'],int('q4 q5' in assembly))
                for x in range(64):
                    self.assertEqual(execute(assembly,x),execute((p/'output').read_text(),x))
