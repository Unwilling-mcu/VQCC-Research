import itertools
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import unittest


def simulate(lines, value):
    phase = 0
    for line in lines.splitlines():
        op, *args = line.split()
        regs = [int(a[1:]) for a in args]
        bits = [(value >> q) & 1 for q in regs]
        if op in ('X', 'CX', 'CCX'):
            if all(bits[:-1]):
                value ^= 1 << regs[-1]
        elif op == 'SWAP':
            if bits[0] != bits[1]:
                value ^= (1 << regs[0]) | (1 << regs[1])
        elif op in ('Z','CZ','CCZ'):
            phase ^= all(bits)
        else:
            raise ValueError(op)
    return value, phase


@unittest.skipUnless(shutil.which('g++'), 'C++17 compiler required')
class FullDecoderPass(unittest.TestCase):
    def test_dirty_wires_and_phase(self):
        root = Path(__file__).resolve().parents[2]
        rng = random.Random(219008)
        def instruction():
            op = rng.choice(['X','CX','CCX','CCX','CCX','CCZ','SWAP','Z','CZ'])
            arity = {'CCZ':3,'CCX':3,'SWAP':2,'CX':2,'CZ':2}.get(op,1)
            return op+' '+' '.join('q'+str(i) for i in rng.sample(range(5),arity))
        cases = ['CCX q0 q1 q2\nCX q3 q0\nX q4\nCX q3 q0\nCCX q1 q0 q4',
                 'CCX q0 q1 q2\nZ q3\nCCX q0 q1 q2',
                 'CCX q0 q1 q2\nZ q2\nCCX q0 q1 q2']
        cases.extend('\n'.join(instruction() for _ in range(64)) for _ in range(32))
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            exe = d/'cse'
            subprocess.run(['g++','-O2','-std=c++17',str(root/'src/dqi/v219_cse.cpp'),'-o',str(exe)],check=True)
            for n, source in enumerate(cases):
                (d/'in').write_text(source+'\n')
                subprocess.run([str(exe),str(d/'in'),str(d/'out')],check=True,capture_output=True)
                new = (d/'out').read_text()
                if n == 0:
                    self.assertEqual(new.count('CCX'), 1)
                if n == 1:
                    self.assertEqual(new.count('CCX'), 0)
                if n == 2:
                    self.assertEqual(new.count('CCX'), 2)
                for value in range(32):
                    self.assertEqual(simulate(source, value),simulate(new,value))
