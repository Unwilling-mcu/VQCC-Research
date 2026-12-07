import unittest
from itertools import product
from src.dqi.v218_arithmetic import accumulate

class Recorder:
    def __init__(self):
        self.gates=[]
    def cx(self,a,b):
        self.gates.append((a,b))
    def ccx(self,a,b,c):
        self.gates.append((a,b,c))
    def apply(self,x):
        for *controls,target in self.gates:
            if all((x>>q)&1 for q in controls):
                x^=1<<target
        return x

class BilinearFrames(unittest.TestCase):
    def test_full_dirty_target_product(self):
        from src.arithmetic.v213 import mul
        # GF(4) Karatsuba over z²+z+1.
        terms=[(1,1,3),(2,2,1),(3,3,2)]
        b=Recorder()
        accumulate(b,[0,1],[2,3],[4,5],terms)
        for x,y,z in product(range(4),repeat=3):
            self.assertEqual(b.apply(x|(y<<2)|(z<<4)),x|(y<<2)|((z^mul(x,y,2,7))<<4))

    def test_cross_term_reuse(self):
        terms=[(7,3,5),(5,7,3),(3,5,7)]
        b=Recorder()
        accumulate(b,range(3),range(3,6),range(6,9),terms)
        for state in range(512):
            result=state
            for a,c,out in terms:
                if (a&state).bit_count()%2 and (c&(state>>3)).bit_count()%2:
                    result^=out<<6
            self.assertEqual(b.apply(state),result)
        with self.assertRaises(ValueError):
            accumulate(b,[0],[0],[1],[(1,1,1)])

class PairedGain(unittest.TestCase):
    def test_both_samples_and_resource_cost_must_improve(self):
        from src.dqi.v218_campaign import improved
        def result(cost, width, mean_t):
            return dict(score=cost, num_qubits=width, toffoli_count=mean_t)
        parent = result(1000, 10, 10)
        gain = result(990, 10, 9)
        self.assertTrue(improved(parent, gain, parent, gain))
        self.assertFalse(improved(parent, gain, parent, parent))
        self.assertFalse(improved(parent, gain, parent, result(990, 11, 9)))
        self.assertFalse(improved(parent, result(999.99, 9, 9), parent, gain))
