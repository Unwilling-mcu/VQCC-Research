import unittest
from itertools import combinations
from random import Random
from functools import reduce
from operator import xor

from src.chemistry.v229_global import graph, relations, lifts, quotient, joint
from src.chemistry.v228_exact_loader import header


class GlobalProof(unittest.TestCase):
    def test_relation_enumeration(self):
        rng = Random(229)
        d = dict(zip(rng.sample(range(60),18),rng.sample(range(1,64),18)))
        actual = list(relations(d))
        expected = [g for n in (3,4,5) for g in combinations(sorted(d),n)
                    if reduce(xor,(d[i] for i in g))==0]
        self.assertEqual(sorted(actual),sorted(expected))

    def test_kernel_detects_alias_and_offsets(self):
        x = [sum(((i>>j)&1)<<i for i in range(64)) for j in range(6)]
        def compute(a, outside):
            products = [a[i]&a[i+1] for i in range(0,6,2)]
            return lifts((0,1,2), quotient([1<<i for i in range(47)]
                + [p<<47 for p in products+outside], [v<<47 for v in a]))
        self.assertEqual(compute(x,[]),[])
        self.assertEqual(len(compute(x,[x[0]&x[3]])),1)
        self.assertTrue(compute(x[:4]+[x[0],x[5]],[]))

    def test_nested_cache(self):
        # Three disjoint terminal pairs have directions A, B and A+B.
        # q46 also feeds an external AND. Remove it jointly.
        body = ['CCX q0 q1 q46','CCX q46 q2 q12','CX q8 q46','CCX q46 q3 q11',
                'CCX q4 q5 q13','CX q13 q11','CCX q6 q7 q13','CX q13 q11']
        # q11 receives the first and last, q13 the second and last.
        v,a,d,_,p = graph('\n'.join(header()+body),1)
        missing, proof = joint((2,3,4),0,a,p,d,quotient(v,a+v[47:]))
        self.assertGreater(missing,0)
        self.assertEqual(proof,'nested_floor')
        body.remove('CX q8 q46')
        v,a,d,_,p = graph('\n'.join(header()+body),1)
        self.assertEqual(joint((2,3,4),0,a,p,d,quotient(v,a+v[47:]))[1],
                         'nested_open')
