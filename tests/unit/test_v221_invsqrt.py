"""Independent truth-table checks of complete nonlinear pebbling schedules."""
from itertools import product
import unittest
from src.invsqrt.v221 import compile_text, replace_wire


def interpret(program, inputs):
    bits = list(inputs) + [0] * 3
    phase = 0
    for line in program.splitlines():
        op, *args = line.split()
        q = [int(w[1:]) for w in args if w.startswith('q')]
        if op in ('X','CX','CCX'):
            bits[q[-1]] ^= all(bits[i] for i in q[:-1])
        elif op in ('Z','CZ','CCZ'):
            phase ^= all(bits[i] for i in q)
        elif op == 'SWAP':
            a,b=q
            bits[a],bits[b]=bits[b],bits[a]
    return bits,phase


class NonlinearPebbling(unittest.TestCase):
    def test_recompute_instead_of_storing_a_product(self):
        lines = [f'APPEND_TO_REGISTER q{i} r0' for i in range(3)]
        lines += ['REGISTER r0 "x"', 'CCX q0 q1 q3','Z q3',
                  'CCX q1 q2 q4','CCZ q0 q2 q4','CCX q1 q2 q4',
                  'Z q3','CCX q0 q1 q3']
        original='\n'.join(lines)
        compact,report=compile_text(original,4)
        self.assertTrue(report['generated'],report)
        self.assertNotIn('q4',compact)
        self.assertGreaterEqual(report['extra_static_ccx'],2)
        for x in product((0,1),repeat=3):
            self.assertEqual(interpret(original,x),interpret(compact,x))

    def test_inverse_polynomial_substitution(self):
        expr=frozenset({(1<<0)|(1<<1),1<<2})
        delta=frozenset({(1<<1)|(1<<3),1<<2})
        def evaluate(p,x):
            return sum((x&m)==m for m in p)%2
        translated=replace_wire(expr,0,delta)
        for x in range(16):
            self.assertEqual(evaluate(translated,x),evaluate(expr,x^evaluate(delta,x)))
