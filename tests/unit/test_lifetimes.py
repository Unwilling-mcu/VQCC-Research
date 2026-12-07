import unittest
from src.invsqrt.lifetimes import compact

class Lifetimes(unittest.TestCase):
    def test_proven_zero_reuse(self):
        text='APPEND_TO_REGISTER q0 r0\nREGISTER r0 "x"\nCX q0 q1\nZ q1\nCX q0 q1\nCX q0 q2\nZ q2\nCX q0 q2\n'
        new,width=compact(text)
        self.assertEqual(width,dict(original_qubits=3,candidate_qubits=2))
        self.assertEqual(new,text.replace('q2','q1'))

    def test_condition_is_conservative(self):
        text='APPEND_TO_REGISTER q0 r0\nCX q0 q1\nHMR q1 b0 if b1\nCX q0 q2\n'
        self.assertEqual(compact(text)[1]['candidate_qubits'],3)

    def test_reject_unknown_operations(self):
        with self.assertRaises(ValueError):
            compact('APPEND_TO_REGISTER q0 r0\nH q1')
