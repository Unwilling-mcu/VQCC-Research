import unittest
from src.chemistry.v228_exact_loader import header,replay_anf,ONES


def program(*ops):
    return '\n'.join(header()+list(ops))+'\n'


class Symbolic(unittest.TestCase):
    def test_measurement_reuse(self):
        prefix=('CCX q11 q12 q46','CCX q11 q12 q13','HMR q46 b0')
        suffix=('CCX q11 q12 q46','HMR q46 b0','CZ q11 q12 if b0')
        good=replay_anf(program(*prefix,'CZ q11 q12 if b0',*suffix),optimize=True)
        self.assertEqual(good['words'][2],{4:ONES,3:ONES})
        self.assertEqual(good['phases'],[{},{},{}])
        self.assertEqual(good['after'],2)
        bad=replay_anf(program(*prefix,*suffix,'CZ q11 q12 if b0'))
        self.assertEqual(bad['phases'],[{}, {3:ONES},{3:ONES}])

    def test_two_way_contract(self):
        # Bit zero of each incoming word controls an update of bit one.
        src=program('CCX q11 q0 q12')
        replay_anf(src,inputs=([0,1],[0,3]))
        with self.assertRaises(ValueError):
            replay_anf(program('CCX q11 q0 q12','Z q12'),inputs=([0,1],[0,3]))
        with self.assertRaises(ValueError):
            replay_anf(program('X q0 if b0'))

    def test_feedback_spacing(self):
        src=program('CCX q0 q1 q46','HMR q46 b0','CZ q0 q1\tif\tb0')
        self.assertFalse(any(replay_anf(src)['phases']))
