import unittest
from random import Random
from src.chemistry.v228_basis import quick, anf, prices, emit
from src.chemistry.v228_exact_loader import optimal_separated_basis, replay_anf


class Tiled(unittest.TestCase):
    def test_rank_transpose_and_legal_extension(self):
        rng=Random(2282)
        t=[rng.getrandbits(35) for _ in range(2048)]
        t2=anf(anf(t)[:1219]+[0]*829)
        self.assertEqual(t2[:1219],t[:1219])
        for low in [(6,), (3,8), (0,2,9)]:
            self.assertEqual(quick(t2,low),optimal_separated_basis(t2,low)['slice_rank_sum'])

    def test_all_dirty_emission(self):
        t=[(int((i&3)==3)*71) ^ ((i>>3)&7)*17 ^ (int((i&65)==65)*621) for i in range(2048)]
        s=optimal_separated_basis(t,[0,1,2])
        p=prices(s)
        src=emit(s)
        r=replay_anf(src,inputs=([0]*len(t),t))
        self.assertEqual(r['before'],p['charged'])
        self.assertFalse(any(replay_anf(src)['phases']))
        self.assertLessEqual(p['peak'],128)
