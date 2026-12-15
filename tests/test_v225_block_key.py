import unittest
from itertools import combinations, product
from random import Random
from src.dqi.v225_block_key import (GF,school,pack,unpack,replay,
    compile_product_terms,decode_model,Screen,trim,apply_reference)


class BlockKeyTests(unittest.TestCase):
    def test_product_tensor(self):
        f=GF()
        for a,b,c in [(1,3,3),(2,2,3),(3,4,4),(4,5,8)]:
            terms=compile_product_terms(a,b,c)
            self.assertLessEqual(len(terms),42*min(a*b,a+b-1))
            # Every input basis pair, not just random polynomial samples.
            for i in range(12*a):
                for j in range(12*b):
                    k=(i//12)+(j//12)
                    expected=0 if k>=c else f.mul(1<<(i%12),1<<(j%12))<<(12*k)
                    dirty=0x9a7 & ((1<<(12*c))-1)
                    actual=replay(terms,1<<i,1<<j,dirty)
                    self.assertEqual(actual,dirty^expected)
                    self.assertEqual(replay(terms,1<<i,1<<j,actual),dirty)

    def test_small_decoders(self):
        f=GF(3,0xb)
        for w in (0,1,2):
            for positions in combinations(range(1,8),w):
                for values in product(range(1,8),repeat=w):
                    errors=dict(zip(positions,values))
                    decode_model(f,errors,2,1)

    def test_full_field(self):
        f=GF()
        rng=Random(225020)
        for w in (0,1,2,7,17,31,35):
            errors=dict(zip(rng.sample(range(1,4096),w),
                            [rng.randrange(1,4096) for _ in range(w)]))
            for cutoff in (2,4,8,70):
                decode_model(f,errors,35,cutoff)

    def test_half_gcd_against_sequential(self):
        f=GF(3,0xb)
        rng=Random(225021)
        for d in range(2,21):
            for _ in range(8):
                a=tuple(rng.randrange(8) for _ in range(d))+(rng.randrange(1,8),)
                b=trim([rng.randrange(8) for _ in range(d)])
                actual=Screen(f,2).half(a,b)
                expected=Screen(f,70).half(a,b)
                self.assertEqual(actual,expected)

    def test_block_counts(self):
        f=GF()
        rng=Random(225022)
        a=tuple(rng.randrange(4096) for _ in range(16))
        b=tuple(rng.randrange(4096) for _ in range(16))
        terms=compile_product_terms(16,16)
        self.assertLessEqual(len(terms),42*31)
        self.assertEqual(replay(terms,pack(a),pack(b)),
                         pack(school(f,a,b)))

    def test_window_dual_axes(self):
        from src.dqi.v225_block_key import compile_window
        f=GF()
        for a,b in [(1,4),(3,5),(5,2),(4,4)]:
            for lo in range(a+b-1):
                for size in range(1,a+b-lo):
                    terms=compile_window(a,b,lo,size)
                    for _ in range(2):
                        rng=Random(1234+a*b+size+lo+_)
                        x=[rng.randrange(4096) for _ in range(a)]
                        y=[rng.randrange(4096) for _ in range(b)]
                        z=pack([rng.randrange(4096) for _ in range(size)])
                        self.assertEqual(replay(terms,pack(x),pack(y),z),
                                         z^pack(school(f,x,y)[lo:lo+size]))
        self.assertEqual(len(compile_window(8,15,7,8)),15*42)
        self.assertEqual(len(compile_product_terms(8,15,2)),3*42)
        with self.assertRaises(ValueError): f.mul(1,-1)
        with self.assertRaises(ValueError): f.pow(1,-1)
