from itertools import product
import unittest
from src.dqi.v226_stream import (GF,encode,restore,pull_row,streamed_pair,phase,solve,school,add,trim)
from src.dqi.v225_block_key import syndromes
from src.dqi.v225_projective import Basis


class Stream(unittest.TestCase):
    def test_arbitrary_series(self):
        f=GF(2,7)
        for n in range(1,6):
            for s in product(range(4),repeat=n):
                x=list(s)
                state=encode(f,x)
                self.assertEqual(pull_row(f,x,state),Basis(f,3,False).key(trim(s),n))
                self.assertEqual(restore(f,x,state),state[3])
                self.assertEqual(tuple(x),s)
                i=n//2
                u,v,x,st=streamed_pair(f,s,i)
                for row in (pull_row(f,x,st),pull_row(f,x,st,True)):
                    a,b=row
                    self.assertIn(add(school(f,a,s),b)[i:],(u,v))
                restore(f,x,st)
                self.assertEqual(tuple(x),s)

    def test_masks(self):
        f=GF(2,7)
        for e in product(range(4),repeat=3):
            s=syndromes(f,{i+1:v for i,v in enumerate(e) if v},6)
            x=list(s)+[0]*(6-len(s))
            state=encode(f,x)
            row=pull_row(f,x,state)
            for m in product(range(4),repeat=3):
                self.assertEqual(phase(f,row,[(f.inv(i+1),v) for i,v in enumerate(m)]),
                                 sum((v&w).bit_count() for v,w in zip(e,m))%2)
            restore(f,x,state)
            self.assertEqual(trim(x),s)

    def test_triangular(self):
        f=GF()
        for split in (False,True):
            a=(1,14,2999,18)
            x=[11,23,29,41,0,11,221]
            z=x.copy()
            solve(f,a,x,split,binary=True)
            self.assertEqual(school(f,a,x)[:len(z)],tuple(z))
            solve(f,a,x,split,True,True)
            self.assertEqual(x,z)
        with self.assertRaises(ValueError):
            solve(f,x,x)

    def test_delayed(self):
        from src.dqi.v226_batch import delayed
        from src.dqi.v226_stream import covector
        f=GF(2,7)
        for s in product(range(4),repeat=5):
            x=list(s)
            gen=delayed(f,x,3)
            prefix,z=next(gen)
            b=list(s)
            encode(f,b,3,True)
            self.assertEqual(prefix+z,b)
            tape,state=next(gen)
            a=list(s)
            st=encode(f,a,stick=True)
            self.assertEqual(a,tape)
            self.assertEqual(list(covector(f,tape,state)),[pull_row(f,a,st)])
            self.assertEqual(list(gen),[])
            self.assertEqual(tuple(x),s)
