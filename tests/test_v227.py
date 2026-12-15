import random
import unittest
from itertools import product
from collections import Counter
from src.dqi.v227_frobenius import (F, power_plan, reciprocal_plan, emit_stage, run_plan,
    block_forward,block_inverse,GF,divide,school,charge)
from src.dqi.v226_stream import encode,invert


class Symbolic:
    """Each CCX gets a unique formal bit. Check both control forms and its entire fanout."""
    def __init__(self,n):
        self.n=n
        self.w=[1<<j for j in range(n)]
        self.pairs=[]

    def cx(self,a,b):
        assert a!=b
        self.w[b]^=self.w[a]

    def ccx(self,a,b,c):
        assert len({a,b,c})==3
        self.w[c]^=1<<(self.n+len(self.pairs))
        self.pairs.append((self.w[a],self.w[b]))


def audit(n,t):
    s=Symbolic(n)
    emit_stage(s,range(n),t)
    expected=[1<<i for i in range(n)]
    k=0
    for a,b,w in t:
        v=a
        if a!=b:
            assert s.pairs[k]==(a,b)
            v=1<<(n+k)
            k+=1
        while w:
            m=w&-w
            expected[m.bit_length()-1]^=v
            w^=m
    assert k==len(s.pairs)==charge(t) and expected==s.w


def plans(n):
    rng=random.Random(227+n)
    x=(1,)+tuple(rng.randrange(4096) for _ in range(n-1))
    z=list(x)
    invert(F,z,0,Counter())
    assert tuple(z)==divide(F,(1,),x,n)
    t=reciprocal_plan(n)
    assert run_plan(x,t)==tuple(z) and run_plan(z,t,True)==x
    stride=2
    while stride<n:
        y=[0]*n
        for j in range(0,n,stride):
            y[j]=F.pow(x[j//stride],stride)
        assert run_plan(x,power_plan(n,stride))==(school(F,x,y)+(0,)*n)[:n]
        stride*=stride
    for stage in t:
        audit(12*n,stage)
    return sum(map(charge,t))


class Validation(unittest.TestCase):
    def test_plans(self):
        for n in (1,2,3,8,16):
            plans(n)
        audit(5,[(3,5,24),(3,3,16),(2,6,8)])

    def test_contract(self):
        for n in (0,-1):
            with self.assertRaises(ValueError):
                reciprocal_plan(n)
        for reg,t in (([1,1,2],[(1,2,4)]), (range(3),[(1,2,2)]),
                      (range(3),[(0,1,2)]),(range(3),[(1,2,8)])):
            with self.assertRaises(ValueError):
                emit_stage(None,reg,t)
        with self.assertRaises(ValueError):
            block_inverse(F,(1,),(False,True))

    def test_blocks(self):
        f=GF(2,7)
        for s in product(range(4),repeat=4):
            for k in range(1,5):
                for sticky in (False,True):
                    x=list(s)
                    state=encode(f,x,k,sticky)
                    y,(flags,d,l)=block_forward(f,s,k,stick=sticky)
                    self.assertEqual(tuple(x),y)
                    self.assertEqual((list(flags),d,l),state[:3])
                    self.assertEqual(block_inverse(f,y,flags),s)

    def test_conjugation(self):
        from src.dqi.v227_suffix import chain
        f=GF(2,7)
        for s in product(range(4),repeat=5):
            for sticky in (False,True):
                for k in (2,4):
                    x=list(s)
                    flags,d,l,_=encode(f,x,stick=sticky)
                    self.assertEqual(chain(f,s,k,sticky)[0],(tuple(x),tuple(flags),d,l))
        for k in (2,4,8,16):
            for s in ((0,)*18,(3,0,1,7,9,8)*3):
                x=list(s)
                flags,d,l,_=encode(F,x,stick=True)
                self.assertEqual(chain(F,s,k,True,True)[0],(tuple(x),tuple(flags),d,l))

    def test_invalid_stride_and_foreign_plan(self):
        from src.dqi.v227_frobenius import rectangle
        with self.assertRaises(ValueError):
            rectangle(1,2,1,2,3,5,3)
        with self.assertRaises(ValueError):
            run_plan((1,0),reciprocal_plan(8))

    def test_matrix_inverse_and_zero_run(self):
        from src.dqi.v227_suffix import suffix
        from src.dqi.v227_frobenius import prefix_tape,block_matrix
        for head in ((0,)*16,(3,)+(0,)*15,(0,)*15+(5,)):
            tape,flags,_,_=prefix_tape(F,head)
            matrix=block_matrix(F,tape,flags,head)
            x=[105,10,2,63,197,0,0]
            initial=x.copy()
            r=suffix(F,x,matrix)
            self.assertEqual(r,len(head)-max(i for i,b in enumerate(flags) if b) if any(flags) else 0)
            self.assertEqual(tuple(x),block_forward(F,head+tuple(initial),16)[0][16:])
            suffix(F,x,matrix,True)
            self.assertEqual(x,initial)
