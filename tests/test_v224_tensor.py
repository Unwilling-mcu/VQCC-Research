import unittest
from random import Random
from src.dqi.v224_tensor import synthesize, table_of, bits


def mul(a,b,n,p):
    v=0
    while b:
        if b&1: v^=a
        b>>=1
        a<<=1
        if a&(1<<n): a^=p
    return v


def mod(a,b):
    while a and a.bit_length()>=b.bit_length():
        a ^= b << (a.bit_length()-b.bit_length())
    return a


def gcd(a,b):
    while b: a,b=b,mod(a,b)
    return a


def irreducible(n,p):
    x=2
    for i in range(1,n+1):
        x=mul(x,x,n,p)
        if i<=n//2 and gcd(x^2,p)!=1: return False
    return x==2


def poly(n):
    for p in range((1<<n)|3,(1<<(n+1)),2):
        if irreducible(n,p): return p
    raise AssertionError("no field polynomial")


def dense(n, left=None, right=None, output=lambda x:x):
    p=poly(n)
    left=left or [1<<i for i in range(n)]
    right=right or [1<<i for i in range(n)]
    return tuple((1<<i,1<<j,output(mul(a,b,n,p)))
                 for i,a in enumerate(left) for j,b in enumerate(right)
                 if a and b)


class V224Tensor(unittest.TestCase):
    def test_fields(self):
        for n,r in [(4,9),(6,15),(12,42),(24,99)]:
            with self.subTest(n=n):
                old=dense(n)
                new,a=synthesize(old,n,n,n)
                self.assertEqual(a["status"],"exact_reduction",a)
                self.assertEqual(len(new),r)
                self.assertEqual(table_of(old,n,n,n),table_of(new,n,n,n))
                self.assertEqual(synthesize(new,n,n,n)[0],new)

    def test_isotopy_and_redundant_image(self):
        n=24
        p=poly(n)
        l=[1<<((i+5)%n) for i in range(n)]
        r=[mul(19,1<<i,n,p) for i in range(n)]
        old=dense(n,l,r,lambda x:x|(mul(x,7,n,p)<<n))
        new,a=synthesize(old,24,24,48)
        self.assertEqual(a["status"],"exact_reduction",a)
        self.assertEqual(len(new),99)
        self.assertEqual(a["basis_pairs"],576)
        self.assertEqual(table_of(old,24,24,48),table_of(new,24,24,48))

    def test_input_radicals(self):
        n=6
        l=[1<<i for i in range(n)]*2
        r=[1<<i for i in range(n)]*2
        old=dense(n,l,r)
        new,a=synthesize(old,12,12,6)
        self.assertEqual(a["effective"],[6,6,6])
        self.assertEqual(len(new),15)
        self.assertEqual(table_of(old,12,12,6),table_of(new,12,12,6))

    def test_disjoint_nonfield(self):
        old=tuple((1<<i,1<<j,1<<(i*6+j)) for i in range(6) for j in range(6))
        self.assertEqual(synthesize(old,6,6,36)[0],old)

    def test_reject_singular_algebra(self):
        old=tuple((1<<i,1<<i,1<<i) for i in range(6))*3
        new,a=synthesize(old,6,6,6)
        self.assertEqual(new,old)
        self.assertEqual(a["status"],"rejected")

    def test_native_lists_and_small_field(self):
        rows = list(map(list,dense(3)))
        new, info = synthesize(rows,3,3,3)
        self.assertEqual(len(new),6)
        info['effective'][0] = -1
        self.assertEqual(synthesize(rows,3,3,3)[1]['effective'],[3]*3)
        with self.assertRaises(TypeError):
            synthesize([(1.2,1,1)],3,3,3)

    def test_nonfield_at_target(self):
        diagonal = [(1<<i,1<<i,1<<i) for i in range(3)]
        self.assertEqual(synthesize(diagonal,3,3,3)[1]['status'],'rejected')
