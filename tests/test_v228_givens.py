import unittest

import numpy as np

from src.chemistry.v228_givens import branches,canonical,possible


class GaugeTests(unittest.TestCase):
    def test_signs_and_dead_angles(self):
        tree=np.array([[0,1],[0,2],[1,3],[2,4]])
        rng=np.random.default_rng(228)
        a=rng.integers(128,size=(1024,4))
        a[:4,0]=[0,32,64,96]
        live,_,order=branches(a,tree)
        self.assertTrue(np.array_equal(live[:4,2],[False,True,False,True]))
        b=canonical(a,tree)
        b[~live]=0
        self.assertFalse(np.any(((b[:,1:]>>5)^(b[:,1:]>>6))&1))
        def expand(words,edges):
            u=np.zeros((len(words),5))
            u[:,0]=1
            for angle,(i,j) in zip(words.T,edges):
                x=u[:,i].copy()
                u[:,i]=x*np.cos(angle*np.pi/64)
                u[:,j]=x*np.sin(angle*np.pi/64)
            return u
        np.testing.assert_allclose(expand(a,tree),expand(b[:,order],tree[order]),rtol=0,atol=1e-14)
        masks=possible(a,live,False)
        self.assertTrue(np.all(masks&(np.uint64(1)<<(b%64).astype(np.uint64))))

    def test_xor_relaxation(self):
        a=np.array([[1,2,3,4,5,6,7,8,9,10]])
        live=np.ones_like(a,bool)
        live[0,0]=False
        masks=possible(a,live,True)
        self.assertEqual(int(masks[0,5]),(1<<64)-1)
        for x in [2,-2]:
            for y in [7,-7]:
                self.assertTrue(int(masks[0,6])>>(x^y)%64&1)
