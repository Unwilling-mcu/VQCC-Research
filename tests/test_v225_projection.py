from itertools import combinations
import unittest
import numpy as np
from src.chemistry.v225_projection import symmetric_witness


class Witness(unittest.TestCase):
    def test_against_all_subsets(self):
        rng=np.random.default_rng(225246)
        for n in (4,7,9):
            d=rng.normal(size=(n,n))
            b=rng.normal(size=(n,n))
            b=(b+b.T)/2
            z=np.linalg.inv(d)
            z/=np.linalg.norm(z,axis=0)
            _,floors=symmetric_witness(z,z.T@b,0.)
            for count in range(1,n+1):
                for keep in combinations(range(n),n-count):
                    q=np.linalg.qr(d[list(keep)].T,mode='reduced')[0]
                    error=np.linalg.norm(b-q@(q.T@b@q)@q.T)
                    self.assertLessEqual(floors[count-1],error+1e-10)
