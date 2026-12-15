import unittest
from itertools import product
from src.dqi.v225_checkpoint import check,GF,Basis
from src.dqi.v225_block_key import trim
from src.dqi.v225_row import SingleRow

class Checkpoint(unittest.TestCase):
    def test_all_gf4_series(self):
        f=GF(2,7)
        for n in range(1,6):
            for series in product(range(4),repeat=n):
                F=(trim(series),(1,))
                M,w=Basis(f,2,False).solve(F,n)
                check(f,M,n)
                single=SingleRow(f,2,False)
                self.assertEqual(single.row(F,n), (M[int(w[1]<w[0])],w))
