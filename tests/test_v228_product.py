import unittest
from src.chemistry.v228_product_space import screen,windows
from src.chemistry.v228_exact_loader import header


class ProductSpace(unittest.TestCase):
    def test_identifies_cross_term(self):
        x,y,z,w=[sum(1<<j for j in range(16) if j>>i&1) for i in range(4)]
        live=[65535,x,y,z,w]
        shared=screen(live,[(x,y),(x,z)],[3])
        self.assertEqual(shared['floor'],1)
        separate=screen(live,[(x,y),(w,z)],[3])
        self.assertEqual(separate['floor'],2)

    def test_replay(self):
        src='\n'.join(header()+['CCX q0 q1 q11','CCX q0 q2 q11'])
        gates=list(windows(src,[0]*8,[0,0,0,1,0,1,0,0]))
        self.assertEqual(len(gates),1)
        self.assertEqual(screen(*gates[0])['floor'],1)
