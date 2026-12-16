import unittest
from random import Random

from src.chemistry.v229_quadratic_cut import (
    Span, quadratic, qxor, zero, factor, value, factor_value,
    screen,
)


class V229QuadraticCut(unittest.TestCase):
    def test_triangle_is_one_product(self):
        # ab+ac+bc == (a+b)(a+c)+a on the Boolean cube.
        ps=[quadratic(1<<i,1<<j) for i,j in ((1,2),(1,3),(2,3))]
        q=zero()
        for p in ps:
            q=qxor(q,p)
        f=factor(q)
        self.assertEqual(len(f[2]),1)
        for x in range(8):
            self.assertEqual(value(q,x),factor_value(f,x))

    def test_full_3gate_window(self):
        # entry includes 128 legal wires plus a full 8-row truth-table one.
        full=255
        x=[sum(((a>>i)&1)<<a for a in range(8)) for i in range(3)]
        entry=x+[0]*125+[full]
        ops=[(x[0],x[1]),(x[0],x[2]),(x[1],x[2])]
        outputs=[7]+[0]*127
        r=screen(entry,ops,outputs)
        self.assertEqual(r["status"],"mathematical_candidate")
        self.assertEqual(r["theoretical_saving"],2)
        self.assertEqual(r["separated_basis_upper_bound"],1)

    def test_three_distinct_outputs_not_free(self):
        full=255
        x=[sum(((a>>i)&1)<<a for a in range(8)) for i in range(3)]
        entry=x+[0]*125+[full]
        ops=[(x[0],x[1]),(x[0],x[2]),(x[1],x[2])]
        outputs=[1,2,4]+[0]*125
        r=screen(entry,ops,outputs)
        self.assertEqual(r["status"],"no_separated_basis_gain")
        self.assertEqual(r["separated_basis_upper_bound"],3)

    def test_random_quadratics(self):
        rng=Random(229015)
        for n in range(1,9):
            for _ in range(40):
                q=zero()
                for _ in range(10):
                    u=rng.randrange(1<<(n+1))
                    v=rng.randrange(1<<(n+1))
                    q=qxor(q,quadratic(u,v))
                f=factor(q)
                for x in range(1<<min(n,6)):
                    self.assertEqual(value(q,x),factor_value(f,x))

    def test_affine_constant(self):
        p=quadratic((1<<0)|(1<<1),(1<<0)|(1<<2))
        f=factor(p)
        for x in range(4):
            self.assertEqual(value(p,x),factor_value(f,x))
        self.assertEqual(len(f[2]),1)

    def test_missing_coordinates_rejected(self):
        s=Span()
        s.add(0b011)
        with self.assertRaises(ValueError):
            s.exact(0b101)
