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

    def test_independent_polar_image(self):
        # Evaluate every 4-variable Boolean quadratic, derive polar image
        # cardinality by finite differences without elimination.
        for mask in range(1024):
            edges = [(i,j) for i in range(4) for j in range(i+1,4)]
            q = (1, mask >> 6, frozenset(e for j,e in enumerate(edges) if mask >> j & 1))
            truth = [1 ^ ((x & (mask >> 6)).bit_count() % 2) ^
                     (sum((x >> a & 1)*(x >> b & 1) for a,b in q[2]) % 2)
                     for x in range(16)]
            images = {tuple(truth[x ^ y] ^ truth[x] ^ truth[y] ^ truth[0]
                            for y in [1,2,4,8]) for x in range(16)}
            f = factor(q)
            self.assertEqual(len(images), 4**len(f[2]))
            self.assertEqual(truth, [factor_value(f,x) for x in range(16)])

    def test_witness_replays_all_physical_rows(self):
        from functools import reduce
        from operator import xor
        a,b,c,d = (0xaaaa,0xcccc,0xf0f0,0xff00)
        entry = [0]*128+[65535]
        entry[3:6] = [65535,a,a^65535]
        entry[72:75] = [b,c,d]
        ops = [(a^65535,b),(a,c),(c,b),(d,a^b),(a,a),(65535,65535)]
        rows = list(range(64))*2
        r = screen(entry,ops,rows)
        def read(v,m):
            return reduce(xor,(x for i,x in enumerate(v) if m>>i & 1),0)
        terms = [read(entry,u)&read(entry,v) for u,v in r['products']]
        self.assertEqual([read([x&y for x,y in ops],m) for m in rows],
                         [read(entry,m)^read(terms,t) for m,t in r['output_corrections']])
        flat = screen(entry,ops,[48]*128)
        self.assertEqual(flat['separated_basis_upper_bound'],0)
        self.assertEqual(read(entry,flat['output_corrections'][0][0]),a^65535)
        with self.assertRaises(ValueError):
            screen(entry[:-1]+[0],ops,rows)
        with self.assertRaises(ValueError):
            screen(entry,ops,[64]*128)

    def test_dependency_and_phase_barriers(self):
        from src.chemistry.v228_product_space import windows
        from src.chemistry.v228_exact_loader import header
        text = '\n'.join(header()+['CCX q0 q1 q46','CCX q46 q2 q47',
            'Z q47','CCX q3 q4 q48','HMR q48 b0','CCX q5 q6 q49',
            'CZ q5 q6 if b0','CCX q7 q8 q50','HMR q50 b0'])
        self.assertEqual([len(o) for _,o,_ in windows(text,[0]*8,[0]*8)],[1]*5)
