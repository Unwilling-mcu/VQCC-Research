import unittest
from random import Random
from src.chemistry.v228_exact_loader import (
    header,replay_loader,optimal_separated_basis,SIZE
)


def circuit(*lines):
    return "\n".join(header()+list(lines))+"\n"


class ExactLoaderTests(unittest.TestCase):
    def test_shared_live_product(self):
        s=circuit("CCX q0 q1 q46","CCX q0 q1 q11",
                  "HMR q46 b0","CZ q0 q1 if b0")
        a=replay_loader(s,optimize=True)
        self.assertEqual((a["ccx_before"],a["ccx_after"]),(2,1))
        self.assertEqual(a["table"],tuple(int(x&3==3) for x in range(SIZE)))
        self.assertIn("CX q46 q11",a["source"])
        self.assertIn("CZ q0 q1 if b0",a["source"])

    def test_affine_controls_and_dirty_words(self):
        s=circuit("X q0","CCX q0 q1 q46","CX q46 q12",
                  "CX q12 q11","CCX q0 q1 q11","CX q12 q11",
                  "HMR q46 b0","CZ q0 q1 if b0","X q0")
        a=replay_loader(s,optimize=True)
        self.assertEqual(a["ccx_after"],1)

    def test_reject_nonlinear_dirty(self):
        with self.assertRaises(ValueError):
            replay_loader(circuit("CCX q11 q0 q12"),True)

    def test_reject_dirty_measure(self):
        with self.assertRaises(ValueError):
            replay_loader(circuit("HMR q11 b0"),True)

    def test_basis_on_known_structure(self):
        # All three low functions share one high function and direction.
        tab=tuple(17 if (x>>3&1) and (x&7) else 0 for x in range(SIZE))
        a=optimal_separated_basis(tab,(0,1,2))
        self.assertEqual(a["slice_rank_sum"],1)
        self.assertEqual(a["standard_slice_rank_sum"],7)
        self.assertTrue(a["exact_all_addresses"])

    def test_random_tables(self):
        rng=Random(228019)
        tab=tuple(rng.getrandbits(35) for _ in range(SIZE))
        for low in ((0,1),(0,1,2),(2,5,8)):
            a=optimal_separated_basis(tab,low)
            self.assertLessEqual(a["slice_rank_sum"],a["standard_slice_rank_sum"])
            self.assertTrue(a["exact_all_addresses"])
