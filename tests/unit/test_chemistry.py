import unittest
import numpy as np
from src.chemistry.reflect import improve

class Gauge(unittest.TestCase):
    def test_gram_and_determinism(self):
        rng=np.random.default_rng(217)
        a=rng.normal(size=(2,7,5))
        w,h,stats=improve(a[:,:-1],a[:,-1],2)
        b=np.concatenate((w,h[:,None]),axis=1)
        np.testing.assert_allclose(b@b.swapaxes(1,2),a@a.swapaxes(1,2),atol=1e-12)
        self.assertLess(stats['after'],stats['before'])
        self.assertEqual(stats,improve(a[:,:-1],a[:,-1],2)[2])
