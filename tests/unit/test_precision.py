from fractions import Fraction
import unittest
from src.optimization.precision_schedule import bound
class Precision(unittest.TestCase):
    def test_conservative_schedules(self):
        self.assertLess(bound((10,16,24)),Fraction(2,10**6))
        self.assertLess(bound((24,24,24)),bound((10,16,24)))
