import unittest
from src.dqi.experiment import run
class FifthPower(unittest.TestCase):
    def test_cost_and_truth_table(self):
        results=run()['results']
        self.assertEqual((results['v213']['CCX'],results['v217']['CCX']),(33,27))
        self.assertLess(results['v217']['CX'],results['v213']['CX'])
