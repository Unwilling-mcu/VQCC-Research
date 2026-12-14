import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src.verification.publication import submission_run
from src.chemistry.v221_qrom import coefficients, factors, indices
from src.invsqrt.v221_digits import phase_word
import math


class CampaignChecks(unittest.TestCase):
    def test_rejected_publication_removes_stale_root(self):
        with tempfile.TemporaryDirectory() as tmp, patch('builtins.print') as emit:
            path=Path(tmp)/'submission.zip'
            path.write_bytes(b'stale')
            with submission_run(tmp) as run:
                self.assertFalse(path.exists())
                self.assertEqual((run.logs/'previous-portfolio.zip').read_bytes(),b'stale')
            emit.assert_not_called()
            self.assertFalse(path.exists())

    def test_invalid_root_does_not_signal_readiness(self):
        with tempfile.TemporaryDirectory() as tmp, patch('builtins.print') as emit:
            with self.assertRaises(ValueError):
                with submission_run(tmp) as run:
                    path=run.logs/'staged'
                    path.write_bytes(b'bad')
                    run.result=(path,'bad',{})
            self.assertFalse((Path(tmp)/'submission.zip').exists())
            emit.assert_not_called()

    def test_factorized_lookup(self):
        table=[0,5,7,2,1,0,5,6]
        coeff=coefficients(table)
        for x,expected in enumerate(table):
            value=coeff[0]
            for mask,direction in factors(coeff[1:]):
                if sum((x&m)==m for m in indices(mask))%2:
                    value ^= direction
            self.assertEqual(value,expected)

    def test_phase_digits(self):
        for x in range(1,4097):
            self.assertEqual(phase_word(x),math.isqrt((1<<70)//x)%(1<<35))

    def test_notebook_embedded_sources(self):
        path=Path('notebooks/V221_Algorithmic_Breakthrough.ipynb')
        self.assertLess(path.stat().st_size,1000000)
        ns={}
        for cell in json.loads(path.read_text())['cells'][1:3]:
            exec(''.join(cell['source']),ns)
        try:
            for name,text in ns['sources'].items():
                self.assertEqual(Path(name).read_text(),text)
        finally:
            ns['scratch'].cleanup()
