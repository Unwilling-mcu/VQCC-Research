import json
from pathlib import Path
import unittest

from src.dqi.v222 import Decoder


class GF8:
    order=7
    antilog=type('Table',(),{'tolist':lambda self:[1,2,4,3,6,7,5]})()
    log=type('Table',(),{'tolist':lambda self:[0,0,1,3,2,6,4,5]})()


class MathematicalDecoder(unittest.TestCase):
    def test_degree_drop_and_restore(self):
        for normalized in (False,True):
            model=Decoder(GF8(),normalized)
            for x in range(1,8):
                for y in range(1,8):
                    values={0:x,1:y}
                    syndrome=[x^model.mul(y,model.exp[k]) for k in range(1,5)]
                    phase,out,restored=model.decode(syndrome,[1,2,0,0,0,0,0])
                    self.assertEqual(out,values)
                    self.assertEqual(restored,syndrome)
                    self.assertEqual(phase,bool(x&1)^bool(y&2))

    def test_capsule(self):
        path=Path('notebooks/V222_Mathematical_Breakthrough.ipynb')
        self.assertLess(path.stat().st_size,1000000)
        ns={}
        code=''.join(json.loads(path.read_text())['cells'][1]['source'])
        exec(code.replace('/kaggle/','/no-mounted-kaggle-v222/'),ns)
        try:
            for file,source in ns['sources'].items():
                self.assertEqual(Path(file).read_text(),source)
        finally:
            ns['scratch'].cleanup()
