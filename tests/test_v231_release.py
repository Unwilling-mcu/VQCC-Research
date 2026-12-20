"""Fail closed on cost, archive or native input errors."""
import json
import tempfile
import unittest
import zlib
from pathlib import Path

from scripts import v231_release as v
from scripts.v231_bundle import bundle


class ReleaseTest(unittest.TestCase):
    def test_unchanged_dqi_and_both_gains_required(self):
        p = dict(before=dict.fromkeys(v.TASKS,2),after=dict(invsqrt=1,dqi=2,dfthcsos=1))
        v.compare(p)
        self.assertGreater(p['local']['after'],p['local']['before'])
        for k,n in [('dqi',1),('invsqrt',2),('dfthcsos',3),('invsqrt',float('nan'))]:
            with self.assertRaises(ValueError):
                v.compare(dict(p,after={**p['after'],k:n}))

    def test_no_stale_publication(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root/'submission.zip'
            output.write_bytes(b'old')
            with self.assertRaises(FileNotFoundError):
                v.run(root/'missing',root/'input',root)
            self.assertFalse(output.exists())
            self.assertEqual(next(root.glob('v231-*/previous-portfolio.zip')).read_bytes(),b'old')

    def test_portable_sources(self):
        data = bundle()
        self.assertLess(len(data)*4/3,950000)
        files = json.loads(zlib.decompress(data))
        for name,text in files.items():
            self.assertFalse(Path(name).is_absolute() or '..' in Path(name).parts)
            if name.endswith('.py'):
                compile(text,name,'exec')
        self.assertIn('Syed Asad Ali',files['research/public_frontier/v231/NOTICE'])

    def test_notebook_offline_unpack_and_input_guard(self):
        import subprocess
        binary = (v.ROOT/'notebooks/V231_Submission_First.ipynb').read_bytes()
        self.assertLess(len(binary),1000000)
        code = ''.join(json.loads(binary)['cells'][1]['source'])
        with tempfile.TemporaryDirectory() as tmp:
            code = code.replace('/kaggle/working',tmp).replace('/kaggle/input',tmp+'/missing')
            with self.assertRaises(subprocess.CalledProcessError):
                exec(code,{})
            root = next(Path(tmp).glob('v231-source-*'))
            for name,text in json.loads(zlib.decompress(bundle())).items():
                self.assertEqual((root/name).read_text(),text)
            self.assertFalse((Path(tmp)/'submission.zip').exists())
