import hashlib,io,tempfile,unittest,zipfile
from pathlib import Path
from src.verification.discovery import recover

class Discovery(unittest.TestCase):
    def test_mixed_wrapped_and_renamed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            inputs=root/'input'
            inputs.mkdir()
            pins={n:hashlib.sha256(n.encode()).hexdigest() for n in ('dqi.kmb','dfthcsos/submission.npz')}
            (inputs/'renamed.kmb').write_bytes(b'dqi.kmb')
            with io.BytesIO() as buf:
                with zipfile.ZipFile(buf,'w') as z:
                    z.writestr('working/nested/submission.npz',b'dfthcsos/submission.npz')
                with zipfile.ZipFile(inputs/'outer.zip','w') as outer:
                    outer.writestr('saved/output.zip',buf.getvalue())
            report={}
            recover(inputs,root/'verified',pins,'unmatched',report)
            self.assertEqual(set(report['accepted']),set(pins))
            self.assertEqual(report['missing'],[])
            (inputs/'renamed.kmb').write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError,'dqi.kmb'):
                recover(inputs,root/'rejected',pins,'unmatched',{})
