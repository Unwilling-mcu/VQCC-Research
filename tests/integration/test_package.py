import hashlib,json,tempfile,unittest,zipfile
from pathlib import Path
from src.verification.package import package,MEMBERS,TASKS

class Packaging(unittest.TestCase):
    def test_exact_verified_bytes_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'dfthcsos').mkdir()
            for name in MEMBERS:
                (root/name).write_bytes(name.encode())
            proof=dict(baseline_members=json.loads(Path('baseline/members.json').read_text()),
                       members={n:hashlib.sha256(n.encode()).hexdigest() for n in MEMBERS},
                       full_official_pass=True,material_gain_reviewed=True,
                       before=dict.fromkeys(TASKS,2),after=dict.fromkeys(TASKS,1))
            receipt=root/'review'
            receipt.write_text(json.dumps(proof))
            output=root/'test.zip'
            package(root,receipt,output)
            with zipfile.ZipFile(output) as z:
                self.assertEqual(set(z.namelist()),MEMBERS)
            (root/'dqi.kmb').write_bytes(b'stale')
            with self.assertRaises(ValueError):
                package(root,receipt,root/'changed.zip')
            self.assertFalse((root/'changed.zip').exists())
