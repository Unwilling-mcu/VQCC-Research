import tempfile, unittest, zipfile
from pathlib import Path
from src.verification.intake import inspect_zip

class ArchiveTests(unittest.TestCase):
    def test_unsafe_paths(self):
        for name in ['../outside','a/../b','C:/drive','/abs','a\\b']:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'x'
                with zipfile.ZipFile(path,'w') as z:
                    z.writestr(name,'data')
                with self.assertRaises(ValueError):
                    inspect_zip(path)

    def test_manifest_and_collisions(self):
        cases=[
            [('a','1'),('A','2')],
            [('a','1'),('a/file','x')],
            [('a/file','x'),('a','1')],
            [('a','1'),('MANIFEST.sha256','deadbeef  a')],
        ]
        for entries in cases:
            with self.subTest(entries=entries), tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'data.zip'
                with zipfile.ZipFile(path,'w') as z:
                    for name,data in entries:
                        z.writestr(name,data)
                with self.assertRaises(ValueError):
                    inspect_zip(path)
