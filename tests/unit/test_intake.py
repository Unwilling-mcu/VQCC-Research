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
