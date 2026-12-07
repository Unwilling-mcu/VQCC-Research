"""Execute the source capsule in a clean directory and check local source identities."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts.v218_notebook import ROOT, NAME, MODULES


class StandaloneDecoder(unittest.TestCase):
    def test_offline_unpack_and_import(self):
        import subprocess
        import sys
        notebook = ROOT / 'notebooks' / NAME
        self.assertLess(notebook.stat().st_size, 1_000_000)
        cells = json.loads(notebook.read_text())['cells']
        namespace = {}
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            for cell in cells:
                if cell['cell_type'] != 'code':
                    continue
                exec(''.join(cell['source']), namespace)
                if 'encoded' not in namespace and 'launch' not in namespace:
                    namespace.update(project=project, official=project / 'absent', mount=ROOT/'research/public_frontier/v218')
            manifest = ROOT / 'research/public_frontier/v218/source-manifest.json'
            self.assertEqual(namespace['source_hashes'], json.loads(manifest.read_text()))
            for name in MODULES:
                self.assertEqual((project / name).read_bytes(), (ROOT / name).read_bytes())
            subprocess.run([sys.executable, '-c', 'from src.dqi import v218_campaign, v218_trace'],
                           cwd=project, check=True)
            namespace['scratch'].cleanup()
