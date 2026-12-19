"""Portable regression checks only. No organizer data or binaries required."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts import v231_control as control


class V231Tests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('node') and (control.ROOT/'.git').exists(),
                         'requires node and git checkout')
    def test_recorded_evidence(self):
        subprocess.run(['node','scripts/v231_audit.mjs'],check=True,cwd=control.ROOT)

    def test_guarded_seed(self):
        runner = object.__new__(control.PairedRunner)
        runner.help = {'dqi':'--num-shots --seed'}
        self.assertEqual(runner.arguments('dqi',''),['--num-shots','102400'])
        self.assertEqual(runner.arguments('dqi','231083')[-2:],['--seed','231083'])
        with self.assertRaises(RuntimeError):
            runner.arguments('dqi','231084')
        runner.help['dqi'] = '--salt'
        with self.assertRaises(RuntimeError):
            runner.arguments('dqi','231083')

    def test_no_native_input_no_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root/'protected.zip'
            archive.write_bytes(b'untouched')
            with self.assertRaises(FileNotFoundError):
                control.run(root/'missing',archive,root/'audit')
            self.assertEqual(archive.read_bytes(),b'untouched')
            self.assertFalse((root/'audit').exists())
            self.assertFalse((root/'submission.zip').exists())
