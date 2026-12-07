import unittest
from src.verification import official_runner_v164 as native

class OfficialContract(unittest.TestCase):
    def test_incomplete_workload(self):
        raw=dict(status='PASS',score=1,verified_shots=256,circuit_sha256='x',value_errors=0,phase_errors=0)
        with self.assertRaises(native.VerificationError):
            native.validate(raw,'dqi','x',0)

    def test_failed_process(self):
        raw=dict(status='PASS',score=10,verified_shots=102400,circuit_sha256='x',value_errors=1,phase_errors=1)
        with self.assertRaises(native.VerificationError):
            native.validate(raw,'dqi','x',1)
        self.assertEqual(native.validate(raw,'dqi','x',0),10)
