"""Exercise Kaggle campaign wiring with synthetic data and simulated official reports."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.verification import kaggle, official_runner_v164 as official
from src.verification import package as packager
from src.verification.intake import digest
from src.verification.portfolio import manifest

class SyntheticEngine:
    class Circuit:
        @staticmethod
        def from_file(*args,**kwargs):
            return SyntheticEngine.Circuit()

        def to_file(self,path,format):
            Path(path).write_text('APPEND_TO_REGISTER q0 r0\nREGISTER r0 "x"\nX q0\n')

class Campaign(unittest.TestCase):
    def test_verified_selection_and_no_gain(self):
        for improvement in (True,False):
            with self.subTest(improvement=improvement), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                inputs=root/'inputs'
                input_base=inputs/'mounted-output'
                working=root/'working'
                working.mkdir()
                (input_base/'dfthcsos').mkdir(parents=True)
                for member in packager.MEMBERS:
                    (input_base/member).write_text(member)
                a=np.random.default_rng(3).normal(size=(2,5,3))
                np.savez(input_base/'dfthcsos/submission.npz',W=a[:,:-1],H2_I=a[:,-1])
                (root/'baseline').mkdir()
                (root/'baseline/members.json').write_text(json.dumps(manifest(input_base)))
                candidate=inputs/'alternate'/'invsqrt.kmb'
                candidate.parent.mkdir()
                candidate.write_text('synthetic public candidate')
                native=root/'official'
                pins={}
                for name in [*official.SCRIPTS.values(),'kickmix/kickmix.so']:
                    p=native/name
                    p.parent.mkdir(parents=True,exist_ok=True)
                    p.write_text('synthetic runtime fixture')
                    pins[name]=digest(p)
                (root/'configs').mkdir()
                (root/'configs/official-pins.json').write_text(json.dumps(pins))
                (root/'configs/campaign.json').write_text('{"min_cost_product_gain":0.0001}')

                class MockRunner:
                    def __init__(self,competition,out):
                        self.out=out
                        self.count=0
                    def verify(self,task,path):
                        self.count+=1
                        h=official.family_sha(path) if task=='dfthcsos' else digest(path)
                        cost=1 if improvement and task=='invsqrt' and digest(path)==digest(candidate) else 2
                        raw=dict(status='PASS',score=cost,circuit_sha256=h,verified_shots=official.FULL_SHOTS[task],
                                 phase_errors=0,value_errors=0)
                        p=self.out/f'synthetic-{self.count}.json'
                        p.write_text(json.dumps(raw))
                        sig=dict(artifact_sha256=h,verifier_sha256=pins[official.SCRIPTS[task]],
                                 runtime=dict(kickmix_sha256=pins['kickmix/kickmix.so']))
                        return dict(cost=cost,raw=raw,returncode=0,timed_out=False,salt='',signature=sig,
                                    stdout_path=str(p),stderr_path=str(p),stdout_sha256=digest(p),stderr_sha256=digest(p),
                                    **{'pass':True})

                original_path=sys.path.copy()
                self.addCleanup(setattr,sys,'path',original_path)
                with (patch.object(kaggle,'ROOT',root),
                      patch.object(packager,'__file__',str(root/'src/verification/package.py')),
                      patch.object(kaggle,'PUBLIC_INVSQRT',digest(candidate)),
                      patch.object(official,'OfficialRunner',MockRunner),
                      patch('src.dqi.native_series.bundled',return_value={'fixture':True}),
                      patch.dict(sys.modules,{'kickmix':SyntheticEngine})):
                    out=kaggle.run(inputs,native,working)
                result=json.loads((out/'receipt.json').read_text())
                self.assertEqual(result['submission_created'],improvement)
                self.assertEqual((out/'submission.zip').exists(),improvement)
                self.assertEqual(set(working.iterdir()),{out})
