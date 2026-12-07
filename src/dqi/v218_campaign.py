"""Run the entire V218 DQI generator and a fixed paired validation campaign."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from ..verification.discovery import recover
from ..verification.intake import digest
from ..verification.official_runner_v164 import OfficialRunner, SCRIPTS, save_json, validate
from ..verification.package import package
from ..verification.portfolio import manifest

HOLDOUT_SEED = 218008
ROOT = Path(__file__).resolve().parents[2]


def holdout(official, circuit, destination):
    env={**os.environ,'PYTHONPATH':str(official/'kickmix'),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    args=[sys.executable,str(official/SCRIPTS['dqi']),str(circuit),'--seed',str(HOLDOUT_SEED),'--max-workers','2']
    result=subprocess.run(args,env=env,text=True,capture_output=True,timeout=7200)
    (destination.with_suffix('.stderr')).write_text(result.stderr)
    destination.write_text(result.stdout)
    raw=json.loads(result.stdout)
    validate(raw,'dqi',digest(circuit),result.returncode)
    return raw


def improved(before,after,paired_before,paired_after):
    def work(raw):
        return raw['num_qubits']**2*raw['toffoli_count']
    return (after['score'] < before['score']*0.9999 and
            paired_after['score'] < paired_before['score']*0.9999 and
            work(paired_after) < work(paired_before))


def campaign(official,mount,working):
    out=Path(tempfile.mkdtemp(dir=working,prefix='v218-'))
    state=dict(status='BUILDING',new_leaderboard_score=None,protected_score=33.61999,
               paired_seed=HOLDOUT_SEED,submission_created=False)
    def persist():
        save_json(out/'receipt.json',state)
    print('Campaign directory',out,flush=True)
    persist()
    try:
        pins=json.loads((ROOT/'configs/official-pins.json').read_text())
        for name,expected in pins.items():
            if digest(official/name)!=expected:
                raise ValueError('Official input differs from pinned release: '+name)
        from .v218_native_test import check
        save_json(out/'inverse-phase.json',check(official/'kickmix',ROOT/'decoder/dqi_source'))
        with tempfile.TemporaryDirectory(dir=working,prefix='decoder-work-') as temp:
            scratch=Path(temp)
            tree=ROOT/'decoder'
            # Build driver stages a fresh decoder. No submitted circuit is transformed.
            from .v218_build import build
            candidate=build(tree,official,scratch/'build',ROOT,True)
            for name in ('build.log','v218-calls.json','driver_report.json','wires.json'):
                shutil.copyfile(candidate.parent/name,out/name)
            state.update(status='VERIFYING',candidate_sha256=digest(candidate),discovery={})
            persist()
            base=scratch/'baseline'
            protected=json.loads((ROOT/'baseline/members.json').read_text())
            recover(mount,base,protected,'',state['discovery'])
            runner=OfficialRunner(official,out)
            records={}
            for label,path in [('before',base/'dqi.kmb'),('after',candidate)]:
                r=runner.verify('dqi',path)
                if not r['pass']:
                    raise RuntimeError('Default DQI verifier failed for '+label)
                records[label]=r
                state[label]=r['raw']
                state[label+'_holdout']=holdout(official,path,out/(label+'-holdout.json'))
                persist()
            if not improved(state['before'],state['after'],state['before_holdout'],state['after_holdout']):
                state['status']='NO_MATERIAL_GAIN'
                return
            chosen=scratch/'selected'
            shutil.copytree(base,chosen)
            shutil.copyfile(candidate,chosen/'dqi.kmb')
            proof=dict(baseline_members=manifest(base),members=manifest(chosen),before={},after={},
                       official_receipts={},full_official_pass=True,material_gain_reviewed=True)
            for task in ('invsqrt','dfthcsos'):
                same=runner.verify(task,base/(task if task=='dfthcsos' else task+'.kmb'))
                if not same['pass']:
                    raise RuntimeError('Protected component failed: '+task)
                for label in records:
                    proof[label][task]=same['cost']
                    proof['official_receipts'][label+'/'+task]=same
            for label,r in records.items():
                proof[label]['dqi']=r['cost']
                proof['official_receipts'][label+'/dqi']=r
            save_json(out/'comparison.json',proof)
            package(chosen,out/'comparison.json',out/'submission.zip')
            state.update(status='FULL_VERIFIED_LOCAL_GAIN',submission_created=True,archive_sha256=digest(out/'submission.zip'))
    except Exception as exc:
        state.update(status='BLOCKED',error=repr(exc))
        raise
    finally:
        persist()
        print(state['status'],out/'receipt.json',flush=True)
