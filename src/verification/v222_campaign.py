"""Public chemistry reconstruction with a frozen DQI and inverter."""
from pathlib import Path
import json
import os
import sys
import tempfile

from . import official_runner_v164 as native
from .intake import digest
from .portfolio import ROOT,manifest
from .discovery import recover
from .publication import submission_run
from .v222_runner import Runner,HOLDOUT


def read(path):
    return json.loads((ROOT/path).read_text())


def run(mount,official,working):
    with submission_run(working,'v222-') as pub:
        state=dict(status='STARTED',holdout_seed=HOLDOUT,origin='public chemistry benchmark',
                   confirmed_public_score=33.62335,new_public_score=None)
        def save():
            native.save_json(pub.logs/'receipt.json',state)
        save()
        try:
            for name,expected in read('configs/official-pins.json').items():
                if digest(official/name)!=expected:
                    raise ValueError('Organizer digest mismatch '+name)
            sys.path[:0]=[str(official/'kickmix'),str(official/'verifiers')]
            from ..chemistry.v222 import generate
            from ..dqi.v222 import screen
            state['euclid']=dict(projective=screen(),normalized=screen(True))
            save()
            runner=Runner(official,pub.logs)
            with tempfile.TemporaryDirectory(dir=working) as temp:
                temp=Path(temp)
                base=temp/'accepted'
                old=temp/'v220'
                new=temp/'candidate'
                new.mkdir()
                for folder,pins in [(old,read('receipts/v220-verified.json')['members']),
                                    (base,read('baseline/members.json'))]:
                    recover(mount,folder,pins,'',state.setdefault(folder.name,{}))
                    if manifest(folder)!=pins:
                        raise ValueError('Recovery mismatch')
                    save()
                for name in ('invsqrt.kmb','dqi.kmb'):
                    os.link(old/name,new/name)
                state['public_family']=generate(old/'dfthcsos',new/'dfthcsos')
                if manifest(new)!=read('receipts/v222-verified.json')['archive']['members']:
                    raise ValueError('Unexpected portfolio bytes')
                save()
                def checked(task,folder,salt=''):
                    path=folder/(task if task=='dfthcsos' else task+'.kmb')
                    result=runner.verify(task,path,salt)
                    if not result['pass']:
                        raise ValueError('Official verification failed '+task)
                    return result
                evidence={}
                costs=dict(before={},after={})
                for task in ('dfthcsos','dqi','invsqrt'):
                    for label,folder in [('before',base),('after',new)]:
                        result=checked(task,folder)
                        evidence[label+'/'+task]=result
                        costs[label][task]=result['cost']
                    if task=='dfthcsos':
                        control=checked(task,old)
                        a=checked(task,old,'v222-holdout')
                        b=checked(task,new,'v222-holdout')
                        state['paired']=[a['raw'],b['raw']]
                        for x,y in [(control,result),(a,b)]:
                            if x['cost']<=y['cost'] or x['raw']['toffoli_count']<=y['raw']['toffoli_count']:
                                state['status']='REJECTED'
                                return
                    state['costs']=costs
                    save()
                if manifest(old)!=read('receipts/v220-verified.json')['members']:
                    raise ValueError('V220 changed')
                state['v220_local']=native.gm(dict(costs['after'],dfthcsos=control['cost']))
                state['candidate_local']=native.gm(costs['after'])
                proof=dict(baseline_members=manifest(base),members=manifest(new),official_receipts=evidence,
                           full_official_pass=True,material_gain_reviewed=True,**costs)
                review=pub.logs/'review.json'
                native.save_json(review,proof)
                pub.prepare(new,review)
                if pub.result[1]!=read('receipts/v222-verified.json')['archive']['sha256']:
                    raise ValueError('Archive differs from the reviewed ZIP')
                state['status']='VERIFIED_PUBLIC_BENCHMARK'
        except Exception as exc:
            state.update(status='BLOCKED',error=repr(exc))
            raise
        finally:
            save()
            print(state['status'],pub.logs/'receipt.json',flush=True)
