"""Kaggle entry point. Never submits to a network service."""
import json
import math
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path
from . import official_runner_v164 as native
from .discovery import recover
from .intake import digest
from .portfolio import ROOT,manifest
from .package import package,TASKS
from .public_candidate import PUBLIC_INVSQRT
from ..chemistry.reflect import generate
from ..invsqrt.lifetimes import compact

def run(mount,official,working):
    out=Path(tempfile.mkdtemp(prefix='v217-',dir=working))
    scratch=tempfile.TemporaryDirectory(prefix='vqcc-trials-',dir=working)
    trials=Path(scratch.name)
    report=dict(status='STARTED',confirmed_kaggle_score=33.61999,new_kaggle_score=None,
                discovery={},experiments={},rejections=[],submission_created=False)
    def save():
        native.save_json(out/'receipt.json',report)
    print('Campaign output',out,flush=True)
    save()
    try:
        from ..dqi.experiment import run as arithmetic_experiment
        native.save_json(out/'portable-arithmetic.json',arithmetic_experiment())
        protected=json.loads((ROOT/'baseline/members.json').read_text())
        pins=json.loads((ROOT/'configs/official-pins.json').read_text())
        for name,h in pins.items():
            if digest(official/name)!=h:
                raise ValueError('Official pin mismatch: '+name)
        base=trials/'protected'
        public=recover(mount,base,protected,PUBLIC_INVSQRT,report['discovery'])
        save()
        from ..dqi.native_series import bundled
        native.save_json(out/'native-series.json',bundled(official/'kickmix'))
        runner=native.OfficialRunner(official,out)
        before={}
        log={}
        for t in sorted(TASKS):
            path=base/(t if t=='dfthcsos' else t+'.kmb')
            r=runner.verify(t,path)
            if not r['pass']:
                raise ValueError('Protected member failed full verification: '+t)
            before[t]=r['cost']
            log['before/'+t]=r
            report.setdefault('baseline_costs',{})[t]=r['cost']
            save()
        chosen=trials/'selected'
        shutil.copytree(base,chosen)
        after=dict(before)
        for t in TASKS:
            log['after/'+t]=log['before/'+t]
        proposals=[]
        family=trials/'chemistry-trial'
        shutil.copytree(base/'dfthcsos',family)
        try:
            chem=generate(base/'dfthcsos/submission.npz',family/'submission.npz')
            report['experiments']['chemistry']=chem
            if chem['after']<chem['before'] and chem['moves']:
                proposals.append(('dfthcsos',family))
        except (ValueError,KeyError,FloatingPointError) as error:
            report['rejections'].append(['chemistry',str(error)])
        sys.path.insert(0,str(official/'kickmix'))
        import kickmix as km
        if public is None:
            public=trials/'public-invsqrt.kmb'
            assembly=ROOT/'research/public_frontier/combo_m4/invsqrt.kmx'
            km.Circuit(assembly.read_text()).to_file(str(public),format='kmb')
            if digest(public)!=PUBLIC_INVSQRT:
                raise ValueError('Public text circuit did not reproduce its upstream hash')
            report['discovery']['public_invsqrt']='embedded licensed combo-m4 text circuit'
        source=base/'invsqrt.kmb'
        kmx=trials/'invsqrt-source.kmx'
        km.Circuit.from_file(str(source),format='kmb').to_file(str(kmx),format='kmx')
        try:
            code,width=compact(kmx.read_text())
            report['experiments']['invsqrt_lifetimes']=width
            if width['candidate_qubits']<width['original_qubits']:
                candidate=trials/'invsqrt-compact.kmb'
                circuit=km.Circuit(code)
                if circuit.num_qubits!=width['candidate_qubits']:
                    raise ValueError('Emitted width mismatch')
                circuit.to_file(str(candidate),format='kmb')
                proposals.append(('invsqrt',candidate))
        except ValueError as error:
            report['rejections'].append(['invsqrt-lifetimes',str(error)])
        if public:
            proposals.append(('invsqrt',public))
        save()
        for task,path in proposals:
            r=runner.verify(task,path)
            report.setdefault('candidate_checks',[]).append(dict(task=task,path=str(path),passed=r['pass'],cost=r['cost']))
            if r['pass'] and r['cost']<after[task]:
                if task=='dfthcsos':
                    shutil.copyfile(path/'submission.npz',chosen/'dfthcsos/submission.npz')
                else:
                    shutil.copyfile(path,chosen/(task+'.kmb'))
                after[task]=r['cost']
                log['after/'+task]=r
            save()
        fraction=1-math.prod(after.values())/math.prod(before.values())
        threshold=json.loads((ROOT/'configs/campaign.json').read_text())['min_cost_product_gain']
        report.update(costs_after=after,cost_product_gain=fraction,minimum_gain=threshold,
                      status='NO_MATERIAL_GAIN',full_portfolio_verified=True)
        if fraction>=threshold and fraction>0:
            proof=dict(baseline_members=manifest(base),members=manifest(chosen),before=before,after=after,
                       official_receipts=log,full_official_pass=True,material_gain_reviewed=True)
            if proof['baseline_members']!=protected:
                raise ValueError('Baseline changed')
            review=out/'verified-comparison.json'
            native.save_json(review,proof)
            package(chosen,review,out/'submission.zip')
            report.update(status='VERIFIED_LOCAL_GAIN',submission_created=True,
                          archive_sha256=digest(out/'submission.zip'))
    except Exception as error:
        report.update(status='BLOCKED',error=str(error),traceback=traceback.format_exc())
        raise
    finally:
        save()
        scratch.cleanup()
        print('Research receipt:',out/'receipt.json',report['status'],flush=True)
    return out

if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
