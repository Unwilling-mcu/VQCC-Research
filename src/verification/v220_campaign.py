"""Fixed paired V220 benchmark and native packaging, with protected inputs."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from . import official_runner_v164 as native
from .discovery import recover
from .intake import digest
from .package import package
from .portfolio import ROOT, manifest
from .v220_runner import Runner,HOLDOUT

def run(mount, official, working):
    from ..chemistry.v220_contract import compile_candidate
    from ..chemistry.v220_factor import compile_candidate as factor
    from ..chemistry.v220_public import generate
    from ..invsqrt.v220_width import witness
    for name,h in json.loads((ROOT/'configs/official-pins.json').read_text()).items():
        if digest(official/name)!=h:
            raise ValueError('Organizer digest mismatch '+name)
    sys.path[:0]=[str(official/'kickmix'),str(official/'verifiers')]
    import kickmix as km
    output=Path(tempfile.mkdtemp(dir=working,prefix='v220-'))
    state=dict(holdout_seed=HOLDOUT,public_score=33.61999,submission_created=False)
    def save():
        native.save_json(output/'receipt.json',state)
    runner=Runner(official,output)
    pins=json.loads((ROOT/'receipts/v220-recovery.json').read_text())
    save()
    try:
        with tempfile.TemporaryDirectory(dir=working) as tmp:
            tmp=Path(tmp)
            accepted,old,selected=[tmp/key for key in ('accepted','v219','selected')]
            for folder,key in [(accepted,'accepted_members'),(old,'v219_members')]:
                log=state.setdefault('discovery',{}).setdefault(key,{})
                recover(mount,folder,pins[key],'',log)
                save()
            shutil.copytree(old,selected,copy_function=os.link)
            chemistry=selected/'dfthcsos'
            shutil.rmtree(chemistry)
            generate(old/'dfthcsos',chemistry)
            spec=json.loads((ROOT/'research/public_frontier/v220/manifest-row.json').read_text())
            if native.family_sha(chemistry)!=spec['sha256']:
                raise ValueError('Incomplete public family')
            state['contract_screen']=compile_candidate(old/'dfthcsos',tmp/'contract')
            state['factor_screen']=factor(official,old/'dfthcsos',tmp/'factor')
            km.Circuit.from_file(str(old/'invsqrt.kmb'),format='kmb').to_file(str(tmp/'inv.kmx'),format='kmx')
            state['affine_width_witness']=witness((tmp/'inv.kmx').read_text())
            save()
            decoder=km.Circuit.from_file(str(old/'dqi.kmb'),format='kmb')
            regs=decoder.register_data
            syndrome={str(w) for i in range(70) for w in regs[f'S{i}']}
            assert len(syndrome)==840
            state['decoder_width']=dict(actual=decoder.num_qubits,mandatory_syndrome_qubits=len(syndrome))
            decoder.to_file(str(tmp/'decoder.kmx'),format='kmx')
            del decoder
            exe=tmp/'fuse'
            subprocess.run(['g++','-O3','-std=c++17',str(ROOT/'src/dqi/v220_fuse.cpp'),'-o',str(exe)],check=True)
            state['fusion']=json.loads(subprocess.check_output([exe,tmp/'decoder.kmx']))
            (tmp/'decoder.kmx').unlink()
            save()
            evidence={}
            before,incumbent,after={},{},{}
            def check(task,path,salt=''):
                r=runner.verify(task,path,salt)
                if not r['pass']:
                    raise ValueError(f'Official verification failed for {task}')
                return r
            for task in ('dfthcsos','invsqrt','dqi'):
                name='dfthcsos' if task=='dfthcsos' else task+'.kmb'
                a=check(task,accepted/name)
                b=a if task=='dqi' else check(task,old/name)
                c=check(task,selected/name) if task=='dfthcsos' else b
                before[task],incumbent[task],after[task]=a['cost'],b['cost'],c['cost']
                evidence['before/'+task],evidence['after/'+task]=a,c
                if task=='dfthcsos':
                    u,v=[check(task,folder/name,'v220-holdout') for folder in (old,selected)]
                    state['paired_chemistry']=[u['raw'],v['raw']]
                    if not (c['cost']<b['cost'] and v['cost']<u['cost'] and
                            c['raw']['toffoli_count']<b['raw']['toffoli_count']):
                        state['status']='REJECTED'
                        return output
                state['verified_costs']=dict(accepted=before,v219=incumbent,candidate=after)
                save()
            if manifest(accepted)!=pins['accepted_members'] or manifest(old)!=pins['v219_members']:
                raise ValueError('Protected input changed')
            state.update(selected_local=native.gm(after),v219_local=native.gm(incumbent))
            if 1-math.prod(after.values())/math.prod(incumbent.values()) < 0.0001:
                state['status']='NO_MATERIAL_GAIN'
                return output
            proof=dict(baseline_members=pins['accepted_members'],members=manifest(selected),before=before,
                       after=after,official_receipts=evidence,full_official_pass=True,material_gain_reviewed=True)
            native.save_json(output/'review.json',proof)
            package(selected,output/'review.json',output/'submission.zip')
            state.update(status='VERIFIED_PUBLIC_COMPONENT_GAIN',submission_created=True,
                         archive_sha256=digest(output/'submission.zip'))
    except Exception as exc:
        state.update(status='BLOCKED',error=repr(exc))
        raise
    finally:
        save()
        print(output, state.get('status'),flush=True)
    return output
