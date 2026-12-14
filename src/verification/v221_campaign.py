"""Run the bounded schedule experiments and gate expensive comparisons."""
import json
import shutil
import sys
import tempfile
from pathlib import Path

from . import official_runner_v164 as native
from .discovery import recover
from .intake import digest
from .portfolio import ROOT, manifest
from .publication import submission_run

SEED = 221731


class Runner(native.OfficialRunner):
    def arguments(self, task, salt):
        args = super().arguments(task, '')
        if salt == 'paired':
            if '--seed' not in self.help[task]:
                raise ValueError('Missing explicit holdout seed option')
            return args + ['--seed', str(SEED)]
        if salt:
            raise ValueError(salt)
        return args


def read(name):
    return json.loads((ROOT/name).read_text())


def compare(official, accepted, incumbent, chosen, publication, state):
    runner = Runner(official,publication.logs)
    evidence = {}
    costs = {key:{} for key in ('before','incumbent','after')}
    paired = state['paired'] = {}
    for task in ('dfthcsos','invsqrt','dqi'):
        name = task if task=='dfthcsos' else task+'.kmb'
        for label,folder in [('before',accepted),('incumbent',incumbent),('after',chosen)]:
            result=runner.verify(task,folder/name)
            if not result['pass']:
                return 'FAILED_DEFAULT'
            evidence[label+'/'+task]=result
            costs[label][task]=result['cost']
        old=evidence['incumbent/'+task]
        new=evidence['after/'+task]
        if old['signature']['artifact_sha256']==new['signature']['artifact_sha256']:
            continue
        if new['cost']>=old['cost']:
            return 'REJECTED_DEFAULT'
        a,b=[runner.verify(task,f/name,'paired') for f in (incumbent,chosen)]
        paired[task]=[a,b]
        if not a['pass'] or not b['pass'] or b['cost']>=a['cost']:
            return 'REJECTED_HOLDOUT'
        if task=='dqi':
            def work(r):
                return r['raw']['num_qubits']**2*r['raw']['toffoli_count']
            if work(b)>=work(a):
                return 'REJECTED_PAIRED_WORK'
    state['local_scores']={k:native.gm(v) for k,v in costs.items()}
    if not paired or state['local_scores']['after']<=state['local_scores']['incumbent']:
        return 'NO_GAIN'
    if manifest(incumbent)!=read('receipts/v220-verified.json')['members']:
        raise ValueError('V220 changed')
    proof=dict(baseline_members=manifest(accepted),members=manifest(chosen),
               official_receipts=evidence,full_official_pass=True,material_gain_reviewed=True,**costs)
    review=publication.logs/'review.json'
    native.save_json(review,proof)
    publication.prepare(chosen,review)
    return 'VERIFIED_GAIN'


def run(mount,official,working,rebuild=False):
    with submission_run(working,'v221-') as publication:
        state=dict(status='STARTED',holdout_seed=SEED,board=read('receipts/v221-board.json'),discovery={})
        def save():
            native.save_json(publication.logs/'receipt.json',state)
        save()
        try:
            for name,expected in read('configs/official-pins.json').items():
                if digest(official/name)!=expected:
                    raise ValueError('Organizer digest mismatch '+name)
            sys.path[:0]=[str(official/'kickmix'),str(official/'verifiers')]
            from ..invsqrt.v221 import compile_candidate
            from ..chemistry.v221_qrom import compile_family
            from ..invsqrt.v221_digits import screen as digits
            from ..dqi.v221_pebble import build_candidate
            import kickmix as km
            with tempfile.TemporaryDirectory(dir=working) as tmp:
                tmp=Path(tmp)
                old=tmp/'v220'
                pins=read('receipts/v220-verified.json')
                recover(mount,old,pins['members'],'',state['discovery'])
                if manifest(old)!=pins['members']:
                    raise ValueError('Protected V220 mismatch')
                save()
                changes={}
                state['digit_recurrence']=digits()
                inv=tmp/'invsqrt.kmb'
                info=state['invsqrt']=compile_candidate(official,old/inv.name,inv)
                if info['generated']:
                    width=km.Circuit.from_file(str(inv),format='kmb').num_qubits
                    estimate=width*(pins['candidate_costs']['invsqrt']/36+info['extra_static_ccx'])
                    info['projected_cost']=estimate
                    if estimate<pins['candidate_costs']['invsqrt']:
                        changes[inv.name]=inv
                save()
                family=tmp/'dfthcsos'
                chem=state['chemistry']=compile_family(old/family.name,family)
                if chem['selected']['per_pass']<chem['source_per_pass']:
                    changes[family.name]=family
                save()
                screen=state['decoder']=read('receipts/v221-decoder.json')
                screen['rebuilt']=False
                if rebuild:
                    dqi=build_candidate(ROOT/'decoder',official,tmp/'build',ROOT)
                    circuit=km.Circuit.from_file(str(dqi),format='kmb')
                    width=circuit.num_qubits
                    charged=int(circuit.operation_statistics().num_toffoli_like)
                    screen.update(rebuilt=True,replay_sha256=digest(dqi),replay_width=width,replay_static_t=charged)
                    if width<=870 and width**2*charged<screen['v220_static_q2t']:
                        changes['dqi.kmb']=dqi
                if not changes:
                    state['status']='NO_STRUCTURAL_GAIN'
                else:
                    base=tmp/'accepted'
                    recover(mount,base,read('baseline/members.json'),'',state.setdefault('accepted',{}))
                    chosen=tmp/'selected'
                    chosen.mkdir()
                    for name in ('dfthcsos','invsqrt.kmb','dqi.kmb'):
                        source=changes.get(name,old/name)
                        (shutil.copytree if source.is_dir() else shutil.copyfile)(source,chosen/name)
                    state['status']=compare(official,base,old,chosen,publication,state)
        except Exception as exc:
            state.update(status='BLOCKED',error=repr(exc))
            raise
        finally:
            save()
            print(state['status'],publication.logs/'receipt.json',flush=True)
