"""Compile the protected portfolio and verify each structurally selected challenger."""
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

from . import official_runner_v164 as native
from .discovery import recover
from .intake import digest
from .package import package
from .portfolio import ROOT, manifest

SEED = 219008
TASKS = ('dqi', 'invsqrt', 'dfthcsos')


class PairedRunner(native.OfficialRunner):
    def arguments(self, task, salt):
        if salt == 'v219-paired':
            return [*super().arguments(task, ''), '--seed', str(SEED)]
        return super().arguments(task, salt)


def dominates(task, before, after, paired_before, paired_after):
    if after['score'] >= before['score'] or paired_after['score'] >= paired_before['score']:
        return False
    if task == 'dqi':
        def work(r):
            return r['num_qubits']**2 * r['toffoli_count']
        return work(paired_after) < work(paired_before)
    return True


def chemistry(official, source, target, baseline):
    import numpy as np
    from dfthcsos.scoreinfra.circuits import load_circuits
    from ..chemistry.v219 import compile_candidate
    from ..chemistry.v219_rank import select_table
    from ..chemistry.v219_channels import compile_candidate as truncate
    # The loader pass preserves all word values. Rank screens share that family.
    loader = compile_candidate(official, source, target)
    family = target if loader['generated'] else source
    alternate = target.with_name('truncated')
    plain = truncate(official, family, alternate)
    charged = baseline['resources']['angles_toffoli_per_pass']
    charged -= sum(item.get('substitutions',0) for item in loader['members'])
    report = dict(loader=loader, projected_channels=plain)
    tables = []
    if plain['generated']:
        cost = min(row['cost'] for row in plain['trials'] if row['cost'] is not None)
        tables.append((cost,alternate/'submission.npz'))
    try:
        import scipy.optimize
    except ImportError:
        report['refit'] = {'blocked':'SciPy unavailable'}
    else:
        params, refit = select_table(official,family/'submission.npz',load_circuits(family),charged)
        report['refit'] = refit
        if params is not None:
            path = target.with_name('refit.npz')
            np.savez(path,**params)
            tables.append((min(r['screening_cost'] for r in refit['attempts'] if r['feasible']),path))
    from ..chemistry.v219_tangent import refit as fixed_rank
    params, fixed = fixed_rank(official, family/'submission.npz', load_circuits(family), charged)
    report['fixed_rank'] = fixed
    if params is not None:
        path = target.with_name('fixed_rank.npz')
        np.savez(path, **params)
        tables.append((fixed['screening_cost'], path))
    if tables:
        if not target.exists():
            shutil.copytree(source,target)
        shutil.copyfile(min(tables,key=lambda pair:pair[0])[1],target/'submission.npz')
    report['generated'] = bool(tables or loader['generated'])
    return report


def run(mount, official, working):
    from ..dqi.v219 import compile_candidate as dqi
    from ..invsqrt.v219 import compile_candidate as invsqrt
    output = Path(tempfile.mkdtemp(prefix='v219-',dir=working))
    state = dict(status='STARTED', public_score=33.61999, new_public_score=None,
                 holdout_seed=SEED, discovery={}, baseline={}, trials={}, submission_created=False)
    def save():
        native.save_json(output/'receipt.json',state)
    print('Campaign output',output,flush=True)
    save()
    try:
        pins = json.loads((ROOT/'configs/official-pins.json').read_text())
        for rel,expected in pins.items():
            if digest(official/rel)!=expected:
                raise ValueError('Official input digest mismatch: '+rel)
        sys.path[:0]=[str(official/'kickmix'),str(official/'verifiers')]
        protected=json.loads((ROOT/'baseline/members.json').read_text())
        runner=PairedRunner(official,output,max_workers=2)
        with tempfile.TemporaryDirectory(dir=working,prefix='v219-trials-') as temp:
            scratch=Path(temp)
            base=scratch/'protected'
            recover(mount,base,protected,'',state['discovery'])
            if manifest(base)!=protected:
                raise ValueError('Protected member set mismatch')
            chosen=scratch/'selected'
            shutil.copytree(base,chosen)
            costs={}
            after={}
            evidence={}
            for task in TASKS:
                rel=task if task=='dfthcsos' else task+'.kmb'
                original=base/rel
                before=runner.verify(task,original)
                if not before['pass']:
                    raise ValueError('Protected verification failed: '+task)
                costs[task]=after[task]=before['cost']
                state['baseline'][task]=before['raw']
                evidence['before/'+task]=evidence['after/'+task]=before
                candidate=scratch/rel
                trial=state['trials'][task]={}
                save()
                if task=='dfthcsos':
                    spec=chemistry(official,original,candidate,before['raw'])
                else:
                    spec=(dqi if task=='dqi' else invsqrt)(official,original,candidate)
                trial['screen']=spec
                options = []
                if spec.get('generated',spec.get('candidate_created',False)):
                    options.append(('original_v219',candidate))
                if task=='invsqrt':
                    import kickmix as km
                    donor=scratch/'credited-public-invsqrt.kmb'
                    donor_text=ROOT/'research/public_frontier/v219_invsqrt/invsqrt.kmx'
                    km.Circuit(donor_text.read_text()).to_file(str(donor),format='kmb')
                    if digest(donor)!='19ac00a3612d1d20489b842bd9b4796d2a7f8e174d67fe924612db7b58aca7e1':
                        raise ValueError('Public control did not reproduce')
                    options.append(('public_19ac00a3',donor))
                if not options:
                    trial['status']='NO_STRUCTURAL_GAIN' if not spec.get('blocked') else 'BLOCKED'
                    save()
                    continue
                # Rank defaults first. Lock the candidate before the independent holdout.
                passed=[]
                trial['default_checks']={}
                for origin,path in options:
                    verified=runner.verify(task,path)
                    trial['default_checks'][origin]={'pass':verified['pass'],'raw':verified['raw']}
                    if verified['pass']:
                        passed.append((verified['cost'],origin,path,verified))
                if not passed:
                    trial['status']='FAILED_DEFAULT'
                    save()
                    continue
                _,origin,candidate,candidate_run=min(passed,key=lambda row:row[0])
                trial.update(default=candidate_run['raw'],origin=origin)
                b=runner.verify(task,original,'v219-paired')
                c=runner.verify(task,candidate,'v219-paired')
                trial.update(before_holdout=b['raw'],candidate_holdout=c['raw'])
                if not b['pass']:
                    raise ValueError('Protected holdout failed: '+task)
                if c['pass'] and dominates(task,before['raw'],candidate_run['raw'],b['raw'],c['raw']):
                    if candidate.is_dir():
                        shutil.copytree(candidate,chosen/rel,dirs_exist_ok=True)
                    else:
                        shutil.copyfile(candidate,chosen/rel)
                    after[task]=candidate_run['cost']
                    evidence['after/'+task]=candidate_run
                    trial['status']='SELECTED'
                else:
                    trial['status']='REJECTED'
                save()
            state.update(baseline_local_score=native.gm(costs), selected_local_score=native.gm(after),
                         cost_product_reduction=1-math.prod(after.values())/math.prod(costs.values()),
                         status='NO_MATERIAL_GAIN')
            if manifest(base)!=protected:
                raise ValueError('Protected files changed')
            if state['cost_product_reduction']>=0.0001:
                proof=dict(baseline_members=protected,members=manifest(chosen),before=costs,after=after,
                           official_receipts=evidence,full_official_pass=True,material_gain_reviewed=True)
                native.save_json(output/'comparison.json',proof)
                package(chosen,output/'comparison.json',output/'submission.zip')
                state.update(status='VERIFIED_LOCAL_GAIN',submission_created=True,archive_sha256=digest(output/'submission.zip'))
    except Exception as exc:
        state.update(status='BLOCKED',error=repr(exc))
        raise
    finally:
        save()
        print(state['status'],output/'receipt.json',flush=True)
    return output
