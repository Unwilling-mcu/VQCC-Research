"""Rebuild two pinned components. Native runs are fresh unless resuming local V231 work."""
import json
import math
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

from scripts.v231_control import ROOT, SEED, PairedRunner, require
from src.verification.official_runner_v164 import gm, save_json, sha
from src.verification.publication import submission_run
from src.verification.v231_package import prepare

INVERTER = '6b4fea0dd9f213401097b9ac8caee5293ed24acb5604a502c2dee14a98b92d42'
CHEM = '0d58cb083ec2e127086342f6b1c52ba21736542b6c7341684944ada9e307afaa'
NPZ = 'dfthcsos/submission.npz'
TASKS = ('invsqrt', 'dfthcsos', 'dqi')
SIZE = 1021709249


def find_archive(location, digest):
    files = [location] if location.is_file() else location.rglob('*')
    for p in files:
        if p.is_file() and p.stat().st_size == SIZE and sha(p) == digest:
            return p
    raise ValueError('Attach exact V222 ZIP, optionally renamed .bin. Required SHA-256 '+digest)


def unroll(archive, before, after, members):
    for folder in (before, after):
        (folder/'dfthcsos').mkdir(parents=True)
    with zipfile.ZipFile(archive) as bundle:
        require(len(members)==18 and sorted(bundle.namelist())==sorted(members),'ZIP contract')
        for name, pin in members.items():
            with bundle.open(name) as src, (before/name).open('xb') as dst:
                shutil.copyfileobj(src,dst)
            require(sha(before/name)==pin, name)
            if name not in ('invsqrt.kmb', NPZ):
                os.link(before/name, after/name)


def compare(panel):
    for task in TASKS:
        a, b = panel['before'][task], panel['after'][task]
        require(math.isfinite(a) and math.isfinite(b) and min(a,b)>0, task)
        require(a == b if task=='dqi' else b < a, 'cost guard '+task)
    panel['local'] = {k:gm(panel[k]) for k in ('before','after')}
    require(panel['local']['after'] > panel['local']['before'], 'no aggregate improvement')


def run(official, location, working, resume_dir=None):
    with submission_run(working,'v231-') as pub, tempfile.TemporaryDirectory(dir=pub.logs) as tmp:
        require(__debug__, 'Assertions required')
        base = json.loads((ROOT/'receipts/v222-verified.json').read_text())
        pins = base['archive']
        for name, pin in json.loads((ROOT/'configs/official-pins.json').read_text()).items():
            require(sha(official/name)==pin, name)
        archive = find_archive(location,pins['sha256'])
        before, after = Path(tmp)/'before', Path(tmp)/'after'
        unroll(archive,before,after,pins['members'])
        sys.path[:0] = [str(official/'kickmix'),str(official/'verifiers')]
        from src.invsqrt.v231_early import generate as inverter
        from src.chemistry.v231_refit import generate as refit
        inv, phase = inverter(before/'invsqrt.kmb',Path(tmp)/'compiler')
        os.link(inv,after/'invsqrt.kmb')
        fit = refit(before/NPZ,after/NPZ)
        save_json(pub.logs/'generation.json',dict(phase=phase,fit=fit))
        members = {**pins['members'],'invsqrt.kmb':INVERTER,NPZ:CHEM}
        require(all(sha(after/k)==v for k,v in members.items()),'build drift')

        # Local continuation reads only the current campaign's content-checked logs.
        # The Kaggle entrypoint never supplies resume_dir.
        runners = {}
        def verify(task, label, seed):
            key = 'control' if label=='before' else (CHEM if task=='dfthcsos' else INVERTER)[:12]
            directory = (resume_dir/key) if resume_dir else pub.logs
            if directory not in runners:
                runners[directory] = PairedRunner(official,directory,resume=bool(resume_dir))
            path = (before if label=='before' else after)/(task if task=='dfthcsos' else task+'.kmb')
            result = runners[directory].verify(task,path,seed)
            require(result['pass'] and result['salt']==seed,task)
            raw = result['raw']
            if task=='dfthcsos':
                expected = (base['checks'][2]['submission_sha256'] if label=='before' else
                            '95f464aa1f123fd835f121f27c44b35fc8ec231227ac825394e17002ee8a6733')
                require(raw['submission_sha256']==expected,'chemistry identity')
                require(all(0<=raw['metrics'][k]<=.020 for k in ('error_1','error_2')), 'physical')
            if not seed and label=='before':
                require(math.isclose(result['cost'],base['costs'][task],rel_tol=1e-12),'control drift')
            return result

        panels = {}
        for panel, seed in [('default',''),('holdout',str(SEED))]:
            p = panels[panel] = dict(before={},after={},official_receipts={})
            logs = p['official_receipts']
            for task in TASKS:
                for label in ('before','after'):
                    r = (logs['before/dqi'] if task=='dqi' and label=='after'
                         else verify(task,label,seed))
                    logs[label+'/'+task] = r
                    p[label][task] = r['cost']
                    save_json(pub.logs/'panels.json',panels)
            compare(p)
            print(panel, p['local'],flush=True)
        require(sha(archive)==pins['sha256'],'changed V222 archive')
        proof = dict(**panels['default'],holdout=panels['holdout'],baseline_version='V222',
                     baseline_members=pins['members'],members=members,full_official_pass=True,
                     material_gain_reviewed=True,holdout_seed=SEED,public_score=None)
        receipt = pub.logs/'review.json'
        save_json(receipt,proof)
        prepare(pub,after,receipt)
        print('Archive SHA-256',pub.result[1],flush=True)


if __name__=='__main__':
    run(*(Path(p).resolve() for p in sys.argv[1:]))
