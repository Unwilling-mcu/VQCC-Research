"""Pinned V222 baseline and paired loader checks. No submission or packaging operations.

From the repository root with pinned NumPy and the official packages on PYTHONPATH:
python -m src.chemistry.v228_verify OFFICIAL V222_ROOT [EXACT_CANDIDATE_DFTHCSOS]
"""
import hashlib
import json
import math
import platform
import resource
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
SEED = 228083  # chosen before running either panel
PUBLIC = 33.63194
TARGETS = (34.,35.20360,36.40106)


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def require(test, why):
    if not test:
        raise ValueError(why)


def family(p):
    files = sorted(p.iterdir())
    require(all(x.is_file() and not x.is_symlink() for x in files), "plain circuits and NPZ required")
    return {'dfthcsos/'+x.name:digest(x) for x in files}


def resources(baseline, panel):
    """Cost = lambda_eff * total_T * Q. Other factors held fixed."""
    cost0=baseline['costs']['dfthcsos']
    r=panel['resources']
    fixed=panel['toffoli_count']-r['angles_toffoli']
    scale=panel['lambda_eff']*panel['num_qubits']
    def project(x):
        t=fixed+2*x
        cost=scale*t
        return dict(loader_per_pass=x,total_t=t,chemistry=cost,
                    conditional_local=baseline['local']*(cost0/cost)**(1/3),
                    conditional_public=PUBLIC*(cost0/cost)**(1/3))
    points=[project(x) for x in (3220,3000,2800,2500,2151)]
    thresholds={}
    for label,start in [('local',baseline['local']),('public',PUBLIC)]:
        thresholds[label]={}
        for t in TARGETS:
            ceiling=math.floor((cost0*(start/t)**3/scale-fixed)/2)
            thresholds[label][str(t)]=ceiling
    return dict(fixed_non_loader_t=fixed,unchanged_lambda_and_qubit_scenarios=points,
                largest_integer_loader_at_target=thresholds)


def run(official,control,candidate=None):
    start=perf_counter()
    official=official.resolve()
    pins=json.loads((ROOT/'configs/official-pins.json').read_text())
    for rel,h in pins.items():
        require(digest(official/rel)==h,rel+' differs from reviewed pin')
    base=json.loads((ROOT/'receipts/v222-verified.json').read_text())
    members=base['archive']['members']
    df={k:v for k,v in members.items() if k.startswith('dfthcsos/')}
    require(len(members)==18 and len(df)==16, 'Unexpected baseline layout')
    require(family(control/'dfthcsos')==df, 'V222 chemistry mismatch')
    for rel in members.keys()-df.keys():
        require(digest(control/rel)==members[rel], 'V222 unchanged task mismatch')
    import numpy as np
    import kickmix
    from dfthcsos import verify as v
    require(Path(v.__file__).resolve()==official/'verifiers/dfthcsos/verify.py', 'verifier import path mismatch')
    require(Path(kickmix.__file__).resolve()==official/'kickmix/kickmix.so', 'Kickmix import path mismatch')
    require(v.SHOTS_PER_ADDRESS==64, 'unexpected default panel')
    result=dict(holdout_seed=SEED,python=platform.python_version(),numpy=np.__version__,
                official_pins=digest(ROOT/'configs/official-pins.json'),baseline_members=members,
                control={},scope='chemistry only, DQI and invsqrt costs inherited from pinned V222')
    if candidate:
        cand=family(candidate)
        require(cand.keys()==df.keys() and cand['dfthcsos/submission.npz']==df['dfthcsos/submission.npz'],
                'exact loader only, retain V222 factorization byte for byte')
        require(cand!=df, 'no loader changed')
        result.update(candidate={},candidate_members=members|cand)
    for panel,kwargs in [('default',{}),('holdout',dict(seed=SEED))]:
        for key,path in [('control',control/'dfthcsos'),('candidate',candidate)]:
            if not path:
                continue
            before=perf_counter()
            check=v.verify(path,**kwargs)
            require(check['status']=='PASS' and check['verified_shots']==78016, 'incomplete verification')
            require(check['num_circuits']==15 and check['resources']['angles_qubits']<=128, 'invalid layout')
            require(math.isclose(check['score'],check['lambda_eff']*check['toffoli_count']*check['num_qubits'],
                                 rel_tol=1e-14), 'chemistry cost')
            if key=='control':
                require(math.isclose(check['score'],base['costs']['dfthcsos'],rel_tol=1e-12),
                        'V222 control cost drift')
            check['wall_seconds']=round(perf_counter()-before,3)
            result[key][panel]=check
            print(key,panel,check['score'],check['wall_seconds'],file=sys.stderr,flush=True)
    result['screen']=resources(base,result['control']['default'])
    if candidate:
        require(family(candidate)==cand,'candidate changed')
        # Recover words directly in addition to the full verifier summaries.
        from dfthcsos.scoreinfra.circuits import load_circuits,recover_words_from_circuits
        with np.load(control/'dfthcsos/submission.npz',allow_pickle=False) as z:
            expected=z['angle_words']
        for src in (control/'dfthcsos',candidate):
            words,_,_=recover_words_from_circuits(load_circuits(src),num_vectors=1219,
                                     num_angles=75,shots_per_address=1,seed=228084)
            require(np.array_equal(expected,words),'mismatch with V222 exact angle words')
        result['all_angle_words_equal']=True
        result['paired_cost_reduction']=all(result['candidate'][p]['score']<c['score']
                                             for p,c in result['control'].items())
        result['aggregate_local_with_unchanged_tasks']=base['local']*(
            base['costs']['dfthcsos']/result['candidate']['default']['score'])**(1/3)
    require(family(control/'dfthcsos')==df,'V222 chemistry changed')
    result['elapsed_seconds']=round(perf_counter()-start,3)
    result['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return result


if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
