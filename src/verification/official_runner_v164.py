"""V164 official verifier runner, with hash-bound resumable receipts.

Original integration code, Apache-2.0.  The competition's verifier and supplied
kickmix runtime are called unchanged.  DQI is approximate by definition, so its
official PASS result and R*Q^2*T score govern acceptance; observed errors are
reported rather than silently dropped.  No Kaggle submission API is called.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import hashlib
import json
import math
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import time
import zipfile

REFERENCE = {'invsqrt': 2076774.233715282, 'dqi': 24439463583672.93,
             'dfthcsos': 3355599588.3155375}
SCRIPTS = {'invsqrt': 'verifiers/invsqrt/verify_submission_invsqrt.py',
           'dqi': 'verifiers/dqi/verify_submission_dqi.py',
           'dfthcsos': 'verifiers/dfthcsos/verify.py'}
FULL_SHOTS = {'invsqrt': 200540928, 'dqi': 102400, 'dfthcsos': 78016}
MEMBERS = tuple(sorted(['invsqrt.kmb', 'dqi.kmb', 'dfthcsos/submission.npz'] +
                       [f'dfthcsos/angle_k_{k}.kmb' for k in range(15)]))


class VerificationError(RuntimeError):
    pass


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()


def json_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
    tmp.replace(path)


def family_sha(directory):
    directory=Path(directory)
    names=sorted(p.name for p in directory.iterdir() if p.is_file())
    angle_names=[f'angle_k_{k}.kmb' for k in range(len(names)-1)]
    if not angle_names or set(names)!={'submission.npz',*angle_names}:
        raise VerificationError('Chemistry members must be submission.npz and contiguous binary angle circuits')
    return hashlib.sha256(''.join(f'{n}\t{sha(directory/n)}\n' for n in sorted(names)).encode()).hexdigest()


def discover_competition(input_root='/kaggle/input',explicit=None):
    valid=lambda p:all((p/v).is_file() for v in SCRIPTS.values())
    if explicit is not None:
        p=Path(explicit).resolve()
        if not valid(p):raise VerificationError('Competition directory lacks the three official verifiers')
        return p
    root=Path(input_root)
    found={p.resolve() for p in [root/'competitions/google-verifiable-quantum-circuit-compilation',
                                 root/'google-verifiable-quantum-circuit-compilation'] if valid(p)}
    if not found:
        found={p.parents[2].resolve() for p in root.rglob('verify_submission_invsqrt.py') if valid(p.parents[2])}
    if len(found)!=1:
        raise VerificationError('Add the official Google Quantum AI competition data to this Kaggle notebook. Found '+str(len(found))+' complete copies.')
    return found.pop()


def parse_status(text):
    dec=json.JSONDecoder();result=None
    for i,ch in enumerate(text):
        if ch=='{':
            try:obj,_=dec.raw_decode(text[i:])
            except ValueError:continue
            if isinstance(obj,dict) and obj.get('status') in ('PASS','FAIL','ERROR'):result=obj
    return result


def validate(raw,task,artifact_sha,returncode,required_shots=None):
    required_shots=FULL_SHOTS[task] if required_shots is None else required_shots
    if returncode!=0 or not isinstance(raw,dict) or raw.get('status')!='PASS':
        raise VerificationError(f'{task}: official verifier did not PASS')
    value=raw.get('score')
    if isinstance(value,bool) or not isinstance(value,(float,int)) or not math.isfinite(value) or value<=0:
        raise VerificationError(f'{task}: invalid official cost')
    if raw.get('verified_shots')!=required_shots:
        raise VerificationError(f'{task}: incomplete workload; expected {required_shots:,} verified shots, got {raw.get("verified_shots")}')
    if task in ('invsqrt','dqi') and raw.get('circuit_sha256')!=artifact_sha:
        raise VerificationError(f'{task}: verifier circuit hash differs from the candidate')
    if task=='dqi':
        for key in ('value_errors','phase_errors'):
            if type(raw.get(key)) is not int or not 0<=raw[key]<=required_shots:
                raise VerificationError('Invalid or missing official DQI count: '+key)
    if task=='invsqrt':
        for key in ('value_errors','phase_errors','scratch_errors','num_errors'):
            if raw.get(key,0)!=0:raise VerificationError('Inverse-square-root errors reported: '+key)
        if raw.get('worst_error_over_tolerance',0)>1:
            raise VerificationError('Inverse-square-root phase tolerance exceeded')
    # DQI failure counts are part of the official repetition-factor objective.
    # A status PASS and a finite cost are required; its observations remain in raw.
    return float(value)


@dataclass
class OfficialRunner:
    competition: Path
    output: Path
    max_workers: int=2
    timeout: int=7200
    resume: bool=True
    chemistry_full_shots: int=78016

    def __post_init__(self):
        if type(self.chemistry_full_shots) is not int or self.chemistry_full_shots<=0 or self.chemistry_full_shots%64:
            raise VerificationError('Invalid full chemistry workload')
        self.full_shots={**FULL_SHOTS,'dfthcsos':self.chemistry_full_shots}
        self.competition=Path(self.competition).resolve();self.output=Path(self.output).resolve()
        self.logs=self.output/'verification_logs';self.logs.mkdir(parents=True,exist_ok=True)
        self.env={**os.environ,'PYTHONPATH':os.pathsep.join([str(self.competition/'kickmix'),str(self.competition/'verifiers')]),
                  'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
        self.script_sha={t:sha(self.competition/p) for t,p in SCRIPTS.items()}
        self.tree_sha=json_sha({str(p.relative_to(self.competition/'verifiers')):sha(p)
                                for p in sorted((self.competition/'verifiers').rglob('*.py'))})
        probe='import kickmix,sys,json,pathlib,hashlib; p=pathlib.Path(kickmix.__file__).resolve(); print(json.dumps(dict(python=sys.version,kickmix_path=str(p),kickmix_sha256=hashlib.sha256(p.read_bytes()).hexdigest())))'
        cp=subprocess.run([sys.executable,'-c',probe],env=self.env,cwd=self.output,capture_output=True,text=True,timeout=60)
        if cp.returncode:raise VerificationError('The official kickmix runtime could not load: '+cp.stderr[-800:])
        self.runtime=json.loads(cp.stdout.strip().splitlines()[-1]);self.help={}
        supplied=self.competition/'kickmix'
        loaded=Path(self.runtime['kickmix_path']).resolve()
        if not loaded.is_relative_to(supplied.resolve()) or loaded.suffix!='.so':
            raise VerificationError('Runtime did not come from the official competition input')

    def arguments(self,task,salt):
        if task not in self.help:
            cp=subprocess.run([sys.executable,str(self.competition/SCRIPTS[task]),'--help'],env=self.env,cwd=self.output,
                              capture_output=True,text=True,timeout=60)
            if cp.returncode:raise VerificationError(task+' CLI help failed: '+cp.stderr[-500:])
            self.help[task]=cp.stdout+'\n'+cp.stderr
            (self.logs/(task+'_help.txt')).write_text(self.help[task])
        supports=lambda s:re.search(r'(?<![\w-])'+re.escape(s)+r'(?![\w-])',self.help[task]) is not None
        args=[]
        if task=='invsqrt':
            if supports('--max-x'):args+=['--max-x','3133452']
            if supports('--shots-per-x'):args+=['--shots-per-x','64']
        if task=='dqi' and supports('--num-shots'):args+=['--num-shots','102400']
        if task=='dfthcsos' and supports('--shots-per-address'):args+=['--shots-per-address','64']
        if salt:
            if not supports('--salt'):raise VerificationError(task+' does not expose a salt parameter')
            args+=['--salt',salt]
        if task in ('invsqrt','dqi') and supports('--max-workers'):args+=['--max-workers',str(self.max_workers)]
        return args

    def verify(self,task,path,salt=''):
        path=Path(path).resolve();digest=family_sha(path) if task=='dfthcsos' else sha(path)
        args=self.arguments(task,salt)
        signature=dict(task=task,artifact_sha256=digest,verifier_sha256=self.script_sha[task],
                       verifier_tree_sha256=self.tree_sha,runtime=self.runtime,args=args,required_shots=self.full_shots[task])
        key=json_sha(signature);rp=self.logs/(key+'.json')
        if self.resume and rp.is_file():
            try:
                old=json.loads(rp.read_text())
                if old['signature']!=signature:raise ValueError('signature')
                if old.get('pass') is not True or old.get('timed_out') is not False:
                    raise ValueError('Only successful completed checks can be resumed')
                for k in ('stdout','stderr'):
                    if sha(old[k+'_path'])!=old[k+'_sha256']:raise ValueError('log changed')
                raw=parse_status(Path(old['stdout_path']).read_text(errors='replace'))
                if raw!=old['raw']:raise ValueError('parsed log changed')
                old['cost']=validate(raw,task,digest,old['returncode'],self.full_shots[task]);old['resumed']=True
                print(f'Reused full official PASS: {task}, {salt or "default"}, cost {old["cost"]:,.6f}',flush=True)
                return old
            except (OSError,ValueError,KeyError,VerificationError):pass
        op,ep=self.logs/(key+'.stdout.log'),self.logs/(key+'.stderr.log')
        cmd=[sys.executable,str(self.competition/SCRIPTS[task]),str(path),*args]
        print(f'FULL official {task}: {self.full_shots[task]:,} shots; salt={salt or "default"}',flush=True)
        start=time.monotonic();last=start;timed_out=False
        with op.open('wb') as stdout,ep.open('wb') as stderr:
            process=subprocess.Popen(cmd,env=self.env,cwd=self.output,stdout=stdout,stderr=stderr,start_new_session=True)
            try:
                while process.poll() is None:
                    now=time.monotonic()
                    if now-start>self.timeout:
                        timed_out=True;os.killpg(process.pid,signal.SIGTERM)
                        try:process.wait(timeout=5)
                        except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
                        break
                    if now-last>=30:
                        print(f'  {task} still running: {(now-start)/60:.1f} min; logs: {op.name}',flush=True);last=now
                    time.sleep(1)
            except BaseException:
                if process.poll() is None:
                    os.killpg(process.pid,signal.SIGTERM)
                    try:process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid,signal.SIGKILL);process.wait()
                raise
        raw=parse_status(op.read_text(errors='replace'))
        result=dict(task=task,salt=salt,signature=signature,command=cmd,raw=raw,returncode=process.returncode,
                    stdout_path=str(op),stderr_path=str(ep),stdout_sha256=sha(op),stderr_sha256=sha(ep),
                    elapsed_seconds=round(time.monotonic()-start,3),timed_out=timed_out,resumed=False)
        try:
            if timed_out:raise VerificationError(task+' timed out')
            if (family_sha(path) if task=='dfthcsos' else sha(path))!=digest:raise VerificationError('Candidate changed during verification')
            if sha(self.competition/SCRIPTS[task])!=self.script_sha[task]:raise VerificationError('Verifier changed during run')
            result['cost']=validate(raw,task,digest,process.returncode,self.full_shots[task]);result['pass']=True
        except VerificationError as e:result.update(cost=None,**{'pass':False,'reason':str(e)})
        save_json(rp,result)
        print(task,'PASS' if result['pass'] else 'FAIL',result.get('cost'),flush=True)
        if not result['pass']:print('Verifier detail:',(ep.read_text(errors='replace')+'\n'+op.read_text(errors='replace'))[-1800:])
        return result


def gm(costs):
    return math.exp(sum(math.log(REFERENCE[t]/costs[t]) for t in REFERENCE)/3)

