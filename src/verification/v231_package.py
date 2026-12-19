"""V222-specific evidence adapter for the shared transactional publisher.

Keep the frozen V218–V222 packager and its older baseline contract intact.
"""
import json
import shutil
import zipfile
from pathlib import Path

from . import official_runner_v164 as official
from .package import MEMBERS, TASKS, validate_evidence
from .publication import verify_archive


def validate_pair(proof, pins):
    validate_evidence(proof,pins)
    for seed, panel in (('',proof),('231083',proof['holdout'])):
        for label in ("before","after"):
            for task in TASKS:
                key = label+'/'+task
                report = panel['official_receipts'][key]
                original = proof['official_receipts'][key]
                signature = original['signature']
                args = signature['args'] + (['--seed',seed] if seed else [])
                if ('--seed' in signature['args'] or '--salt' in signature['args'] or
                        report['signature'] != dict(signature,args=args) or report['salt']!=seed or
                        report['pass'] is not True or report['timed_out'] is not False):
                    raise ValueError('Panel mismatch '+key)
                for stream in ('stdout','stderr'):
                    if official.sha(Path(report[stream+'_path']))!=report[stream+'_sha256']:
                        raise ValueError('Log changed '+key)
                raw = official.parse_status(Path(report['stdout_path']).read_text())
                cost = official.validate(raw,task,signature['artifact_sha256'],report['returncode'])
                if raw!=report['raw'] or cost!=panel[label][task]:
                    raise ValueError('Cost mismatch '+key)
                if task=='dfthcsos' and not all(0<=raw['metrics'][x]<=.020 for x in ('error_1','error_2')):
                    raise ValueError('Physical tolerance')
        if not official.gm(panel['after']) > official.gm(panel['before']):
            raise ValueError('Missing paired improvement')


def prepare(pub, root, receipt):
    repo = Path(__file__).resolve().parents[2]
    proof = json.loads(receipt.read_text())
    protected = json.loads((repo/'receipts/v222-verified.json').read_text())['archive']['members']
    members = proof['members']
    if (pub.result is not None or proof['baseline_version']!='V222' or
            proof['baseline_members']!=protected or set(members)!=MEMBERS or
            {n for n in MEMBERS if protected[n]!=members[n]}!={'invsqrt.kmb','dfthcsos/submission.npz'} or
            proof['material_gain_reviewed'] is not True or proof['full_official_pass'] is not True):
        raise ValueError('Invalid release manifest')
    validate_pair(proof,json.loads((repo/'configs/official-pins.json').read_text()))
    staged = pub.logs/'verified-portfolio.zip'
    with zipfile.ZipFile(staged,'x') as archive:
        for name in sorted(MEMBERS):
            path = root/name
            if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
                raise ValueError(name)
            with path.open('rb') as src, archive.open(zipfile.ZipInfo(name),'w',force_zip64=True) as dst:
                shutil.copyfileobj(src,dst)
    pub.result = staged,verify_archive(staged,members),members
