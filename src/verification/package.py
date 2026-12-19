"""Package a manually reviewed full official run. No network operations."""
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

from . import official_runner_v164 as official
from .intake import digest

MEMBERS = {'dqi.kmb', 'invsqrt.kmb', 'dfthcsos/submission.npz'} | {
    f'dfthcsos/angle_k_{i}.kmb' for i in range(15)}
TASKS = {'dqi', 'invsqrt', 'dfthcsos'}


def validate_evidence(proof, pins, seed=''):
    for label, hashes in [('before',proof['baseline_members']),('after',proof['members'])]:
        for task in sorted(TASKS):
            report = proof['official_receipts'][label+'/'+task]
            signature = report['signature']
            if task=='dfthcsos':
                listing = ''.join(f'{Path(n).name}\t{hashes[n]}\n' for n in sorted(hashes) if n.startswith('dfthcsos/'))
                identity = hashlib.sha256(listing.encode()).hexdigest()
            else:
                identity = hashes[task+'.kmb']
            if (signature['artifact_sha256']!=identity or
                    signature['verifier_sha256']!=pins[official.SCRIPTS[task]] or
                    signature['runtime']['kickmix_sha256']!=pins['kickmix/kickmix.so'] or
                    report['pass'] is not True or report['timed_out'] is not False or report['salt']!=seed or
                    (seed and signature['args'][-2:]!=['--seed',seed]) or
                    (not seed and '--seed' in signature.get('args',[]))):
                raise ValueError('Official receipt mismatch for '+label+'/'+task)
            stdout = Path(report['stdout_path'])
            if digest(stdout)!=report['stdout_sha256'] or digest(Path(report['stderr_path']))!=report['stderr_sha256']:
                raise ValueError('Official logs changed')
            raw=official.parse_status(stdout.read_text())
            cost=official.validate(raw,task,identity,report['returncode'])
            if cost!=proof[label][task] or raw!=report['raw']:
                raise ValueError('Official cost or result mismatch')


def package(root, receipt, output):
    proof = json.loads(receipt.read_text())
    repo = Path(__file__).resolve().parents[2]
    paired = proof.get('baseline_version') == 'V222'
    if paired:
        protected = json.loads((repo/'receipts/v222-verified.json').read_text())['archive']['members']
    else:
        protected = json.loads((repo/'baseline/members.json').read_text())
    if (proof['baseline_members'] != protected or set(protected) != MEMBERS
            or set(proof['members']) != MEMBERS or proof['members'] == protected
            or proof['full_official_pass'] is not True or proof['material_gain_reviewed'] is not True):
        raise ValueError('Missing reviewed full verification or member set')
    pins=json.loads((Path(__file__).resolve().parents[2]/'configs/official-pins.json').read_text())
    validate_evidence(proof,pins)
    if paired:
        holdout = proof['holdout']
        validate_evidence(dict(holdout, baseline_members=protected, members=proof['members']),
                          pins, '231083')
        for panel in (proof,holdout):
            if not official.gm(panel['after']) > official.gm(panel['before']):
                raise ValueError('Missing paired improvement')
    costs = []
    for label in ('before', 'after'):
        values = proof[label]
        if set(values) != TASKS or not all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in values.values()):
            raise ValueError('Invalid task costs')
        costs.append(sum(math.log(v) for v in values.values()))
    if costs[1] >= costs[0]:
        raise ValueError('No cost product improvement')
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp)/'portfolio.zip'
        with zipfile.ZipFile(staging, 'x', allowZip64=True) as archive:
            for name in sorted(MEMBERS):
                path = root/name
                if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
                    raise ValueError(name)
                with path.open('rb') as source, archive.open(zipfile.ZipInfo(name), 'w', force_zip64=True) as dest:
                    shutil.copyfileobj(source, dest)
        with zipfile.ZipFile(staging) as archive:
            for name in MEMBERS:
                with archive.open(name) as stream:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != proof['members'][name]:
                        raise ValueError(f'Changed member {name}')
        os.link(staging, output)


if __name__ == '__main__':
    package(*map(Path, sys.argv[1:]))
