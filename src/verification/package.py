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

MEMBERS = {'dqi.kmb', 'invsqrt.kmb', 'dfthcsos/submission.npz'} | {
    f'dfthcsos/angle_k_{i}.kmb' for i in range(15)}
TASKS = {'dqi', 'invsqrt', 'dfthcsos'}


def package(root, receipt, output):
    proof = json.loads(receipt.read_text())
    protected = json.loads((Path(__file__).resolve().parents[2]/'baseline/members.json').read_text())
    if (proof['baseline_members'] != protected or set(protected) != MEMBERS
            or set(proof['members']) != MEMBERS or proof['members'] == protected
            or proof['full_official_pass'] is not True or proof['material_gain_reviewed'] is not True):
        raise ValueError('Missing reviewed full verification or member set')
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
