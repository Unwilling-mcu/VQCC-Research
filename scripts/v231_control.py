"""Read-only V222 native replay. Run with PYTHONPATH=. from repository root."""
import hashlib
import json
import math
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

from src.verification.official_runner_v164 import OfficialRunner, gm, save_json, sha

ROOT = Path(__file__).resolve().parents[1]
SEED = 231083


class PairedRunner(OfficialRunner):
    """Request an independent fixed draw, identical across binaries."""

    def arguments(self, task, salt):
        args = super().arguments(task, '')
        if salt:
            if salt != str(SEED) or '--seed' not in self.help[task]:
                raise RuntimeError('Cannot establish fixed paired seed for '+task)
            args += ['--seed', salt]
        return args


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def run(official, archive, output):
    def read(name):
        return json.loads((ROOT/name).read_text())

    baseline = read('receipts/v222-verified.json')
    pins = baseline['archive']
    require(pins == read('receipts/v231-frontier.json')['baseline']['archive'], 'pin drift')
    expected = {'invsqrt.kmb','dqi.kmb','dfthcsos/submission.npz'}
    expected.update(f'dfthcsos/angle_k_{i}.kmb' for i in range(15))
    require(set(pins['members']) == expected, 'unexpected V222 contract')
    official = official.resolve()
    archive = archive.resolve()
    output = output.resolve()
    require(not output.is_relative_to(official), 'use a separate work directory')
    for name,digest in read('configs/official-pins.json').items():
        require(sha(official/name)==digest, name)
    output.mkdir(exist_ok=False,parents=True)
    report = {'control_only':True, 'panels':{}, 'holdout_seed':SEED, 'score_claim':None}
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        root = Path(tmp)
        (root/'dfthcsos').mkdir()
        with archive.open('rb') as f:
            require(hashlib.file_digest(f,'sha256').hexdigest()==pins['sha256'], 'archive')
            f.seek(0)
            with zipfile.ZipFile(f) as z:
                require(len(z.namelist())==18 and set(z.namelist())==expected, 'members')
                for name in sorted(expected):
                    with z.open(name) as src, (root/name).open('xb') as dst:
                        shutil.copyfileobj(src,dst)
                    require(sha(root/name)==pins['members'][name], name)
        report['archive'] = pins
        runner = PairedRunner(official,output,resume=False)
        for panel,seed in [('default',''),('independent',str(SEED))]:
            values = {}
            checks = report['panels'][panel] = {}
            for task in ('invsqrt','dqi','dfthcsos'):
                path = root/(task if task=='dfthcsos' else task+'.kmb')
                result = runner.verify(task,path,seed)
                checks[task] = result
                save_json(output/'control.json',report)
                require(result['pass'], task)
                raw = result['raw']
                if task == 'dfthcsos':
                    require(raw['submission_sha256']==baseline['checks'][2]['submission_sha256'],
                            'chemistry digest')
                    require(all(0<=raw['metrics'][k]<=0.020 for k in ('error_1','error_2')),
                            'physical tolerance')
                if panel=='default':
                    require(math.isclose(result['cost'],baseline['costs'][task],rel_tol=1e-12),
                            'default drift '+task)
                values[task] = result['cost']
            checks['local_gm'] = gm(values)
            save_json(output/'control.json',report)
        require(sha(archive)==pins['sha256'],'archive changed')
    return report


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
