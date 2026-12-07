"""Full paired comparison with the inherited runner and reviewed organizer pins."""
import json
import sys
from pathlib import Path
from . import official_runner_v164 as native
from .intake import digest
from .package import MEMBERS,TASKS

ROOT = Path(__file__).resolve().parents[2]

def manifest(directory):
    files = {str(p.relative_to(directory)):p for p in directory.rglob('*') if p.is_file()}
    if set(files)!=MEMBERS:
        raise ValueError('Expected precisely 18 competition members')
    return {name:digest(files[name]) for name in sorted(files)}

def compare(official, baseline, candidate, output):
    pins=json.loads((ROOT/'configs/official-pins.json').read_text())
    if any(digest(official/name)!=value for name,value in pins.items()):
        raise ValueError('Organizer input differs from pinned version')
    protected=manifest(baseline)
    if protected!=json.loads((ROOT/'baseline/members.json').read_text()):
        raise ValueError('Protected baseline mismatch')
    changed=manifest(candidate)
    if protected==changed:
        raise ValueError('Candidate identical to baseline')
    output.mkdir(parents=True,exist_ok=False)
    runner=native.OfficialRunner(official,output)
    result=dict(baseline_members=protected,members=changed,full_official_pass=False,
                material_gain_reviewed=False,official_receipts={})
    for label,directory in [('before',baseline),('after',candidate)]:
        result[label]={}
        for task in sorted(TASKS):
            path=directory/(task if task=='dfthcsos' else task+'.kmb')
            receipt=runner.verify(task,path)
            if receipt.get('pass') is not True:
                raise native.VerificationError(f'Full official verification failed for {label}/{task}')
            result[label][task]=receipt['cost']
            result['official_receipts'][label+'/'+task]=receipt
    if manifest(baseline)!=protected or manifest(candidate)!=changed:
        raise ValueError('Member changed during comparison')
    result['full_official_pass']=True
    native.save_json(output/'comparison.json',result)
    return result

if __name__=='__main__':
    compare(*map(Path,sys.argv[1:]))
