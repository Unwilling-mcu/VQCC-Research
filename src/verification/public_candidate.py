"""Compare one reproduced public inverse-square-root circuit in the protected portfolio."""
import shutil
import tempfile
import zipfile
from pathlib import Path
from .intake import digest, inspect_zip
from .portfolio import ROOT, compare
import json
import sys

PUBLIC_INVSQRT = '50f0140e0b6f37d4728047fc0791cc85958ee40977a54d84ad597f94ee5c0e19'

def challenge(official, protected_zip, invsqrt, output):
    pins=json.loads((ROOT/'baseline/members.json').read_text())
    if inspect_zip(protected_zip)!=pins or digest(invsqrt)!=PUBLIC_INVSQRT:
        raise ValueError('Protected portfolio or public challenger differs from its pinned identity')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        baseline=Path(tmp)/'baseline'
        candidate=Path(tmp)/'candidate'
        with zipfile.ZipFile(protected_zip) as z:
            for name in sorted(pins):
                dest=baseline/name
                dest.parent.mkdir(parents=True,exist_ok=True)
                with z.open(name) as src, dest.open('xb') as out:
                    shutil.copyfileobj(src,out)
        candidate.mkdir()
        for name in sorted(pins):
            dest=candidate/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(invsqrt if name=='invsqrt.kmb' else baseline/name,dest)
        if digest(candidate/'invsqrt.kmb')!=PUBLIC_INVSQRT:
            raise ValueError('Challenger changed during copy')
        result=compare(official,baseline,candidate,output)
        if result['after']['invsqrt'] < result['before']['invsqrt']:
            shutil.move(candidate,output/'candidate')
        print('Full official before and after costs:',result['before'],result['after'])

if __name__=='__main__':
    challenge(*map(Path,sys.argv[1:]))
