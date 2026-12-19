"""Build the offline Kaggle runner only for the reviewed V231 output."""
import base64
import hashlib
import json
import zlib
from pathlib import Path

from scripts.v231_release import ROOT, INVERTER, CHEM, NPZ
from src.verification.publication import verify_archive


def bundle():
    paths = ['scripts/v231_control.py','scripts/v231_release.py','src/invsqrt/v231_early.py',
             'src/chemistry/v231_refit.py','configs/official-pins.json','receipts/v222-verified.json']
    paths.extend('src/verification/'+n+'.py' for n in ('official_runner_v164','intake','package','publication','v231_package'))
    paths.extend('research/public_frontier/v231/'+n for n in ('sources.json','weights.json','NOTICE','LICENSE'))
    files = {p:(ROOT/p).read_text() for p in paths}
    for pkg in ('scripts','src','src/verification','src/invsqrt','src/chemistry'):
        files[pkg+'/__init__.py'] = ''
    return zlib.compress(json.dumps(files,ensure_ascii=False).encode(),9)


def cell(kind,source):
    c = dict(cell_type=kind,metadata={},source=source.splitlines(keepends=True))
    if kind=='code':
        c.update(execution_count=None,outputs=[])
    return c


def notebook():
    data = bundle()
    title = """# V231 · Earlier measurement and chemistry replay

Attach the official Google VQCC competition and the **original V222 submission.zip** as a private input. Rename it to `v222.bin` before upload if Kaggle unpacks ZIP files. Run All on Linux CPU with Internet off. Allow several GB of free space and time for ten full native checks. The notebook checks the original archive and all 18 members.

Syed Asad Ali is the original circuit builder. The inverter adapts varianceofx, Atakan Aldemir and Roman M. Roman M supplied the refit and fitted weights. V222 supplies the unchanged DQI and 15 loaders. This is public-derived work. The full credits, Apache license, checkpoints and Python source are embedded and extracted under `v231-source-*`.

Only a strict local gain on the default workload and fixed holdout 231083 publishes `/kaggle/working/submission.zip`. Keep the separate verification logs. No submission API is called. Local scores cannot establish a public score or prize eligibility.
"""
    boot = """import base64, hashlib, json, os, subprocess, sys, tempfile, zlib
from pathlib import Path
working = Path('/kaggle/working')
mount = Path('/kaggle/input')
official = mount/'competitions/google-verifiable-quantum-circuit-compilation'
src = Path(tempfile.mkdtemp(dir=working,prefix='v231-source-'))
if os.path.lexists(working/'submission.zip'):
    (working/'submission.zip').replace(src/'previous-portfolio.zip')
"""
    b64 = base64.b64encode(data).decode()
    lines = [repr(b64[i:i+10000]) for i in range(0,len(b64),10000)]
    boot += "data = base64.b64decode(\n"+"\n".join(lines)+")\n"
    boot += f"if hashlib.sha256(data).hexdigest() != '{hashlib.sha256(data).hexdigest()}': raise ValueError('Payload changed')\n"
    boot += """for name, text in json.loads(zlib.decompress(data)).items():
    p = src/name
    if not p.resolve().is_relative_to(src): raise ValueError(name)
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(text)
env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONPATH=str(src))
subprocess.run([sys.executable,'-u','-m','scripts.v231_release',official,mount,working],cwd=src,env=env,check=True)
"""
    compile(boot,'V231','exec')
    return json.dumps(dict(nbformat=4,nbformat_minor=4,metadata=dict(
        kernelspec=dict(name='python3',display_name='Python 3',language='python')),
        cells=[cell('markdown',title),cell('code',boot)]),ensure_ascii=False).encode()


def build(directory):
    pub = json.loads((directory/'publication.json').read_text())
    review = json.loads((directory/'review.json').read_text())
    base = json.loads((ROOT/'receipts/v222-verified.json').read_text())['archive']['members']
    expected = {**base, 'invsqrt.kmb':INVERTER, NPZ:CHEM}
    if pub['members'] != expected or verify_archive(Path(pub['path']), expected)!=pub['sha256']:
        raise ValueError('Missing verified release')
    if any(p['local']['before'] >= p['local']['after'] for p in (review,review['holdout'])):
        raise ValueError('Non-improving run')
    body = notebook()
    if len(body)>=1_000_000:
        raise ValueError('Kaggle source too large')
    (ROOT/'notebooks/V231_Submission_First.ipynb').write_bytes(body)
    print(len(body),hashlib.sha256(body).hexdigest())


if __name__=='__main__':
    import sys
    build(Path(sys.argv[1]))
