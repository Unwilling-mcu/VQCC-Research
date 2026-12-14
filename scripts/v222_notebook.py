"""Build an offline V222 notebook with assembly, coefficient differences and notices."""
import base64
import hashlib
import json
import lzma
import textwrap
from v219_notebook import ROOT, RUN

INTRO="""# V222 · Mathematical breakthrough search

Attach the official competition, the verified V220 ZIP and the earlier accepted 33.61999 portfolio. Select Run All on a CPU notebook. V219's public score is 33.62335. This run keeps the exact V220 DQI and inverter and reconstructs the credited public chemistry benchmark from six assembly files and array differences. Its local result cannot predict a public draw.

Two original Euclidean decoder models check the syndrome, values and phase against independent field arithmetic. Their estimated arithmetic costs excluded them from submission. Only the public chemistry change advances to full default and paired verification at seed 222731. Successful runs print READY_TO_SUBMIT /kaggle/working/submission.zip. Review the v222-* logs for costs, provenance and hashes. There is no automatic submission."""
def generate():
    names=['src/verification/'+n+'.py' for n in ('official_runner_v164','discovery','intake','package','portfolio','publication','v222_campaign','v222_runner')]
    names+=['src/dqi/v222.py','src/chemistry/v222.py','baseline/members.json','configs/official-pins.json',
            'receipts/v220-verified.json','receipts/v222-verified.json','receipts/v222-euclid.json','receipts/v222-stages.json','receipts/v222-sample.json',
            'research/public_frontier/v219_invsqrt/NOTICE','research/public_frontier/v219_invsqrt/Flouro-NOTICE.txt',
            'research/public_frontier/v220/NOTICE']
    names+=sorted(str(f.relative_to(ROOT)) for f in (ROOT/'research/public_frontier/v222').glob('*'))
    files={n:(ROOT/n).read_text() for n in names}
    blob=lzma.compress(json.dumps(files,ensure_ascii=False).encode(),preset=6)
    start="""import base64, hashlib, json, lzma, tempfile, os, fcntl
from pathlib import Path
from contextlib import nullcontext
working=Path('/kaggle/working')
with ((working/'.v222.lock').open('a+b') if working.is_dir() else nullcontext()) as lock:
    if lock is not None:
        fcntl.flock(lock,fcntl.LOCK_EX)
        stale=working/'submission.zip'
        if os.path.lexists(stale):
            stale.replace(Path(tempfile.mkdtemp(dir=working,prefix='v222-previous-'))/'previous-portfolio.zip')
"""
    load=f"payload=base64.b64decode({base64.b64encode(blob).decode()!r},validate=True)\nif hashlib.sha256(payload).hexdigest()!={hashlib.sha256(blob).hexdigest()!r}: raise ValueError('Source digest mismatch')\nsources=json.loads(lzma.decompress(payload))\n"
    launch=RUN.replace('v219_campaign','v222_campaign').replace('official data and accepted portfolio','official data, V220 and the earlier accepted portfolio')
    code=start+textwrap.indent(load+launch,'    ')
    compile(code,'V222','exec')
    cells=[dict(cell_type='markdown',id='instructions',metadata={},source=INTRO.splitlines(True)),
           dict(cell_type='code',id='campaign',metadata={},outputs=[],execution_count=None,source=code.splitlines(True))]
    text=json.dumps(dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python'))),indent=1)+'\n'
    print(len(text.encode()))
    assert len(text.encode())<1000000
    (ROOT/'notebooks/V222_Mathematical_Breakthrough.ipynb').write_text(text)
if __name__=='__main__':
    generate()
