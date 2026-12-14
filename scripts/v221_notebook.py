"""Build V221 using the pinned, redistributable V218 source capsule."""
import ast
import base64
import hashlib
import json
import lzma
from pathlib import Path
from v218_notebook import ROOT, RUN as decoder_setup
from v219_notebook import RUN as bootstrap

intro="""# V221 · Algorithmic breakthrough search

Attach the official competition data and the exact V220 portfolio. Run All with a CPU runtime. The notebook screens a nonlinear inverter schedule and synthesizes all 15 chemistry loaders. It uses the recorded complete DQI build by default. Set REBUILD_DQI to True for a fresh build with the embedded generator and [pinned fixture data](https://raw.githubusercontent.com/Unwilling-mcu/VQCC-Research/7dabffe6d5822aafcb743c8ca1eab5c49e25bb94/research/public_frontier/v218/V218_decoder_fixtures.bin). Only this optional rebuild needs the fixture upload or Internet access.

The protected score is 33.62335 on Kaggle. The December 14 snapshot lists first place at 36.40105 and sixth at 35.03188. The V220 local control scored 33.5738728519. No V221 gain is established.

For a structurally improved challenger attach the earlier 33.61999 portfolio for full baseline verification. Default and independent paired checks gate publication. A successful run prints READY_TO_SUBMIT /kaggle/working/submission.zip. Rejected runs save their receipt under v221-* and retire stale archives. No entry is submitted automatically."""
setup="""import base64, hashlib, io, json, lzma, os, shutil, subprocess, sys, tarfile, tempfile, fcntl
from pathlib import Path
REBUILD_DQI = False
mount=Path('/kaggle/input')
working=Path('/kaggle/working')
scratch=tempfile.TemporaryDirectory()
project=Path(scratch.name)
"""

def generate():
    original=json.loads((ROOT/'notebooks/V218_Full_Decoder_Integration.ipynb').read_text())
    assigns=ast.parse(''.join(original['cells'][2]['source'])).body
    capsule={a.targets[0].id:ast.literal_eval(a.value) for a in assigns}
    names=['src/verification/'+n+'.py' for n in ['official_runner_v164','intake','portfolio','package','discovery','publication','v221_campaign']]
    names+=['src/invsqrt/v221.py','src/invsqrt/v221_digits.py','src/chemistry/v221_qrom.py','src/dqi/v221_pebble.py','src/dqi/v221_check.py',
            'baseline/members.json','configs/official-pins.json','receipts/v220-verified.json','receipts/v221-board.json',
            'receipts/v221-decoder.json','research/public_frontier/v221.json','research/public_frontier/v220/NOTICE',
            'research/public_frontier/v220/LICENSE','research/public_frontier/v219_invsqrt/NOTICE']
    sources={p:(ROOT/p).read_text() for p in names}
    bundle=base64.b64encode(lzma.compress(json.dumps(sources).encode())).decode()
    source='sources=json.loads(lzma.decompress(base64.b64decode('+repr(bundle)+')))\n'
    capsule_text='\n'.join(k+'='+repr(v) for k,v in capsule.items())+'\n'
    restore=decoder_setup.split('def launch():')[0]
    launch=bootstrap[bootstrap.index('for name, source'):].replace('v219_campaign','v221_campaign')
    launch=launch.replace('run(*map(Path,sys.argv[1:]))','run(*map(Path,sys.argv[1:4]),rebuild=sys.argv[4]=="True")').replace('str(working)],cwd','str(working),str(REBUILD_DQI)],cwd').replace('accepted portfolio','V220 portfolio')
    from textwrap import indent
    body='''if working.is_dir():
    stale=working/'submission.zip'
    if os.path.lexists(stale):
        stale.replace(Path(tempfile.mkdtemp(dir=working,prefix='v221-previous-'))/'previous-portfolio.zip')
if REBUILD_DQI:
'''+indent(restore,'    ')+launch
    code="""from contextlib import nullcontext
with ((working/'.v221.lock').open('a+b') if working.is_dir() else nullcontext()) as lock:
    if lock is not None:
        fcntl.flock(lock,fcntl.LOCK_EX)
"""+indent(body,'    ')
    cells=[]
    for kind,text in [('markdown',intro),('code',setup),('code',source+capsule_text),('code',code)]:
        c=dict(cell_type=kind,metadata={},source=text.splitlines(True),id=hashlib.sha256(text.encode()).hexdigest()[:12])
        if kind=='code':
            compile(text,'V221','exec')
            c.update(outputs=[],execution_count=None)
        cells.append(c)
    content=json.dumps(dict(nbformat=4,nbformat_minor=5,metadata=original['metadata'],cells=cells),indent=1)+'\n'
    print(len(content.encode()))
    assert len(content.encode())<1_000_000
    (ROOT/'notebooks/V221_Algorithmic_Breakthrough.ipynb').write_text(content)

if __name__=='__main__':
    generate()
