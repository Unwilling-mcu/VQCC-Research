"""Generate a standalone Kaggle notebook below its source-size limit."""
import base64
import hashlib
import json
import lzma
from pathlib import Path
from v219_notebook import ROOT, RUN

def generate():
    names=['src/verification/'+f+'.py' for f in ('v220_runner','v220_campaign','official_runner_v164',
               'discovery','intake','portfolio','package')]
    names += ['src/chemistry/'+f+'.py' for f in ('v219','v220_contract','v220_factor','v220_public')]
    names += ['src/invsqrt/v220_width.py','src/dqi/v220_fuse.cpp','configs/official-pins.json',
              'baseline/members.json','receipts/v220-recovery.json','receipts/v220-verified.json',
              'research/public_frontier/v219_invsqrt/NOTICE','research/public_frontier/v219_invsqrt/Flouro-NOTICE.txt']
    names += [str(p.relative_to(ROOT)) for p in sorted((ROOT/'research/public_frontier/v220').glob('*')) if p.is_file()]
    sources={name:(ROOT/name).read_text() for name in names}
    packed=lzma.compress(json.dumps(sources,ensure_ascii=False).encode(),preset=6)
    load="import base64, json, lzma, hashlib\npayload = base64.b64decode("+repr(base64.b64encode(packed).decode())+")\nassert hashlib.sha256(payload).hexdigest()=="+repr(hashlib.sha256(packed).hexdigest())+"\nsources=json.loads(lzma.decompress(payload))"
    intro="""# V220 · Rank recovery compiler
Attach the official competition, the accepted 33.61999 portfolio, and the V219 verified portfolio. Run All on a CPU notebook. All compiler code, public chemistry inputs, attributions and reference verification results are embedded. The protected portfolios are private external inputs with 18 pinned hashes each.

The credited public chemistry family removes one loader Toffoli per pass. The campaign also screens original affine interpolation, multi-output factorization, inverter affine width and complete-decoder stage fusion. Default native verification checks every selected task. An independent chemistry comparison uses seed 220019. A verified cost-product reduction of at least 0.01% against V219 unlocks local ZIP creation under /kaggle/working/v220-*/. Allocation of competition prizes depends on the organizer's source and reproduction requirements."""
    code=RUN.replace('src.verification.v219_campaign','src.verification.v220_campaign').replace('official data and accepted portfolio','official data and both protected portfolios')
    cells=[]
    for kind,text in [('markdown',intro),('code',load),('code',code)]:
        c=dict(cell_type=kind,source=text.splitlines(True),metadata={},id=hashlib.sha256(text.encode()).hexdigest()[:10])
        if kind=='code':
            compile(text,'v220','exec')
            c.update(outputs=[],execution_count=None)
        cells.append(c)
    data=json.dumps(dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python'))),indent=1)+'\n'
    assert len(data.encode())<1_000_000
    (ROOT/'notebooks/V220_Rank_Recovery_Compiler.ipynb').write_text(data)

if __name__=='__main__':
    generate()
