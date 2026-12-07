"""Generate the self-contained Kaggle component experiment from reviewed source."""
from pathlib import Path
import json
import hashlib
root = Path(__file__).resolve().parents[1]
paths = ['configs/v217.toml', 'src/arithmetic/v213.py', 'src/arithmetic/sparse.py',
         'src/arithmetic/LICENSE', 'src/verification/replay.py', 'src/dqi/experiment.py',
         'src/dqi/native_series.py', 'src/compiler/builder.py', 'src/verification/intake.py',
         'src/verification/official_runner_v164.py', 'src/verification/package.py',
         'src/verification/portfolio.py','src/verification/public_candidate.py',
         'baseline/members.json','configs/official-pins.json']
sources = {p:(root/p).read_text() for p in paths}
code = """import subprocess, tempfile, sys
from pathlib import Path
""" + 'sources = '+repr(sources) + """
with tempfile.TemporaryDirectory() as temp:
    for name, content in sources.items():
        path = Path(temp)/name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(content)
    subprocess.run([sys.executable, '-m', 'src.dqi.experiment'], cwd=temp, check=True)
    # Optional native experiment: set VQCC_RITHVIK_ZIP to the reviewed archive path.
    import os
    if os.environ.get('VQCC_RITHVIK_ZIP'):
        archive = str(Path(os.environ['VQCC_RITHVIK_ZIP']).resolve(strict=True))
        subprocess.run([sys.executable, '-m', 'src.dqi.native_series', archive], cwd=temp, check=True)
    keys = ['VQCC_OFFICIAL','VQCC_ACCEPTED_ZIP','VQCC_PUBLIC_INVSQRT','VQCC_REPORT_DIR']
    if any(os.environ.get(key) for key in keys):
        if not all(os.environ.get(key) for key in keys):
            raise ValueError('Full comparison requires ' + ', '.join(keys))
        paths = [str(Path(os.environ[key]).resolve()) for key in keys]
        subprocess.run([sys.executable,'-m','src.verification.public_candidate',*paths],cwd=temp,check=True)
"""
intro = """# V217 sparse fifth-power circuit
Run on Python 3.11+ with the standard library. The experiment reproduces the V213 fifth power, emits V217 and checks both against independent polynomial arithmetic on every field input. The output contains component costs. Integrating this circuit requires a same-source stride-four product in the executed DQI generator and full official verification.

For optional native series checks, set VQCC_RITHVIK_ZIP to archive (4).zip under Python 3.13 with NumPy. For a full Kaggle comparison, set VQCC_OFFICIAL to the official competition directory, VQCC_ACCEPTED_ZIP to the accepted archive, VQCC_PUBLIC_INVSQRT to the reproduced combo-m4 invsqrt.kmb and VQCC_REPORT_DIR to a fresh directory under /kaggle/working. The comparison keeps the protected DQI and chemistry members, runs the official full workloads and records their costs. This separate public challenger credits team ThemBones, the combo-m4 authors and Almond Labs. A passing lower-cost candidate is retained for manual review.

V213 was supplied under Apache-2.0 and credits Syed Asad Ali. V217 changes the interpolation support and reuses its emitter. The bundled source includes the license."""
cells = [dict(cell_type='markdown',metadata={},source=intro.splitlines(True)),
         dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(True))]
for c in cells:
    c['id']=hashlib.sha256(''.join(c['source']).encode()).hexdigest()[:12]
nb=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3')))
(root/'notebooks/V217_Sparse_Fifth.ipynb').write_text(json.dumps(nb,indent=1)+'\n')
