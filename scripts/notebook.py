"""Generate the self-contained Kaggle component experiment from reviewed source."""
from pathlib import Path
import json
import hashlib
root = Path(__file__).resolve().parents[1]
paths = ['configs/v217.toml', 'src/arithmetic/v213.py', 'src/arithmetic/sparse.py',
         'src/arithmetic/LICENSE', 'src/verification/replay.py', 'src/dqi/experiment.py',
         'src/dqi/native_series.py', 'src/compiler/builder.py', 'src/verification/intake.py']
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
"""
intro = """# V217 sparse fifth-power circuit
Run on Python 3.11+ with the standard library. The experiment reproduces the V213 fifth power, emits V217 and checks both against independent polynomial arithmetic on every field input. The output contains component costs. Integrating this circuit requires a same-source stride-four product in the executed DQI generator and full official verification.
    
V213 was supplied under Apache-2.0 and credits Syed Asad Ali. V217 changes the interpolation support and reuses its emitter. The bundled source includes the license."""
cells = [dict(cell_type='markdown',metadata={},source=intro.splitlines(True)),
         dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(True))]
for c in cells:
    c['id']=hashlib.sha256(''.join(c['source']).encode()).hexdigest()[:12]
nb=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3')))
(root/'notebooks/V217_Sparse_Fifth.ipynb').write_text(json.dumps(nb,indent=1)+'\n')
