"""Build V219 with all compiler and verification adapters embedded as plain source."""
import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = 'V219_Breakthrough_Compiler.ipynb'
MODULES = [f'src/verification/{name}.py' for name in
           ('v219_campaign','official_runner_v164','discovery','intake','package','portfolio')]
MODULES += ['src/dqi/v219.py','src/dqi/v219_slots.cpp','src/dqi/v219_cse.cpp',
            'src/chemistry/v219.py','src/chemistry/v219_channels.py','src/chemistry/v219_rank.py',
            'src/invsqrt/v219.py','src/invsqrt/v219_phase.py','baseline/members.json','configs/official-pins.json']
MODULES += ['src/invsqrt/v219_segmented.py','src/chemistry/v219_tangent.py'] + ['research/public_frontier/v219_invsqrt/'+name
           for name in ('NOTICE','Flouro-NOTICE.txt','LICENSE','invsqrt.kmx')]
INTRO = """# V219 · Full portfolio compiler

Attach the official Google VQCC competition and the dataset or notebook output containing your accepted **33.61999** portfolio. Run All on a Linux CPU notebook. The source for all three compilers is embedded. Internet access and the V218 fixture file are unnecessary. Full runs need several GB of free disk for the DQI assembly, a C++17 compiler, a Kickmix-compatible Python with NumPy, and SciPy for the constrained chemistry refit.

V219 searches for shared nonlinear products and reusable wires in DQI, affine substitutions and measurement-based erasures in invsqrt, and exact ANGLE substitutions and lower ensemble ranks in chemistry. A full default check measures each protected task. A structurally selected challenger is checked using the unchanged verifier and a prespecified common seed of 219008. The public invsqrt control descends from Syed Asad Ali's generator, with the maoxin123, Elias T.-H. Shieh and Aaron Flouro changes credited in the embedded notices. Its results are labeled separately from V219 compiler results. The output v219-*/receipt.json records selection, costs and local geometric mean. Packaging requires a verified improvement. The notebook has no submission API call."""
RUN = """import sys, shutil, tempfile, subprocess, hashlib, json
from pathlib import Path
scratch = tempfile.TemporaryDirectory()
project = Path(scratch.name)
for name, source in sources.items():
    path = project / name
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(source)
mount = Path('/kaggle/input')
working = Path('/kaggle/working')
if mount.is_dir() and working.is_dir():
    official = mount/'competitions/google-verifiable-quantum-circuit-compilation'
    if not official.is_dir():
        matches = [p.parents[2] for p in mount.rglob('verify_submission_dqi.py') if (p.parents[2]/'kickmix/kickmix.so').is_file()]
        if len(matches)!=1:
            raise RuntimeError('Attach the official VQCC competition under Add Input.')
        official = matches[0]
    pins = json.loads(sources['configs/official-pins.json'])
    with (official/'kickmix/kickmix.so').open('rb') as f:
        if hashlib.sha256(f.read()).hexdigest()!=pins['kickmix/kickmix.so']:
            raise ValueError('Unexpected Kickmix runtime')
    for py in dict.fromkeys([sys.executable,shutil.which('python3.13'),'/usr/bin/python3.13','/usr/local/bin/python3.13']):
        if py and Path(py).is_file():
            probe = subprocess.run([py,'-I','-c','import numpy,sys;sys.path.insert(0,sys.argv[1]);import kickmix;print(kickmix.__file__)',str(official/'kickmix')],capture_output=True,text=True)
            if probe.returncode == 0 and Path(probe.stdout.strip()).resolve().is_relative_to((official/'kickmix').resolve()):
                break
    else:
        raise RuntimeError('Use the organizer-supported Python runtime with NumPy.')
    subprocess.run([py,'-c','from src.verification.v219_campaign import run;from pathlib import Path;import sys;run(*map(Path,sys.argv[1:]))',str(mount),str(official),str(working)],cwd=project,check=True)
else:
    print('Sources restored. On Kaggle attach the official data and accepted portfolio, then select Run All.')
"""

def generate():
    files={p:(ROOT/p).read_text() for p in MODULES}
    cells=[]
    for kind, code in [('markdown',INTRO),('code','sources = '+repr(files)),('code',RUN)]:
        cell=dict(cell_type=kind,metadata={},source=code.splitlines(True),id=hashlib.sha256(code.encode()).hexdigest()[:12])
        if kind=='code':
            cell.update(outputs=[],execution_count=None)
        cells.append(cell)
    text=json.dumps(dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(
        kernelspec=dict(name='python3',language='python',display_name='Python 3'))),indent=1)+'\n'
    if len(text.encode())>=1_000_000:
        raise ValueError('Notebook exceeds Kaggle size limit')
    (ROOT/'notebooks'/NAME).write_text(text)

if __name__=='__main__':
    generate()
