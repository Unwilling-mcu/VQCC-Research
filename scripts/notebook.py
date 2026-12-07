"""Generate a self-contained, offline Kaggle research notebook."""
from pathlib import Path
import hashlib
import json
root = Path(__file__).resolve().parents[1]
modules = ['src/arithmetic/v213.py','src/arithmetic/sparse.py','src/arithmetic/LICENSE',
           'src/verification/replay.py','src/dqi/experiment.py','src/dqi/native_series.py',
           'src/compiler/builder.py','src/verification/intake.py','src/verification/package.py',
           'src/verification/official_runner_v164.py','src/verification/portfolio.py',
           'src/verification/public_candidate.py','src/verification/discovery.py',
           'src/verification/kaggle.py','src/chemistry/reflect.py','src/invsqrt/lifetimes.py',
           'configs/v217.toml','configs/campaign.json','configs/official-pins.json','baseline/members.json']
modules.extend(str(p.relative_to(root)) for p in sorted((root/'research/public_frontier/combo_m4').iterdir()))
modules.extend(str(p.relative_to(root)) for p in sorted((root/'research/public_frontier/series').iterdir()) if p.is_file())
intro = """# V217 · Verifiable quantum circuit compilation

Attach the official competition data and the notebook output or dataset containing the accepted 33.61999 portfolio. Select **Run All**. Loose members, ZIP archives with directory prefixes, and nested submission.zip files are discovered by content hash. The circuit assembly, license notices, arithmetic compiler and research code are bundled here. Internet access is unnecessary.

The portable experiment compares V213 and V217 over all 4,096 field inputs. Kaggle then runs full native verification of the protected portfolio and tests chemistry normalization, inverse-square-root scratch reuse and the reproduced public inverse-square-root circuit. The DQI arithmetic result is a component experiment. The protected decoder is carried into portfolio comparisons. The output directory contains a receipt on failure or success. A submission.zip is created for manual review only when the full official results and exact archived hashes pass and the cost product improves by at least 0.01%.

The combo-m4 circuit credits team ThemBones, Syed Asad Ali, the kit authors and Almond Labs; complete upstream credits and license texts are embedded. V213 is supplied under Apache-2.0. Source and measured results are in the project pull request."""
setup = """import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
MOUNT = Path('/kaggle/input')
OFFICIAL = MOUNT/'competitions/google-verifiable-quantum-circuit-compilation'
WORKING = Path('/kaggle/working')
ON_KAGGLE = MOUNT.is_dir() and WORKING.is_dir()
workspace = tempfile.TemporaryDirectory()
project = Path(workspace.name)
"""
bundle = 'sources = '+repr({p:(root/p).read_text() for p in modules})+'''
for name, content in sources.items():
    path = project/name
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(content)
'''
run = """def execute(python, module, *args):
    subprocess.run([python, '-m', module, *map(str,args)],cwd=project,check=True)

python = sys.executable
if ON_KAGGLE:
    # The native build is tied to the organizer's CPython ABI.
    choices = [sys.executable, shutil.which('python3.13'), '/usr/bin/python3.13', '/usr/local/bin/python3.13']
    for choice in dict.fromkeys(x for x in choices if x and Path(x).is_file()):
        probe = subprocess.run([choice,'-c','import sys; sys.path.insert(0,sys.argv[1]); import numpy,kickmix; print(kickmix.__file__)',str(OFFICIAL/'kickmix')],
                               capture_output=True,text=True)
        if probe.returncode==0 and Path(probe.stdout.strip()).resolve().is_relative_to((OFFICIAL/'kickmix').resolve()):
            python=choice
            break
    else:
        failure=Path(tempfile.mkdtemp(prefix='v217-',dir=WORKING))/'receipt.json'
        failure.write_text(json.dumps({'status':'NATIVE_RUNTIME_UNAVAILABLE','official_path':str(OFFICIAL),'interpreters_tried':choices,'submission_created':False},indent=2))
        print('Research receipt:',failure)
        raise RuntimeError('Attach the official competition data and use its supported CPython runtime.')
execute(python, 'src.dqi.experiment')
if os.environ.get('VQCC_RITHVIK_ZIP'):
    execute(python,'src.dqi.native_series',Path(os.environ['VQCC_RITHVIK_ZIP']).resolve())
if ON_KAGGLE:
    execute(python,'src.verification.kaggle',MOUNT,OFFICIAL,WORKING)
"""
cells=[]
for kind,source in [('markdown',intro),('code',setup),('code',bundle),('code',run)]:
    cell=dict(cell_type=kind, metadata={}, source=source.splitlines(True),
              id=hashlib.sha256(source.encode()).hexdigest()[:12])
    if kind=='code':
        cell.update(outputs=[],execution_count=None)
    cells.append(cell)
nb=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3')))
(root/'notebooks/V217_Sparse_Fifth.ipynb').write_text(json.dumps(nb,indent=1)+'\n')
