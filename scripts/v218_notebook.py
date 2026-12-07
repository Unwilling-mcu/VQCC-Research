"""Generate the standalone notebook from a traced public decoder source tree."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import tarfile
import lzma

ROOT=Path(__file__).resolve().parents[1]
NAME='V218_Full_Decoder_Integration.ipynb'
MODULES=['src/dqi/'+n+'.py' for n in ('v218_arithmetic','v218_trace','v218_build','v218_campaign','v218_native_test')]
MODULES+=['src/verification/'+n+'.py' for n in ('discovery','intake','official_runner_v164','package','portfolio')]
MODULES+=['src/compiler/builder.py','src/arithmetic/v213.py','src/arithmetic/sparse.py','src/arithmetic/LICENSE',
          'baseline/members.json','configs/official-pins.json','research/public_frontier/v218/README.md']
INTRO="""# V218 · Full Decoder Arithmetic Integration

For offline use, upload [V218_decoder_fixtures.bin](https://raw.githubusercontent.com/Unwilling-mcu/VQCC-Research/7dabffe6d5822aafcb743c8ca1eab5c49e25bb94/research/public_frontier/v218/V218_decoder_fixtures.bin) as a Kaggle dataset file and attach it via Add Input. With Internet enabled, the notebook can download the same pinned file automatically. It contains the public generator's JSON fixtures.

Attach the official Google VQCC competition data and the accepted 33.61999 output or dataset, then **Run All** on a CPU notebook. The notebook includes the licensed decoder source, arithmetic implementations, and notices. Allow several GB of scratch space for the complete emitted circuit and intermediate text passes.

This build replaces the inverse-trace phase inside the full Reed–Solomon decoder. It computes the third, fifteenth and 255th powers of a field element and applies a trilinear phase. The middle step uses the sparse GF(4096) fifth power. The 70 syndrome registers and all 4,095 phase-mask registers are compiled. The inverse-square-root and chemistry members come from the exact protected portfolio.

The full default verifier and a prespecified independent 102,400-shot DQI holdout compare the candidate with the protected decoder. The selected portfolio can be packaged only on a material cost reduction in both comparisons, reduced paired Q²T, and full official passes for every selected task. All results are local competition-verifier measurements. There is no submission API call. See the output v218-* directory for the report."""
SETUP="""import base64, hashlib, io, json, lzma, os, shutil, subprocess, sys, tarfile, tempfile
from pathlib import Path
mount = Path('/kaggle/input')
official = mount/'competitions/google-verifiable-quantum-circuit-compilation'
working = Path('/kaggle/working')
scratch = tempfile.TemporaryDirectory()
project = Path(scratch.name)
"""
RUN="""payload=lzma.decompress(base64.b64decode(encoded,validate=True))
if hashlib.sha256(payload).hexdigest()!=tar_sha256:
    raise ValueError('Decoder source capsule digest mismatch')
fixture_name='V218_decoder_fixtures.bin'
fixture_digest='71e49a06e9dbcfec1468cbc1a5a0d14a627447e426c372ecd34b4b91fc9cabd4'
fixture_url='https://raw.githubusercontent.com/Unwilling-mcu/VQCC-Research/7dabffe6d5822aafcb743c8ca1eab5c49e25bb94/research/public_frontier/v218/'+fixture_name
fixture_names={name for name in source_hashes if name.startswith('decoder/') and name.endswith('.json')}
def unpack(payload, expected):
    with tarfile.open(fileobj=io.BytesIO(payload),mode='r:') as archive:
        seen=set()
        for member in archive:
            dest=project/member.name
            if (not member.isfile() or Path(member.name).is_absolute() or '..' in Path(member.name).parts
                    or member.name in seen or member.name not in expected):
                raise ValueError(member.name)
            content=archive.extractfile(member).read()
            if hashlib.sha256(content).hexdigest()!=source_hashes[member.name]:
                raise ValueError('Source mismatch '+member.name)
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(content)
            seen.add(member.name)
        if seen!=set(expected):
            raise ValueError('Incomplete source capsule')
unpack(payload,set(source_hashes)-fixture_names)
def load_fixtures():
    import urllib.request
    for path in mount.rglob(fixture_name):
        if path.is_file() and path.stat().st_size==5151204:
            data=path.read_bytes()
            if hashlib.sha256(data).hexdigest()==fixture_digest:
                return data
    try:
        with urllib.request.urlopen(fixture_url,timeout=30) as response:
            data=response.read(5151205)
    except OSError as exc:
        raise RuntimeError('Attach '+fixture_name+' as a Kaggle input, then select Run All. Download: '+fixture_url) from exc
    if hashlib.sha256(data).hexdigest()!=fixture_digest:
        raise ValueError('Unexpected fixture data. Attach the pinned file: '+fixture_url)
    return data
unpack(lzma.decompress(load_fixtures()),fixture_names)
del payload,encoded
def launch():
    if not official.is_dir() or not working.is_dir():
        print('Source unpacked. Full native run requires the official Kaggle mount and accepted portfolio.')
        return
    pins=json.loads((project/'configs/official-pins.json').read_text())
    with (official/'kickmix/kickmix.so').open('rb') as runtime:
        if hashlib.file_digest(runtime,'sha256').hexdigest()!=pins['kickmix/kickmix.so']:
            raise ValueError('Unexpected organizer runtime digest')
    for py in dict.fromkeys([sys.executable,shutil.which('python3.13'),'/usr/bin/python3.13','/usr/local/bin/python3.13']):
        if py and Path(py).is_file():
            probe=subprocess.run([py,'-I','-c','import sys;sys.path.insert(0,sys.argv[1]);import numpy,kickmix;print(kickmix.__file__)',str(official/'kickmix')],capture_output=True,text=True)
            if probe.returncode==0 and Path(probe.stdout.strip()).resolve().is_relative_to((official/'kickmix').resolve()):
                break
    else:
        raise RuntimeError('The supplied Kickmix runtime requires a compatible Python with NumPy.')
    subprocess.run([py,'-c','from src.dqi.v218_campaign import campaign;from pathlib import Path;import sys;campaign(*map(Path,sys.argv[1:]))',str(official),str(mount),str(working)],cwd=project,check=True)
launch()
"""

def generate(tree):
    files={f:(ROOT/f).read_bytes() for f in MODULES}
    for p in sorted(tree.rglob('*')):
        if p.is_file():
            files['decoder/'+p.relative_to(tree).as_posix()]=p.read_bytes()
    records={k:hashlib.sha256(v).hexdigest() for k,v in sorted(files.items())}
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w') as archive:
        for name,data in sorted(files.items()):
            if name.startswith('decoder/') and name.endswith('.json'):
                continue
            info=tarfile.TarInfo(name)
            info.size=len(data)
            archive.addfile(info,io.BytesIO(data))
    data=buf.getvalue()
    encoded=base64.b64encode(lzma.compress(data,preset=6)).decode()
    bundle='source_hashes = '+repr(records)+'\ntar_sha256 = '+repr(hashlib.sha256(data).hexdigest())+'\nencoded = (\n'+''.join('    '+repr(encoded[i:i+100])+'\n' for i in range(0,len(encoded),100))+')\n'
    cells=[]
    for kind,source in [('markdown',INTRO),('code',SETUP),('code',bundle),('code',RUN)]:
        c=dict(cell_type=kind,metadata={},id=hashlib.sha256(source.encode()).hexdigest()[:12],source=source.splitlines(True))
        if kind=='code':
            c.update(execution_count=None,outputs=[])
        cells.append(c)
    nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3')),cells=cells)
    content=json.dumps(nb,indent=1)+'\n'
    if len(content.encode())>=1_000_000:
        raise ValueError('Notebook exceeds Kaggle source limit')
    (ROOT/'notebooks'/NAME).write_text(content)
    (ROOT/'research/public_frontier/v218/source-manifest.json').write_text(json.dumps(records,indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_tree',type=Path)
    generate(parser.parse_args().source_tree)
