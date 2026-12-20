"""Restore only the byte-identical, previously verified V231 archive.

Run from a checkout with Python 3.11+ and NumPy. Supply the private original
V222 ZIP. Only a public inverter is downloaded. No upload or verifier API.
"""
from base64 import b64decode
import json
import lzma
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import urlopen
import zipfile

from scripts.v231_release import ROOT, NPZ, INVERTER, CHEM, find_archive, unroll, require, sha
from src.verification.publication import verify_archive, submission_run

URL = ('https://api.kaggle.com/v1/datasets/download/manwithacat/vqcc-apache-public-picks/'
       'circuits%2Finvsqrt%2F6b4fea0dd9f2.kmb?datasetVersionNumber=58')


def weights(original, out):
    import numpy as np
    data = json.loads((ROOT/'research/public_frontier/v231/weights.json').read_bytes())
    def bits(key):
        raw = lzma.decompress(b64decode(data[key]))
        return np.frombuffer(raw,dtype='<u8').reshape(9,128,45)
    fit = (bits('START') ^ bits('FIT_XOR')).view('<f8')
    with np.load(original,allow_pickle=False) as z:
        arrays = dict(z)
    arrays.update(W=fit[:,:-1],H2_I=fit[:,-1])
    with zipfile.ZipFile(out,'x') as z:
        for name in ('U','W','H2_I','H1_I','Hsym_lower','tree_edges','angle_words'):
            entry = zipfile.ZipInfo(name+'.npy')
            entry.create_system = 0
            a = arrays[name]
            with z.open(entry,'w',force_zip64=True) as f:
                np.lib.format.write_array(f,np.ascontiguousarray(a) if a.ndim else a,allow_pickle=False)
    require(sha(out)==CHEM,'Unknown chemistry serialization')


def restore(original, output, local_inverter=None):
    original = original.resolve()
    output = output.resolve()
    require(original.is_file() and original != output/'submission.zip','Supply a separate V222 file')
    output.mkdir(parents=True,exist_ok=True)
    require(not (output/'submission.zip').exists(),'Use a fresh destination')
    with submission_run(output,'restore-') as pub, tempfile.TemporaryDirectory(dir=pub.logs) as tmp:
        evidence = json.loads((ROOT/'receipts/v231-release.json').read_bytes())
        baseline = json.loads((ROOT/'receipts/v222-verified.json').read_bytes())['archive']
        members = {**baseline['members'],'invsqrt.kmb':INVERTER,NPZ:CHEM}
        require(evidence['archive']['members']==members,'Member set')
        for panel in ('default','holdout'):
            m = evidence['totals'][panel]
            require(m['V231']>m['V222'],'No verified gain')
        src, dst = Path(tmp)/'base',Path(tmp)/'rebuilt'
        unroll(find_archive(original,baseline['sha256']),src,dst,baseline['members'])
        inv = dst/'invsqrt.kmb'
        with (local_inverter.open('rb') if local_inverter else urlopen(URL, timeout=120)) as f:
            inv.write_bytes(f.read(302069))
        require(sha(inv)==INVERTER,'Inverter mismatch')
        weights(src/NPZ,dst/NPZ)
        staged = pub.logs/'restored.zip'
        with zipfile.ZipFile(staged,'x') as z:
            for name in sorted(members):
                with (dst/name).open('rb') as f, z.open(zipfile.ZipInfo(name),'w',force_zip64=True) as g:
                    shutil.copyfileobj(f,g)
        digest = verify_archive(staged,members)
        require(digest==evidence['archive']['sha256'],'Reconstruction differs from verified archive')
        pub.result = staged,digest,members
        print('Restored verified SHA-256',digest)


if __name__=='__main__':
    restore(*map(Path,sys.argv[1:]))
