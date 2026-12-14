"""Lossless reconstruction of the credited Experiment 163 chemistry benchmark."""
import base64
import json
import lzma
import shutil
import numpy as np
from ..verification.portfolio import ROOT
from ..verification.official_runner_v164 import family_sha
from ..verification.intake import digest


def generate(source,target):
    import kickmix as km
    files=ROOT/'research/public_frontier/v222'
    spec=json.loads((files/'provenance.json').read_text())
    shutil.copytree(source,target)
    for text in files.glob('angle_k_*.txt'):
        km.Circuit(text.read_text()).to_file(str(target/(text.stem+'.kmb')),format='kmb')
    with np.load(source/'submission.npz',allow_pickle=False) as z:
        params={k:z[k] for k in z.files}
    for key,encoded in json.loads((files/'array-delta.json').read_text()).items():
        old=params[key]
        raw=lzma.decompress(base64.b64decode(encoded,validate=True))
        mask=np.frombuffer(raw,'u1').reshape(old.itemsize,old.size).T.flatten()
        params[key]=(np.frombuffer(old.tobytes(),'u1')^mask).view(old.dtype).reshape(old.shape)
    np.savez_compressed(target/'submission.npz',**params)
    if digest(target/'submission.npz')!=spec['factorization_sha256'] or family_sha(target)!=spec['sha256']:
        raise ValueError('Public family failed exact regeneration')
    return spec['sha256']
