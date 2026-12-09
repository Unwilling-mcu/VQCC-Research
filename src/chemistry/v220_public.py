"""Rebuild the credited public chemistry control from its table and one KMX."""
import base64
import io
import json
import lzma
import shutil
from pathlib import Path

import numpy as np

from ..verification.intake import digest

SOURCE = Path(__file__).resolve().parents[2]/'research/public_frontier/v220'


def generate(original, target):
    import kickmix as km
    spec = json.loads((SOURCE/'manifest-row.json').read_text())
    shutil.copytree(original,target)
    with np.load(original/'submission.npz',allow_pickle=False) as z:
        params = {k:z[k] for k in z.files}
    for key in ('W','H2_I'):
        raw = lzma.decompress(base64.b64decode((SOURCE/(key+'.npy.xz.b64')).read_text()))
        params[key] = np.load(io.BytesIO(raw),allow_pickle=False)
    np.savez(target/'submission.npz', **params)
    if digest(target/'submission.npz') != spec['factorization_sha256']:
        raise ValueError('Public factorization did not reproduce')
    km.Circuit((SOURCE/'angle_k_11.kmx').read_text()).to_file(str(target/'angle_k_11.kmb'),format='kmb')
