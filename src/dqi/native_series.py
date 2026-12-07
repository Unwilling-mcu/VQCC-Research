"""Paired native series-reciprocal checks on hash-pinned generator code."""
import json
import sys
import tempfile
import zipfile
from pathlib import Path
from unittest.mock import patch
from ..compiler.builder import xor_fifth
from ..arithmetic.v213 import emit_into_builder
from ..verification.intake import digest, inspect_zip

KIT = '32b1b2f12a5c96eddd0b7fde53a1b100a22ff9d8d756336d031c42a50da847a5'
ENGINE = 'c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'

def run(archive):
    if digest(archive) != KIT:
        raise ValueError('Unexpected release')
    entries = inspect_zip(archive)
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(archive) as z:
        for name in ('quantum_reciprocal.py','field_tensor.py','kickmix.so'):
            member = next(n for n in entries if n.endswith('/'+name))
            if name=='kickmix.so' and entries[member]!=ENGINE:
                raise ValueError('Engine mismatch')
            (Path(tmp)/name).write_bytes(z.read(member))
        sys.path.insert(0,tmp)
        return checks()


def checks():
    import quantum_reciprocal as generator
    original = generator.xor_frobenius_product
    def dense(builder,left,right,target,degree,exponent):
        if degree==12 and exponent in (2,4,16) and tuple(left)==tuple(right):
            return emit_into_builder(builder,left,target,exponent)
        return original(builder,left,right,target,degree,exponent)

    def specialized(builder,left,right,target,degree,exponent):
        if degree==12 and exponent==4 and tuple(left)==tuple(right):
            return xor_fifth(builder,left,target)
        return dense(builder,left,right,target,degree,exponent)

    reports = {}
    for name, implementation in [('upstream',original),('v213',dense),('v217',specialized)]:
        with patch.object(generator,'xor_frobenius_product',implementation):
            reports[name] = generator.run_checks()
    return dict(**reports, full_decoder_verified=False)


def bundled(engine):
    if digest(engine/'kickmix.so') != ENGINE:
        raise ValueError('Engine mismatch')
    directory=Path(__file__).resolve().parents[2]/'research/public_frontier/series'
    sys.path[:0]=[str(directory),str(engine)]
    return checks()


if __name__=='__main__':
    path=Path(sys.argv[1])
    print(json.dumps(bundled(path) if path.is_dir() else run(path),indent=2))
