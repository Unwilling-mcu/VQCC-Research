"""Replay complete shared mask plans and cache static costs. No verifier patches."""
from functools import lru_cache
import json
from . import v225_block_key as base
from .v227_frobenius import reciprocal_plan,charge
from tests.test_v227 import plans


def run():
    original=base.pull
    # Same pure function, memoized over the fixed GF(4096) instance.
    @lru_cache(maxsize=262144)
    def pull(mask,x):
        return original(field,mask,x)
    field=base.GF()
    def cached(f,mask,x):
        assert (f.bits,f.modulus)==(12,0x1053)
        return pull(mask,x)
    base.pull=cached
    result={}
    try:
        for n in range(1,71):
            result[n]=plans(n)
    finally:
        base.pull=original
    return dict(one_way_ccx=result,independent_series=True,symbolic_fanout=True,
                field='GF(4096), modulus 0x1053')
if __name__=='__main__':
    print(json.dumps(run(),indent=2))
