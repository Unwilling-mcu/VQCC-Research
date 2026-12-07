"""Accumulate a GF(4096) fifth power on a disjoint 12-wire target."""
from ..arithmetic.sparse import compile_fifth
from ..arithmetic.v213 import emit
from functools import cache

@cache
def fifth_gates():
    terms, linear, _ = compile_fifth()
    return tuple(emit(terms, linear))

def xor_fifth(builder, source, target):
    wires = tuple(source) + tuple(target)
    if len(source)!=12 or len(target)!=12 or len(set(wires))!=24:
        raise ValueError('Expected two disjoint 12-wire registers')
    for op,*indices in fifth_gates():
        getattr(builder,op.lower())(*(wires[i] for i in indices))
