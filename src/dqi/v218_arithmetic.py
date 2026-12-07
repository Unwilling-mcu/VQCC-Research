"""Source-level arithmetic integration for the combo-m4 public decoder."""
from collections import Counter
from functools import lru_cache
from itertools import groupby
import inspect
import json
from pathlib import Path
import sys

counts=Counter()


@lru_cache(maxsize=256)
def schedule(terms):
    # Consecutive contributions using the same three pivots can keep all
    # parity views exposed. XOR differences carry each frame to its successor.
    def pivots(term):
        return tuple((m & -m).bit_length()-1 for m in term)
    def cost(order):
        frames=(0,0,0)
        n=0
        for term in order:
            masks=tuple(m^(m&-m) for m in term)
            n+=sum((a^b).bit_count() for a,b in zip(frames,masks))
            frames=masks
        return n+sum(m.bit_count() for m in frames)
    result=[]
    for p,group in groupby(sorted(terms,key=pivots),key=pivots):
        rows=list(group)
        order=min((rows,sorted(rows)),key=cost)
        result.append((p,order))
    return result


def accumulate(builder,left,right,target,terms=None):
    if terms is None:
        from field_tensor import multiplication_tensor
        terms=multiplication_tensor()
    if len(set((*left,*right,*target)))!=len(left)+len(right)+len(target):
        raise ValueError('Overlapping bilinear operands')
    caller=sys._getframe(1)
    counts[f'product/{Path(caller.f_code.co_filename).name}/{caller.f_code.co_name}/{len(left)}x{len(right)}->{len(target)}']+=1
    def transition(register,pivot,delta,fanout):
        while delta:
            bit=delta & -delta
            wire=register[bit.bit_length()-1]
            if fanout:
                builder.cx(register[pivot],wire)
            else:
                builder.cx(wire,register[pivot])
            delta^=bit
    for pivots,rows in schedule(tuple(map(tuple,terms))):
        frames=(0,0,0)
        for term in rows:
            masks=tuple(m^(m&-m) for m in term)
            for i,reg in enumerate((left,right,target)):
                transition(reg,pivots[i],frames[i]^masks[i],i==2)
            builder.ccx(left[pivots[0]],right[pivots[1]],target[pivots[2]])
            frames=masks
        for i,reg in enumerate((left,right,target)):
            transition(reg,pivots[i],frames[i],i==2)


def install(out):
    import atexit
    import kickmix as km
    import field_tensor
    import quantum_reciprocal as qr
    import npclose
    from src.compiler.builder import xor_fifth
    assert km.GF2Field(12).modulus==0x1053
    original=field_tensor.accumulate_product
    old_frob=qr.xor_frobenius_product
    def frob(builder,left,right,target,degree,exponent):
        counts[f'frobenius/{degree}/{exponent}']+=1
        if degree==12 and exponent==4 and tuple(left)==tuple(right):
            counts['same_source_fifth']+=1
            return xor_fifth(builder,left,target)
        return old_frob(builder,left,right,target,degree,exponent)
    for module in list(sys.modules.values()):
        namespace=getattr(module,'__dict__',{})
        if namespace.get('accumulate_product') is original:
            namespace['accumulate_product']=accumulate
        if namespace.get('xor_frobenius_product') is old_frob:
            namespace['xor_frobenius_product']=frob
    # A 6-bit norm is consumed, then recomputed in step 6 of the closing.
    # Retain it across inversion only where six further temporary wires fit.
    source=inspect.getsource(npclose._body)
    call="    cm = Prior.inverse_six_deferred(builder, child)"
    again="    c = init_norm(builder, norm[:6], norm[6:], i12['delta'])"
    assert source.count(call)==source.count(again)==1
    source=source.replace(call,"""    cached = None
    if builder.max_qubits - builder.num_allocated_qubits >= 12:
        cached = builder.alloc_qubits(6)
        builder.cx(child,cached)
        counts['retained_norm'] += 1
    else:
        counts['recomputed_norm'] += 1
"""+call).replace(again,"    c = cached if cached is not None else init_norm(builder,norm[:6],norm[6:],i12['delta'])")
    npclose.counts=counts
    exec(compile(source,'<V218 retained subfield norm>','exec'),npclose.__dict__)
    import os
    mode=os.environ.get('V218_TRACE','sparse')
    if mode in ('sparse','dense'):
        import phase_inverse12
        from src.dqi.v218_trace import apply
        phase_inverse12.fixed_inverse_trace12=lambda builder,source: apply(builder,source,mode)
    elif mode!='parity':
        raise ValueError('Unknown V218_TRACE mode')
    counts['same_source_fifth']=0
    atexit.register(lambda:(out/'v218-calls.json').write_text(json.dumps(dict(sorted(counts.items())),indent=2)))
