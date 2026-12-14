"""Joint basis-row permutation and rank-factorized, two-level reversible QROM."""
from pathlib import Path
import numpy as np


def indices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length()-1
        mask ^= bit


def row_order(words, sorted_basis):
    # Only permute the 127 two-body vectors within each rho. The coefficient
    # axis and supplied U entries must move with the loaded vector.
    order=np.arange(len(words))
    if sorted_basis:
        for start in range(76,len(words),127):
            block=words[start:start+127]
            idx=np.lexsort(block[:,:5].T[::-1])
            order[start:start+len(block)]=start+idx
    return order


def coefficients(values):
    """Mobius transform on the Boolean cube, using packed output bits."""
    a=values.copy()
    axis=1
    while axis<len(a):
        for i in range(len(a)):
            if i & axis:
                a[i] ^= a[i^axis]
        axis <<= 1
    return a


def factors(nonconstant):
    """Factor binary output directions. Each independent column costs one AND."""
    basis={}
    functions=[]
    directions=[]
    for m,d in enumerate(nonconstant,1):
        for bit in sorted(basis,reverse=True):
            if d>>bit & 1:
                row,j=basis[bit]
                d ^= row
                functions[j] ^= 1<<m
        if d:
            basis[d.bit_length()-1]=d,len(functions)
            functions.append(1<<m)
            directions.append(d)
    return list(zip(functions,directions))


def assemble(delta, low):
    n=11
    width=35
    rows=[]
    def op(name,*qs):
        rows.append(name+' '+' '.join(f'q{q}' for q in qs))
    for reg,(name,wires) in enumerate([('selection',range(n))]+[
            (f'word_{i}',range(n+7*i,n+7*(i+1))) for i in range(5)]):
        for q in wires:
            rows.append(f'APPEND_TO_REGISTER q{q} r{reg}')
        rows.append(f'REGISTER r{reg} "{name}"')
    used=n+width
    mono={}
    built=[]
    bit=0
    def erase(a,b,t):
        nonlocal bit
        rows.extend([f'HMR q{t} b{bit}',f'CZ q{a} q{b} if b{bit}'])
        bit+=1
    for m in range(1,1<<low):
        k=m.bit_length()-1
        prev=m^(1<<k)
        if not prev:
            mono[m]=k
        else:
            mono[m]=used
            gate=(mono[prev],k,used)
            op('CCX',*gate)
            built.append(gate)
            used+=1
    high=list(range(low,n))
    temporary=list(range(used,used+len(high)-1))
    parity=used+len(high)-1
    if parity>=128:
        raise ValueError('ANGLE qubit cap')
    words=[sum(int(x)<<(7*j) for j,x in enumerate(row)) for row in delta]
    span=1<<low
    for start in range(0,len(words),span):
        block=words[start:start+span]
        # Extend the last partial block by its last legal value.
        values=coefficients(block+[block[-1]]*(span-len(block)))
        neg=[q for i,q in enumerate(high) if not (start>>low>>i & 1)]
        for q in neg:op('X',q)
        ladder=[]
        control=high[0]
        for q,t in zip(high[1:],temporary):
            ladder.append((control,q,t))
            op('CCX',control,q,t)
            control=t
        for i in indices(values[0]):op('CX',control,n+i)
        for f,d in factors(values[1:]):
            wires=[mono[m] for m in indices(f)]
            for q in wires:op('CX',q,parity)
            pivot,*others=[n+i for i in indices(d)]
            for q in others:op('CX',pivot,q)
            op('CCX',control,parity,pivot)
            for q in others:op('CX',pivot,q)
            for q in wires:op('CX',q,parity)
        for gate in reversed(ladder):erase(*gate)
        for q in neg:op('X',q)
    for gate in reversed(built):erase(*gate)
    return '\n'.join(rows)+'\n'


def compile_family(source,target):
    """Emit every loader for the cheapest of four deterministic full-family layouts."""
    import kickmix as km
    from dfthcsos.scoreinfra.circuits import load_circuits,recover_words_from_circuits
    with np.load(source/'submission.npz',allow_pickle=False) as z:
        params={k:z[k] for k in z.files}
    original,_,_=recover_words_from_circuits(load_circuits(source),num_vectors=1219,num_angles=75,
                                               shots_per_address=1,seed=0)
    trials=[]
    for low in (4,5):
        for sort in (False,True):
            order=row_order(original,sort)
            table=original[order]
            total=0
            peak=0
            for k in range(15):
                group=table[:,5*k:5*k+5]
                delta=group^(table[:,5*k-5:5*k] if k else 0)
                c=km.Circuit(assemble(delta,low))
                total+=int(c.operation_statistics().num_toffoli_like)
                peak=max(peak,c.num_qubits)
            trials.append(dict(low_bits=low,sorted_basis=sort,per_pass=total,loader_peak=peak))
    best=min(trials,key=lambda row:row['per_pass'])
    order=row_order(original,best['sorted_basis'])
    table=original[order]
    target.mkdir()
    for k in range(15):
        delta=table[:,5*k:5*k+5]^(table[:,5*k-5:5*k] if k else 0)
        km.Circuit(assemble(delta,best['low_bits'])).to_file(str(target/f'angle_k_{k}.kmb'),format='kmb')
    for r in range(9):
        begin=76+127*r
        local=order[begin:begin+127]-begin
        for key in ('U','W'):
            params[key][r]=params[key][r,local]
    params['angle_words']=table
    np.savez(target/'submission.npz',**params)
    check,_,_=recover_words_from_circuits(load_circuits(target),num_vectors=len(table),num_angles=75,
                                            shots_per_address=1,seed=0)
    if not np.array_equal(table,check):
        raise ValueError('Complete native forward/reverse word replay failed')
    report=dict(trials=trials,selected=best,source_per_pass=3224,all_addresses=len(table),
                projected_total_t=6422+2*best['per_pass'],target_per_pass=2824,
                eligible=best['per_pass']<=2824)
    return report
