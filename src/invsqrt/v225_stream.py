"""Normalized telescoping phase tables. Run with pinned Kickmix and verifier on PYTHONPATH."""
from fractions import Fraction
from math import isqrt, pi
import json
import numpy as np
import kickmix as km
from invsqrt.verify_submission_invsqrt import (
    ProblemSpecInvSqrt, reference_values, half_turns_to_units, rotation_t_count,
    validate_registers
)

SPEC = ProblemSpecInvSqrt.for_n_p(10)
P = 30
BASELINE = 60127.786384860774


def table(prefix, bit=None):
    # A parity index of one means the original exponent is even.
    def val(word, parity):
        # m=word/2^22. Round 2^P/sqrt(m*2^(1-parity)) exactly.
        return (isqrt((1 << (2*P+2+22-(1-parity))) // word) + 1) >> 1
    words = []
    for parity in range(2):
        for high in range(1 << prefix):
            start = (1 << 22) + (high << (22-prefix))
            if bit is None:
                words.append(val(start,parity))
            else:
                # Midpoint of discrete omitted prefixes, not of the entire suffix.
                mid = start + (1 << (21-prefix)) - (1 << (22-bit))
                words.append(val(mid,parity)-val(mid+(1 << (22-bit)),parity))
    return np.asarray(words,dtype=np.int64)


def plan(n,budget):
    yield n,None,table(n)
    for bit in range(n+1,22):
        k = min(bit-1,budget-bit)
        yield k,bit,table(k,bit)


def exact_ticks(xs, tables):
    shift=22-np.frexp(xs)[1].astype(np.int64)
    mantissa=(xs<<shift) & ((1<<21)-1)
    ans=np.zeros_like(xs)
    for k,i,tab in tables:
        address=(mantissa>>(21-k)) | ((shift&1)<<k)
        if i is None:
            ans+=tab[address]
        else:
            ans-=tab[address]*((mantissa>>(21-i))&1)
    return ans << (shift>>1)


def generate(tables):
    b=km.CircuitBuilder()
    b.set_max_qubits(96)
    x=b.create_quantum_register(22,'x')
    s=b.alloc_qubits(5)
    for j in reversed(range(5)):
        step=1<<j
        b.flip_if_equal(x[22-step:],0,target=s[j])
        b.left_rotate(x,step,control=s[j])
    for k,i,tab in tables:
        addr=km.array([*x[21-k:21],s[0]])
        width=int(tab.max()).bit_length()
        z=b.alloc_qubits(width)
        b.init_lookup(address=addr,table=tab.tolist(),target=z)
        stream=z
        if i is not None:
            stream=b.alloc_qubits(width)
            for j in range(width):
                b.init_and(z[j],x[21-i],stream[j])
        pad=b.alloc_qubits(10)
        rot=km.array([*stream,*pad])
        b.left_rotate(rot,s[1:])
        for j,q in enumerate(rot):
            b.z_pow(q,Fraction((1 if i is None else -1)<<j,1<<(P+9)))
        b.right_rotate(rot,s[1:])
        b.free(pad)
        if i is not None:
            for j in reversed(range(width)):
                b.del_and(z[j],x[21-i],stream[j])
            b.free(stream)
        measured=b.alloc_bits(width)
        b.hmr(z,measured)
        with b.unary_iteration(addr) as it:
            for value,match in it:
                for j in range(width):
                    if int(tab[value])>>j & 1:
                        b.cz(measured[j],match)
        b.free(measured)
        b.free(z)
    for j in range(5):
        step=1<<j
        b.right_rotate(x,step,control=s[j])
        b.flip_if_equal(x[22-step:],0,target=s[j])
    b.free(s)
    return b.finish_circuit()


def scan():
    xs=np.arange(1,SPEC.max_x+1,dtype=np.int64)
    target,tol=reference_values(SPEC,xs)
    rows=[]
    for n,budget in [(11,25),(12,25),(12,26),(13,26),(13,27),(14,27)]:
        tables=list(plan(n,budget))
        theta=exact_ticks(xs,tables).astype(np.uint64) << (64-P-10)
        error=np.abs((theta-target).view(np.int64))
        margin=tol.astype(np.int64)-error
        ratio=error/tol
        row=dict(base_prefix=n,budget=budget,entries=sum(len(t) for _,_,t in tables),
                 worst_ratio=float(ratio.max()),worst_input=int(ratio.argmax())+1,
                 margin_ticks=int(margin.min()),violations=int((margin<0).sum()))
        rows.append(row)
    return rows


def diagnostic(row,seed):
    from invsqrt.verify_submission_invsqrt import to_bits,from_bits
    tables=list(plan(row['base_prefix'],row['budget']))
    c=generate(tables)
    x,scratch=validate_registers(c,SPEC)
    rng=np.random.default_rng(seed)
    xs=np.array(sorted(set([1,SPEC.max_x,row['worst_input']]+[
        (1<<j)+delta for j in range(1,22) for delta in (-1,0,1)])))
    xs=np.r_[xs,rng.integers(1,SPEC.max_x+1,1024-len(xs))].astype(np.uint64)
    sim=km.Simulator(batch_size=len(xs),seed=seed,debug_print=False,counting_operations=True)
    sim.write_across_shots(x,to_bits(xs,SPEC.width))
    sim.do(c)
    if not np.array_equal(from_bits(sim.read_across_shots(x)),xs):
        raise AssertionError('input restoration')
    if sim.read_across_shots(scratch).any():
        raise AssertionError('scratch restoration')
    actual=np.array([half_turns_to_units(sim.read_shot_phase(i)) for i in range(len(xs))],dtype=np.uint64)
    expected=exact_ticks(xs.astype(np.int64),tables).astype(np.uint64) << (64-P-10)
    if not np.array_equal(expected,actual):
        raise AssertionError('native phase')
    stats=sim.operation_statistics()
    ccx=stats.num_toffoli_like/len(xs)
    t=stats.num_t_like/len(xs)
    nr=stats.num_z_pow(min_clifford_hierarchy_level=4)/len(xs)
    eps=pi*row['margin_ticks']/2**64/nr
    cost=(ccx+(t+nr*rotation_t_count(eps))/4)*c.num_qubits
    return dict(checked=len(xs),seed=seed,qubits=c.num_qubits,mean_ccx=ccx,mean_t=t,
                mean_general_rotations=nr,eps=eps,estimated_cost=cost,
                factor_vs_control=cost/BASELINE,phase_and_restoration='PASS')


if __name__=='__main__':
    rows=scan()
    for row in rows:
        if row['margin_ticks']>0 and row['budget']==26:
            row['diagnostics']=[diagnostic(row,s) for s in (225511,225512)]
    print(json.dumps(dict(inputs=SPEC.max_x,fraction_bits=P,control=BASELINE,
                          status='SCREEN_ONLY',official_verification=None,results=rows),indent=2))
