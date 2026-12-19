"""Apache-2.0 public inverter adaptation. See research/public_frontier/v231.
Syed Asad Ali, original builder. Modified by VQCC-Research for V231.
All three upstream routines are called on the protected V222 input.
"""
from pathlib import Path
from hashlib import sha256
import time
from dataclasses import dataclass
from fractions import Fraction
from collections import Counter
from invsqrt.verify_submission_invsqrt import ProblemSpecInvSqrt, reference_values


def sha(p):
    return sha256(Path(p).read_bytes()).hexdigest()


# varianceofx. V222 has the same prefix used by the seven-control compiler.
"""Replace the arithmetic flag x<64 by two filters on normalized words."""
import io,json,hashlib
from pathlib import Path
import numpy as np
import kickmix as km

def snapshot(lines,cut,xs,seed):
    c=km.Circuit('\n'.join(lines[:cut])+'\n')
    sim=km.Simulator(batch_size=len(xs),seed=seed)
    sim.clear_for_shot()
    sim.write_across_shots(list(c.register_data['x']),((xs[None,:]>>np.arange(22)[:,None])&1).astype(bool))
    sim.do(c)
    return sim.read_across_shots([km.q(i) for i in range(36)])
def embed(v,ws):
    return sum(1<<w for j,w in enumerate(ws) if v>>j&1)
def val(mask,q):
    z=np.zeros(q.shape[1],bool)
    for j in range(36):
        if mask>>j&1:z^=q[j]
    return ~z if mask>>36&1 else z
def coordinates(q,target):
    def pack(v):return int.from_bytes(np.packbits(v,bitorder='little'),'little')
    base={}
    def red(v,m):
        while v and v.bit_length() in base:
            x,y=base[v.bit_length()]
            v^=x;m^=y
        return v,m
    for i in [36]+[j for j in range(36) if j!=18]:
        v,m=red(pack(q[i]) if i!=36 else (1<<len(target))-1,1<<i)
        if v:base[v.bit_length()]=v,m
    v,m=red(pack(target),0)
    assert not v and np.array_equal(val(m,q),target)
    return m

def flip(mask,t):
    assert not mask>>t&1
    return [f'CX q{i} q{t}' for i in range(36) if mask>>i&1]+[f'X q{t}']*(mask>>36)

def on_forms(forms,template):
    forms=list(forms)
    controls=[];prefix=[]
    for i,x in enumerate(forms):
        p=next(j for j in range(36) if x>>j&1 and j not in controls)
        controls.append(p)
        prefix+=flip(x^(1<<p),p)
        for j in range(i+1,len(forms)):
            if forms[j]>>p&1:forms[j]^=x^(1<<p)
    return prefix+[template.format(*controls)]+prefix[::-1]

def compile_flag(parent,output,solution):
    buf=io.BytesIO()
    km.Circuit.from_file(parent).to_file(buf,format='kmx')
    old=buf.getvalue().decode().splitlines()
    assert old[9133]=='CCX q32 q33 q20' and old[9455]=='CCX q18 q19 q20'
    assert old[10716]=='CCX q19 q28 q18' and old[10817]=='HMR q18 b501'
    xs=np.arange(1,256)
    q=snapshot(old,9133,xs,377)
    u=snapshot(old,10719,xs,377)
    W=solution['solution']['wires'][:-1]+[36]
    def fetch(name,keys):return [embed(solution[name][k],W) for k in keys]
    a,b,l=fetch('first','ABE')
    c,d,e,f,g=fetch('solution','ABCDE')
    P=(val(a,q)&val(b,q))^val(l,q)
    Q=(val(c,q)&val(d,q))^(val(e,q)&val(f,q))^val(g,q)
    assert np.array_equal(P&Q,xs<64)
    assert np.all(q[[32,33,28]]) and np.array_equal(u[18],xs>=64)
    assert np.array_equal(P&Q,snapshot(old,9456,xs,248)[20])
    # The old prefix computes the saturation indicator on q19.
    code=old[:9137]
    emit=code.extend
    emit(on_forms([a,b],'CCX q{} q{} q20'))
    t=flip(l,20)
    emit(t+['CCX q19 q20 q18']+t[::-1])
    emit(['HMR q19 b470','HMR q20 b471'])
    emit(on_forms([a,b],'CZ q{} q{} if b471'))
    emit(on_forms([c,d],'CCX q{} q{} q19'))
    emit(on_forms([e,f],'CCX q{} q{} q19'))
    emit(flip(g,19))
    emit(['HMR q20 b472',old[9455],old[9456],'HMR q19 b473'])
    emit(on_forms([c,d],'CZ q{} q{} if b473'))
    emit(on_forms([e,f],'CZ q{} q{} if b473'))
    emit(on_forms([g],'Z q{} if b473'))
    emit(['HMR q19 b1713'])
    emit(old[9664:10719])
    # b474 has already paid the sign of x<64. The remaining sign
    # is P restricted to the 192 unsaturated addresses in sector seven.
    aa,bb,ll=[coordinates(u[:,63:],val(m,q)[63:])for m in (a,b,l)]
    emit(on_forms([ll],'CZ q18 q{} if b474'))
    emit(on_forms([aa,bb],'CCZ q18 q{} q{} if b474'))
    end=len(code)
    emit(old[10817:])
    for seed in [377,5001]:
        assert np.array_equal(snapshot(code,end,xs,seed),snapshot(old,10817,xs,seed))
    child=km.Circuit('\n'.join(code)+'\n')
    assert child.num_qubits==36
    child.to_file(output,format='kmb')
    return dict(retained=int(P.sum()),positives=int((P&Q).sum()),remapped=[aa,bb,ll],
                operations=len(child),saved_expected_toffoli=0.5,
                sha256=hashlib.sha256(Path(output).read_bytes()).hexdigest())


solution={'first': {'count': 54, 'A': 1989491, 'B': 29601530, 'E': 1197174012, 'support': '0x42234350468402446040000081c150004ed304390d932488ffffffffffffffff'}, 'solution': {'A': 256137126, 'B': 93633005, 'C': 89909853, 'D': 285263546, 'E': 1438835960, 'wires': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 21, 22, 23, 24, 25, 26, 27, 29, 30, 31, 34, 35, 'one']}}
# Generated by flag_seven.py using the reviewed Seven Controls V2 schedule.
cut = 34622
shift = '''CX q26 q28
CX q28 q26
SWAP q33 q28
SWAP q32 q28
CCX q32 q33 q25
SWAP q32 q28
SWAP q33 q28
CX q28 q26
CX q26 q28
CX q25 q26
CX q26 q25
CX q26 q28
CX q28 q26
CX q28 q33
CX q33 q28
CCX q32 q33 q31
CX q33 q28
CX q28 q33
CX q28 q26
CX q26 q28
CX q26 q25
CX q25 q26
CX q26 q33
CX q26 q32
SWAP q28 q26
CX q33 q28
CX q33 q32
CX q32 q28
CX q32 q33
CCX q32 q33 q29
CX q32 q33
CX q32 q28
CX q33 q32
CX q33 q28
SWAP q28 q26
CX q26 q32
CX q26 q33
CX q32 q23
CX q33 q23
CX q28 q23
CX q26 q23
CX q25 q23
CX q31 q23
Z q20 if b528
Z q21 if b526
Z q21 if b528
CCX q23 q20 q34
X q35
CX q34 q35
CX q23 q35
CX q20 q35
CX q21 q35
CX q34 q20
CX q34 q0
CX q34 q4
CX q34 q6
CX q34 q14
CX q34 q16
CX q35 q21
CX q35 q1
CX q35 q5
CX q35 q7
CX q35 q15
CX q35 q17
HMR q34 b2113
CZ q23 q0 if b2113
HMR q35 b2114
CZ q23 q1 if b2114
CX q32 q23
CX q33 q23
CX q28 q23
CX q26 q23
CX q25 q23
CX q31 q23
CX q18 q12
CX q18 q10
CX q18 q4
CX q16 q10
CX q16 q8
CX q16 q2
CX q14 q8
CX q14 q6
CX q14 q0
CX q12 q18
CX q12 q14
CX q12 q10
CX q12 q8
CX q12 q4
CX q12 q2
CX q12 q0
CX q10 q18
CX q10 q14
CX q10 q12
CX q10 q6
CX q10 q2
CX q8 q18
CX q8 q14
CX q8 q4
CX q8 q0
CX q6 q18
CX q6 q16
CX q6 q14
CX q6 q10
CX q6 q8
CX q6 q4
CX q6 q2
CX q4 q16
CX q4 q14
CX q4 q12
CX q4 q8
CX q4 q6
CX q4 q2
CX q4 q0
CX q2 q14
CX q2 q6
CX q0 q12
CX q0 q4
CX q19 q13
CX q19 q11
CX q19 q5
CX q17 q11
CX q17 q9
CX q17 q3
CX q15 q9
CX q15 q7
CX q15 q1
CX q13 q19
CX q13 q15
CX q13 q11
CX q13 q9
CX q13 q5
CX q13 q3
CX q13 q1
CX q11 q19
CX q11 q15
CX q11 q13
CX q11 q7
CX q11 q3
CX q9 q19
CX q9 q15
CX q9 q5
CX q9 q1
CX q7 q19
CX q7 q17
CX q7 q15
CX q7 q11
CX q7 q9
CX q7 q5
CX q7 q3
CX q5 q17
CX q5 q15
CX q5 q13
CX q5 q9
CX q5 q7
CX q5 q3
CX q5 q1
CX q3 q15
CX q3 q7
CX q1 q13
CX q1 q5
CX q32 q23
CSWAP q23 q4 q6
CSWAP q23 q8 q10
CX q32 q23
CX q33 q23
CSWAP q23 q4 q8
CX q32 q23
CSWAP q23 q6 q10
CX q33 q23
CSWAP q23 q5 q7
CSWAP q23 q9 q11
CX q32 q23
CX q33 q23
CSWAP q23 q5 q9
CX q32 q23
CSWAP q23 q7 q11
CX q0 q35
CX q2 q35
CX q35 q0
CX q35 q2
CX q32 q23
CX q26 q23
CX q31 q23
CSWAP q23 q0 q2
CX q28 q23
CX q29 q23
CSWAP q23 q0 q35
CX q33 q23
CX q26 q23
CX q31 q23
CSWAP q23 q0 q2
CX q35 q2
CX q35 q0
CX q2 q35
CX q0 q35
CX q1 q35
CX q3 q35
CX q35 q1
CX q35 q3
CX q33 q23
CX q28 q23
CX q26 q23
CX q31 q23
CX q29 q23
CSWAP q23 q1 q3
CX q28 q23
CX q29 q23
CSWAP q23 q1 q35
CX q33 q23
CX q26 q23
CX q31 q23
CSWAP q23 q1 q3
CX q35 q3
CX q35 q1
CX q3 q35
CX q1 q35
CX q12 q35
CX q14 q35
CX q16 q35
CX q18 q35
CX q35 q12
CX q35 q14
CX q35 q16
CX q35 q18
CX q12 q14
CX q12 q18
CX q12 q35
CX q16 q14
CX q18 q14
CX q12 q14
CX q33 q23
CX q28 q23
CX q26 q23
CX q31 q23
CSWAP q23 q12 q14
CX q12 q14
CX q18 q14
CX q16 q14
CX q12 q35
CX q12 q18
CX q12 q14
CX q14 q16
CX q14 q18
CX q14 q35
CX q18 q16
CX q14 q16
CX q32 q23
CX q33 q23
CX q26 q23
CX q31 q23
CSWAP q23 q14 q16
CX q14 q16
CX q18 q16
CX q14 q35
CX q14 q18
CX q14 q16
CX q14 q18
CX q14 q16
CX q28 q23
CX q29 q23
CSWAP q23 q14 q16
CX q14 q16
CX q14 q18
CX q14 q35
CX q14 q12
CZ q32 q14 if b528
CX q32 q23
CX q33 q23
CX q31 q23
CSWAP q23 q14 q12
CX q14 q12
CX q14 q35
CX q12 q14
CX q12 q16
CX q12 q35
CX q12 q14
CZ q32 q12 if b528
CX q32 q23
CX q26 q23
CX q29 q23
CSWAP q23 q12 q14
CX q12 q14
CX q12 q35
CX q12 q16
CX q12 q14
CX q12 q14
CX q12 q16
CX q12 q18
CX q16 q14
CX q12 q14
CX q28 q23
CX q26 q23
CX q29 q23
CSWAP q23 q12 q14
CX q12 q14
CX q16 q14
CX q12 q18
CX q12 q16
CX q12 q14
CX q12 q18
CX q16 q14
CX q18 q14
CX q12 q14
CX q32 q23
CX q33 q23
CX q28 q23
CX q26 q23
CX q31 q23
CX q29 q23
CSWAP q23 q12 q14
CX q12 q14
CX q18 q14
CX q16 q14
CX q12 q18
CX q35 q12
CX q35 q14
CX q35 q16
CX q35 q18
CX q12 q35
CX q14 q35
CX q16 q35
CX q18 q35
CX q13 q35
CX q15 q35
CX q17 q35
CX q19 q35
CX q35 q13
CX q35 q15
CX q35 q17
CX q35 q19
CX q13 q15
CX q13 q19
CX q13 q35
CX q17 q15
CX q19 q15
CX q13 q15
CX q33 q23
CX q28 q23
CX q31 q23
CSWAP q23 q13 q15
CX q13 q15
CX q19 q15
CX q17 q15
CX q13 q35
CX q13 q19
CX q13 q15
CX q15 q17
CX q15 q19
CX q15 q35
CX q19 q17
CX q15 q17
CX q32 q23
CX q33 q23
CX q26 q23
CX q31 q23
CSWAP q23 q15 q17
CX q15 q17
CX q19 q17
CX q15 q35
CX q15 q19
CX q15 q17
CX q15 q19
CX q15 q17
CX q28 q23
CX q29 q23
CSWAP q23 q15 q17
CX q15 q17
CX q15 q19
CX q15 q35
CX q15 q13
CZ q32 q15 if b528
CZ q32 q15 if b526
CX q32 q23
CX q33 q23
CX q31 q23
CSWAP q23 q15 q13
CX q15 q13
CX q15 q35
CX q13 q15
CX q13 q17
CX q13 q35
CX q13 q15
CZ q32 q13 if b528
CZ q32 q13 if b526
CX q32 q23
CX q26 q23
CX q29 q23
CSWAP q23 q13 q15
CX q13 q15
CX q13 q35
CX q13 q17
CX q13 q15
CX q13 q15
CX q13 q17
CX q13 q19
CX q17 q15
CX q13 q15
CZ q32 q13 if b520
CX q28 q23
CX q26 q23
CX q29 q23
CSWAP q23 q13 q15
CX q13 q15
CX q17 q15
CX q13 q19
CX q13 q17
CX q13 q15
CX q13 q19
CX q17 q15
CX q19 q15
CX q13 q15
CZ q32 q13 if b520
CX q32 q23
CX q33 q23
CX q28 q23
CX q26 q23
CX q31 q23
CX q29 q23
CSWAP q23 q13 q15
CX q13 q15
CX q19 q15
CX q17 q15
CX q13 q19
CX q35 q13
CX q35 q15
CX q35 q17
CX q35 q19
CX q13 q35
CX q15 q35
CX q17 q35
CX q19 q35
CX q18 q16
CX q18 q14
CX q18 q12
CX q18 q6
CX q18 q0
CX q16 q18
CX q16 q14
CX q16 q12
CX q16 q6
CX q16 q4
CX q16 q2
CX q14 q18
CX q14 q16
CX q14 q12
CX q14 q10
CX q14 q6
CX q14 q4
CX q12 q18
CX q12 q16
CX q12 q14
CX q12 q10
CX q12 q8
CX q12 q6
CX q12 q4
CX q12 q0
CX q10 q18
CX q10 q16
CX q10 q14
CX q10 q12
CX q10 q8
CX q10 q4
CX q10 q2
CX q8 q18
CX q8 q14
CX q8 q12
CX q8 q10
CX q6 q18
CX q6 q4
CX q6 q2
CX q6 q0
SWAP q8 q6
CX q4 q18
CX q4 q16
CX q4 q12
CX q4 q10
CX q4 q2
CX q4 q0
CX q2 q18
CX q2 q16
CX q2 q14
CX q2 q12
CX q2 q8
CX q2 q6
CX q2 q4
CX q2 q0
CX q0 q18
CX q0 q10
CX q0 q8
CX q19 q17
CX q19 q15
CX q19 q13
CX q19 q7
CX q19 q1
CX q17 q19
CX q17 q15
CX q17 q13
CX q17 q7
CX q17 q5
CX q17 q3
CX q15 q19
CX q15 q17
CX q15 q13
CX q15 q11
CX q15 q7
CX q15 q5
CX q13 q19
CX q13 q17
CX q13 q15
CX q13 q11
CX q13 q9
CX q13 q7
CX q13 q5
CX q13 q1
CX q11 q19
CX q11 q17
CX q11 q15
CX q11 q13
CX q11 q9
CX q11 q5
CX q11 q3
CX q9 q19
CX q9 q15
CX q9 q13
CX q9 q11
CX q7 q19
CX q7 q5
CX q7 q3
CX q7 q1
SWAP q9 q7
CX q5 q19
CX q5 q17
CX q5 q13
CX q5 q11
CX q5 q3
CX q5 q1
CX q3 q19
CX q3 q17
CX q3 q15
CX q3 q13
CX q3 q9
CX q3 q7
CX q3 q5
CX q3 q1
CX q1 q19
CX q1 q11
CX q1 q9
CX q28 q23
CX q26 q23
CX q29 q23
CZ q25 q8 if b528
CZ q25 q9 if b528
CZ q26 q4 if b528
CZ q26 q5 if b528
CZ q28 q12 if b528
CZ q28 q13 if b528
CZ q29 q10 if b528
CZ q29 q11 if b528
CZ q31 q0 if b528
CZ q31 q1 if b528
CZ q31 q12 if b528
CZ q31 q13 if b528
CZ q31 q2 if b528
CZ q31 q3 if b528
CZ q31 q4 if b528
CZ q31 q5 if b528
CZ q31 q6 if b528
CZ q31 q7 if b528
CZ q32 q10 if b528
CZ q32 q11 if b528
CZ q32 q14 if b528
CZ q32 q15 if b528
CZ q32 q16 if b528
CZ q32 q17 if b528
CZ q32 q18 if b528
CZ q32 q19 if b528
CZ q32 q4 if b528
CZ q32 q5 if b528
CZ q32 q6 if b528
CZ q32 q7 if b528
CZ q33 q16 if b528
CZ q33 q17 if b528
CZ q25 q9 if b526
CZ q26 q5 if b526
CZ q28 q13 if b526
CZ q29 q11 if b526
CZ q31 q1 if b526
CZ q31 q13 if b526
CZ q31 q3 if b526
CZ q31 q5 if b526
CZ q31 q7 if b526
CZ q32 q11 if b526
CZ q32 q15 if b526
CZ q32 q17 if b526
CZ q32 q19 if b526
CZ q32 q5 if b526
CZ q32 q7 if b526
CZ q33 q17 if b526
CZ q29 q3 if b520
CZ q29 q5 if b520
CZ q31 q3 if b520
CZ q31 q5 if b520
CZ q32 q13 if b520
CZ q32 q15 if b520
CZ q32 q25 if b15
CZ q32 q33 if b15
Z q26 if b15
Z q28 if b15
CZ q32 q25 if b16
CZ q32 q28 if b16
CZ q33 q28 if b16
Z q26 if b16
CZ q32 q25 if b17
Z q26 if b17
CZ q32 q25 if b470
Z q26 if b470
CZ q32 q25 if b501
Z q26 if b501
Z q26 if b501
Z q26 if b520
CZ q33 q26 if b520
CZ q33 q26 if b528
Z q20 if b528
Z q21 if b526
Z q21 if b528
CX q29 q31
CX q29 q25
CX q29 q33
CX q29 q32
CX q31 q25
CX q31 q26
CX q31 q28
CX q31 q33
CX q31 q32
SWAP q31 q29
CX q25 q31
CX q25 q33
CX q26 q29
CX q26 q31
CX q26 q25
CX q26 q33
CX q28 q26
CX q28 q33
CX q33 q25
CX q33 q28
CX q33 q32
CX q32 q25
CX q32 q28
HMR q31 b2310
PUSH_CONDITION if b2310
CCX q29 q28 q27
CX q27 q28
X q2
X q3
CCZ q27 q2 q3
X q3
X q2
HMR q27 b2309
X q4
X q5
CCZ q29 q4 q5 if b2309
X q5
X q4
HMR q29 b2308
PUSH_CONDITION if b2308
X q28
CCX q26 q28 q22
X q28
CX q22 q28
X q6
X q7
CCZ q22 q6 q7
X q7
X q6
HMR q22 b2307
PUSH_CONDITION if b2307
X q10
X q11
CCX q25 q10 q34
CCX q34 q11 q31
Z q31 if b2310
X q8
X q9
CCZ q31 q8 q9
X q9
X q8
HMR q31 b2356
CZ q34 q11 if b2356
HMR q34 b2376
CZ q25 q10 if b2376
X q11
X q10
POP_CONDITION
BIT_INVERT b2307
PUSH_CONDITION if b2307
X q10
X q11
CCZ q25 q10 q11 if b2310
X q11
X q10
POP_CONDITION
BIT_INVERT b2307
HMR q25 b2305
X q12
X q13
CCZ q26 q12 q13 if b2305
X q13
X q12
HMR q26 b2304
X q14
X q15
CCZ q28 q14 q15 if b2304
X q15
X q14
HMR q28 b2303
X q16
X q17
CCZ q33 q16 q17 if b2303
X q17
X q16
POP_CONDITION
BIT_INVERT b2308
PUSH_CONDITION if b2308
SWAP q28 q22
HMR q22 b2307
PUSH_CONDITION if b2307
X q10
X q11
CCX q25 q10 q34
CCX q34 q11 q31
Z q31 if b2310
X q8
X q9
CCZ q31 q8 q9
X q9
X q8
HMR q31 b2356
CZ q34 q11 if b2356
HMR q34 b2376
CZ q25 q10 if b2376
X q11
X q10
POP_CONDITION
BIT_INVERT b2307
PUSH_CONDITION if b2307
X q10
X q11
CCZ q25 q10 q11 if b2310
X q11
X q10
POP_CONDITION
BIT_INVERT b2307
HMR q25 b2305
X q12
X q13
CCZ q26 q12 q13 if b2305
X q13
X q12
HMR q26 b2304
PUSH_CONDITION if b2304
X q16
X q17
CCX q33 q16 q34
CCX q34 q17 q28
Z q28 if b2307
X q14
X q15
CCZ q28 q14 q15
X q15
X q14
HMR q28 b2353
CZ q34 q17 if b2353
HMR q34 b2373
CZ q33 q16 if b2373
X q17
X q16
POP_CONDITION
BIT_INVERT b2304
PUSH_CONDITION if b2304
X q16
X q17
CCZ q33 q16 q17 if b2307
X q17
X q16
POP_CONDITION
BIT_INVERT b2304
POP_CONDITION
BIT_INVERT b2308
POP_CONDITION
BIT_INVERT b2310
PUSH_CONDITION if b2310
CX q29 q26
CCX q26 q28 q22
CX q29 q26
CX q26 q22
CX q22 q28
SWAP q28 q27
HMR q27 b2309
X q4
X q5
CCZ q29 q4 q5 if b2309
X q5
X q4
HMR q29 b2308
X q6
X q7
CCZ q22 q6 q7 if b2308
X q7
X q6
HMR q22 b2307
PUSH_CONDITION if b2307
X q10
X q11
CCX q25 q10 q34
CCX q34 q11 q31
X q8
X q9
CCZ q31 q8 q9
X q9
X q8
HMR q31 b2356
CZ q34 q11 if b2356
HMR q34 b2376
CZ q25 q10 if b2376
X q11
X q10
POP_CONDITION
HMR q25 b2305
X q12
X q13
CCZ q26 q12 q13 if b2305
X q13
X q12
HMR q26 b2304
PUSH_CONDITION if b2304
X q16
X q17
CCX q33 q16 q34
CCX q34 q17 q28
Z q28 if b2309
X q14
X q15
CCZ q28 q14 q15
X q15
X q14
HMR q28 b2353
CZ q34 q17 if b2353
HMR q34 b2373
CZ q33 q16 if b2373
X q17
X q16
POP_CONDITION
BIT_INVERT b2304
PUSH_CONDITION if b2304
X q16
X q17
CCZ q33 q16 q17 if b2309
X q17
X q16
POP_CONDITION
BIT_INVERT b2304
POP_CONDITION
BIT_INVERT b2310
HMR q33 b2302
X q18
X q19
CCZ q32 q18 q19 if b2302
X q19
X q18
X q32
CX q20 q32
CX q21 q32
X q35
Z_POW q35 0.5
X q35'''.splitlines()

def seven(source, work):
    filtered=work/'filtered.kmb'
    compile_flag(source, filtered, solution)
    buf=io.BytesIO()
    km.Circuit.from_file(filtered,format='kmb').to_file(buf,format='kmx')
    prefix=buf.getvalue().decode().splitlines()[:cut]
    out=work/'seven.kmb'
    km.Circuit('\n'.join(prefix+shift)+'\n').to_file(out,format='kmb')
    assert sha(out)=='eea0b104ab5603ca3988325b6dfdd2ef6f0b299c1f6c2c7a59cd9b9ede400147'
    return out


# Atakan Aldemir
"""Change three controls and use their intermediate values to pay the b534 sign."""
from collections import defaultdict
from io import BytesIO

# V25, 0-based lines of the KMX representation emitted by Kickmix.
WIRES = (16, 17, 18, 19, 20, 21, 22, 27, 35)
OLD = ((2, 311), (87, 98), (388, 863))    # bit 9 is the constant 1
NEW = ((341, 177), (256, 104), (132, 10))
LINEAR = 209

# Insert before these original rows. m0 and m1 are the two intermediate q34 states.
# Each pair is a CZ. A singleton is Z, the empty tuple applies a global sign.
SIGN = {
    11993: [(), (17,), (18,), (27,), (17,21), (18,19), (18,21), (18,27),
            (19,20), (19,27), (19,35), (20,22), (20,27), (20,35), (22,27), (22,35)],
    21045: [(16,18), (16,21)],
    21069: [(16,22), (17,22), (19,22), (22,35)],
    21084: [(16,34), (17,34), (19,34)],
    21101: [(17,27), (22,27)],
    'm0': [(34,16), (34,18), (34,20)],
    'm1': [(34,18)],
    21159: [(22,34), (35,34)],
    22103: [(17,22)],
}

def parity_product(x, pair):
    a, b = pair
    return ((x & a).bit_count() & (x & b).bit_count()) & 1

def check_controls():
    for x in range(512):
        old = sum(parity_product(512 | x, pair) for pair in OLD) % 2
        new = sum(parity_product(x, pair) for pair in NEW) % 2
        assert old == new ^ ((x & LINEAR).bit_count() & 1)
    print('CONTROL_IDENTITY', 512, 'assignments checked')

def occupied(mask):
    return [i for i in range(len(WIRES)) if mask >> i & 1]

def into(control, target):
    return [f'CX q{WIRES[i]} q{WIRES[target]}' for i in occupied(control) if i != target]

def parity_ccx(a, b):
    choices = []
    for u,v in ((a,b),(b,a)):
        for i in occupied(u):
            # After writing the first parity into i, express the second in the new basis.
            second = v ^ (u ^ (1 << i)) if v >> i & 1 else v
            for j in occupied(second):
                if j != i:
                    before = into(u,i) + into(second,j)
                    choices.append(before + [f'CCX q{WIRES[i]} q{WIRES[j]} q34'] + before[::-1])
    return min(choices, key=len)

def signs(site):
    for controls in SIGN.get(site, ()):
        op = ('NEG', 'Z', 'CZ')[len(controls)]
        yield ' '.join([op] + ['q' + str(k) for k in controls] + ['if b534'])

def phase_bridge(lines):
    assert len(lines) == 35497 and lines[11992] == 'HMR q30 b534'
    assert lines[11998] == 'CCZ q35 q19 q22 if b534'
    assert lines[11993:11998] == lines[11999:12004][::-1]
    result = []
    for i, line in enumerate(lines):
        result.extend(signs(i))
        if 11993 <= i < 12004:
            continue
        if i == 21113:
            for k, pair in enumerate(NEW):
                result.extend(parity_ccx(*pair))
                result.extend(signs('m' + str(k)))
            result.extend(f'CX q{WIRES[j]} q34' for j in occupied(LINEAR))
        if not 21113 <= i < 21156:
            result.append(line)
    keep = lambda seq: [s for s in seq if s.startswith(('HMR ', 'Z_POW '))]
    assert keep(result) == keep(lines)
    return result

def compile_inverse(km, raw):
    assert sha256(raw).hexdigest() == 'eea0b104ab5603ca3988325b6dfdd2ef6f0b299c1f6c2c7a59cd9b9ede400147'
    original = km.Circuit.from_file(BytesIO(raw), format='kmb')
    stream = BytesIO()
    original.to_file(stream, format='kmx')
    revised = phase_bridge(stream.getvalue().decode().splitlines())
    updated = km.Circuit('\n'.join(revised) + '\n')
    assert original.num_qubits == updated.num_qubits == 36
    counts = [c.operation_statistics().num_toffoli_like for c in (original, updated)]
    assert counts == [1782, 1781]
    output = BytesIO()
    updated.to_file(output, format='kmb')
    print('INVERSE_STATIC_TOFFOLIS', counts, flush=True)
    return output.getvalue()


# Roman M. Bind source-specific helpers to each invocation.
def generate(source, work):
    if not __debug__:
        raise RuntimeError('Assertions required')
    if sha(source)!='19ac00a3612d1d20489b842bd9b4796d2a7f8e174d67fe924612db7b58aca7e1':
        raise ValueError('V222 inverter digest')
    work.mkdir(exist_ok=False)
    check_controls()
    path=seven(source,work)
    raw=compile_inverse(km,path.read_bytes())
    assert sha256(raw).hexdigest()=='f926b359206ae809acbf7fd62ea7c4f178004359bb5292421210dd84182d5452'
    base=km.Circuit.from_file(io.BytesIO(raw),format='kmb')
    LINES=str(base).splitlines()
    inv=work/'invsqrt.kmb'
    pins={'invsqrt.kmb':'6b4fea0dd9f213401097b9ac8caee5293ed24acb5604a502c2dee14a98b92d42'}
    @dataclass(slots=True)
    class Op:
        kind: str
        args: tuple
        ctrl: int


    def parse(line):
        a = line.split()
        if not a or a[0] in ("APPEND_TO_REGISTER", "REGISTER"):
            return Op("noop", (), -1)
        ctrl = -1
        if len(a) > 2 and a[-2] == "if":
            ctrl = int(a[-1][1:])
            a = a[:-2]
        return Op(a[0], tuple(int(x[1:]) for x in a[1:] if x.startswith(("q", "b"))), ctrl)


    OPS = list(map(parse, LINES))
    assert [LINES[i] for i in [6619, 6629, 6734, 6744]] == [
        "HMR q22 b325",
        "HMR q27 b326",
        "HMR q27 b331",
        "HMR q22 b332",
    ]


    def repay(first, last, a, v, c4, c5, newbit):
        assert OPS[first].args[0] == c4 and OPS[last].args[0] == c5
        return LINES[first + 1 : last] + [
            f"CX q{c4} q{c5}",
            f"CX q{a} q{v}",
            f"CX q{a} q{c4}",
            f"HMR q{c5} b{newbit}",
            f"CZ q{v} q{c4} if b{newbit}",
            f"CX q{a} q{c4}",
            f"CX q{a} q{v}",
            LINES[first],
        ]


    def push(bit, body):
        return [f"PUSH_CONDITION if b{bit}", *body, "POP_CONDITION"]


    def residual(bit):
        # u = a + b + d + v + (a + v)(c + v) + v, v cancels.
        # (a+v)(c+v) = ac+av+cv+v.
        return [f"Z q{j} if b{bit}" for j in (15, 16, 18, 23)] + [
            f"CZ q{a} q{b} if b{bit}" for a, b in [(15, 17), (15, 23), (17, 23)]
        ]


    def get_u(q):
        # Toggle target q by u with one AND.
        return [f"CX q{j} q{q}" for j in (15, 16, 18)] + [
            "CX q23 q15",
            "CX q23 q17",
            f"CCX q15 q17 q{q}",
            "CX q23 q17",
            "CX q23 q15",
        ]
    def early_changes():
        # b332=b326=0, b1319=b1359=!b1180 (see bit wiring below).
        # At line 23058 old = R ^ q34 ^ q20 ^ (q19&q23) ^ q22 ^ 1
        # At 23458 R = u ^ q34 ^ q19 ^ (q18&q23)
        # At 23629 u = a^b^d^(a^v)(c^v)
        b = 2400
        m = [
            f"HMR q30 b{b}",
            f"NEG if b{b}",
            f"Z q34 if b{b}",
            f"Z q20 if b{b}",
            f"CZ q19 q23 if b{b}",
            f"Z q22 if b{b}",
        ]
        # K=J&(c^e), J=(d^e^f)&(e^y^1). On K&(b^c) the value R
        # equals a ^ (a^b^d)&(a^q23). This is only used for sign.
        xgate = ["CX q15 q16", "CX q18 q16", "CX q15 q23"]
        cheap = (
            xgate
            + ["CCX q16 q23 q30"]
            + xgate[::-1]
            + [
                "CX q15 q30",
                "CX q18 q30",
                "CX q16 q17",
                "CCZ q27 q30 q17",
                "CX q16 q17",
                "CX q18 q30",
                "CX q15 q30",
            ]
            + xgate
            + ["HMR q30 b2406", "CZ q16 q23 if b2406"]
            + xgate[::-1]
        )
        return [
            (6619, 6630, repay(6619, 6629, 19, 30, 22, 27, 2404)),
            (6734, 6745, repay(6734, 6744, 20, 30, 27, 22, 2405)),
            (23058, 23061, push(1319, m)),
            (23321, 23322, [LINES[23321] + " if b1318"]),
            (23328, 23329, [LINES[23328] + " if b1318"]),
            (
                23346,
                23366,
                LINES[23349:23358]
                + push(1318, LINES[23346:23349] + LINES[23358:23366])
                + push(1319, push(1354, cheap)),
            ),
            (23389, 23390, [LINES[23389] + " if b1318"]),
            (23395, 23396, [LINES[23395] + " if b1318"]),
            (23458, 23461, [f"Z q34 if b{b}", f"Z q19 if b{b}", f"CZ q18 q23 if b{b}"]),
            (23622, 23623, ["X q30 if b1358"]),
            (
                23628,
                23630,
                ["CX q35 q30 if b1358"]
                + residual(b)
                + [LINES[23629]]
                + push(1359, push(1380, get_u(30))),
            ),
            (
                23670,
                23685,
                ["BIT_INVERT b2403 if b1358"]
                + push(1359, ["BIT_INVERT b2403 if b1380"])
                + push(2403, LINES[23670:23685]),
            ),
            (23688, 23695, push(2403, LINES[23688:23695])),
        ]


    def alter(changes):
        prev = 0
        out = []
        for i, j, body in sorted(changes, key=lambda v: v[0]):
            assert prev <= i <= j, (prev, i, j)
            out += LINES[prev:i] + body
            prev = j
        return out + LINES[prev:]


    def early():
        return alter(early_changes())


    lines = early()
    candidate = km.Circuit.from_file(io.BytesIO(("\n".join(lines) + "\n").encode()), format="kmx")
    candidate.to_file(str(inv), format="kmb")
    assert sha(inv) == pins["invsqrt.kmb"]
    assert base.num_qubits == candidate.num_qubits == 36
    print("New inverse", sha(inv))
    print("Rewritten intervals", len(early_changes()))
    from functools import lru_cache
    from collections import defaultdict


    @lru_cache(None)
    def expand(src, tgt):
        return [
            sum(((v >> tgt.index(i)) & 1) << j for j, i in enumerate(src))
            for v in range(1 << len(tgt))
        ]


    def lift(x, ids):
        ix, v = x
        if ix == ids:
            return v
        return sum(((v >> src) & 1) << i for i, src in enumerate(expand(ix, ids)))


    Z = ((), 0)
    U = ((), 1)


    def op(x, y, kind):
        if kind == "and":
            if x == Z or y == Z:
                return Z
            if x == U:
                return y
            if y == U:
                return x
        if x is None or y is None:
            return None
        ids = tuple(sorted(set(x[0]) | set(y[0])))
        # Larger supports only occur in free Pauli corrections. Carry a sentinel
        # and explicitly refuse if it ever reaches a charged instruction.
        if len(ids) > 9:
            return None
        a, b = lift(x, ids), lift(y, ids)
        w = a & b if kind == "and" else a ^ b
        if w == 0:
            return Z
        if w == (1 << (1 << len(ids))) - 1:
            return U
        return ids, w


    def both(x, y):
        return op(x, y, "and")


    def add(x, y):
        return op(x, y, "xor")


    def expected_counts(circuit):
        lines = str(circuit).splitlines()
        stack = [U]
        flags = [Z] * 4096 + [U]
        mu = defaultdict(Fraction)
        support = 0
        for i, line in enumerate(lines):
            inst = parse(line)
            k, v = inst.kind, inst.args
            active = both(stack[-1], flags[inst.ctrl])
            if k == "PUSH_CONDITION":
                stack.append(active)
            elif k == "POP_CONDITION":
                stack.pop()
            elif k == "BIT_INVERT":
                flags[v[0]] = add(flags[v[0]], active)
            elif k == "HMR":
                # Update x via x <- x XOR guard*(x XOR fresh).
                f = flags[v[1]]
                fresh = ((i,), 2)
                flags[v[1]] = fresh if active == U else add(f, both(active, add(f, fresh)))
            elif k in ("CCX", "CCZ", "CSWAP", "Z_POW"):
                assert active is not None, (i, line)
                typ = "toffoli"
                if k == "Z_POW":
                    angle = Fraction(line.split()[2])
                    if angle % Fraction(".5") == 0:
                        continue
                    if angle % Fraction(".25") == 0:
                        typ = "T"
                    else:
                        assert active == U
                        mu["rot"] += 1
                        continue
                support = max(support, len(active[0]))

                mu[typ] += Fraction(active[1].bit_count(), 1 << len(active[0]))
        assert stack == [U] and mu["rot"] == 33 and mu["T"] == Fraction(9, 2)
        return mu["toffoli"], support


    means = [expected_counts(c) for c in (base, candidate)]
    assert means[0][0] - means[1][0] == Fraction(1, 2)
    print(means)
    def bits(v):
        return int.from_bytes(np.packbits(v, bitorder="little").tobytes(), "little")


    def bitarray(v, n):
        return np.unpackbits(
            np.frombuffer(v.to_bytes((n + 7) // 8, "little"), np.uint8), bitorder="little"
        )[:n]


    MASK64 = (1 << 64) - 1


    def rotation_units(token):
        """Return the exact number of 2**-128 turns in a KMX Z_POW literal."""
        angle = Fraction(token)
        units = angle * (1 << 127)
        assert units.denominator == 1
        sim = km.Simulator(batch_size=1, seed=101)
        sim.do(km.Circuit("X q0\nZ_POW q0 " + token + "\n"))
        assert (angle - sim.read_shot_phase(0)) % 2 == 0
        return units.numerator % (1 << 128)


    def xor_to(dst, items):
        for k, v in items.items():
            w = dst.get(k, 0) ^ v
            if w:
                dst[k] = w
            else:
                dst.pop(k, None)
        return dst


    def plus(a, b):
        return xor_to(a.copy(), b)


    def mul(a, b):
        if not a or not b:
            return {}
        if a is b:
            return a
        if a is ONE:
            return b
        if b is ONE:
            return a
        if len(b) == 1 and len(a) > 1:
            a, b = b, a
        z = {}
        for i, x in a.items():
            for j, y in b.items():
                k = i | j
                v = z.get(k, 0) ^ (x & y)
                if v:
                    z[k] = v
                else:
                    z.pop(k, None)
        return z


    def check_phase(path, xs):
        global ONE
        t = time.monotonic()
        n = len(xs)
        u = (1 << n) - 1
        ONE = {0: u}
        circuit = km.Circuit.from_file(path, format="kmb")
        lines = str(circuit).splitlines()
        inp = [bits(xs >> j & 1) for j in range(22)]
        q = [{0: v} if v else {} for v in inp] + [{} for i in range(14)]
        flags = [{} for i in range(4096)] + [ONE]
        stack = [ONE]
        phase = {}
        rotations = []
        nm = 0
        peak = Counter()
        for i, line in enumerate(lines):
            inst = parse(line)
            k, v = inst.kind, inst.args
            if k == "noop":
                continue
            g = mul(stack[-1], flags[inst.ctrl])
            if k == "PUSH_CONDITION":
                stack.append(g)
            elif k == "POP_CONDITION":
                stack.pop()
            elif k == "BIT_INVERT":
                flags[v[0]] = plus(flags[v[0]], g)
            elif k == "HMR":
                x, b = v
                new = mul(g, {1 << nm: u})
                nm += 1
                xor_to(phase, mul(q[x], new))
                q[x] = plus(q[x], mul(g, q[x]))
                flags[b] = plus(plus(flags[b], mul(g, flags[b])), new)
            elif not g:
                continue
            elif k == "NEG":
                xor_to(phase, g)
            elif k == "Z":
                xor_to(phase, mul(q[v[0]], g))
            elif k == "CZ":
                xor_to(phase, mul(g, mul(q[v[0]], q[v[1]])))
            elif k == "CCZ":
                xor_to(phase, mul(g, mul(mul(q[v[0]], q[v[1]]), q[v[2]])))
            elif k == "Z_POW":
                arg = mul(g, q[v[0]])
                assert len(arg) <= 1, (i, k, len(arg))
                if arg:
                    key, col = next(iter(arg.items()))
                    assert key.bit_count() <= 1
                    angle = rotation_units(line.split()[2])
                    rotations.append((key, col, angle))
            elif k == "X":
                q[v[0]] = plus(q[v[0]], g)
            elif k == "CX":
                q[v[1]] = plus(q[v[1]], mul(q[v[0]], g))
            elif k == "CCX":
                q[v[2]] = plus(q[v[2]], mul(g, mul(q[v[0]], q[v[1]])))
            elif k in ("CSWAP", "SWAP"):
                a, b = v[-2:]
                d = mul(plus(q[a], q[b]), g if k == "SWAP" else mul(g, q[v[0]]))
                q[a] = plus(q[a], d)
                q[b] = plus(q[b], d)
            else:
                raise ValueError((i, line))
            if i % 100 == 0 or k == "HMR":
                peak["phase"] = max(peak["phase"], len(phase))
                peak["q"] = max(peak["q"], max(map(len, q)))
                if peak["phase"] > 4500 or peak["q"] > 512:
                    raise ValueError((i, peak))

        print(
            "ANF",
            n,
            nm,
            "HMRs",
            peak,
            "remaining phase",
            [(k.bit_length(), k.bit_count(), c.bit_count()) for k, c in list(phase.items())[:7]],
            "rotations",
            Counter(k.bit_length() for k, c, d in rotations),
            flush=True,
        )
        assert stack == [ONE] and q == [{0: v} if v else {} for v in inp] + [{}] * 14
        keys = {k for k, col, angle in rotations} | set(phase)
        assert len(keys) <= 2 and 0 in keys, ("unexpected phase terms", len(keys))
        for target in keys:
            total = np.zeros(n, np.uint64)
            low = np.zeros_like(total)
            for k, col, angle in rotations:
                if k == target:
                    mask = bitarray(col, n).view(np.bool_)
                    lo = np.uint64(angle & MASK64)
                    np.add(total, np.uint64(angle >> 64), out=total, where=mask)
                    if lo:
                        np.add(low, lo, out=low, where=mask)
                        total += mask & (low < lo)
            if target in phase:
                total[bitarray(phase[target], n).view(np.bool_)] += np.uint64(1 << 63)
            if target:
                assert not np.any(low | total), (
                    "uncorrected conditional rotation",
                    np.count_nonzero(low | total),
                )
            else:
                total += low >> np.uint64(63)
                truth, tol = reference_values(ProblemSpecInvSqrt.for_n_p(10), xs)
                err = np.abs((total - truth).view(np.int64)).view(np.uint64)
                assert np.all(err < tol)
                margin = tol - err
                assert np.min(margin) > 0
                print(
                    "min absolute margin",
                    int(np.min(margin)),
                    int(xs[np.argmin(margin)]),
                    "max relative",
                    float(np.max(err / tol)),
                    int(xs[np.argmax(err / tol)]),
                    flush=True,
                )
        print("PASS", path.name, sha(path), "n", n, "s", round(time.monotonic() - t, 3), flush=True)


    spec = ProblemSpecInvSqrt.for_n_p(10)
    check_phase(inv, np.arange(1, spec.max_x + 1, dtype=np.uint64))
    return inv, dict(input=sha(source),output=sha(inv),inputs=spec.max_x,
                     intervals=len(early_changes()),mean_parent=str(means[0][0]),
                     mean_child=str(means[1][0]),phase_and_restoration='PASS')
