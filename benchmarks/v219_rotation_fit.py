"""Independent full-domain diagnostic of achievable phase slack with fixed predicates.

Invoke with the public KMX path and an output JSON path. The measurement outcomes
are fixed to zero for this mathematical relaxation. An implementation must still
work on every outcome. This diagnostic never writes a challenger circuit.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog


def predicates(assembly, max_x):
    x = np.arange(1, max_x + 1)
    all_bits = (1 << max_x) - 1
    byte_count = (max_x + 7) // 8
    def pack(values):
        return int.from_bytes(np.packbits(values, bitorder='little').tobytes(), 'little')
    def unpack(value):
        return np.unpackbits(np.frombuffer(value.to_bytes(byte_count, 'little'), np.uint8),
                             bitorder='little')[:max_x]
    lines = assembly.splitlines()
    wires = [int(s.split()[1][1:]) for s in lines if s.startswith('APPEND_TO_REGISTER')]
    width = 1+max(int(t[1:]) for line in lines for t in line.split() if t.startswith('q') and t[1:].isdigit())
    values = [0]*width
    for i,wire in enumerate(wires):
        values[wire] = pack((x >> i) & 1)
    original = values.copy()
    classical = {}
    stack = [True]
    sign = 0
    columns = []
    phase = np.zeros(max_x,dtype=np.longdouble)
    for line in lines:
        words = line.split()
        op = words[0]
        active = stack[-1] and ('if' not in words or classical.get(words[-1], False))
        if op=='PUSH_CONDITION':
            stack.append(active)
            continue
        if op=='POP_CONDITION':
            stack.pop()
            continue
        if not active or op in ('REGISTER','APPEND_TO_REGISTER'):
            continue
        q = [int(t[1:]) for t in words if t.startswith('q')]
        if op == 'BIT_INVERT':
            classical[words[1]] = not classical.get(words[1],False)
        elif op == 'NEG':
            sign ^= all_bits
        elif op in ('X','CX','CCX','Z','CZ','CCZ'):
            controlled = op.endswith('X')
            mask = all_bits
            for i in (q[:-1] if controlled else q):
                mask &= values[i]
            if controlled:
                values[q[-1]] ^= mask
            else:
                sign ^= mask
        elif op in ('SWAP','CSWAP'):
            a,b = q[-2:]
            diff = values[a]^values[b]
            if op=='CSWAP':
                diff &= values[q[0]]
            values[a] ^= diff
            values[b] ^= diff
        elif op == 'HMR':
            values[q[0]] = 0
            classical[words[2]] = False
        elif op == 'Z_POW':
            angle = (Fraction(words[2])/2 + Fraction(1,2))%1-Fraction(1,2)
            predicate = unpack(values[q[0]])
            phase += predicate*np.longdouble(angle.numerator)/np.longdouble(angle.denominator)
            if angle.denominator>8:
                columns.append(predicate)
        else:
            raise ValueError('Unsupported instruction '+op)
    if values!=original or len(stack)!=1:
        raise ValueError('Branch failed value/scratch or scope restoration')
    ideal = 1/np.sqrt(x.astype(np.longdouble))
    error = phase + unpack(sign)*.5 - ideal
    return np.stack(columns,axis=1), np.asarray(error-np.rint(error),float), np.asarray(2**-24*ideal,float)


def fit(assembly):
    a,error,tol = predicates(assembly,3133452)
    scale = 1e12
    delta = np.zeros(a.shape[1])
    active = set()
    def residual():
        e = error.copy()
        for j in np.flatnonzero(delta):
            e += a[:,j]*(delta[j]/scale)
        return e
    for _ in range(30):
        margin = tol-abs(residual())
        new={s+int(np.argmin(margin[s:s+8192])) for s in range(0,len(tol),8192)}
        if new<=active:
            break
        active.update(new)
        idx=np.array(sorted(active))
        m=a[idx].astype(float)
        rows=np.vstack((m,-m))
        result=linprog([0.]*len(delta)+[-1],A_ub=np.column_stack((rows,np.ones(len(rows)))),
                       b_ub=scale*np.r_[tol[idx]-error[idx],tol[idx]+error[idx]],
                       bounds=[(-5000,5000)]*len(delta)+[(0,None)],method='highs')
        if not result.success:
            raise RuntimeError(result.message)
        delta=result.x[:-1]
    e = residual()
    return dict(all_zero_measurement_branch=True,inputs=len(tol),adjustable_rotations=len(delta),
                original_slack_turns=float(min(tol-abs(error))),achieved_slack_turns=float(min(tol-abs(e))),
                max_error_over_tolerance=float(np.max(abs(e)/tol)),active_inputs=len(active),
                angle_deltas_turns=(delta/scale).tolist())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('assembly',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(fit(args.assembly.read_text()),indent=2)+'\n')
