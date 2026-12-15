"""Quantized consensus orbitals and folded selector cubes across rho groups."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from .v221_qrom import indices,coefficients,factors
from .v226_directions import angles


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
    # One unconditional low table, one seventh-bit delta, then exceptions.
    # Choose the most frequent full 128-row period as the background.
    from collections import Counter
    periods=Counter(tuple(words[i:i+2*span]) for i in range(0,len(words)-2*span+1,2*span))
    bg=periods.most_common(1)[0][0]
    def chunks():
        yield 0,[],list(bg[:span])
        yield span,[low],[a^b for a,b in zip(bg,bg[span:])]
        for start in range(0,len(words),span):
            block=[words[j]^bg[j%(2*span)] for j in range(start,min(start+span,len(words)))]
            if any(block):
                yield start,high,block
    for start,active,block in chunks():
        values=coefficients(block+[block[-1]]*(span-len(block)))
        if not active:
            for m,z in enumerate(values):
                for i in indices(z):
                    if m:
                        op('CX',mono[m],n+i)
                    else:
                        op('X',n+i)
            continue
        neg=[q for q in active if not (start>>q & 1)]
        for q in neg:op('X',q)
        ladder=[]
        control=active[0]
        for q,t in zip(active[1:],temporary):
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


def run(path):
    from scipy.optimize import linear_sum_assignment
    import kickmix as km
    from dfthcsos import verify as v
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors as unpack
    from dfthcsos.scoreinfra.circuits import recover_words_from_circuits
    from .v219_rank import compress_one
    pins=json.loads(Path('receipts/v222-verified.json').read_text())['archive']['members']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==pins['dfthcsos/submission.npz']
    a=v.load_inputs(path)
    with np.load(path,allow_pickle=False) as p:
        tree=p['tree_edges']
        words=p['angle_words']
    u=unpack(words[76:]/64,tree).reshape(9,127,76)
    records=[]
    for group,shared,rank in [(3,64,45),(9,64,44),(9,127,40)]:
        tables=[]
        for j in range(0,9,group):
            ref=u[j]
            take=np.argsort(np.linalg.norm(a.w[j],axis=1))[:shared]
            ids=[]
            center=np.zeros_like(ref[take])
            mass=np.zeros(shared)
            for g in range(j,j+group):
                strength=np.linalg.norm(a.w[g],axis=1)
                loss=(1-(ref[take]@u[g].T)**2)*strength**2
                ix=linear_sum_assignment(loss)[1]
                ids.append(np.setdiff1d(np.arange(127),ix))
                sign=np.where(np.sum(ref[take]*u[g,ix],axis=1)<0,-1,1)
                center+=u[g,ix]*(sign*strength[ix]**2)[:,None]
                mass+=strength[ix]**2
            common=angles(center/mass[:,None],tree)
            for ix in ids:
                g=j+len(tables)%group
                private=words[76+127*g+ix]
                # 76+52 aligns common rows at the next 128-address boundary.
                tables.append(np.vstack([private[:52],common,private[52:],common[:1]]))
        table=np.vstack([words[:76],*tables])
        new=unpack(table[76:]/64,tree).reshape(9,128,76)
        circuits=[]
        for i in range(0,75,5):
            delta=table[:,i:i+5]^(table[:,i-5:i] if i else 0)
            circuits.append(km.Circuit(assemble(delta,6)))
        got,_,t=recover_words_from_circuits(circuits,num_vectors=len(table),num_angles=75,
                                             shots_per_address=1,seed=227062)
        assert np.array_equal(got,table)
        for ridge in [1e-5,0.02]:
            w=[]; shift=[]
            for i,z in enumerate(new):
                h=np.linalg.solve((z@z.T)**2+ridge*np.eye(128),((z@u[i].T)**2)@a.w[i])
                s=a.W[i]
                while h.shape[1]>rank:
                    h,s=compress_one(h,s,z)
                w.append(h)
                shift.append(s)
            params=dict(a.params,U=new,W=np.array(w),H2_I=np.array(shift)+np.sum(w,axis=1))
            b=v.load_inputs(params)
            m=v.evaluate_words(b,got,tree,7)
            res=v.resource_costs(b,circuits,7,t)
            rec=dict(group=group,shared=shared,rank=rank,ridge=ridge,loader_per_pass=t/2,
                     qubits=res['qubits'],total_charged=res['toffoli'],words_recovered=len(got),
                     physical_pass=bool(v.passes_accuracy(m)))
            for key in ('lambda_eff','error_1','error_2','Lambda','E_gap'):
                rec[key]=float(m[key]) if np.isfinite(m[key]) else None
            records.append(rec)
    return records
if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
