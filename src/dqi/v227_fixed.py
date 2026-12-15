"""Native constant-prefix specialization. No quantum coefficient costs are implied."""
import json
import numpy as np
import kickmix as km
from .v227_frobenius import F,block_matrix,prefix_tape,block_forward,reciprocal_plan,emit_stage,bits


def diagonal(a):
    cols=[F.mul(a,1<<j) for j in range(12)]
    rows=[sum(((v>>i)&1)<<j for j,v in enumerate(cols)) for i in range(12)]
    ops=[]
    for i in range(12):
        if not (rows[i]>>i)&1:
            h=next(j for j in range(i+1,12) if (rows[j]>>i)&1)
            ops.append((h,i))
            rows[i]^=rows[h]
        for j in range(12):
            if i!=j and (rows[j]>>i)&1:
                ops.append((i,j))
                rows[j]^=rows[i]
    assert rows==[1<<j for j in range(12)]
    return ops[::-1]


def affine(n,c,v,scale,r):
    # From a clean r-word prefix and X, produce scale*(v+cX).
    ops=[]
    diag=diagonal(F.mul(c[r],scale))
    for j in reversed(range(r,n)):
        ops.extend((12*j+s,12*j+t) for s,t in diag)
        for k in range(1,min(j-r+1,len(c)-r)):
            a=F.mul(c[r+k],scale)
            for s in range(12):
                for t in bits(F.mul(a,1<<s)):
                    ops.append((12*(j-k)+s,12*j+t))
    for j,a in enumerate(v[:n]):
        ops.extend((None,12*j+t) for t in bits(F.mul(a,scale)))
    return ops


def trial(head,m):
    q,flags,_,_=prefix_tape(F,head)
    a,u,c,v=block_matrix(F,q,flags,head)
    r=next(i for i,z in enumerate(c) if z)
    n=m+r
    pre=affine(n,c,v,a[0],r)
    post=affine(n,c,a,v[0],r)[::-1]
    plan=reciprocal_plan(n)
    b=km.CircuitBuilder()
    reg=b.create_quantum_register(12*n,'X')
    def linear(ops):
        for i,j in ops:
            if i is None:
                b.x(reg[j])
            else:
                b.cx(reg[i],reg[j])
    linear(pre)
    for t in plan:
        emit_stage(b,reg,t)
    linear(post)
    b.z(reg[-1])
    linear(reversed(post))
    for t in reversed(plan):
        emit_stage(b,reg,t)
    linear(reversed(pre))
    circuit=b.finish_circuit()
    for seed in (227081,227082):
        rng=np.random.default_rng(seed)
        x=rng.integers(0,4096,(64,n))
        x[:,:r]=0
        x[0]=0
        inp=((x[:,:,None]>>np.arange(12))&1).astype(bool).reshape(64,-1).T.copy()
        expected=[block_forward(F,head+tuple(map(int,row[r:])),len(head))[0][-1]>>11 for row in x]
        sim=km.Simulator(batch_size=64,seed=seed)
        sim.use_same_registers_as(circuit)
        sim.write_across_shots(reg,inp)
        sim.do(circuit)
        assert np.array_equal(sim.read_across_shots(reg),inp)
        assert np.array_equal(sim.read_phase_flipped_across_shots(),expected)
    return dict(k=len(head),tail=m,r=r,ops=dict(circuit.operation_statistics()),
                qubits=circuit.num_qubits,constant_head=True,phase_and_restore=True,
                seeds=[227081,227082],shots_per_seed=64)


if __name__=='__main__':
    from dqi.verify_submission_dqi import FieldTables,ProblemSpecDQI,sample_shots
    panel=sample_shots(ProblemSpecDQI.benchmark_instance(),FieldTables(km.GF2Field(12)),
                       np.random.default_rng(227061),32)
    print(json.dumps([trial(tuple(map(int,panel[0][0,:k])),70-k) for k in (16,8,4,2)],indent=2))
