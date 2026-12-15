"""Native block primitives. Run only with pinned Kickmix and NumPy."""
import json
import numpy as np
import kickmix as km
from .v225_block_key import compile_window
from .v218_arithmetic import accumulate


def erase_product(builder,left,right,z,terms):
    """z must contain only this product computed from unchanged sources."""
    def pivot(reg,mask):
        j=(mask&-mask).bit_length()-1
        for i,w in enumerate(reg):
            if i!=j and mask>>i&1:
                builder.cx(w,reg[j])
        return reg[j]
    m=builder.alloc_bits(len(z))
    builder.hmr(z,m)
    for u,v,w in terms:
        a,b=pivot(left,u),pivot(right,v)
        bit=pivot(m,w)
        builder.ccz(a,b,bit)
        pivot(m,w)
        pivot(right,v)
        pivot(left,u)
    builder.free(m)


def shear(builder,q,x,y):
    """In-place (x,y) -> (y,x+qy) over F[z]/z^n. Two disjoint n-word rows."""
    if len(x)!=len(y) or len(q)%12 or len(x)%12:
        raise ValueError("row shape")
    n=len(x)//12
    accumulate(builder,q,y,x,compile_window(len(q)//12,n,0,n))
    builder.swap(x,y)


def trial(a,b,start,c,kind):
    shots=256
    gen=np.random.default_rng(225039)
    f=km.GF2Field(12)
    assert f.modulus==0x1053
    build=km.CircuitBuilder()
    registers=[build.create_quantum_register(12*n,name) for n,name in zip((a,b,c),'XYZ')]
    x,y,z=registers
    terms=compile_window(a,b,start,c)
    inputs=[gen.integers(0,4096,(shots,n)) for n in (a,b,c)]
    if kind=='hmr': inputs[-1].fill(0)
    expected=[w.copy() for w in inputs]
    lhs,rhs,acc=inputs
    for j in range(shots):
        for i,u in enumerate(lhs[j]):
            for k,v in enumerate(rhs[j]):
                if start<=i+k<start+c:
                    expected[2][j,i+k-start]^=f.mul(int(u),int(v))
    if kind=='shear':
        assert start==0 and b==c
        shear(build,x,z,y)
        expected[1],expected[2]=expected[2],expected[1]
    else:
        accumulate(build,x,y,z,terms)
        if kind=='hmr':
            # Mark a nontrivial phase before erasure, so residual signs are visible.
            build.z(z[0])
            erase_product(build,x,y,z,terms)
    circuit=build.finish_circuit()
    def bits(array):
        return ((array[:,:,None]>>np.arange(12))&1).astype(bool).reshape(shots,-1).T.copy()
    for seed in (225040,225041):
        sim=km.Simulator(batch_size=shots,seed=seed)
        sim.use_same_registers_as(circuit)
        for reg,value in zip(registers,inputs):
            sim.write_across_shots(reg,bits(value))
        sim.do(circuit)
        phase=(expected[-1][:,0]&1).astype(bool) if kind=='hmr' else np.zeros(shots,bool)
        assert np.array_equal(phase,sim.read_phase_flipped_across_shots())
        for i,(reg,value) in enumerate(zip(registers,expected)):
            want=inputs[2] if kind=='hmr' and i==2 else value
            assert np.array_equal(sim.read_across_shots(reg),bits(want))
    stats=circuit.operation_statistics()
    assert stats.num_toffoli_like==len(terms)
    return dict(kind=kind,a=a,b=b,start=start,c=c,qubits=circuit.num_qubits,
                charged=int(stats.num_toffoli_like),ops=dict(stats),
                tests_per_seed=shots,seeds=[225040,225041],phase_and_values='PASS')


if __name__=='__main__':
    print(json.dumps([trial(*args) for args in [
        (4,7,3,4,'hmr'),(8,15,7,8,'dirty'),(16,16,0,31,'dirty'),
        (2,17,0,17,'shear'),(16,16,0,4,'dirty')]],indent=2))
