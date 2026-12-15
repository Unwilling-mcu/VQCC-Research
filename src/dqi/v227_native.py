"""Native round trip with a phase probe, plus a separate forward check."""
import json
import numpy as np
import kickmix as km
from .v227_frobenius import reciprocal_plan,emit_stage,charge,F,divide


def trial(n):
    stages=reciprocal_plan(n)
    b=km.CircuitBuilder()
    reg=b.create_quantum_register(12*n,'X')
    for stage in stages:
        emit_stage(b,reg,stage)
    b.z(reg[-1])
    forward=b.finish_circuit()
    b=km.CircuitBuilder()
    reg=b.create_quantum_register(12*n,'X')
    for stage in stages:
        emit_stage(b,reg,stage)
    b.z(reg[-1])
    for stage in reversed(stages):
        emit_stage(b,reg,stage)
    both=b.finish_circuit()
    def matrix(a):
        return ((a[:,:,None]>>np.arange(12))&1).astype(bool).reshape(len(a),-1).T.copy()
    for seed in (227041,227042):
        rng=np.random.default_rng(seed)
        x=rng.integers(4096,size=(128,n))
        x[0]=0
        x[1]=4095
        x[:,0]=1
        y=np.array([divide(F,(1,),tuple(map(int,row)),n) for row in x])
        for circuit,target in ((forward,y),(both,x)):
            sim=km.Simulator(batch_size=len(x),seed=seed)
            sim.use_same_registers_as(circuit)
            sim.write_across_shots(reg,matrix(x))
            sim.do(circuit)
            assert np.array_equal(sim.read_across_shots(reg),matrix(target))
            assert np.array_equal(sim.read_phase_flipped_across_shots(),y[:,-1]>>11)
    one=forward.operation_statistics()
    two=both.operation_statistics()
    assert int(one.num_toffoli_like)==sum(map(charge,stages))
    assert int(two.num_toffoli_like)==2*int(one.num_toffoli_like)
    return dict(n=n,qubits=both.num_qubits,forward=dict(one),roundtrip=dict(two),
                seeds=[227041,227042],cases_per_seed=128,phase_and_restoration=True)

if __name__=='__main__':
    print(json.dumps([trial(n) for n in (8,16,24,35,48,70)],indent=2))
