"""Exhaustive native checks of the direct inverse-trace phase oracle."""
import json
from pathlib import Path
import sys
import numpy as np
from .v218_trace import apply

def check(engine,source_tree):
    sys.path[:0]=[str(engine),str(next(source_tree.rglob('field_tensor.py')).parent)]
    import kickmix as km
    f=km.GF2Field(12)
    assert f.modulus==0x1053
    inputs=np.arange(4096)
    bits=((inputs[None,:]>>np.arange(12)[:,None])&1).astype(bool)
    def expected(x):
        y=f.invert(x) if x else 0
        t=0
        for _ in range(12):
            t^=y
            y=f.mul(y,y)
        return t
    phases=np.array([expected(int(x)) for x in inputs],dtype=bool)
    results={}
    for mode in ['dense','sparse']:
        b=km.CircuitBuilder()
        b.set_max_qubits(12)
        word=b.create_quantum_register(12,'x')
        apply(b,word,mode)
        assert b.num_allocated_qubits==12 and b.max_qubits==12
        circuit=b.finish_circuit()
        for seed in (218,219):
            sim=km.Simulator(batch_size=4096,seed=seed)
            sim.use_same_registers_as(circuit)
            sim.write_across_shots(word,bits)
            sim.do(circuit)
            assert np.array_equal(sim.read_phase_flipped_across_shots(),phases)
            assert np.array_equal(sim.read_across_shots(word),bits)
            for i in range(12,circuit.num_qubits):
                assert not sim.read_across_shots(km.array([km.q(i)])).any()
        results[mode]=dict(qubits=circuit.num_qubits,static_T=int(circuit.operation_statistics().num_toffoli_like),
                           ops=len(circuit),all_inputs=4096,seeds=[218,219],phase_errors=0,scratch_errors=0)
    return results

if __name__=='__main__':
    print(json.dumps(check(*map(Path,sys.argv[1:])),indent=2))
