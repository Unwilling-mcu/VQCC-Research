"""Independent native check of the 12-bit checkpointed projective scan phase."""
import json
from pathlib import Path
import sys

import numpy as np

from .v221_pebble import analytical_screen, masked_cell


def verify(official,tree):
    tree=Path(tree)
    sys.path[:0]=[str(Path(official)/'kickmix')]+sorted({str(p.parent) for p in tree.rglob('*.py')})
    import kickmix as km
    b=km.CircuitBuilder()
    locator=b.create_quantum_register(12,'locator')
    value=b.create_quantum_register(12,'value')
    mask=b.create_classical_register(12,'mask')
    helpers=b.alloc_qubits(6)
    masked_cell(b,locator,value,mask,helpers)
    b.free(helpers)
    assert b.num_allocated_qubits==24
    circuit=b.finish_circuit()
    rng=np.random.default_rng(221019)
    words=np.arange(4096)
    onehot=1<<(words%12)
    inputs=[(words,rng.integers(4096,size=4096),rng.integers(4096,size=4096)),
            (words*0,words,rng.integers(4096,size=4096)),
            (words*0,rng.integers(4096,size=4096),words),
            (words*0,onehot,1<<((words//12)%12))]
    def bits(x):
        return ((x[None,:]>>np.arange(12)[:,None])&1).astype(bool)
    for seed in (221019,221020):
        for loc,val,mask_word in inputs:
            sim=km.Simulator(batch_size=4096,seed=seed)
            sim.use_same_registers_as(circuit)
            for reg,x in [(locator,loc),(value,val),(mask,mask_word)]:
                sim.write_across_shots(reg,bits(x))
            sim.do(circuit)
            expected=(loc==0)&np.array([(int(x).bit_count()&1)!=0 for x in val&mask_word])
            assert np.array_equal(sim.read_phase_flipped_across_shots(),expected)
            for reg,x in [(locator,loc),(value,val),(mask,mask_word)]:
                assert np.array_equal(sim.read_across_shots(reg),bits(x))
            assert not sim.read_across_shots(helpers).any()
    return dict(status='PASS',phase_and_restore_shots=2*len(inputs)*4096,
                static_charged=int(circuit.operation_statistics().num_toffoli_like),
                num_qubits=circuit.num_qubits,hypotheses=analytical_screen())


if __name__=='__main__':
    print(json.dumps(verify(*sys.argv[1:]),indent=2))
