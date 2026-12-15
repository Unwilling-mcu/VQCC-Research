"""Diagnostic simulator only. Each added private bit records one tensor entry."""
import sys, json, hashlib, subprocess
from pathlib import Path
import numpy as np
import kickmix as km
from dqi.verify_submission_dqi import (FieldTables,ProblemSpecDQI,sample_shots,
                                      validate_registers,to_bits,optimal_dqi_weights)
def run(root):
    control=km.Circuit.from_file(str(root/'tree/full.kmb'),format='kmb')
    offset=control.num_bits
    ncalls=len((root/'calls').read_text().splitlines())
    path=root/'probe.kmx'
    with path.open('wb') as dest:
        subprocess.run(['awk','-v',f'j={offset}',r'/^INFO_TAG "V224_[a-f0-9]+"/ {print "BIT_INVERT b" j++;next} {print}',str(root/'trace.kmx')],stdout=dest,check=True)
    probe=km.Circuit.from_file(str(path),format='kmx')
    assert probe.num_bits==offset+ncalls,(probe.num_bits,offset+ncalls)
    spec=ProblemSpecDQI.benchmark_instance()
    q,b,junk=validate_registers(control,spec)
    q,b=km.array(q),km.array(b)
    tabs=FieldTables(km.GF2Field(12))
    shots=1024
    x,y,p=sample_shots(spec,tabs,np.random.default_rng(224031),shots,optimal_dqi_weights(spec.m,spec.max_errors,spec.degree,spec.r)**2)
    def trial(c):
        sim=km.Simulator(batch_size=shots,debug_print=False,counting_operations=True,seed=224032)
        sim.use_same_registers_as(c)
        sim.write_across_shots(q,to_bits(x,spec.degree))
        sim.write_across_shots(b,to_bits(y,spec.degree))
        sim.do(c)
        out=sim.read_across_shots(km.array([km.q(i) for i in range(c.num_qubits)]))
        return sim,sim.read_phase_flipped_across_shots(),out,int(sim.operation_statistics().num_toffoli_like)
    sim,phase,out,t=trial(probe)
    counts=sim.read_across_shots(km.array([km.b(offset+i) for i in range(ncalls)])).sum(axis=1).tolist()
    print('Probe',t,min(counts),max(counts),flush=True)
    _,ref,expected,t0=trial(control)
    assert np.array_equal(phase,ref) and np.array_equal(out,expected) and t==t0
    result=dict(shots=shots,seed=224031,simulation_seed=224032,probe_matches_control=True,
                phase_mismatches=int((phase!=p).sum()),mean_charged=t/shots,counts=counts)
    (root/'dynamic.json').write_text(json.dumps(result))
if __name__=='__main__':
    run(Path(sys.argv[1]))
