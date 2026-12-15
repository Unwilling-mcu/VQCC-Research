"""Native coherent triangular division, phase mark, and complete inverse."""
import json
import numpy as np
import kickmix as km
from .v218_arithmetic import accumulate
from .v225_block_key import compile_window


def trial(n,degree,split):
    b=km.CircuitBuilder()
    a=b.create_quantum_register(12*degree,'A')
    y=b.create_quantum_register(12*n,'Y')
    work=[]
    def visit(lo,hi):
        if hi-lo<2:
            return
        m=(lo+hi)//2 if split else hi-1
        visit(lo,m)
        d=min(degree,hi-lo-1)
        count=min(hi-m,d)
        work.append((a[:12*d],y[12*lo:12*m],y[12*m:12*(m+count)],
                     compile_window(d,m-lo,m-lo-1,count)))
        visit(m,hi)
    visit(0,n)
    for task in work:
        accumulate(b,*task)
    b.z(y[-1])
    for task in reversed(work):
        accumulate(b,*task)
    c=b.finish_circuit()
    charged=int(c.operation_statistics().num_toffoli_like)
    assert charged==2*sum(len(t[-1]) for t in work)
    f=km.GF2Field(12)
    for seed in [226071,226072]:
        rng=np.random.default_rng(seed)
        sim=km.Simulator(batch_size=256,seed=seed)
        sim.use_same_registers_as(c)
        def load(reg,size):
            z=rng.integers(4096,size=(256,size))
            bits=((z[:,:,None]>>np.arange(12))&1).astype(bool).reshape(256,-1).T.copy()
            sim.write_across_shots(reg,bits)
            return z,bits
        u,ab=load(a,degree)
        x,yb=load(y,n)
        for r in range(256):
            for j in range(1,n):
                for i in range(min(j,degree)):
                    x[r,j]^=f.mul(int(x[r,j-i-1]),int(u[r,i]))
        sim.do(c)
        assert np.array_equal(sim.read_phase_flipped_across_shots(),x[:,-1]>>11)
        for reg,bits in ((a,ab),(y,yb)):
            assert np.array_equal(sim.read_across_shots(reg),bits)
    return dict(words=n,degree=degree,split=split,roundtrip_ccx=charged,
                qubits=c.num_qubits,windows=len(work),seeds=[226071,226072],
                per_seed=256,phase_and_restoration=True)

if __name__=='__main__':
    print(json.dumps([trial(35,18,s) for s in (False,True)],indent=2))
