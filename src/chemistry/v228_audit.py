"""Reproduce KMB exports locally, exact dirty ANF and legal bidirectional checks."""
import json,sys
from pathlib import Path
import numpy as np
from .v228_exact_loader import replay_anf, W, SIZE
from .v228_verify import digest,require,ROOT


def packed(x):
    return np.packbits(x,bitorder='little').tobytes()


def evaluate(poly,inputs):
    out=0
    for m,c in poly.items():
        while m:
            b=m&-m
            c&=inputs[b.bit_length()-1]
            m^=b
        out^=c
    return out


def compare(km,binary,text,check,seed):
    addresses=np.arange(SIZE)
    inp=np.random.default_rng(seed).integers(0,2,(46,SIZE),dtype=np.uint8).astype(bool)
    inp[:11]=((addresses>>np.arange(11)[:,None])&1).astype(bool)
    dirty=[int.from_bytes(packed(row),'little') for row in inp[11:]]
    expected=[evaluate(p,dirty) for p in check['words']]
    outputs=[]
    for c in (binary,km.Circuit(text)):
        sim=km.Simulator(batch_size=SIZE,seed=seed,counting_operations=True)
        sim.use_same_registers_as(c)
        wires=km.array([km.q(i) for i in range(c.num_qubits)])
        sim.write_across_shots(wires[:46],inp)
        sim.do(c)
        z=sim.read_across_shots(wires)
        phase=sim.read_phase_flipped_across_shots()
        require(np.array_equal(z[:11],inp[:11]) and not z[46:].any(),'wire cleanup')
        require([int.from_bytes(packed(row),'little') for row in z[11:46]]==expected,'dirty values')
        require(not phase[:1219].any(),'legal dirty phase')
        outputs.append((packed(phase),packed(z)))
    require(outputs[0]==outputs[1],'native phase/value differential')


def run(official,source,out):
    for name,h in json.loads((ROOT/'configs/official-pins.json').read_text()).items():
        require(digest(official/name)==h,name)
    import kickmix as km
    require(Path(km.__file__).resolve()==(official/'kickmix/kickmix.so').resolve(),'wrong runtime')
    pins=json.loads((ROOT/'receipts/v222-verified.json').read_text())['archive']['members']
    for name,h in pins.items():
        if name.startswith('dfthcsos/'):
            require(digest(source/Path(name).name)==h,name)
    out.mkdir(parents=True,exist_ok=True)
    with np.load(source/'submission.npz',allow_pickle=False) as a:
        w=a['angle_words']
    require(w.shape==(1219,75),'shape')
    prev=[0]*1219
    loaders=[]
    for k in range(15):
        stem=f'angle_k_{k}'
        raw=source/(stem+'.kmb')
        c=km.Circuit.from_file(str(raw),format='kmb')
        path=out/(stem+'.kmx')
        c.to_file(str(path),format='kmx')
        data=path.read_text()
        cur=[sum(int(x)<<(7*j) for j,x in enumerate(row)) for row in w[:,5*k:5*k+5]]
        contract=replay_anf(data,inputs=(prev,cur),optimize=True)
        full=replay_anf(data,optimize=True)
        prev=cur
        require(not any(v&((1<<1219)-1) for p in full['phases'] for v in p.values()),'legal signs')
        for seed in (228101,228102):
            compare(km,c,full['source'],full,seed)
        stats=c.operation_statistics()
        require(c.num_qubits<=128 and stats.num_toffoli_like==full['before'],'native size')
        loaders.append(dict(k=k,kmb=digest(raw),kmx=digest(path),qubits=c.num_qubits,
             before=full['before'],after=full['after'],reachable_after=contract['after'],
             outcome_terms=len(full['phases'])-1,off_domain_phase_terms=sum(bool(p) for p in full['phases']),
             dirty_degree=max(m.bit_count() for p in full['words'] for m in p)))
    return dict(loaders=loaders,totals={key:sum(r[key] for r in loaders) for key in ('before','after','reachable_after')},
        native_dirty_seeds=[228101,228102],addresses_per_seed=SIZE,paired_legal_rows=1219,
        legal_phase_polynomials_zero=True,all_dirty_symbolic=True)

if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
