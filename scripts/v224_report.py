"""Combine a completed private trace, instrumented simulator and Polytof runs."""
import json,sys,hashlib
from collections import Counter
from pathlib import Path
from scripts.v224_audit import identify
from src.dqi.v224_tensor import table_of
def read(p):
    return json.loads(Path(p).read_text())

def build(root):
    run=root/'audit'
    data=read(root/'tables.json')
    maps=data['maps']
    dyn=read(run/'dynamic.json')
    counts=dyn.pop('counts')
    prof=read(run/'profile.json')
    search={r['hash']:r for r in read(root/'all/summary.json')}
    assert search.keys()==maps.keys()
    unique=set()
    bystage=Counter()
    for (h,site,q,terms),(label,n,depth,stage),hits in zip(map(json.loads,(run/'calls').open()),prof,counts,strict=True):
        assert h==label and (depth or hits==dyn['shots'])
        a=maps[h]
        if h not in unique:
            unique.add(h)
            shape=tuple(map(len,q))
            check,new=identify(site,terms,shape)
            assert new==tuple(map(tuple,terms))
            assert search[h]['fgs']==len(new)
            a.update({k:check[k] for k in ('verified_pairs','interpolated_terms') if k in check})
            a['table_sha256']=hashlib.sha256(json.dumps(table_of(new,*shape)).encode()).hexdigest()
            if h.startswith('162cac63'):a['structure']='dual numbers over GF(64)'
            a['observed_calls']=a['observed_charged']=0
        a['observed_calls']+=hits
        a['observed_charged']+=hits*n
        bystage[stage]+=hits*n/dyn['shots']
    assert len(unique)==len(maps)
    for a in maps.values():
        a['mean_calls']=a['observed_calls']/dyn['shots']
        a['mean_charged']=a['observed_charged']/dyn['shots']
    data.update(diagnostic=dyn,mean_tensor_charges_by_stage=bystage,
                unique_tables=len(set(a['table_sha256'] for a in maps.values())),
                charged_static=sum(a['static_charged'] for a in maps.values()),
                joint=read(root/'joint2/extended.json'))
    v=read('receipts/v218-full-decoder.json')['variants']['public_parent']
    for name in ('full','dqi'):
        path=root.parent/'v218/restored-control'/(name+'.kmb')
        with path.open('rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest()==v['build']['unretained_sha256' if name=='full' else 'output_sha256']
    digest=(root/'sha').read_text().split()[0]
    assert digest==(root/'stripped').read_text().split()[0]
    data['control_kmx_sha256']=digest
    Q=v['build']['qubits']
    base=read('receipts/v222-verified.json')
    data['control']={'Q':Q,'static_Q2T':Q*Q*v['build']['static_toffoli_like'],'inherited':{}}
    for label,r in v['verification'].items():
        scale=Q*Q*r['repetition_factor']
        data['control']['inherited'][label]=dict(mean_Q2T=Q*Q*r['toffoli_count'],R=r['repetition_factor'],cost=r['score'],
            conditional_mean_gate_ceiling={str(goal):base['costs']['dqi']*(base['local']/goal)**3/scale for goal in (34,35,35.20360,36.40106)})
    return data
if __name__=='__main__':
    print(json.dumps(build(Path(sys.argv[1])),indent=2))
