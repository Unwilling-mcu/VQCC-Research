"""Run pinned Polytof executables on actual field_tensor tables in an isolated directory."""
import json, re, subprocess, sys
from pathlib import Path
import numpy as np
from src.dqi.v224_tensor import table_of,bits

def run(calls,bin_dir,work):
    tensors=work/'data/tensors'
    pools=work/'data/cpd/topp'
    for folder in (tensors,pools,work/'data/transform'):
        folder.mkdir(parents=True,exist_ok=True)
    examples={}
    for line in calls.read_text().splitlines():
        h,s,q,t=json.loads(line)
        examples.setdefault((tuple(map(len,q)),len(t),h),t)
    def launch(label,program,*args):
        p=subprocess.run([bin_dir/program,*map(str,args)],cwd=work,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=120)
        (work/label).write_text(p.stdout)
        if p.returncode or 'FAIL' in p.stdout: raise ValueError(p.stdout[-500:])
        return p.stdout
    results=[]
    seen=set()
    for idx,((shape,rank,h),terms) in enumerate(sorted(examples.items()),7100):
        n,m,k=shape
        triples=[(i,n+j,n+m+z) for i,row in enumerate(table_of(terms,n,m,k))
                 for j,w in enumerate(row) for z in bits(w)]
        np.save(tensors/f'{idx}.npy',np.array([(n+m+k,)*3,*triples],dtype=np.int64))
        words=[]
        for a,b,c in terms:
            for v in (a,b<<n,c<<(n+m)):
                words.extend([v&((1<<64)-1),v>>64])
        np.save(pools/f'{idx}-{rank:05d}.npy',np.array([words],dtype=np.uint64))
        fg=launch(f'{idx}.fg','seeded',idx,'--continue','--fgs','--verify','-s',8,'-m',20,'-f',5000,'-t',1)
        assert 'Continued from' in fg and f'=== Rank {rank} ===' in fg
        best=int(re.search(r'Best rank: (\d+)',fg)[1])
        if (shape,rank) in seen:
            results.append(dict(hash=h,shape=shape,incumbent=rank,fgs=best))
            continue
        seen.add((shape,rank))
        bco=launch(f'{idx}.bco','bco',idx,'--save','--verify','--patience',1,'-t',1)
        nnz=len(np.load(tensors/f'{idx+1000}.npy'))-1
        cp=launch(f'{idx}.cp','seeded',idx+1000,'--sge','--verify','-t',1)
        assert ' ok' in cp
        r=dict(hash=h,shape=shape,incumbent=rank,nnz=len(triples),bco_nnz=nnz,
               sge=int(re.search(r'SGE .*? -> (\d+)',cp)[1]),
               fgs=min(map(int,re.findall(r'=== Rank (\d+) ===',fg))))
        print(r,flush=True)
        results.append(r)
    (work/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':
    run(*(Path(x).resolve() for x in sys.argv[1:]))
