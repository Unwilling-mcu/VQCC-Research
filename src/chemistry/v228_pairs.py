"""Allow off-span products that cancel in pairs in the fixed V228 windows."""
from pathlib import Path
import json,sys
from itertools import combinations
import numpy as np
from .v228_product_space import insert,rank,windows,ROOT,require,digest


def support(piv,free,left):
    # Tag the original independent product coordinates. A pair may have
    # two unrelated right operands and needs only its SUM in the old span.
    basis=piv.copy()
    mask=0
    for p in left:
        for x in free:
            t=insert(basis,p&x,0)
            if t:
                mask|=t
    return mask


def probe(entry,ops,rows):
    if rank(rows)==len(ops):
        return 0,0,0
    piv={}
    for v in entry:
        insert(piv,v,0)
    free=[v for v,_ in piv.values()]
    for i,(a,b) in enumerate(ops):
        require(insert(piv,a&b,1<<i) is None,'expected independent original products')
    directions=[sum(((r>>i)&1)<<j for j,r in enumerate(rows)) for i in range(len(ops))]
    require(all(directions),'dead product')
    pairs=set()
    for i,(a,b) in enumerate(ops):
        for c,d in ops[i+1:i+3]:
            for left in (a,b):
                for right in (c,d):
                    pairs.add(tuple(sorted((left,right))))
    counts=[support(piv,free,p).bit_count() for p in pairs]
    return len(counts),max(counts,default=0),sum(k>2 for k in counts)


def run(kmx,npz):
    pins=json.loads((ROOT/'receipts/v228-audit.json').read_text())['loaders']
    require(digest(npz)==json.loads((ROOT/'receipts/v222-verified.json').read_text())['archive']['members']['dfthcsos/submission.npz'],'NPZ')
    with np.load(npz,allow_pickle=False) as z:
        words=z['angle_words']
    previous=[0]*1219
    results=[]
    for k,pin in enumerate(pins):
        path=kmx/f'angle_k_{k}.kmx'
        require(digest(path)==pin['kmx'],'KMx')
        current=[sum(int(x)<<(7*j) for j,x in enumerate(row)) for row in words[:,5*k:5*k+5]]
        cases=[probe(*w) for w in windows(path.read_text(),previous,current)]
        previous=current
        results.append(dict(slot=k,tests=sum(t[0] for t in cases),largest=max(t[1] for t in cases),
                            above_two=sum(t[2] for t in cases)))
    return dict(slots=results,pairs=sum(r['tests'] for r in results),
                support_above_two=sum(r['above_two'] for r in results))

if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
