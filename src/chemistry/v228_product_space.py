"""Search for shared parity products inside exact vector-valued loader windows.

Allow even the full entry span as free controls and offsets in the screen.
This relaxation can reject a window but cannot authorize a rewrite.
"""
import json,sys
from pathlib import Path
import numpy as np
from .v228_exact_loader import parse,bits,initial
from .v228_verify import digest,require,ROOT


def insert(piv,v,tag):
    while v:
        j=v.bit_length()
        if j not in piv:
            piv[j]=(v,tag)
            return None
        f,mask=piv[j]
        v^=f
        tag^=mask
    return tag


def rank(rows):
    piv={}
    for v in rows:
        insert(piv,v,0)
    return len(piv)


def windows(text,prev,cur):
    n=len(prev)
    full=(1<<(2*n))-1
    x=[(v&((1<<n)-1))*(1+(1<<n)) for v in initial()[:11]]
    x.extend(sum(((w>>j)&1)<<i for i,w in enumerate(prev+cur)) for j in range(35))
    x+=[0]*82
    history=[0]*128
    ops=[]
    for op,qs,line in parse(text,allow_overwrite=True):
        if op=='CCX':
            a,b,t=qs
            if history[a] or history[b]:
                yield entry,ops,history
                history=[0]*128
                ops=[]
            if not ops:
                entry=x+[full]
            history[t]^=1<<len(ops)
            ops.append((x[a],x[b]))
            x[t]^=x[a]&x[b]
        elif op=='CX':
            a,b=qs
            x[b]^=x[a]
            history[b]^=history[a]
        elif op=='X':
            x[qs[0]]^=full
        else:
            if ops:
                yield entry,ops,history
                history=[0]*128
                ops=[]
            if op=='HMR':
                x[qs[0]]=0
    if ops:
        yield entry,ops,history
    assert all(x[11+j]==sum(((w>>j)&1)<<i for i,w in enumerate(cur+prev)) for j in range(35))


def screen(entry,ops,output):
    # V = entry span, P = product columns modulo V. For fixed p find
    # (p*V + V) intersect (P + V) exactly by tagging the columns of P.
    base={}
    for x in entry:
        insert(base,x,0)
    free=[v for v,_ in base.values()]
    terms=[]
    change=[]
    for a,b in ops:
        p=a&b
        coord=insert(base,p,1<<len(terms))
        if coord is None:
            change.append(1<<len(terms))
            terms.append(p)
        else:
            change.append(coord^(1<<len(terms)))
    rows=[]
    for row in output:
        z=0
        for i in bits(row):
            z^=change[i]
        rows.append(z)
    demand=rank(rows)
    info=dict(ccx=len(ops),independent=len(terms),target_rank=demand)
    if len(ops)==demand:
        return dict(info,floor=demand)
    choices=set(x for a,b in ops for x in (a,b,a^b))
    # Include pairwise sums between controls of nearby gates, then
    # permit *any* partner from the entire entry span.
    for i,(a,b) in enumerate(ops):
        for c,d in ops[i+1:i+3]:
            choices.update((a^c,a^d,b^c,b^d))
    links=set()
    mixed=0
    largest=0
    for left in choices:
        piv=base.copy()
        possible={}
        for v in free:
            tag=insert(piv,left&v,0)
            if tag:
                insert(possible,tag,0)
        mask=0
        for v,_ in possible.values():
            mask|=v
        if mask.bit_count()>1:
            mixed+=1
            links.add(mask)
        largest=max(largest,mask.bit_count())
    # Each single-product column is contained in one component. Count
    # independent output projections separately inside every component.
    groups=[1<<i for i in range(len(terms))]
    for mask in sorted(links):
        rest=[]
        for g in groups:
            if mask&g:
                mask|=g
            else:
                rest.append(g)
        groups=rest+[mask]
    floor=sum(rank(x&g for x in rows) for g in groups)
    return dict(info,floor=floor,left_forms=len(choices),mixed=mixed,
                max_support=largest,largest_component=max(map(int.bit_count,groups),default=0))


def run(kmx,npz):
    pins=json.loads((ROOT/'receipts/v228-audit.json').read_text())['loaders']
    require(digest(npz)==json.loads((ROOT/'receipts/v222-verified.json').read_text())['archive']['members']['dfthcsos/submission.npz'],'NPZ')
    with np.load(npz,allow_pickle=False) as z:
        words=z['angle_words']
    results=[]
    prev=[0]*1219
    for k,pin in enumerate(pins):
        path=kmx/f'angle_k_{k}.kmx'
        require(digest(path)==pin['kmx'],'KMX')
        cur=[sum(int(x)<<(7*j) for j,x in enumerate(row)) for row in words[:,5*k:5*k+5]]
        trials=[screen(*w) for w in windows(path.read_text(),prev,cur)]
        prev=cur
        totals={j:sum(t.get(j,0) for t in trials) for j in ('ccx','independent','target_rank','left_forms','mixed','floor')}
        assert totals['ccx']==pin['before']
        print(k,totals,file=sys.stderr,flush=True)
        results.append(dict(k=k,windows=len(trials),totals=totals,
                            open_windows=[t for t in trials if t['floor']<t['ccx']]))
    return dict(model='one listed left parity, arbitrary entry partner, individual product in existing quotient span, fixed windows',
                results=results,restricted_floor=sum(r['totals']['floor'] for r in results))
if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
