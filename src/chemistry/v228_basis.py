"""Separated low/high synthesis on *chained* deltas, not standalone zero-word calls."""
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np
from .v228_exact_loader import (N,W,SIZE,WIDTH,ONES,initial,parse,optimal_separated_basis,bits)


def recover(kmx,npz):
    """Follow actual value path. Phase and dirty-word checks belong to the separate audit."""
    pin=json.loads(Path("receipts/v222-verified.json").read_text())["archive"]["members"]
    if hashlib.sha256(npz.read_bytes()).hexdigest()!=pin["dfthcsos/submission.npz"]:
        raise ValueError("V222 input mismatch")
    with np.load(npz,allow_pickle=False) as data:
        table=data["angle_words"].astype(np.int64)
    a=initial()
    a[N:N+W]=[0]*W
    for k in range(15):
        old=a.copy()
        path=kmx/f'angle_k_{k}.kmx'
        cost=0
        for op,qs,_ in parse(path.read_text(),allow_overwrite=True):
            if op=='X':
                a[qs[0]]^=ONES
            elif op=='CX':
                a[qs[1]]^=a[qs[0]]
            elif op=='CCX':
                a[qs[2]]^=a[qs[0]]&a[qs[1]]
                cost+=1
            elif op=='HMR':
                a[qs[0]]=0
            elif op not in ('Z','CZ'):
                raise ValueError(op)
        assert a[:N]==old[:N] and not any(a[N+W:])
        def packed(words):
            return tuple(sum(((p>>x)&1)<<i for i,p in enumerate(words)) for x in range(SIZE))
        expected=(table[:,5*k:5*k+5]<<(7*np.arange(5))).sum(axis=1)
        assert np.array_equal(packed(a[N:N+W])[:1219],expected)
        yield packed([a[i]^old[i] for i in range(N,N+W)]),cost


def rank(cols):
    span={}
    for v in cols:
        while v:
            key=v.bit_length()
            if key in span:
                v^=span[key]
            else:
                span[key]=v
                break
    return len(span)


def quick(table,low):
    # Rank on the shorter 35-column axis. Transpose once per partition.
    a=np.array(table,dtype=np.uint64).reshape((2,)*N)
    lo=[N-1-i for i in sorted(low,reverse=True)]
    a=a.transpose(lo+[i for i in range(N) if i not in lo]).reshape(1<<len(low),-1)
    a=a[1:]^a[0]
    a^=a[:,0:1].copy()
    columns=np.packbits(((a[:,:,None]>>np.arange(W,dtype=np.uint64))&1).astype('u1'),axis=1,bitorder='little')
    columns=[[int.from_bytes(v.tobytes(),'little') for v in row.T] for row in columns]
    combos=[[0]*W]
    weights=[]
    for c in range(1,1<<len(columns)):
        bit=c&-c
        z=[x^y for x,y in zip(columns[bit.bit_length()-1],combos[c^bit])]
        combos.append(z)
        weights.append((rank(z),c))
    selected=[]
    score=0
    for w,c in sorted(weights):
        if rank(selected+[c])>len(selected):
            selected.append(c)
            score+=w
            if len(selected)==len(columns):
                break
    return score


def anf(rows):
    rows=list(rows)
    i=1
    while i<len(rows):
        for j in range(i,len(rows)):
            if i&j:
                rows[j]^=rows[j^i]
        i*=2
    return rows


def prices(screen):
    """Cost an explicit XOR schedule with streamed high-function batches.

    Make all three local monomial bases, one CCX per nonlinear monomial.
    A cross monomial of the two high halves updates every required function
    in a batch via fanout conjugation. Piggyback the anchor onto batch zero.
    HMR uncomputes each temporary after its last read. For each outcome pay
    the sign using CZ on the same two monomial wires (Z or constant phase
    on linear/constant terms). Each product counted once per relevant batch.
    """
    b=len(screen['low'])
    high=N-b
    terms=screen['terms']
    rows=[v|sum(((f>>i)&1)<<(W+j) for j,(_,f,_) in enumerate(terms))
          for i,v in enumerate(screen['anchor'])]
    columns=anf(rows)
    assert anf(columns)==rows
    scenarios=[]
    for split in range(1,high):
        groups=[b,split,high-split]
        prep=sum((1<<w)-w-1 for w in groups)
        capacity=WIDTH-N-W-prep
        if capacity<=0:
            continue
        # Local monomials are free to XOR after prep. Count each cross pair once.
        cross=[v for i,v in enumerate(columns) if i>>split and i&((1<<split)-1) and v]
        batches=0
        products=0
        for start in range(0,max(1,len(terms)),capacity):
            take=((1<<capacity)-1)<<(W+start)
            if start==0:
                take|=(1<<W)-1
            products+=sum(bool(v&take) for v in cross)
            batches+=1
        scenarios.append(dict(high_split=split,local_prep=prep,high_cross=products,
              term_ccx=len(terms),batches=batches,peak=N+W+prep+min(len(terms),capacity),
              charged=prep+products+len(terms)))
    return min(scenarios,key=lambda r:r['charged'])



def emit(screen):
    """Emit exactly the priced schedule. For each measured high bit repay its
    ANF using still-live monomial registers. The high functions vanish at zero."""
    from .v228_exact_loader import header
    lines=header()
    plan=prices(screen)
    built=[]
    feedback=0
    def gate(name,*w):
        lines.append(name+' '+' '.join('q'+str(q) for q in w))
    def erase(w,pairs):
        nonlocal feedback
        lines.append(f'HMR q{w} b{feedback}')
        for pair in pairs:
            if pair:
                lines.append(('CZ' if len(pair)==2 else 'Z')+' '+
                     ' '.join(f'q{i}' for i in pair)+f' if b{feedback}')
        feedback+=1
    def monomials(axis):
        d={}
        for i in range(1,1<<len(axis)):
            l=i&-i
            q=axis[l.bit_length()-1]
            if i==l:
                d[i]=q
            else:
                d[i]=N+W+len(built)
                built.append((d[i^l],q,d[i]))
                gate('CCX',*built[-1])
        return d
    def update(ctrl,targets):
        if not targets:
            return
        if len(ctrl)<=1:
            for w in targets:
                gate('CX' if ctrl else 'X',*ctrl,w)
        else:
            q,*rest=targets
            for w in rest:
                gate('CX',q,w)
            gate('CCX',*ctrl,q)
            for w in rest:
                gate('CX',q,w)
    low=monomials(screen['low'])
    high=[i for i in range(N) if i not in screen['low']]
    n=plan['high_split']
    a=monomials(high[:n])
    b=monomials(high[n:])
    for i,mask in enumerate(anf(screen['low_only'])):
        if mask:
            assert i
            update([low[i]],[N+j for j in bits(mask)])
    first=N+W+len(built)
    capacity=WIDTH-first
    terms=screen['terms']
    for start in range(0,max(1,len(terms)),capacity):
        part=terms[start:start+capacity]
        rows=[(v if start==0 else 0)|sum(((f>>i)&1)<<(W+j) for j,(_,f,_) in enumerate(part))
             for i,v in enumerate(screen['anchor'])]
        correct=[[] for _ in part]
        for m,z in enumerate(anf(rows)):
            if not z:
                continue
            u,v=m%2**n,m>>n
            ctrl=([a[u]] if u else [])+([b[v]] if v else [])
            assert ctrl or z>>W==0
            targets=[]
            for j in bits(z):
                if j<W:
                    targets.append(N+j)
                else:
                    targets.append(first+j-W)
                    correct[j-W].append(ctrl)
            update(ctrl,targets)
        for j,(l,_,out) in enumerate(part):
            coeff=anf([(l>>i)&1 for i in range(len(low)+1)])
            assert not coeff[0]
            p,*rest=[low[i] for i,x in enumerate(coeff) if x]
            for w in rest:
                gate('CX',w,p)
            update([p,first+j],[N+i for i in bits(out)])
            for w in rest:
                gate('CX',w,p)
            erase(first+j,correct[j])
    for a,b,c in reversed(built):
        erase(c,[(a,b)])
    return '\n'.join(lines)+'\n'


def native(t,low):
    from .v228_exact_loader import replay_anf
    import kickmix as km
    s=optimal_separated_basis(t,low)
    plan=prices(s)
    text=emit(s)
    a=replay_anf(text)
    assert not any(a['phases'])
    for j,out in enumerate(a['words']):
        assert out=={1<<j:ONES,0:sum(((v>>j)&1)<<i for i,v in enumerate(t))} or (
            out=={1<<j:ONES} and not any((v>>j)&1 for v in t))
    c=km.Circuit(text)
    assert c.operation_statistics().num_toffoli_like==plan['charged'] and c.num_qubits==plan['peak']
    return dict(charged=plan['charged'],peak=plan['peak'],all_dirty_anf=True,
                all_independent_hmr_signs_cleared=True,kmx_sha256=hashlib.sha256(text.encode()).hexdigest())

def run(kmx,npz):
    rows=[]
    for k,(t,cost) in enumerate(recover(kmx,npz)):
        trials=[]
        for n in (1,2,3):
            scores=sorted((quick(t,p),p) for p in combinations(range(N),n))
            # Retain both the best rank and natural split for complete costing.
            for low in sorted({scores[0][1],tuple(range(n))}):
                s=optimal_separated_basis(t,low)
                assert (s['slice_rank_sum'],low) in scores
                trials.append(dict(partitions=len(scores),minimum_rank=scores[0][0],low=low,
                    standard=s['standard_slice_rank_sum'],optimized=s['slice_rank_sum'],
                    simultaneous_high_dimension=s['simultaneous_high_nonlinear_span'],
                    schedule=prices(s)))
        # Legal rows are downward closed under taking bit subsets.
        alt=anf(anf(t)[:1219]+[0]*(SIZE-1219))
        assert tuple(alt[:1219])==t[:1219]
        tests=[dict(low=list(range(n)),schedule=prices(optimal_separated_basis(alt,range(n)))) for n in (1,2,3)]
        selected=min(trials+tests,key=lambda r:r['schedule']['charged'])
        rows.append(dict(k=k,baseline=cost,screened=trials,legal_anf_extension=tests,
            best=selected['schedule']['charged'],native=native(alt if selected in tests else t,selected['low'])))
        print(k,cost,rows[-1]['best'],file=sys.stderr,flush=True)
    return dict(source='V222 chained forward deltas, legal rows verified against protected NPZ',
        nonlegal_extension='Source extension is chained values only. The alternative extension zeros ANF coefficients from 1219 onwards. Emitted XOR oracles reproduce all legal transitions. Their dirty action need not match the original off the chain.',
        sum_baseline=sum(r['baseline'] for r in rows),modeled_family=sum(r['best'] for r in rows),
        better_loaders=[r['k'] for r in rows if r['best']<r['baseline']],loaders=rows,
        scope='Exact matroid screen over 231 coordinate partitions per loader. Tiled monomial costs on selected partitions. The cheapest priced schedule for each member is compiled and counted with Kickmix, without a full official run.')

if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
