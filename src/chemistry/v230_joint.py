"""Three same-epoch pilots. Rejection only, no emission or submission."""
import json
import sys
from pathlib import Path
from itertools import combinations

import numpy as np

from .v228_verify import digest, require, ROOT
from .v228_exact_loader import bits, xor
from .v228_product_space import insert, rank
from .v229_global import graph
from .v230_ssa import Loader

PILOTS = {2:2,3:3,10:4}


def mix(values, mask):
    return xor(values[j] for j in bits(mask))


def deficit(base, targets):
    piv = {}
    for x in base:
        insert(piv,x,0)
    before = len(piv)
    for y in targets:
        insert(piv,y,0)
    return len(piv)-before


def smt_rank(free, targets):
    """SMT checks for an output dependence, a necessary condition to save
    one AND even if the nonlinear network has unrestricted nested controls.
    """
    import z3
    piv = {}
    for v in free:
        insert(piv,v,0)
    rows = sorted(piv.items(),reverse=True)
    masks = []
    for v in targets:
        for k,(x,_) in rows:
            if v >> (k-1) & 1:
                v ^= x
        masks.append(v)
    # Column constraints are added lazily from violating witness addresses.
    c = z3.BitVec('combination',len(masks))
    solver = z3.Solver()
    solver.add(c != 0)
    witnesses = []
    while solver.check()==z3.sat:
        residual = mix(masks,solver.model().eval(c).as_long())
        if not residual:
            return 'dependent',witnesses
        j = residual.bit_length()-1
        witnesses.append(j)
        parity = z3.BoolVal(False)
        for i,v in enumerate(masks):
            if v >> j & 1:
                parity = z3.Xor(parity,z3.Extract(i,i,c)==1)
        solver.add(z3.Not(parity))
    require(solver.check()==z3.unsat,'solver unknown')
    return 'unsat',witnesses


def compressed(cache, operands):
    # Every codimension-one linear cache image, then replace a surviving
    # direction by a new nonlinear combination of two pairs of inputs.
    for mask in range(1,1<<len(cache)):
        pivot = next(bits(mask))
        yield 'linear', [x ^ (cache[pivot] if mask>>j & 1 else 0)
                         for j,x in enumerate(cache) if j!=pivot]
    for i,j in combinations(range(len(cache)),2):
        others = [x for k,x in enumerate(cache) if k not in (i,j)]
        a,b = operands[i]
        c,d = operands[j]
        for y in ((a^c)&(b^d),(a^d)&(b^c),a&d,b&c):
            yield 'nonlinear', others+[y]


def pilot(s, text, k, count):
    values, ins, directions, _, ports = graph(text,230000+k)
    require(ports==s.ports,'symbolic ports')
    leaf = [i for i,f in enumerate(s.fanout) if f and not any(s.fanout[j] for j in f)]
    g = leaf[-count:]
    users = sorted(set.union(*(s.fanout[i] for i in g)))
    require(len(g)==count and len(users)>=12,'cone')
    epoch = {s.events[s.charged[i]].epoch for i in g+users}
    require(epoch=={0},'phase boundary')
    # The small cut permits every parity of unselected nodes as an offset.
    # Expose every untouched consumer port, never silently drop a cache use.
    small = users[:4+2*count]
    picked = g+small
    outside = [v for i,v in enumerate(values) if i-47 not in picked]
    external = [p for i,p in enumerate(ports) if i//2 not in picked]+s.labels
    mask = sum(1<<(i+47) for i in picked)
    demanded = []
    piv = {}
    for p in external:
        if insert(piv,p & mask,0) is None:
            demanded.append(mix(values,p & mask))
    lower = deficit(outside,demanded)
    status, witnesses = smt_rank(outside,demanded)
    # Expand to every consumer. No boundary constraints on the old caches.
    # Use the complete target transfer, even if a word depends on many terms.
    selected = set(g+users)
    mask = sum(1<<(i+47) for i in selected)
    require(all(not (p & mask) for i,p in enumerate(ports) if i//2 not in selected),
            'escaping consumer')
    targets = [mix(values,p & mask) for p in s.labels]
    free = [v for i,v in enumerate(values) if i-47 not in selected]
    stripped = [(mix(values,ports[2*j] & ~mask),mix(values,ports[2*j+1] & ~mask))
                for j in users]
    cache = [values[47+i] for i in g]
    operands = [ins[2*i:2*i+2] for i in g]
    # Grant every stripped direct and neighboring cross-pair product,
    # unrestricted cache-to-free interactions and all cache-cache terms.
    fixed = free + [u&v for u,v in stripped]
    for (a,b),(c,d) in zip(stripped,stripped[1:]):
        fixed.extend((a&c,a&d,b&c,b&d))

    def missing(new):
        return deficit(fixed+new+[x&y for x in new for y in free]+
                       [x&y for x,y in combinations(new,2)], targets)

    require(missing(cache)==0,'original reconstruction')
    trials = {'linear':[], 'nonlinear':[]}
    for kind,new in compressed(cache,operands):
        trials[kind].append(missing(new))
    return dict(cache=g,first_consumers=small,cut_ccx=len(picked),cut_rank=lower,
                dependence_smt=status,witness_addresses=witnesses,
                closure_consumers=users,epoch=0,closure_ccx=len(selected),
                output_rank=deficit(free,targets),stripped_deficit=missing([]),
                compressed_deficits=trials)


def run(kmx, folder):
    pins = json.loads((ROOT/'receipts/v228-audit.json').read_text())['loaders']
    manifest = json.loads((ROOT/'receipts/v222-verified.json').read_text())['archive']['members']
    require(len(manifest)==18 and all(digest(folder/p)==h for p,h in manifest.items()),'V222')
    with np.load(folder/'dfthcsos/submission.npz',allow_pickle=False) as z:
        words = z['angle_words']
    prev = [0]*1219
    rows = []
    for k,pin in enumerate(pins):
        path = kmx/f'angle_k_{k}.kmx'
        require(digest(path)==pin['kmx'],'protected loader')
        text = path.read_text()
        cur = [sum(int(x)<<(7*j) for j,x in enumerate(row)) for row in words[:,5*k:5*k+5]]
        s = Loader(text)
        s.audit(text,prev,cur,230100+k)
        prev = cur
        f = list(filter(bool,s.fanout))
        row = dict(slot=k,events=len(s.events),versions=len(s.last),peak_live=s.peak(),
                   charged=len(s.charged),outcomes=len(s.phase)-1,
                   min_pair_consumers=min(len(a|b) for a,b in combinations(f,2)))
        if k in PILOTS:
            row['pilot'] = pilot(s,text,k,PILOTS[k])
        rows.append(row)
        del s
    return dict(v222_hashes=18,paired_addresses=1219,dirty_addresses=2048,
                exact_anf_and_sign_replay=True,slots=rows,native_candidate=None)


if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
