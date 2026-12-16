"""Conditional lower bounds for affine-input products in full loader DAGs."""
import json
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from random import Random

from .v228_exact_loader import bits, initial, ONES, parse
from .v228_product_space import insert, rank
from .v228_verify import ROOT, digest, require


def graph(text, seed):
    # Restrict the arbitrary-dirty contract to deterministic witnesses.
    # Linear independence on a subset proves independence on the full domain.
    rng = Random(seed)
    values = initial()[:11]+[rng.getrandbits(2048) for _ in range(35)]+[ONES]
    wires = [1 << i for i in range(46)]+[0]*82
    ports = []
    inputs = []
    barriers = []
    epoch = 0

    def evaluate(mask):
        z = 0
        for i in bits(mask):
            z ^= values[i]
        return z

    for op, q, _ in parse(text, allow_overwrite=True):
        if op == 'X':
            wires[q[0]] ^= 1 << 46
        elif op == 'CX':
            wires[q[1]] ^= wires[q[0]]
        elif op == 'CCX':
            a, b, t = q
            ports.extend((wires[a], wires[b]))
            u, v = evaluate(wires[a]), evaluate(wires[b])
            inputs.extend((u,v))
            barriers.append(epoch)
            wires[t] ^= 1 << len(values)
            values.append(u & v)
        else:
            # Value-only relaxation. Drop sign requirements and allow
            # virtual cache reads after reset. Never move a physical gate.
            epoch += 1
            if op == 'HMR':
                wires[q[0]] = 0
    directions = [0]*(len(values)-47)
    for j, row in enumerate(ports+wires):
        for i in bits(row >> 47):
            directions[i] |= 1 << j
    require(rank(values) == len(values), "dependent witness columns")
    return values, inputs, directions, barriers, ports


def relations(d):
    """Every zero XOR of 3..5 distinct nonzero terminal directions, once."""
    require(len(set(d.values())) == len(d) and all(d.values()), "shorter relation")
    pairs = defaultdict(list)
    for i,j in combinations(sorted(d),2):
        pairs[d[i]^d[j]].append((i,j))
    for i in d:
        for p in pairs.get(d[i],()):
            if i < p[0]:
                yield (i,*p)
    for group in pairs.values():
        for a,b in combinations(group,2):
            if a[1] < b[0]:
                yield a+b
    for i,j,k in combinations(sorted(d),3):
        for p in pairs.get(d[i]^d[j]^d[k],()):
            if k < p[0]:
                yield (i,j,k,*p)


def quotient(values, inputs):
    base = {}
    for i,v in enumerate(values):
        require(insert(base,v,1 << i) is None, "dependent basis")
    rows = sorted(base.items(),reverse=True)

    @lru_cache(None)
    def project(i,j):
        x = inputs[i] & inputs[j]
        tag = 0
        for k,(v,t) in rows:
            if x >> (k-1) & 1:
                x ^= v
                tag ^= t
        return x, tag >> 47
    return project


def lifts(group, project):
    # Modulo all nonselected products and primary inputs, every selected
    # diagonal gives a unit vector. Lift the relations of the remaining
    # cross-products by cancelling their selected coordinates.
    ids = [j for i in group for j in (2*i,2*i+1)]
    piv = {}
    kernel = []
    for a,b in combinations(range(len(ids)),2):
        if a//2 == b//2:
            continue
        rem, t = project(ids[a],ids[b])
        sig = 1 << (a*len(ids)+b)
        for k,i in enumerate(group):
            if t >> i & 1:
                sig ^= 1 << (2*k*len(ids)+2*k+1)
        dep = insert(piv,rem,sig)
        if dep is not None:
            kernel.append(dep)
    return kernel


def joint(group, j, inputs, ports, directions, project):
    """Remove cache node j at the same time. Relax all external products
    to free offsets. Can the stripped inputs even span the desired outputs
    quadratically? Only external AND ports and final values are constrained.
    """
    selected = (*group,j)
    mask = sum(1 << i for i in selected)
    ids = [a for i in selected for a in (2*i,2*i+1)]
    clear = [bool(ports[a] & (1 << (47+j))) for a in ids]
    # project uses original controls, followed by the cache columns.
    extra = len(inputs)+j
    piv = {}
    expanded = {}
    core_unique = True
    n = 2*len(group)
    for x,y in combinations(range(len(ids)),2):
        a,b = ids[x],ids[y]
        rem, tag = project(min(a,b),max(a,b))
        # Grant access to the deleted node as well as both of its
        # operands. Track only the polar projection on terminal controls.
        core = (1 << (x*n+y)) if y < n else 0
        dep = insert(expanded,(rem << len(directions)) | (tag & mask),core)
        if dep:
            core_unique = False
        for cond,i in ((clear[x],b),(clear[y],a)):
            if cond:
                r,t = project(i,extra)
                rem ^= r
                tag ^= t
        if clear[x] and clear[y]:
            tag ^= 1 << j
        insert(piv,(rem << len(directions)) | (tag & mask),0)
    for a in ids:
        rem, tag = project(a,extra)
        if insert(expanded,(rem << len(directions)) | (tag & mask),0):
            core_unique = False
    # Restrict each demanded output to selected coordinates.
    targets = {}
    for i in selected:
        for p in bits(directions[i]):
            if p >= 2*len(directions) or p//2 not in selected:
                targets[p] = targets.get(p,0) | (1 << i)
    before = len(piv)
    for row in targets.values():
        insert(piv,row,0)
    need = rank(targets.values())
    if need == len(selected):
        proof = 'port_rank'
    elif (need == len(group) and core_unique and
          before == len(ids)*(len(ids)-1)//2 and
          any(p < len(ports) for p in targets) and
          all(rank([row & ~(1 << i) for row in targets.values()]) == need
              for i in group)):
        # A saving would force every AND into the demand modulo offsets.
        # First AND can only give the cache. Injectivity before restoring
        # the cache fixes its lift up to local affine terms. The second
        # cannot give two or more terminal pairs with one rank-two polar.
        proof = 'nested_floor'
    else:
        proof = 'nested_open'
    return len(piv)-before, proof


def analyze(text, slot):
    values, inputs, d, barriers, ports = graph(text,229000+slot)
    portmask = (1 << len(ports))-1
    cache = [i for i,v in enumerate(d) if v & portmask]
    term = {i:v for i,v in enumerate(d) if not v & portmask}
    require(rank([d[i] & portmask for i in cache]) == len(cache), "cache rank")
    project = quotient(values, inputs+values[47:])
    rel = list(relations(term))
    stats = Counter()
    unresolved = []

    def check(g, kind):
        stats[kind] += 1
        if len({barriers[i] for i in g}) > 1:
            stats["cross_phase_groups"] += 1
        if rank([term[i] for i in g]) == len(g):
            stats["direction_floor"] += 1
            return
        stats["rank_deficient"] += 1
        kernel = lifts(g,project)
        if not kernel:
            # Each active product contributes a whole 2x2 alternating block
            # to the joint polar column space. One new AND adds at most two.
            stats["full_polar_floor"] += 1
            if rank([term[i] for i in g]) == len(g)-1 and all(
                    rank([term[i] for i in g if i != j]) == len(g)-1 for j in g):
                stats["nested_terminal_floor"] += 1
        else:
            stats["unresolved"] += 1
            unresolved.append([list(g),len(kernel)])

    for g in rel:
        check(g, f"relations_{len(g)}")
    # Multiple simultaneous relations permit savings with a product outside
    # the demanded span. Cover every intersecting pair of triples.
    triples = [g for g in rel if len(g)==3]
    merged = {tuple(sorted(set(a+b))) for a,b in combinations(triples,2) if set(a)&set(b)}
    for g in sorted(merged):
        check(g,"joined_triples")
    # Larger independent blocks and actual unions across cache eras.
    width = 16 if len(cache)==82 else 8
    for i in range(0,len(term)-width+1,width//2):
        check(tuple(term)[i:i+width],"sliding")
    # Joint cache + output tests. Include high slots with no short relations.
    groups = rel[:32] or [tuple(term)[i:i+5] for i in range(0,len(term)-4,5)]
    for g in groups:
        influence = {i:sum((ports[p] >> (47+i)) & 1 for t in g for p in (2*t,2*t+1))
                     for i in cache}
        j = max(cache,key=influence.get)
        require(influence[j]>0,"absent cache")
        missing, proof = joint(g,j,inputs,ports,d,project)
        stats[proof] += 1
        stats["joint_tests"] += 1
        stats["joint_missing_dimensions"] += missing
        stats["joint_infeasible"] += bool(missing)
        if not missing:
            stats["joint_span_only"] += 1
    return dict(slot=slot, ccx=len(d), cache_port_rank=len(cache),
                terminal=len(term), terminal_rank=rank(term.values()),
                stats=dict(stats), unresolved=unresolved)


def run(kmx):
    pins = json.loads((ROOT/'receipts/v228-audit.json').read_text())['loaders']
    slots = []
    counts = Counter()
    for k,pin in enumerate(pins):
        p = kmx/f"angle_k_{k}.kmx"
        require(digest(p)==pin["kmx"],"protected KMX")
        r = analyze(p.read_text(),k)
        require(r["ccx"] == pin["before"],"product count")
        slots.append(r)
        counts.update(r["stats"])
    return dict(model="Full loader value DAG, affine controls on selected operands, all outside columns free as offsets",
                witnesses="2048 addresses with deterministic dirty words per slot, Python Random(229000+slot)",
                totals=dict(counts), slots=slots, native_candidate=None, new_score=None)


if __name__ == '__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2))
