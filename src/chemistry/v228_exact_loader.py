"""V228 exact loader workbench (no approximation or orbital changes).

A: replay the full 11-bit address cube with symbolic dirty word registers.
Replace a CCX only if its exact product is in the live GF(2) linear span.
Unchanged HMR and phase gates see exactly the same basis-state values.
B: screen an optimal low-variable *dual basis* for separated bilinear
synthesis of the complete vector-valued truth table. This minimizes only
the sum of slice ranks in this family, not global multiplicative complexity.
High-function preparation, live storage, cleanup and controlled emission
must be priced before using the screen. No native verifier is called here.
"""
import json
from pathlib import Path
from itertools import combinations
from operator import index

N=11
W=35
WIDTH=128
SIZE=1<<N
ONES=(1<<SIZE)-1
CONST=1<<WIDTH


def bits(x):
    if x<0:
        raise ValueError("negative mask")
    while x:
        b=x&-x
        yield b.bit_length()-1
        x^=b


def xor(xs):
    v=0
    for x in xs:
        v^=x
    return v


class Span:
    def __init__(self):
        self.pivots={}
    def reduce(self,v):
        c=0
        for k,(u,a) in sorted(self.pivots.items(),reverse=True):
            if v>>k&1:
                v^=u
                c^=a
        return v,c
    def insert(self,v,c):
        r,d=self.reduce(v)
        if not r:
            return False
        self.pivots[r.bit_length()-1]=(r,c^d)
        return True
    def coord(self,v):
        r,c=self.reduce(v)
        return None if r else c


def header():
    out=[]
    for i,(name,qs) in enumerate([("selection",range(11))]+[
        (f"word_{j}",range(11+7*j,18+7*j)) for j in range(5)]):
        out.extend(f"APPEND_TO_REGISTER q{q} r{i}" for q in qs)
        out.append(f'REGISTER r{i} "{name}"')
    return out


def parse(source, *, allow_overwrite=False):
    lines=[l.strip() for l in source.splitlines() if l.strip()]
    h=header()
    if lines[:len(h)]!=h:
        raise ValueError("unexpected loader register contract")
    seen=set()
    for line in lines[len(h):]:
        s=line.split()
        op=s[0]
        arity={"X":1,"CX":2,"CCX":3,"Z":1,"CZ":2,"HMR":1}.get(op)
        if arity is None:
            raise ValueError("unsupported operation: "+line)
        def number(x,p):
            if not x.startswith(p) or not x[1:].isdigit():
                raise ValueError("invalid operand: "+line)
            return int(x[1:])
        qs=tuple(number(x,"q") for x in s[1:1+arity])
        if len(qs)!=arity or len(set(qs))!=arity or max(qs)>=WIDTH:
            raise ValueError("invalid qubits: "+line)
        tail=s[1+arity:]
        if op=="HMR":
            if len(tail)!=1:
                raise ValueError("invalid measurement")
            b=number(tail[0],"b")
            if b in seen and not allow_overwrite:
                raise ValueError("reused measurement index")
            seen.add(b)
        elif op in ("Z","CZ") and tail:
            if len(tail)!=2 or tail[0]!="if" or number(tail[1],"b") not in seen:
                raise ValueError("unknown phase condition")
        elif tail:
            raise ValueError("unsupported conditional value gate")
        yield op,qs,line


def initial():
    a=[sum(1<<x for x in range(SIZE) if x>>i&1) for i in range(N)]
    a += [1<<(SIZE+j) for j in range(W)]
    return a+[0]*(WIDTH-N-W)


def product(a,b):
    if (a|b)>>SIZE:
        raise ValueError("nonlinear dependency on dirty word input")
    return a&b


def span_at(a,target):
    s=Span()
    s.insert(ONES,CONST)
    # Prefer controls independent of word inputs when possible. Including
    # symbolic dirty columns also permits exact cancellations of word bits.
    for i in sorted(range(WIDTH),key=lambda i:(a[i]>>SIZE!=0,i)):
        if i!=target and a[i]:
            s.insert(a[i],1<<i)
    return s


def replay_loader(source, optimize=False, cx_limit=96):
    """Fail closed on unsupported gates; phases are preserved syntactically.

    Invariant: the exact classical value of each wire on all addresses and
    every possible dirty initial word is unchanged at every gate boundary.
    Value gates must be unconditioned and HMR may not depend on dirty words.
    Consequently the replacement leaves the quantum branch amplitudes,
    measurement signs and existing conditioned phase corrections unchanged
    on the specified initialized-workspace subspace.
    """
    a=initial()
    start=a[:]
    out=header()
    old=new=extra=0
    changes=[]
    for op,qs,line in parse(source):
        if op=="X":
            a[qs[0]]^=ONES
        elif op=="CX":
            c,t=qs
            a[t]^=a[c]
        elif op=="CCX":
            u,v,t=qs
            p=product(a[u],a[v])
            old+=1
            c=span_at(a,t).coord(p) if optimize else None
            if c is not None and c.bit_count()<=cx_limit:
                # Independent exact bit-vector check, including dirty bits.
                check=xor(ONES if i==WIDTH else a[i] for i in bits(c))
                if check!=p or c>>t&1:
                    raise AssertionError("invalid span certificate")
                out.extend(f"X q{t}" if i==WIDTH else f"CX q{i} q{t}" for i in bits(c))
                changes.append(dict(ccx_index=old,target=t,controls=c.bit_count()))
                extra+=c.bit_count()
                a[t]^=p
                continue
            new+=1
            a[t]^=p
        elif op=="HMR":
            if a[qs[0]]>>SIZE:
                raise ValueError("measurement depends on dirty input")
            a[qs[0]]=0
        # Z/CZ change phase only; never move or delete them.
        out.append(line)
    if a[:N]!=start[:N] or any(a[N+W:]):
        raise ValueError("selection or scratch restoration failed")
    if any((a[N+j]>>SIZE)!=(1<<j) for j in range(W)):
        raise ValueError("output is not an XOR oracle on arbitrary dirty words")
    table=tuple(sum(((a[N+j]>>x)&1)<<j for j in range(W)) for x in range(SIZE))
    text="\n".join(out)+"\n"
    if optimize:
        independent=replay_loader(text)
        if independent["table"]!=table or independent["ccx_before"]!=new:
            raise AssertionError("candidate replay failed")
    return dict(table=table,source=text,ccx_before=old,ccx_after=new,
                cx_added=extra,changes=changes)


def rows_rank(rows):
    s=Span()
    for v in rows:
        s.insert(v,0)
    return len(s.pivots)


def factor(rows):
    """Return (high-function bitset, output direction) rank factors."""
    s=Span()
    dirs=[]
    cs=[]
    for v in rows:
        if s.insert(v,1<<len(dirs)):
            dirs.append(v)
        c=s.coord(v)
        if c is None:
            raise AssertionError("span failure")
        cs.append(c)
    result=tuple((sum(((c>>i)&1)<<h for h,c in enumerate(cs)),v)
                 for i,v in enumerate(dirs))
    if any(xor(v for f,v in result if f>>h&1)!=row for h,row in enumerate(rows)):
        raise AssertionError("rank factor mismatch")
    return result


def split_table(table,low):
    low=tuple(sorted(low))
    if not 1<=len(low)<=3 or len(set(low))!=len(low) or min(low)<0 or max(low)>=N:
        raise ValueError("use 1 to 3 distinct low address bits")
    if len(table)!=SIZE:
        raise ValueError("full address cube required")
    table=tuple(index(v) for v in table)
    if any(v<0 or v>=1<<W for v in table):
        raise ValueError("invalid output word")
    high=tuple(i for i in range(N) if i not in low)
    def embed(x,axis):
        return sum(((x>>j)&1)<<i for j,i in enumerate(axis))
    a=[embed(i,low) for i in range(1<<len(low))]
    b=[embed(i,high) for i in range(1<<len(high))]
    return [[table[h|l] for h in b] for l in a]


def optimal_separated_basis(table,low):
    """Minimum sum of ranks over every independent low dual basis.

    Anchor both axes: R(l,h)=F(l,h)+F(l,0)+F(0,h)+F(0,0).
    Enumerate all nonzero dual vectors (127 for three low bits). Their
    weights are ranks of the corresponding high-by-output matrices.
    Greedy independent-set selection is optimal for this vector matroid.
    This certifies the optimum of the *separated-basis* restricted family,
    not the optimum over arbitrary tensor decompositions or native gates.
    """
    f=split_table(table,low)
    anchor=tuple(f[0])
    low_only=tuple(row[0]^f[0][0] for row in f)
    d=len(f)-1
    a=[tuple(v^base^lo for v,base in zip(row,anchor))
       for row,lo in zip(f[1:],low_only[1:])]
    combos=[(0,)*len(anchor)]
    for m in range(1,1<<d):
        b=m&-m
        combos.append(tuple(x^y for x,y in zip(combos[m^b],a[b.bit_length()-1])))
    ranks=[rows_rank(row) for row in combos]
    s=Span()
    chosen=[]
    for m in sorted(range(1,1<<d),key=lambda m:(ranks[m],m)):
        if s.insert(m,1<<len(chosen)):
            chosen.append(m)
            if len(chosen)==d:
                break
    dual=[s.coord(1<<i) for i in range(d)]
    if any(c is None for c in dual):
        raise AssertionError("not a basis")
    g=[sum(((c>>j)&1)<<(i+1) for i,c in enumerate(dual)) for j in range(d)]
    terms=tuple((lowfn,hi,direction) for m,lowfn in zip(chosen,g)
                for hi,direction in factor(combos[m]))
    for l,row in enumerate(f):
        for h,v in enumerate(row):
            got=anchor[h]^low_only[l]^xor(o for u,w,o in terms if u>>l&1 and w>>h&1)
            if got!=v:
                raise AssertionError("lossless basis reconstruction failed")
    # Span dimension is the number of independent nonlinear high functions
    # required if every one must be simultaneously live. It is NOT a bound
    # for all streaming schedules. Count input linear functions separately.
    hs=Span()
    nh=len(anchor)
    hs.insert((1<<nh)-1,0)
    for i in range(N-len(low)):
        hs.insert(sum(1<<h for h in range(nh) if h>>i&1),0)
    affine=len(hs.pivots)
    for col in range(W):
        hs.insert(sum(((v>>col)&1)<<h for h,v in enumerate(anchor)),0)
    for _,h,_ in terms:
        hs.insert(h,0)
    return dict(low=list(low),slice_rank_sum=sum(ranks[m] for m in chosen),
                standard_slice_rank_sum=sum(ranks[1<<i] for i in range(d)),
                selected_dual=chosen,selected_ranks=[ranks[m] for m in chosen],
                simultaneous_high_nonlinear_span=len(hs.pivots)-affine,
                high_function_preparation_and_cleanup="not priced",
                native_cost=None,exact_all_addresses=True,
                anchor=anchor,low_only=low_only,terms=terms)


# Non-XOR extension. A term m -> v means dirty monomial m with its
# address-dependent coefficient vector v. Boolean reduction uses x^2=x.
def plus(x,y):
    d=x.copy()
    for m,v in y.items():
        w=d.get(m,0)^v
        if w:
            d[m]=w
        else:
            d.pop(m,None)
    return d


def times(x,y):
    d={}
    for m,v in x.items():
        for n,w in y.items():
            z=m|n
            d[z]=d.get(z,0)^(v&w)
    return {m:v for m,v in d.items() if v}


def anf_coordinates(values,target,desired,constant):
    pivots={}
    def reduce(v,mask):
        while v:
            m=max(v)
            pivot=m,v[m].bit_length()
            if pivot not in pivots:
                pivots[pivot]=v,mask
                return None
            d,b=pivots[pivot]
            v=plus(v,d)
            mask^=b
        return mask
    reduce(constant,CONST)
    for i,v in enumerate(values):
        if i!=target:
            reduce(v,1<<i)
    control=reduce(desired,0)
    if control is not None:
        check={}
        for i in bits(control):
            check=plus(check,constant if i==WIDTH else values[i])
        if check!=desired or control>>target&1:
            raise AssertionError("ANF dependency failure")
    return control


def replay_anf(source, *, inputs=None, optimize=False, cx_limit=96):
    """Full-cube, arbitrary dirty words unless both legal transition inputs are given.

    inputs=(previous,current) restricts the proof to the specified paired
    forward and reverse rows. This weaker result cannot certify dirty words.
    All HMR outcomes have independent sign coefficients even on bit reuse.
    """
    if inputs is None:
        full=ONES
        dirty=[{1<<j:ONES} for j in range(W)]
        addresses=initial()[:N]
    else:
        prev,cur=map(tuple,inputs)
        n=len(prev)
        if len(cur)!=n or not 1<=n<=SIZE or any(not 0<=index(x)<1<<W for x in prev+cur):
            raise ValueError("transition inputs")
        full=(1<<(2*n))-1
        mask=(1<<n)-1
        addresses=[(v&mask)*(1+(1<<n)) for v in initial()[:N]]
        def paired(rows):
            return [({0:z} if z else {}) for j in range(W)
                    for z in [sum(((index(x)>>j)&1)<<i for i,x in enumerate(rows))]]
        dirty=paired(prev+cur)
    one={0:full}
    a=[({0:v} if v else {}) for v in addresses]+dirty+[{} for _ in range(WIDTH-N-W)]
    start=a[:N]
    out=header()
    phases=[{}]
    latest={}
    changes=[]
    charged=0
    for op,qs,line in parse(source,allow_overwrite=True):
        if op=='X':
            a[qs[0]]=plus(a[qs[0]],one)
        elif op=='CX':
            a[qs[1]]=plus(a[qs[1]],a[qs[0]])
        elif op=='CCX':
            u,v,t=qs
            p=times(a[u],a[v])
            charged+=1
            c=anf_coordinates(a,t,p,one) if optimize else None
            a[t]=plus(a[t],p)
            if c is not None and c.bit_count()<=cx_limit:
                changes.append((charged,t,c.bit_count()))
                out.extend(f"X q{t}" if i==WIDTH else f"CX q{i} q{t}" for i in bits(c))
                continue
        elif op=='HMR':
            latest[int(line.split()[-1][1:])]=len(phases)
            phases.append(a[qs[0]])
            a[qs[0]]={}
        elif op in ('Z','CZ'):
            b=latest[int(line.split()[-1][1:])] if 'if' in line.split() else 0
            p=a[qs[0]] if op=='Z' else times(a[qs[0]],a[qs[1]])
            phases[b]=plus(phases[b],p)
        else:
            raise ValueError("unsupported operation")
        out.append(line)
    if a[:N]!=start or any(a[N+W:]):
        raise ValueError("selection or scratch restoration failed")
    words=a[N:N+W]
    if inputs is not None and (words!=paired(cur+prev) or any(phases)):
        raise ValueError("transition or phase mismatch")
    text="\n".join(out)+"\n"
    if optimize and changes:
        check=replay_anf(text,inputs=inputs)
        if (words,phases)!=(check['words'],check['phases']):
            raise AssertionError('symbolic differential')
    return dict(words=words,phases=phases,source=text,changes=changes,
                before=charged,after=charged-len(changes))


def specialize(polys,words):
    """Evaluate ANF words at one input function per dirty bit."""
    result=[]
    for poly in polys:
        z=0
        for mask,coef in poly.items():
            for j in bits(mask):
                coef&=words[j]
            z^=coef
        result.append(z)
    return result


def audit_family(source,target,low_sets=((0,1,2),)):
    """Write only full-dirty equivalent KMX. Screen the actual chained deltas."""
    import hashlib
    source,target=Path(source),Path(target)
    pins=json.loads((Path(__file__).resolve().parents[2]/'receipts/v228-audit.json').read_text())['loaders']
    paths=[source/f'angle_k_{k}.kmx' for k in range(15)]
    reports=[]
    output=[]
    legal=(1<<1219)-1
    previous=[0]*W
    for k,p in enumerate(paths):
        raw=p.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=pins[k]['kmx']:
            raise ValueError(f'KMX pin mismatch at slot {k}')
        a=replay_anf(raw.decode(),optimize=True)
        if any(v&legal for poly in a['phases'] for v in poly.values()):
            raise ValueError('uncorrected phase on legal inputs')
        current=specialize(a['words'],previous)
        if any((x^y)&legal for x,y in zip(previous,specialize(a['words'],current))):
            raise ValueError('reverse transition')
        delta=[x^y for x,y in zip(previous,current)]
        table=tuple(sum(((v>>i)&1)<<j for j,v in enumerate(delta)) for i in range(SIZE))
        previous=current
        output.append(a['source'])
        r=dict(ccx_before=a['before'],ccx_after=a['after'],changes=a['changes'],
               cx_added=sum(v[2] for v in a['changes']),loader=k)
        r['screens']=[{key:v for key,v in optimal_separated_basis(table,low).items()
                       if key not in ('terms','anchor','low_only')} for low in low_sets]
        reports.append(r)
    target.mkdir(parents=True,exist_ok=False)
    for path,text in zip(paths,output):
        (target/path.name).write_text(text)
    return dict(status="EXACT_CLASSICAL_REPLAY_ONLY",
                before=sum(r["ccx_before"] for r in reports),
                after=sum(r["ccx_after"] for r in reports),
                loaders=reports,official_verification=None,new_score=None)


if __name__=="__main__":
    import sys
    print(json.dumps(audit_family(sys.argv[1],sys.argv[2]),indent=2))
