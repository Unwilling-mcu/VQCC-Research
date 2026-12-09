"""Exact exterior-square factorization of simultaneous nonlinear loader updates.

In an affine frame before a reversible block, each CCX is (d,a,b): add the
direction d times the product of affine parities a,b. A block is closed when
any stored direction changes any other control. Equal-direction updates then
sum as quadratic Boolean polynomials. Symplectic elimination realizes each
such quadratic part with rank/2 products; linear and constant residuals are free.
"""
from collections import defaultdict
from pathlib import Path
import shutil
import tempfile


def bits(x):
    while x:
        low = x & -x
        yield low.bit_length() - 1
        x ^= low


def synthesize(products, n):
    """Return (affine remainder, product list) for a sum over the Boolean ring."""
    sym = [0] * n
    linear = 0
    constant = 1 << n
    low = constant - 1
    for a,b in products:
        linear ^= (a & b)
        if a & constant:
            linear ^= b & low
        if b & constant:
            linear ^= a & low
        for i in bits(a & low):
            sym[i] ^= b & low
        for i in bits(b & low):
            sym[i] ^= a & low
    pairs = []
    for i in range(n):
        if not sym[i]:
            continue
        j = next(bits(sym[i]))
        a,b = sym[j],sym[i]
        pairs.append((a,b))
        linear ^= a & b
        for k in bits(a):
            sym[k] ^= b
        for k in bits(b):
            sym[k] ^= a
    return linear,pairs


def update(direction, controls, n):
    """Conjugate a physical X, CX or CCX into an affine-frame update."""
    target = next(bits(direction))
    rest = direction ^ (1 << target)
    parity_forms = list(controls)
    gates = []
    def cx(a,b):
        gates.append(f'CX q{a} q{b}')
        for j,v in enumerate(parity_forms):
            if v & (1 << b):
                parity_forms[j] ^= 1 << a
    for bit in bits(rest):
        cx(target,bit)
    assert all(not (f >> target & 1) for f in parity_forms)
    pivots = []
    for i in range(len(parity_forms)):
        form = parity_forms[i]
        # Previous extracted parities are allowed as controls, never targets.
        unused=form & ~sum(1 << p for p in pivots)
        pivot = next(bits(unused))
        pivots.append(pivot)
        for k in bits(form ^ (1 << pivot)):
            cx(k,pivot)
    op = ('X','CX','CCX')[len(pivots)]
    core = op + ' ' + ' '.join(f'q{q}' for q in [*pivots,target])
    return [*gates,core,*reversed(gates)]


def compile_rows(source,n):
    constant=1 << n
    out=[]
    replacements=0
    blocks=0
    largest=0
    def start():
        std=[1<<i for i in range(n)]
        return std[:],std,[],[],{}
    forms,inv,rows,terms,old_controls=start()
    def flush():
        nonlocal replacements,blocks,largest,forms,inv,rows,terms,old_controls
        groups=defaultdict(list)
        for d,a,b in terms:
            groups[d].append((a,b))
        compact={}
        for d,products in groups.items():
            if len(products)>1:
                linear,pairs=synthesize(products,n)
                if len(pairs)<len(products):
                    compact[d]=(linear,pairs)
                    replacements+=len(products)-len(pairs)
        if compact:
            blocks+=1
            for d,(linear,pairs) in compact.items():
                for a,b in pairs:
                    out.extend(update(d,[a,b],n))
                if linear & (constant-1):
                    out.extend(update(d,[linear & (constant-1)],n))
                if linear & constant:
                    out.extend(update(d,[],n))
            out.extend(line for line,d in rows if d not in compact)
        else:
            out.extend(line for line,_ in rows)
        largest=max(largest,len(terms))
        forms,inv,rows,terms,old_controls=start()

    for line in source.splitlines():
        w=line.split()
        if not w or w[0] not in ('X','CX','CCX') or 'if' in w:
            if rows: flush()
            out.append(line)
            continue
        ids=[int(x[1:]) for x in w[1:]]
        if w[0]=='X':
            forms[ids[0]] ^= constant
        elif w[0]=='CX':
            a,b=ids
            forms[b] ^= forms[a]
            inv[a] ^= inv[b]
        else:
            a,b,t=ids
            def frames():
                return inv[t],forms[a],forms[b]
            d,p,q=frames()
            if any((d & old).bit_count()%2 for old in old_controls) or any(
                    (e & p).bit_count()%2 or (e & q).bit_count()%2 for e,_,_ in terms):
                flush()
                d,p,q=frames()
            old_controls[p]=old_controls[q]=True
            terms.append((d,p,q))
            rows.append((line,d))
            continue
        rows.append((line,None))
    if rows: flush()
    return '\n'.join(out)+'\n',dict(saved_ccx=replacements,reduced_blocks=blocks,
                                    max_simultaneous_products=largest)


def compile_candidate(official,source_family,target_family):
    import kickmix as km
    checks=[]
    with tempfile.TemporaryDirectory(dir=target_family.parent) as temp:
        stage=Path(temp)
        for member in sorted(source_family.glob('angle_k_*.kmb')):
            native=km.Circuit.from_file(str(member),format='kmb')
            assembly=stage/'source.kmx'
            native.to_file(str(assembly),format='kmx')
            compiled,info=compile_rows(assembly.read_text(),native.num_qubits)
            before=int(native.operation_statistics().num_toffoli_like)
            info.update(member=member.name,before=before,after=before-info['saved_ccx'])
            if info['saved_ccx']:
                c=km.Circuit(compiled)
                if c.num_qubits>native.num_qubits or int(c.operation_statistics().num_toffoli_like)!=info['after']:
                    raise ValueError('Native factorization cost mismatch')
                c.to_file(str(stage/member.name),format='kmb')
            checks.append(info)
        emitted=any(c['saved_ccx'] for c in checks)
        if emitted:
            shutil.copytree(source_family,target_family)
            for f in stage.glob('*.kmb'):
                shutil.copyfile(f,target_family/f.name)
    return dict(generated=emitted,members=checks)
