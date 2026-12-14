"""Bounded quadratic rematerialization for complete Kickmix inverter programs.

Every recipe describes the current value of its destination in the *other* wires.
During an idle gap two different endpoint recipes can erase and restore that
value. The screen counts simultaneous wires after dropping every eligible gap,
even mutually conflicting gaps, yielding an optimistic bound for this pass.
"""
from collections import Counter
import hashlib
from pathlib import Path
import re
import tempfile

WIRE = re.compile(r'\bq(\d+)\b')
ZERO = frozenset()
ONE = frozenset({0})
LIMIT = 12


def bounded(expr, target):
    if len(expr) > LIMIT or any(m.bit_count() > 2 or m & (1 << target) for m in expr):
        return None
    return expr


def replace_wire(expr, target, delta):
    bit = 1 << target
    result = set(expr)
    for term in expr:
        if term & bit:
            for added in delta:
                value = (term ^ bit) | added
                result.symmetric_difference_update([value])
    return frozenset(result)


def emit(recipe, target):
    rows = []
    for term in sorted(recipe):
        controls = [i for i in range(term.bit_length()) if term >> i & 1]
        rows.append(' '.join([('X','CX','CCX')[len(controls)], *('q'+str(i) for i in controls+[target])]))
    return rows


def screen(assembly):
    lines = assembly.splitlines()
    operands = [tuple(map(int, WIRE.findall(line))) for line in lines]
    width = max(q for qs in operands for q in qs)+1
    inputs = {q for line, qs in zip(lines,operands) if line.startswith('APPEND_TO_REGISTER ') for q in qs}
    recipes = [None if i in inputs else ZERO for i in range(width)]
    active = set(inputs)
    ends = {}
    gaps = []
    occupancy = []
    release = []
    depth = 0
    def change(t, delta, guard):
        for j, expr in enumerate(recipes):
            if expr is None:
                continue
            if j == t:
                recipes[j] = None if guard else bounded(expr ^ delta,j)
            elif any(m & (1 << t) for m in expr):
                recipes[j] = None if guard else bounded(replace_wire(expr,t,delta),j)
    for i,(line,qs) in enumerate(zip(lines,operands)):
        parts = line.split()
        op = parts[0]
        qs = () if op in ('REGISTER','APPEND_TO_REGISTER') else qs
        for q in qs:
            if q in ends:
                left,opened = ends.pop(q)
                if left+1 < i and depth == 0 and recipes[q] is not None:
                    gaps.append((left,i,q,opened,recipes[q]))
        occupancy.append(sum(1<<j for j in active.union(qs)))
        guarded = depth > 0 or 'if' in parts
        if op in ('X','CX','CCX'):
            t = qs[-1]
            change(t, frozenset({sum(1<<j for j in qs[:-1])}),guarded)
        elif op in ('SWAP','CSWAP'):
            a,b = qs[-2:]
            if guarded:
                change(a, ZERO, True)
                change(b, ZERO, True)
            else:
                change(b, frozenset({1<<a}),False)
                control = (1<<qs[0]) if op=='CSWAP' else 0
                change(a, frozenset({control | (1<<b)}),False)
                change(b, frozenset({1<<a}),False)
        elif op in ('R','HMR'):
            change(qs[0], ZERO, True)
            if not guarded:
                recipes[qs[0]] = ZERO
        elif op=='PUSH_CONDITION':
            depth+=1
        elif op=='POP_CONDITION':
            depth-=1
        elif op not in {'Z','CZ','CCZ','NEG','Z_POW','REGISTER','APPEND_TO_REGISTER',
                        'BIT_INVERT','BIT_STORE0','BIT_STORE1','BIT_XOR'}:
            raise ValueError(op)
        active.update(qs)
        freed = tuple(q for q in qs if recipes[q]==ZERO)
        release.append(freed)
        active.difference_update(freed)
        for q in qs:
            if depth==0 and recipes[q]:
                ends[q] = i,recipes[q]
    # Each wire's gaps are disjoint. A difference array gives the exact number
    # of eligible parked values at every operation in this recipe family.
    sweep = [0]*(len(lines)+1)
    for left,right,q,_,_ in gaps:
        sweep[left+1] += 1
        sweep[right] -= 1
    n=0
    histogram=Counter()
    worst_idx=0
    for i, live in enumerate(occupancy):
        n+=sweep[i]
        possible=live.bit_count()-n
        histogram[possible]+=1
        if possible==max(histogram):
            worst_idx=i
    lower=max(histogram)
    return (lines,operands,inputs,release,gaps),dict(source_width=width,charged_recipe_gaps=sum(
        any(m.bit_count()==2 for m in a|b) for _,_,_,a,b in gaps),
        recipe_gaps=len(gaps),family_minimum_peak=lower,blocking_cut=worst_idx+1,
        blocking_operation=lines[worst_idx],optimistic_live_histogram=dict(sorted(histogram.items())),
        width_35_possible=lower<=35,width_34_possible=lower<=34)


def compile_text(assembly, limit):
    (lines,operands,inputs,release,gaps),report=screen(assembly)
    report.update(width_limit=limit, generated=False)
    if max(inputs, default=-1) >= limit:
        report.update(status='REGISTER_EXCEEDS_LIMIT')
        return None,report
    if report['family_minimum_peak']>limit:
        report['status']='INFEASIBLE_IN_SCREENED_FAMILY'
        return None,report
    # Overlapping parks may conflict in endpoint supports. Allocate and check
    # every emitted elementary instruction, abandoning an infeasible schedule.
    start={(a,q):(b,left,right) for a,b,q,left,right in gaps}
    mapping={q:q for q in inputs}
    parked={}
    out=[]
    charged=0
    def physical(line):
        for q in map(int,WIRE.findall(line)):
            if q in parked:
                raise ValueError('overlapping endpoint supports')
            if q not in mapping:
                free=next((k for k in range(limit) if k not in mapping.values()),None)
                if free is None:
                    raise ValueError('insufficient live slots')
                mapping[q]=free
        out.append(WIRE.sub(lambda m:'q'+str(mapping[int(m[1])]),line))
    try:
        for i,(line,qs) in enumerate(zip(lines,operands)):
            for q in qs:
                if q in parked:
                    end,recipe=parked.pop(q)
                    assert end==i
                    for gate in emit(recipe,q):
                        physical(gate)
                        charged+=gate.startswith('CCX')
            physical(line)
            for q in release[i]:
                mapping.pop(q,None)
            for q in qs:
                gap=start.get((i,q))
                if gap and q in mapping:
                    end,clear,restore=gap
                    for gate in emit(clear,q):
                        physical(gate)
                        charged+=gate.startswith('CCX')
                    mapping.pop(q)
                    parked[q]=(end,restore)
        # Return every measured register to the locations in its declaration.
        for q in sorted(inputs):
            if q not in mapping:
                physical(f'X q{q}')
                physical(f'X q{q}')
            slot=mapping[q]
            if slot!=q:
                out.append(f'SWAP q{slot} q{q}')
                for j,k in tuple(mapping.items()):
                    if k==q:
                        mapping[j]=slot
                mapping[q]=q
    except ValueError as exc:
        report.update(status='SCHEDULE_REJECTED',reason=str(exc))
        return None,report
    report.update(status='COMPILED',generated=True,extra_static_ccx=charged)
    return '\n'.join(out)+'\n',report


def compile_candidate(official,source_kmb,target_kmb):
    import sys
    sys.path.insert(0,str(Path(official)/'kickmix'))
    import kickmix as km
    if Path(km.__file__).resolve().parent!=(Path(official)/'kickmix').resolve():
        raise ValueError('Unexpected runtime')
    with tempfile.TemporaryDirectory() as tmp:
        kmx=Path(tmp)/'invsqrt.kmx'
        km.Circuit.from_file(str(source_kmb),format='kmb').to_file(str(kmx),format='kmx')
        program=kmx.read_text()
        code,report=compile_text(program,35)
        report['source_sha256']=hashlib.sha256(Path(source_kmb).read_bytes()).hexdigest()
        if code is not None:
            kmx.write_text(code)
            km.Circuit.from_file(str(kmx),format='kmx').to_file(str(target_kmb),format='kmb')
        return report
