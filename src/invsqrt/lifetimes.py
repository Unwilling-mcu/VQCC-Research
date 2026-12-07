"""Color scratch intervals separated by mathematically proven zero values.

Track bounded Boolean polynomials in input bits. Replace oversized or
conditional updates by fresh independent atoms. This loses proofs of zeros
but preserves every zero that the pass can prove. All phase operations and
measurement outcomes remain at their original instruction positions.
"""
import heapq
import itertools
import re

WIRE = re.compile(r'\bq(\d+)\b')
ZERO = frozenset()
ONE = frozenset({frozenset()})
PHASE = {'Z','CZ','CCZ','Z_POW','NEG','BIT_INVERT','BIT_STORE0','BIT_STORE1','BIT_XOR','REGISTER','APPEND_TO_REGISTER'}
ARITY = {'X':1,'CX':2,'CCX':3,'SWAP':2,'CSWAP':3,'R':1,'HMR':1}

def compact(text):
    lines=text.splitlines()
    reserved={int(w) for line in lines if line.startswith('APPEND_TO_REGISTER ')
              for w in WIRE.findall(line)}
    if not reserved:
        raise ValueError('Missing public register declarations')
    atoms=itertools.count()
    def unknown():
        return frozenset({frozenset({next(atoms)})})
    values={w:unknown() for w in reserved}
    physical={w:w for w in reserved}
    available=[]
    next_wire=0
    peak=max(reserved)
    old_peak=peak
    depth=0
    output=[]
    def bounded(value):
        return value if len(value)<=24 else unknown()
    def product(a,b):
        if a==b:
            return a
        if len(a)*len(b)>64:
            return unknown()
        terms=set()
        for left in a:
            for right in b:
                terms.symmetric_difference_update([left|right])
        return bounded(frozenset(terms))
    for line in lines:
        words=line.split()
        if not words:
            output.append(line)
            continue
        op=words[0]
        q=list(map(int,WIRE.findall(line)))
        if op=='PUSH_CONDITION':
            depth+=1
        elif op=='POP_CONDITION':
            depth-=1
            if depth<0:
                raise ValueError('Unbalanced condition')
        elif op not in PHASE and (op not in ARITY or len(q)!=ARITY[op]):
            raise ValueError('Unsupported instruction '+op)
        for w in q:
            old_peak=max(old_peak,w)
            if w not in physical:
                if available:
                    loc=heapq.heappop(available)
                else:
                    while next_wire in reserved:
                        next_wire+=1
                    loc=next_wire
                    next_wire+=1
                physical[w]=loc
                peak=max(peak,loc)
                values[w]=ZERO
        output.append(WIRE.sub(lambda m:'q'+str(physical[int(m.group(1))]),line))
        if op in ARITY:
            targets=q[-2:] if op.endswith('SWAP') else q[-1:]
            if depth or 'if' in words:
                for t in targets:
                    values[t]=unknown()
            elif op in ('HMR','R'):
                values[q[0]]=ZERO
            elif op=='SWAP':
                values[q[0]],values[q[1]]=values[q[1]],values[q[0]]
            elif op=='CSWAP':
                c,a,b=q
                change=product(values[c],bounded(values[a]^values[b]))
                values[a]=bounded(values[a]^change)
                values[b]=bounded(values[b]^change)
            else:
                control=ONE
                for w in q[:-1]:
                    control=product(control,values[w])
                values[q[-1]]=bounded(values[q[-1]]^control)
        for w in set(q)-reserved:
            if values[w]==ZERO:
                heapq.heappush(available,physical.pop(w))
    if depth:
        raise ValueError('Unbalanced condition stack')
    return '\n'.join(output)+'\n', dict(original_qubits=old_peak+1,candidate_qubits=peak+1)
