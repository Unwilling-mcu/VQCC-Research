"""Fold clean temporary ANDs used only for diagonal phase kickback."""
import re
from collections import Counter

Q = re.compile(r'\bq(\d+)\b')

def fold(text):
    lines=text.splitlines()
    registers={q for line in lines if line.startswith('APPEND_TO_REGISTER ') for q in Q.findall(line)}
    width=1+max(map(int,Q.findall(text)))
    zero=set(map(str,range(width)))-registers
    active={}
    edits={}
    count=Counter()
    depth=0
    for i,line in enumerate(lines):
        op=line.split()[0]
        q=Q.findall(line)
        if op in ('PUSH_CONDITION','POP_CONDITION'):
            depth+=1 if op=='PUSH_CONDITION' else -1
            active.clear()
            continue
        conditional=bool(depth or ' if ' in line)
        writes=q[-1:] if op in ('X','CX','CCX') else (q[-2:] if op in ('SWAP','CSWAP') else q[:1] if op in ('HMR','R') else [])
        for t,(a,b,start,uses) in list(active.items()):
            if t in q and op=='HMR' and not conditional:
                # Keep the measurement so downstream masks still see an
                # independent random bit. Erasing |ab> adds (-1)^(m ab).
                # Push this phase onto the source before any later operations.
                bit=line.split()[2]
                before=f'CZ q{a} q{b} if {bit}'
                edits[start]=[]
                edits[i]=[line,before]
                for idx in uses:
                    edits[idx]=[lines[idx].replace('Z q'+t,'CZ q'+a+' q'+b,1)]
                count['phase_only_and']+=1
                del active[t]
            elif t in q and op=='Z':
                uses.append(i)
            elif t in q or a in writes or b in writes:
                del active[t]
        if op=='CCX' and not conditional and q[-1] in zero and len(set(q))==3:
            active[q[-1]]=(q[0],q[1],i,[])
        zero.difference_update(writes)
        if op in ('HMR','R') and not conditional:
            zero.add(q[0])
    out=[]
    for i,line in enumerate(lines):
        out.extend(edits.get(i,[line]))
    return '\n'.join(out)+'\n',dict(count)
