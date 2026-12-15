"""Account for emitted calls, conditional execution and adjacent shared operands."""
import json, hashlib, sys
from collections import Counter
from pathlib import Path
from src.dqi.v224_tensor import synthesize,table_of,bits,Span

def identify(s,terms,shape):
    new,a=synthesize(terms,*shape)
    # Independent oracle, without expanding either tensor as a sum of tables.
    def eval_at(t,i,j):
        v=0
        for x,y,z in t:
            if (x>>i)&(y>>j)&1: v^=z
        return v
    n,m,k=shape
    table=table_of(new,n,m,k)
    for i in range(n):
        for j in range(m):
            assert table[i][j]==eval_at(terms,i,j)
    family={'altered':'aligned Wronskian pair','joint_half':('J_B' if len(terms)==173 else 'J_A'),
            'prefix':'terminal derivative jet','update':'projected carry update'}
    typ='GF(2^%d) isotope'%n if 'field_degree' in a else family.get(s[0].split(':')[0],s[0])
    a.update(structure=typ,basis_pairs=n*m,calls=0,guarded=0,stages=Counter(),sites=Counter(),
             additional_helpers=0,static_saving=0,static_charged=0,classical_calls=0)
    return a,new

def summarize(root):
    calls=list(map(json.loads,(root/'calls').read_text().splitlines()))
    stages=Counter()
    profile=[]; maps={}; prev=None; joint={}; guards=Counter()
    stage='start'; depth=0; idx=0; active=None; gap=True
    with (root/'trace.kmx').open('rb') as lines:
        for line in lines:
            if line.startswith(b'INFO_TAG "STAGE_'):
                stage=line.split(b'STAGE_')[1].split(b'"')[0].decode()
            elif line.startswith(b'INFO_TAG "V224_end'):
                assert active and count in (0,len(terms))
                a['static_charged']+=count
                if not count: a['classical_calls']+=1
                profile.append([h,count,depth,stage])
                active=None;gap=False
                continue
            elif line.startswith(b'INFO_TAG "V224_'):
                h,s,q,terms=calls[idx];idx+=1
                assert h[:12].encode() in line and not active
                assert len(set(sum(q,[])))==sum(map(len,q))
                if h not in maps:
                    a,new=identify(s,terms,tuple(map(len,q)))
                    maps[h]=a
                a=maps[h];a['calls']+=1;a['sites'][s[0]]+=1;a['stages'][stage]+=1
                a['guarded']+=int(depth!=0)
                if depth:guards[stage]+=1
                a['static_saving']+=len(terms)-a['selected_terms']
                if not gap and prev and depth==0:
                    old,r=prev
                    # No intervening operation. Same ordered input bundle and
                    # completely disjoint other inputs and destinations.
                    for i in (0,1):
                        for j in (0,1):
                            if r[i]==q[j] and not set(r[1-i]+r[2])&set(q[1-j]+q[2]):
                                key=f'{old}:{i}:{h}:{j}'
                                joint[key]=joint.get(key,0)+1
                prev=h,q
                active=h;count=0
                continue
            if line.startswith(b'PUSH_CONDITION'):depth+=1
            if line.startswith(b'POP_CONDITION'):depth-=1
            if line.startswith((b'CCX ',b'CCZ ',b'CSWAP ')):
                stages[stage]+=1
                if active:
                    assert line.startswith(b'CCX ') and b' if ' not in line
                    count+=1
            if not active:gap=True
    assert not depth and not active and idx==len(calls)
    assert sum(stages.values())==333740
    for a in maps.values():
        assert a['static_charged']==(a['calls']-a['classical_calls'])*a['original_terms']
        a['unconditional_per_shot']=a['calls']-a['guarded']
    (root/'profile.json').write_text(json.dumps(profile))
    return dict(calls=idx,stages=stages,guarded=guards,adjacent=joint,maps=maps)

if __name__=='__main__':
    print(json.dumps(summarize(Path(sys.argv[1])),indent=2))
