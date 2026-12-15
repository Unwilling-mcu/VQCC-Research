"""Enumerate every reachable pivot pattern from the initial shifted weights."""
import json
from .v227_frobenius import GF,block_forward,block_inverse,invert,Counter
from .v226_stream import encode
from .v227_suffix import chain


def paths(n,stick,d=-1,label=0):
    if n==0:
        yield ()
        return
    enabled=d<0 or (not stick and not d and not label)
    for flip in range(1+int(enabled)):
        for tail in paths(n-1,stick,(-d if flip else d)-1,label^flip):
            yield (bool(flip),)+tail


def run():
    f=GF(1,3)
    counts={}
    for k in (2,4,8,16):
        for stick in (False,True):
            count=0
            for flags in paths(k,stick):
                # Choose q=1 for exchanges and zero otherwise. Every pattern has this witness.
                s=list(map(int,flags))+[1,0,1]
                for i in reversed(range(k)):
                    if flags[i]:
                        invert(f,s,i,Counter())
                x=s.copy()
                fs,d,l,_=encode(f,x,k,stick)
                assert tuple(fs)==flags
                y,state=block_forward(f,s,k,stick=stick)
                assert y==tuple(x) and state==(flags,d,l)
                assert block_inverse(f,y,flags)==tuple(s)
                x=s.copy()
                fs,d,l,_=encode(f,x,stick=stick)
                assert chain(f,s,k,stick)[0]==(tuple(x),tuple(fs),d,l)
                count+=1
            counts[f'{k}_sticky_{stick}']=count
    return counts
if __name__=='__main__':
    print(json.dumps(run(),indent=2))
