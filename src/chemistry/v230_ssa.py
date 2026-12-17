"""Value versions and independent measurement outcomes for ANGLE loaders."""
from dataclasses import dataclass
from random import Random

from .v228_exact_loader import (ONES, initial, parse, plus, times,
                                specialize, replay_anf)
from .v228_verify import require


@dataclass(slots=True)
class Event:
    op: str
    sources: tuple
    dest: int | None
    outcome: int
    wire: int
    epoch: int


class Loader:
    def __init__(self, text):
        self.events = []
        self.last = [-1]*128
        self.current = list(range(128))
        self.charged = []
        self.phase = [{}]
        self.bindings = {}
        self.values = [{0:x} for x in initial()[:11]] + [
            {1 << j:ONES} for j in range(35)] + [{} for _ in range(82)]
        self.linear = [1 << i for i in range(46)] + [0]*82
        self.ports = []
        self.labels = []
        epoch = 0
        for i,(op,qs,line) in enumerate(parse(text,allow_overwrite=True)):
            src = tuple(self.current[q] for q in qs)
            for s in src:
                self.last[s] = i
            a = [self.values[s] for s in src]
            f = [self.linear[s] for s in src]
            dest = None
            outcome = 0
            if op == 'X':
                val, mask = plus(a[0],{0:ONES}), f[0] ^ (1 << 46)
            elif op == 'CX':
                val, mask = plus(*a), f[0] ^ f[1]
            elif op == 'CCX':
                val = plus(a[2],times(*a[:2]))
                mask = f[2] ^ (1 << (47+len(self.charged)))
                self.ports.extend(f[:2])
                self.charged.append(i)
            elif op == 'HMR':
                outcome = len(self.phase)
                self.bindings[line.split()[-1]] = outcome
                self.phase.append(a[0])
                val, mask = {}, 0
            elif op in ('Z','CZ'):
                if ' if ' in line:
                    outcome = self.bindings[line.split()[-1]]
                sign = a[0] if op == 'Z' else times(*a)
                self.phase[outcome] = plus(self.phase[outcome],sign)
            else:
                raise ValueError(op)
            if op not in ('Z','CZ'):
                dest = len(self.values)
                self.current[qs[-1]] = dest
                self.values.append(val)
                self.linear.append(mask)
                self.last.append(i)
            self.events.append(Event(op,src,dest,outcome,qs[-1],epoch))
            if op in ('HMR','Z','CZ'):
                epoch += 1
        for s in self.current[:46]:
            self.last[s] = len(self.events)
        self.outputs = [self.values[s] for s in self.current]
        self.labels = [self.linear[s] for s in self.current]
        self.fanout = [set() for _ in self.charged]
        for p,form in enumerate(self.ports):
            for j in range(47,form.bit_length()):
                if form >> j & 1:
                    self.fanout[j-47].add(p//2)

    def peak(self):
        live = sum(i>=0 for i in self.last[:128])
        peak = live
        for i,e in enumerate(self.events):
            live -= sum(self.last[j]==i for j in e.sources)
            if e.dest is not None and self.last[e.dest]>i:
                live += 1
            peak = max(live,peak)
        return peak

    def audit(self, text, prev, cur, seed):
        ref = replay_anf(text)
        replay_anf(text,inputs=(prev,cur))
        require(self.outputs[11:46]==ref['words'] and self.phase==ref['phases'],
                'source polynomial differential')
        # Independent packed basis-state simulation from original gates.
        rng = Random(seed)
        dirty = [rng.getrandbits(2048) for _ in range(35)]
        w = initial()[:11]+dirty+[0]*82
        outcomes = {}
        sign = 0
        draws = [ONES]
        for op,q,line in parse(text,allow_overwrite=True):
            if op=='X':
                w[q[0]] ^= ONES
            elif op=='CX':
                w[q[1]] ^= w[q[0]]
            elif op=='CCX':
                w[q[2]] ^= w[q[0]] & w[q[1]]
            elif op=='HMR':
                b = rng.getrandbits(2048)
                draws.append(b)
                outcomes[line.split()[-1]] = b
                sign ^= b & w[q[0]]
                w[q[0]] = 0
            else:
                cond = outcomes[line.split()[-1]] if ' if ' in line else ONES
                sign ^= cond & w[q[0]] & w[q[-1]]
        require(w==specialize(self.outputs,dirty),'dirty differential')
        require(len(draws)==len(self.phase),'instrument size')
        for bit,poly in zip(draws,specialize(self.phase,dirty)):
            sign ^= bit & poly
        require(sign==0,'branch sign')
