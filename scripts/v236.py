"""V236 reversible phase circuits. Run in an empty directory with NumPy 2.2.4."""
"""Screen fixed-point phase tables using the full VQCC integer domain."""
import numpy as np
N=3133452
def table(degree,bits,precision):
    # x=2^e*(1+(index+t)/count), t in [0,1).
    count=1<<bits
    nodes=(1+np.cos(np.pi*(np.arange(degree+1)+.5)/(degree+1)))/2
    values=(1+(np.arange(count)[:,None]+nodes)/count)**-.5
    coef=np.linalg.solve(np.vander(nodes,increasing=True),values.T).T
    return np.rint(np.stack([coef,coef/np.sqrt(2)])*(1<<precision)).astype(np.int64)

import numpy as np
def adjust(b,p):
    lut=table(2,b,p).reshape(-1,3)
    lower=np.full(len(lut),-1e9)
    upper=-lower.copy()
    for e in range(N.bit_length()):
        x=np.arange(1<<e,min(N+1,2<<e),dtype=np.int64)
        h=(x-(1<<e))<<b
        idx=(h>>e)+((e%2)<<b)
        r=h%(1<<e)
        c=lut[idx]
        a=c[:,1]+((c[:,2]*r+(1<<e)//2)>>e)
        y=c[:,0]+((a*r+(1<<e)//2)>>e)
        ideal=(1<<(p+e//2))/np.sqrt(x)
        np.maximum.at(lower,idx,ideal*(1-2**-24)-y)
        np.minimum.at(upper,idx,ideal*(1+2**-24)-y)
    shift=np.minimum(np.rint((lower+upper)/2).astype(int),(1<<p)-1-lut[:,0])
    bad=(shift<lower)|(shift>upper)
    return np.where(shift)[0],shift[shift!=0],int(bad.sum())

"""Measurement-free inverse-square-root phase circuits, little endian."""
from decimal import Decimal
from pathlib import Path
from collections import Counter
import numpy as np

class Circuit:
    def __init__(self):
        self.q=0
        self.ops=[]
        self.x=self.alloc(22)
    def alloc(self,n):
        self.q+=n
        return list(range(self.q-n,self.q))
    def gate(self,*args):
        assert len(set(args))==len(args)
        self.ops.append(('X','CX','CCX')[len(args)-1]+' '+ ' '.join('q%d'%q for q in args))
    def add(self,a,b,minus=False):
        assert len(a)==len(b)
        start=len(self.ops)
        carry=[self.zero]+a[:-1]
        for x,y,z in zip(a,b,carry):
            self.gate(x,y)
            self.gate(x,z)
            self.gate(z,y,x)
        for x,y,z in reversed(list(zip(a,b,carry))):
            self.gate(z,y,x)
            self.gate(x,z)
            self.gate(z,y)
        if minus: self.ops[start:]=self.ops[start:][::-1]
    def load(self,addr,rows,bus):
        # In-place split of a one-hot path into left and right children.
        def walk(n,parent,index):
            if n==len(addr):
                for bit,q in enumerate(bus):
                    if (rows[index]>>bit)&1: self.gate(parent,q)
                return
            child=stack[n]
            self.gate(parent,addr[n],child)
            self.gate(child,parent)
            walk(n+1,parent,index)
            self.gate(child,parent)
            walk(n+1,child,index+(1<<n))
            self.gate(parent,addr[n],child)
        root,*stack=self.alloc(len(addr)+1)
        self.gate(root)
        walk(0,root,0)
        self.gate(root)
    def normalize(self):
        # prefix[e] is one when all higher bits are zero.
        prefix=self.alloc(23)
        self.gate(prefix[22])
        f=self.alloc(21)
        exp=self.alloc(5)
        for e in reversed(range(22)):
            self.gate(prefix[e+1],self.x[e],prefix[e])
            for j in range(e):
                self.gate(prefix[e],self.x[j],f[21-e+j])
            for k in range(5):
                if e>>k&1: self.gate(prefix[e],exp[k])
            self.gate(prefix[e+1],prefix[e])
        return f,exp
    def scaled(self,y,r,k):
        # Magnitudes alternate signs. Negative products round ties toward zero.
        n=max(len(y),len(r))+1
        prod=self.alloc(n+len(r))
        bias=(1<<(len(r)-1))-(k%2==0)
        for j in range(len(r)):
            if bias>>j&1: self.gate(prod[j])
        row=self.row[:n]
        for index,bit in enumerate(r):
            for u,v in zip(y,row): self.gate(bit,u,v)
            self.add(row,prod[index:index+n])
            for u,v in zip(y,row): self.gate(bit,u,v)
        return prod[len(r):]
    def build(self,d,b,p):
        f,exp=self.normalize()
        r=f[:-b]
        lut=table(d,b,p).reshape(-1,d+1)
        if (d,b,p)==(2,7,26):
            ids,delta,bad=adjust(b,p)
            assert not bad
            lut[ids,0]+=delta
        assert np.all(lut*((-1)**np.arange(d+1))>=0)
        widths=[int(abs(col).max()).bit_length() for col in lut.T]
        rows=[sum(abs(int(a))<<sum(widths[:j]) for j,a in enumerate(row)) for row in lut]
        coeff=[self.alloc(n) for n in widths]
        self.load(f[-b:]+exp[:1],rows,sum(coeff,[]))
        self.zero=self.alloc(1)[0]
        self.row=self.alloc(max(max(widths[1:]),len(r))+1)
        self.pad=self.alloc(p)
        y=coeff[-1]
        for k in reversed(range(d)):
            high=self.scaled(y,r,k)
            y=coeff[k]
            self.add((high+self.pad)[:len(y)],y,True)
        assert len(y)==p
        # Controlled cyclic rotations implement a variable right shift with ten guard zeros.
        phase=self.alloc(10)+y
        for k,bit in enumerate(exp[1:]):
            perm=list(range(len(phase)))
            for j in range(len(phase)):
                s=perm.index((j+(1<<k))%len(phase))
                if j==s: continue
                a,c=phase[j],phase[s]
                self.gate(a,c)
                self.gate(bit,c,a)
                self.gate(a,c)
                perm[j],perm[s]=perm[s],perm[j]
        return phase
    def write(self,name,phase):
        header=['APPEND_TO_REGISTER q%d r0'%q for q in self.x]+['REGISTER r0 "x"']
        angles=['Z_POW q%d %s'%(q,format(Decimal(2)**(j+1-len(phase)),'.44f')) for j,q in enumerate(phase)]
        lines=header+self.ops+angles+self.ops[::-1]
        Path(name).write_text('\n'.join(lines)+'\n')
        print(name,self.q,Counter(l.split()[0] for l in lines))


"""Lower Toffoli counts via measured temporary products and carry cleanup."""
from pathlib import Path
from decimal import Decimal

class Measured(Circuit):
    def add(self,a,b,minus=False):
        self.ops.append((a,b,minus))
    def write(self,name,phase):
        # Emit inverse arithmetic explicitly. Only the Boolean gates are self inverse.
        scratch=self.alloc(max(len(a[0]) for a in self.ops if isinstance(a,tuple)))
        lines=['APPEND_TO_REGISTER q%d r0'%q for q in self.x]+['REGISTER r0 "x"']
        resources={}
        def emit(op,*q):
            lines.append(op+' '+' '.join('q%d'%v for v in q))
        def clear(x,y,z):
            emit('HMR',z)
            lines[-1]+=' b0'
            lines.append(f'CZ q{x} q{y} if b0')
        def cx(a,b): emit('CX',a,b)
        def adder(a,b,minus):
            # maj(a,b,c) = a XOR ((a XOR b) AND (a XOR c)).
            if minus:
                for t in b: emit('X',t)
            for k in range(len(a)-1):
                x,y,z=a[k],b[k],scratch[k]
                cx(x,y)
                cx(x,z)
                emit('CCX',y,z,scratch[k+1])
                cx(x,scratch[k+1])
            cx(a[-1],b[-1])
            cx(scratch[len(a)-1],b[-1])
            for k in reversed(range(len(a)-1)):
                x,y,z=a[k],b[k],scratch[k]
                cx(x,scratch[k+1])
                clear(y,z,scratch[k+1])
                cx(x,z)
                cx(z,y)
            if minus:
                for t in b: emit('X',t)
        # A temporary row starts at zero, feeds the restoring adder and is erased.
        # The load tree and normalizer are left unchanged.
        for backwards in (False,True):
            for op in (self.ops[::-1] if backwards else self.ops):
                if isinstance(op,tuple):
                    a,b,m=op
                    adder(a,b,m!=backwards)
                elif op.startswith('CCX ') and int(op.split()[-1][1:]) in self.row:
                    x,y,z=[int(v[1:]) for v in op.split()[1:]]
                    if z in resources:
                        assert resources.pop(z)==(x,y)
                        clear(x,y,z)
                    else:
                        resources[z]=(x,y)
                        lines.append(op)
                else: lines.append(op)
            assert not resources
            if not backwards:
                for j,q in enumerate(phase):
                    lines.append('Z_POW q%d %s'%(q,format(Decimal(2)**(j+1-len(phase)),'.44f')))
        Path(name).write_text('\n'.join(lines)+'\n')


"""Reuse clean wires between normalization, ROM, addition and phase stages."""
from pathlib import Path
import re

class Compact(Measured):
    def normalize(self):
        start=self.q
        result=super().normalize()
        self.prefix=list(range(start,start+23))
        self.end_normal=len(self.ops)
        return result
    def load(self,addr,rows,bus):
        start=self.q
        super().load(addr,rows,bus)
        self.rom=list(range(start,self.q))
        self.end_rom=len(self.ops)
    def write(self,name,phase):
        super().write(name,phase)
        lines=Path(name).read_text().splitlines()
        ans=[]
        def reg(line):
            return list(map(int,re.findall(r'q(\d+)',line)))
        def relabel(line,mapping):
            return re.sub(r'q(\d+)',lambda m:'q'+str(mapping.get(int(m[1]),int(m[1]))),line)
        # Prefix wires hold P_e = P_{e+1} (1 XOR x_e). Clear with HMR.
        erase=[]
        remake=[f'X q{self.prefix[-1]}']
        for e in range(22):
            a,b=self.prefix[e:e+2]
            erase.extend([f'HMR q{a} b0',f'Z q{b} if b0',f'CZ q{b} q{e} if b0'])
        erase.append(f'X q{self.prefix[-1]}')
        for e in reversed(range(22)):
            a,b=self.prefix[e:e+2]
            remake.extend([f'CCX q{b} q{e} q{a}',f'CX q{b} q{a}'])
        p=23+self.end_normal
        q=23+self.end_rom
        ans.extend(lines[:p]+erase)
        def rom(seq):
            live={}
            for line in seq:
                if line.startswith('CCX '):
                    x,y,z=reg(line)
                    if z in live:
                        assert live.pop(z)==(x,y)
                        ans.extend([f'HMR q{z} b0',f'CZ q{x} q{y} if b0'])
                        continue
                    live[z]=(x,y)
                ans.append(line)
            assert not live
        rom(lines[p:q])
        # Interval color operations between QROMs. Registers with external
        # values stay fixed. Other wires begin and end clean in this block.
        mid=lines[q:-(q-23)]
        bound=set(range(22))|set(sum([reg(s) for s in lines[:q]],[]))
        bound-=set(self.prefix+self.rom)
        active={}
        for t,line in enumerate(mid):
            for v in reg(line):
                if v not in bound: active.setdefault(v,[t,t])[1]=t
        last={v:len(mid) for v in bound}
        mapping={}
        for v,(lo,hi) in sorted(active.items(),key=lambda pair:pair[1][0]):
            k=0
            while last.get(k,-1)>=lo: k+=1
            last[k]=hi
            mapping[v]=k
        ans.extend(relabel(line,mapping) for line in mid)
        rom(lines[-(q-23):-self.end_normal])
        ans.extend(remake+lines[-self.end_normal:])
        Path(name).write_text('\n'.join(ans)+'\n')



if __name__=='__main__':
    for d,b,p in [(2,7,27),(3,4,30),(1,10,30)]:
        c=Circuit()
        c.write('degree%d.kmx'%d,c.build(d,b,p))
    c=Measured()
    c.write('measured.kmx',c.build(2,7,27))
    for b,p in [(7,27),(6,30),(6,28),(7,26)]:
        c=Compact()
        c.write('compact%d_%d.kmx'%(b,p),c.build(2,b,p))
