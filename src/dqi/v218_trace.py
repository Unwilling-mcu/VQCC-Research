"""Frobenius addition-chain phase oracle for Tr(inv0(x)) in GF(4096)."""
from functools import cache
from ..arithmetic import sparse,v213
from ..dqi.v218_arithmetic import counts


@cache
def power_gates(exponent,mode):
    if exponent==17:
        terms,linear,_=v213.compile_power17()
    elif exponent==5 and mode=='sparse':
        terms,linear,_=sparse.compile_fifth()
    else:
        terms,linear,_=v213.compile_kernel(exponent)
    return tuple(v213.emit(terms,linear))


def compute(b,source,exponent,mode):
    target=b.alloc_qubits(12)
    wires=(*source,*target)
    if len(set(wires))!=24:
        raise ValueError('Power target must be clean and disjoint')
    for op,*q in power_gates(exponent,mode):
        getattr(b,op.lower())(*(wires[i] for i in q))
    return target


@cache
def coefficients(exponent):
    def f(x):
        return v213.power(x,exponent)
    singles=[f(1<<i) for i in range(12)]
    pairs=[(i,j,f((1<<i)^(1<<j))^singles[i]^singles[j])
           for i in range(12) for j in range(i)]
    return singles,pairs


def erase(b,source,target,exponent):
    # Each HMR produces a phase (-1)^(m.f(source)). Its quadratic ANF
    # is paid with classical-mask-controlled Cliffords. No quantum work wire.
    mask=b.alloc_bits(12)
    b.hmr(target,mask)
    b.free(target)
    linear,pairs=coefficients(exponent)
    for i,word in enumerate(linear):
        for k in v213.bits(word):
            b.cz(mask[k],source[i])
    for i,j,word in pairs:
        for k in v213.bits(word):
            b.ccz(mask[k],source[i],source[j])
    b.free(mask)


def trace(x):
    return v213.xor(v213.power(x,1<<i) for i in range(12))


@cache
def trace_terms(tensor):
    squares=[v213.power(1<<i,2) for i in range(12)]
    eighths=[v213.power(1<<i,8) for i in range(12)]
    result=[]
    for a,b,out in tensor:
        left=sum(((a&v).bit_count()%2)<<i for i,v in enumerate(squares))
        right=sum(trace(v213.mul(out,v))<<i for i,v in enumerate(eighths))
        result.append((left,b,right))
    return tuple(result)


def apply(builder,source,mode):
    import field_tensor
    cap=builder.max_qubits
    builder.set_max_qubits(max(cap,builder.num_allocated_qubits+36))
    counts['trace_inverse/'+mode]+=1
    a=compute(builder,source,3,mode)
    u=compute(builder,a,5,mode)
    c=compute(builder,u,17,mode)
    for masks in trace_terms(tuple(field_tensor.multiplication_tensor())):
        regs=(a,source,c)
        pivots=[field_tensor.parity_pivot(builder,r,m) for r,m in zip(regs,masks)]
        builder.ccz(*pivots)
        for r,m in reversed(tuple(zip(regs,masks))):
            field_tensor.parity_pivot(builder,r,m)
    erase(builder,u,c,17)
    erase(builder,a,u,5)
    erase(builder,source,a,3)
    builder.set_max_qubits(cap)
