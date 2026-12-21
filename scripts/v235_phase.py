"""Screen fixed-point phase tables using the full VQCC integer domain."""
import numpy as np
import json
N=3133452
def table(degree,bits,precision):
    # x=2^e*(1+(index+t)/count), t in [0,1).
    count=1<<bits
    nodes=(1+np.cos(np.pi*(np.arange(degree+1)+.5)/(degree+1)))/2
    values=(1+(np.arange(count)[:,None]+nodes)/count)**-.5
    coef=np.linalg.solve(np.vander(nodes,increasing=True),values.T).T
    return np.rint(np.stack([coef,coef/np.sqrt(2)])*(1<<precision)).astype(np.int64)
def test(d,b,p):
    lut=table(d,b,p)
    worst=0
    fails=0
    exact=0
    for e in range(N.bit_length()):
        x=np.arange(1<<e,min(N+1,2<<e),dtype=np.int64)
        h=(x-(1<<e))<<b
        c=lut[e%2,h>>e]
        r=h% (1<<e)
        y=c[:,d]
        for k in range(d-1,-1,-1):
            y=c[:,k]+((y*r+((1<<e)//2))>>e)
        den=1<<(p+e//2)
        err=np.abs(y/den*np.sqrt(x)-1)
        worst=max(worst,float(err.max()))
        # Python integers avoid 64-bit overflow in the exact check.
        lo=(den*((1<<24)-1))**2
        hi=(den*((1<<24)+1))**2
        for n,a in enumerate(y.tolist(),1<<e):
            fails+=not (lo<=((a*a*n)<<48)<=hi)
            exact+=1
    assert exact==N
    return dict(degree=d,index_bits=b,fraction_bits=p,rows=len(lut[0])*2,
                coefficient_widths=[int(np.abs(v).max()).bit_length() for v in lut.transpose(2,0,1)],
                worst_relative=worst,violations=fails,inputs=exact)
if __name__=='__main__':
    for config in [(1,10,30),(1,11,30),(2,6,30),(2,7,27),(2,7,28),(2,7,30),(3,4,30),(3,5,30)]:
        print(json.dumps(test(*config)),flush=True)
