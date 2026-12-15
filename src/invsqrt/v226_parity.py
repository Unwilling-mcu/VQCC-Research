"""Exact modular Walsh support test on a valid subcube of the phase oracle."""
import json
import numpy as np


def run(n=16):
    from invsqrt.verify_submission_invsqrt import ProblemSpecInvSqrt,reference_values
    spec=ProblemSpecInvSqrt.for_n_p(10)
    xs=1+2*np.arange(1<<n,dtype=np.int64)
    assert xs[-1]<=spec.max_x and n>=4
    target,tol=reference_values(spec,xs)
    # Unsigned arithmetic is precisely modulo 2^64. Sum of tolerances uses Python ints.
    budget=sum(map(int,tol))
    for i in range(n):
        pair=target.reshape(-1,2,1<<i)
        l,r=pair[:,0].copy(),pair[:,1].copy()
        pair[:,0]=l+r
        pair[:,1]=l-r
    distance=np.minimum(target[1:],-target[1:])
    required=int((distance>budget).sum())
    return dict(cube_bits=n,max_input=int(xs[-1]),tolerance_sum=budget,
                minimum_modular_distance=int(distance.min()),
                minimum_general_rotations=required,required_t_per_rotation_to_tie=60127.786384860774*4/spec.width/required,
                status='REJECT_AFFINE_PARITY_PHASE')

if __name__=='__main__':
    print(json.dumps(run(),indent=2))
