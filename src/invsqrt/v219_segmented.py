"""Exhaustive numerical screen for segmented, fixed-point phase synthesis."""
import numpy as np
from numpy.polynomial import Chebyshev, Polynomial


def screen(max_x=3133452, fraction=32):
    """Interpolate on each dyadic bin and round at every Horner multiplication.

    Coordinates are z=m-left, m=x/2**floor(log2(x)); 0<=z<1/segments.
    The reference architecture retains x, a separate product accumulator, and
    the coefficient register. Only its schoolbook partial-product ANDs are
    charged here. Adders, exponent selection, rotations and QROM cost extra.
    """
    scale=1<<fraction
    results=[]
    for segments,degree in [(8,2),(16,3),(32,2),(64,2),(128,1)]:
        left=1+np.arange(segments)/segments
        nodes=(1+np.cos(np.pi*(np.arange(degree+1)+.5)/(degree+1)))/(2*segments)
        # Fit against the actual target function, using Chebyshev nodes.
        coeff=np.rint(np.stack([np.polynomial.polynomial.polyfit(nodes,1/np.sqrt(l+nodes),degree)
                                for l in left])*scale).astype(np.int64)
        worst=0.;worst_x=0
        for start in range(1,max_x+1,65536):
            x=np.arange(start,min(start+65536,max_x+1))
            ex=np.frexp(x)[1]-1
            m=np.ldexp(x.astype(float),-ex)
            row=np.minimum(((m-1)*segments).astype(int),segments-1)
            z=m-left[row]
            y=coeff[row,degree].copy()
            for k in reversed(range(degree)):
                y=coeff[row,k]+np.rint(y*z).astype(np.int64)
            # m and z are exact dyadics; floating-product rounding near a
            # half unit may change one low bit. This is a numerical screen.
            phase=np.rint(np.exp2(-ex*.5)*y/scale*2**38)/2**38
            tol=np.abs(phase*np.sqrt(x)-1)*2**24
            idx=int(np.argmax(tol))
            if tol[idx]>worst:
                worst=float(tol[idx]);worst_x=int(x[idx])
        # For each multiply emit one AND for each factor-bit pair retained
        # at or above 2^-fraction. At least these partial products occur
        # in the specified dense fixed-width schoolbook implementation.
        offset_bits=21-int(np.log2(segments))
        high_start=int(np.log2(segments))+1
        ands=degree*sum(fraction-i+1 for i in range(high_start,high_start+offset_bits))
        results.append(dict(segments=segments,degree=degree,worst_error_over_tolerance=worst,
            worst_x=worst_x,checked_inputs=max_x,numeric_pass=worst<=1,peak_width_lower_bound=22+fraction+fraction,
            dense_fixed_width_partial_products_per_full_precision_path=ands))
    return results
