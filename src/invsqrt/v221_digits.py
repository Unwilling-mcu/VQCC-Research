"""Independent digit-by-digit phase alternative with an explicit circuit budget."""
import math


def phase_word(x, bits=35):
    """Greatest y with x*y*y <= 2**(2*bits). x=1 has zero phase modulo one."""
    if x==1:
        return 0
    y=0
    for i in reversed(range(bits)):
        trial=y | (1<<i)
        if x*trial*trial <= 1<<(2*bits):
            y=trial
    return y


def screen():
    # In the out-of-place schoolbook architecture each decision forms the
    # candidate square, then its product with the input, before uncomputing.
    # Count just the ANDs of input bits with nonconstant cross-square bits.
    # Width alone suffices to reject this family, so no multiplier estimate
    # is needed beyond the specified dense product array.
    bits=35
    xmax=3133452
    worst=0.
    for x in range(1,xmax+1):
        y=math.isqrt((1<<(2*bits))//x)
        worst=max(worst,abs(y*math.sqrt(x)/(1<<bits)-1)*(1<<24))
    return dict(fraction_bits=bits,checked=xmax,worst_numeric_ratio=worst,
                rigorous_truncation_ratio_bound=math.sqrt(xmax)*2**(24-bits),
                input_plus_result=22+bits,clean_product_architecture_width=22+bits+2*bits+(22+2*bits),
                dense_forward_product_ands=bits*22*2*bits,
                status='REJECTED_DENSE_RECURRENCE')
