"""Bound one normalized inverse-square-root Newton step with truncation."""
from fractions import Fraction

def next_error(relative_error, output_bits):
    # For x in [1,4], absolute rounding down by <2^-b adds at most
    # 2*2^-b to the relative error. All intermediate products here are exact.
    e = Fraction(relative_error)
    if not 0 <= e < 1 or output_bits < 1:
        raise ValueError('Expected a convergent seed and positive precision')
    return (3*e**2 + e**3)/2 + Fraction(2,2**output_bits)
