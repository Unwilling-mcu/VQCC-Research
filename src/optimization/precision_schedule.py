"""Compare exact-intermediate Newton output schedules by a rigorous bound."""
from fractions import Fraction
from ..invsqrt.precision import next_error

def bound(bits, initial=Fraction(1,8)):
    error = initial
    for width in bits:
        error = next_error(error,width)
    return error

if __name__=='__main__':
    for schedule in ((24,24,24),(10,16,24)):
        print(schedule, float(bound(schedule)))
