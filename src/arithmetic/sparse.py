"""Sparse interpolation of the fifth power. GF(16) basis x^4+x+1."""
from . import v213 as field
from .v213 import bits, mul, par, power, quadratic4, xor


def interpolation():
    degrees = sorted({4*i+j for i in range(3) for j in range(3)})
    # Reduce evaluation rows with their transformation vectors. At full
    # rank, each pivot row gives one coefficient as a sum of evaluations.
    rows = {}
    for p in range(16):
        row = [field.power(p, d, 4, 0x13) for d in degrees]
        row += [int(i == p) for i in range(16)]
        for i, pivot in sorted(rows.items()):
            row = add_multiple(row, pivot, row[i])
        pivot_index = next((i for i in range(len(degrees)) if row[i]), None)
        if pivot_index is None:
            continue
        inv = field.power(row[pivot_index], 14, 4, 0x13)
        row = [field.mul(x, inv, 4, 0x13) for x in row]
        rows = {i: add_multiple(v, row, v[pivot_index]) for i, v in rows.items()}
        rows[pivot_index] = row
        if len(rows) == len(degrees):
            break
    assert len(rows) == len(degrees)
    polynomials = {}
    for point in range(16):
        coeff = [0]*11
        for index, degree in enumerate(degrees):
            coeff[degree] = rows[index][len(degrees)+point]
        if any(coeff):
            polynomials[point] = coeff
    return list(polynomials), list(polynomials.values())


def add_multiple(row, pivot, scalar):
    return [x ^ field.mul(y, scalar, 4, 0x13) for x, y in zip(row, pivot)]


def compile_fifth(poly=0x1053):
    """Return quadratic parity products and linear columns in the binary basis."""
    root = next(x for x in range(2, 4096) if (power(x, 4, 12, poly) ^ x ^ 1) == 0)
    embedding = [xor(power(root, j, 12, poly) for j in bits(x)) for x in range(16)]
    theta = next(x for x in range(2, 4096) if x not in embedding)
    columns = [mul(embedding[1 << bit], power(theta, degree, 12, poly), 12, poly)
               for degree in range(3) for bit in range(4)]
    coordinates = {xor(columns[i] for i in bits(word)): word for word in range(4096)}
    assert len(coordinates) == 4096

    local_terms, local_linear = quadratic4(5)
    points, interpolants = interpolation()
    products = {}
    linear = [0] * 12
    for point, polynomial in zip(points, interpolants):
        def evaluate(word):
            coeffs = coordinates[word]
            return xor(mul((coeffs >> (4*j)) & 15, power(point, j, 4, 0x13), 4, 0x13)
                       for j in range(3))

        evaluation_columns = [evaluate(1 << i) for i in range(12)]
        weight = xor(mul(embedding[c], power(theta, j, 12, poly), 12, poly)
                     for j, c in enumerate(polynomial))

        def pullback(mask):
            return sum(par(column & mask) << i for i, column in enumerate(evaluation_columns))

        def lift(value):
            return mul(weight, embedding[value], 12, poly)

        for left, right, target in local_terms:
            a, b, update = pullback(left), pullback(right), lift(target)
            if not (a and b and update):
                continue
            if a == b:
                for i in bits(a):
                    linear[i] ^= update
            else:
                key = tuple(sorted((a, b)))
                products[key] = products.get(key, 0) ^ update
        for i, column in enumerate(evaluation_columns):
            linear[i] ^= lift(xor(local_linear[j] for j in bits(column)))

    terms = [(a, b, update) for (a, b), update in sorted(products.items()) if update]
    return terms, linear, len(local_terms)
