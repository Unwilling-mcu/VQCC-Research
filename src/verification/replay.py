"""Independent carryless polynomial arithmetic and bit-parallel gate replay."""
def multiply(a, b):
    product = 0
    for i in range(12):
        if b & (1 << i):
            product ^= a << i
    while product.bit_length() > 12:
        product ^= 0x1053 << (product.bit_length() - 13)
    return product


def plane(values, bit):
    return sum(((x >> bit) & 1) << i for i, x in enumerate(values))


def check_fifth(gates):
    values = range(4096)
    source = [plane(values, i) for i in range(12)]
    dirty = list(reversed(source))
    wires = source + dirty
    def replay(sequence):
        for op, *q in sequence:
            if op == 'CX':
                wires[q[1]] ^= wires[q[0]]
            elif op == 'CCX':
                wires[q[2]] ^= wires[q[0]] & wires[q[1]]
            else:
                raise ValueError(op)
    expected = []
    for x in values:
        square = multiply(x, x)
        expected.append(multiply(multiply(square, square), x))
    replay(gates)
    assert wires == source + [dirty[i] ^ plane(expected, i) for i in range(12)]
    replay(reversed(gates))
    assert wires == source + dirty
