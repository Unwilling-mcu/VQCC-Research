"""Complete ANGLE loader synthesis by exact Boolean-function span membership.

The 2**s truth-table coordinates encode functions of the s selection bits.
Additional coordinates encode coefficients of arbitrary incoming word bits.
HMR resets the measured wire; all recorded phase corrections remain in order.
"""
import shutil
import sys
import tempfile
from pathlib import Path


def parity_representation(functions, needed):
    """Return a mask of available XOR summands, or None if none represents needed."""
    pivots = {}
    for source, function in enumerate(functions):
        mask = 1 << source
        while function:
            pivot = function.bit_length()
            row = pivots.get(pivot)
            if row is None:
                pivots[pivot] = function, mask
                break
            function ^= row[0]
            mask ^= row[1]
    mask = 0
    while needed:
        row = pivots.get(needed.bit_length())
        if row is None:
            return None
        needed ^= row[0]
        mask ^= row[1]
    return mask


def resynthesize(assembly):
    rows = assembly.splitlines()
    registers = {}
    qubits = {}
    for line in rows:
        op, *args = line.split()
        if op == 'APPEND_TO_REGISTER':
            qubits.setdefault(args[1], []).append(int(args[0][1:]))
        elif op == 'REGISTER':
            registers[args[1].strip('"')] = qubits[args[0]]
    selection = registers['selection']
    if not 1 <= len(selection) <= 12:
        raise ValueError('Unsupported selection register')
    points = 1 << len(selection)
    constant = (1 << points) - 1
    width = max(int(token[1:]) for line in rows for token in line.split()
                if token.startswith('q') and token[1:].isdigit()) + 1
    values = [0] * width
    for i, wire in enumerate(selection):
        values[wire] = sum(1 << x for x in range(points) if x & (1 << i))
    dirty_bits = 0
    for name, wires in registers.items():
        if name != 'selection':
            for wire in wires:
                values[wire] = 1 << (points + dirty_bits)
                dirty_bits += 1
    output = []
    substitutions = 0
    extra_cx = 0
    charged = 0
    historical = [values[q] for q in selection]+[constant]
    dependent = 0
    symbolic_products = {}
    for line in rows:
        op, *args = line.split()
        if op in {'REGISTER', 'APPEND_TO_REGISTER', 'Z', 'CZ', 'CCZ', 'NEG'}:
            output.append(line)
            continue
        wires = [int(token[1:]) for token in args if token.startswith('q')]
        if 'if' in args:
            raise ValueError('Conditional value update outside supported loader language')
        if op == 'X':
            values[wires[0]] ^= constant
        elif op == 'CX':
            values[wires[1]] ^= values[wires[0]]
        elif op == 'HMR':
            values[wires[0]] = 0
        elif op == 'CCX':
            charged += 1
            a, b, target = wires
            left, right = sorted((values[a], values[b]))
            if left == 0 or left ^ right == constant:
                product = 0
            elif left == right or right == constant:
                product = left
            elif left == constant:
                product = right
            elif right >> points:
                # Treat unknown dirty products as independent Boolean functions.
                # This can miss an identity but never introduces one.
                key = (left, right)
                product = symbolic_products.setdefault(key, 1 << (points + dirty_bits + len(symbolic_products)))
            else:
                product = left & right
            if parity_representation(historical, product) is None:
                historical.append(product)
            else:
                dependent += 1
            sources = values.copy()
            sources[target] = 0
            sources.append(constant)
            mask = parity_representation(sources, product)
            values[target] ^= product
            if mask is not None:
                substitutions += 1
                while mask:
                    bit = mask & -mask
                    source = bit.bit_length() - 1
                    if source == width:
                        output.append(f'X q{target}')
                    else:
                        output.append(f'CX q{source} q{target}')
                        extra_cx += 1
                    mask ^= bit
                continue
        else:
            raise ValueError('Unexpected ANGLE opcode '+op)
        output.append(line)
    return '\n'.join(output)+'\n', dict(input_ccx=charged, substitutions=substitutions,
        historical_dependencies=dependent, replacement_cx=extra_cx, selection_points=points, arbitrary_word_bits=dirty_bits)


def compile_candidate(official, source_family, target_family):
    import kickmix as km
    rows = []
    with tempfile.TemporaryDirectory(dir=target_family.parent) as temporary:
        staging = Path(temporary)
        for path in sorted(source_family.glob('angle_k_*.kmb')):
            circuit = km.Circuit.from_file(str(path), format='kmb')
            kmx = staging/'angle.kmx'
            circuit.to_file(str(kmx), format='kmx')
            try:
                compiled, report = resynthesize(kmx.read_text())
            except ValueError as exc:
                rows.append(dict(member=path.name, skipped=str(exc)))
                shutil.copyfile(path, staging/path.name)
                continue
            after = km.Circuit(compiled)
            before_t = int(circuit.operation_statistics().num_toffoli_like)
            after_t = int(after.operation_statistics().num_toffoli_like)
            if after.num_qubits > circuit.num_qubits or before_t-after_t != report['substitutions']:
                raise ValueError('Native resource check disagrees with synthesis')
            report.update(member=path.name, qubits_before=circuit.num_qubits, qubits_after=after.num_qubits,
                          charged_before=before_t, charged_after=after_t)
            rows.append(report)
            if after_t < before_t:
                after.to_file(str(staging/path.name),format='kmb')
            else:
                shutil.copyfile(path, staging/path.name)
        generated = any(r.get('substitutions', 0) for r in rows)
        if generated:
            target_family.mkdir()
            for path in staging.glob('*.kmb'):
                shutil.copyfile(path, target_family/path.name)
            shutil.copyfile(source_family/'submission.npz', target_family/'submission.npz')
    return dict(generated=generated, members=rows)
