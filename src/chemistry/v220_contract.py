"""Exact CCX interpolation on both directions of the coherent ANGLE register contract."""
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .v219 import parity_representation


def column(bits):
    return int.from_bytes(np.packbits(bits, bitorder='little').tobytes(), 'little')


def compile_member(assembly, width, previous, following):
    # Include every address with both legitimate incoming words. Equality on these
    # basis columns extends linearly to all superpositions in the loader contract.
    count, batch = previous.shape
    both = np.concatenate((previous, following))
    expected = np.concatenate((following, previous))
    addresses = np.tile(np.arange(count), 2)
    ones = (1 << len(addresses)) - 1
    rows = assembly.splitlines()
    registers, names = {}, {}
    for row in rows:
        w = row.split()
        if w[0] == 'APPEND_TO_REGISTER':
            registers.setdefault(w[2], []).append(int(w[1][1:]))
        if w[0] == 'REGISTER':
            names[w[2].strip('"')] = registers[w[1]]
    values, finish = [0] * width, [0] * width
    for i,q in enumerate(names['selection']):
        values[q] = finish[q] = column(addresses >> i & 1)
    for j in range(batch):
        for i,q in enumerate(names[f'word_{j}']):
            values[q] = column(both[:,j] >> i & 1)
            finish[q] = column(expected[:,j] >> i & 1)
    compiled = []
    removed = 0
    for row in rows:
        w = row.split()
        op = w[0]
        qs = [int(token[1:]) for token in w if token.startswith('q')]
        if op in {'REGISTER','APPEND_TO_REGISTER','CZ','Z','CCZ','NEG'}:
            pass
        elif 'if' in w:
            raise ValueError('Conditional non-diagonal operation')
        elif op == 'HMR':
            values[qs[0]] = 0
        elif op == 'X':
            values[qs[0]] ^= ones
        elif op == 'CX':
            values[qs[1]] ^= values[qs[0]]
        elif op == 'CCX':
            a,b,t = qs
            product = values[a] & values[b]
            free = values.copy()
            free[t] = 0
            mask = parity_representation([*free, ones], product)
            values[t] ^= product
            if mask is not None:
                removed += 1
                while mask:
                    bit = mask & -mask
                    k = bit.bit_length()-1
                    compiled.append(f'X q{t}' if k == width else f'CX q{k} q{t}')
                    mask ^= bit
                continue
        else:
            raise ValueError(op)
        compiled.append(row)
    if values != finish:
        raise ValueError('Source failed the exact forward/reverse word contract')
    return '\n'.join(compiled)+'\n', removed


def compile_candidate(source, target):
    import kickmix as km
    with np.load(source/'submission.npz', allow_pickle=False) as data:
        shape = data['angle_words'].shape
    from dfthcsos.scoreinfra.circuits import load_circuits, recover_words_from_circuits
    table, _, _ = recover_words_from_circuits(load_circuits(source),num_vectors=shape[0],num_angles=shape[1],shots_per_address=1,seed=0)
    previous = np.zeros_like(table[:,:5])
    savings = []
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp)
        for k in range(15):
            name = f'angle_k_{k}.kmb'
            circuit = km.Circuit.from_file(str(source/name),format='kmb')
            circuit.to_file(str(stage/'loader.kmx'),format='kmx')
            following = table[:,5*k:5*k+5]
            rows, removed = compile_member((stage/'loader.kmx').read_text(),circuit.num_qubits,previous,following)
            previous = following
            savings.append(removed)
            if removed:
                out = km.Circuit(rows)
                assert circuit.operation_statistics().num_toffoli_like-out.operation_statistics().num_toffoli_like == removed
                out.to_file(str(stage/name),format='kmb')
        if any(savings):
            shutil.copytree(source,target)
            for path in stage.glob('*.kmb'):
                shutil.copyfile(path,target/path.name)
    return dict(saved_per_loader=savings, generated=any(savings), checked_basis_columns=2*len(table))
