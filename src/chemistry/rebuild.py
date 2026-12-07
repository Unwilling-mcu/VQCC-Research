"""Regenerate the public carried chemistry member from checked archive (3)."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from ..verification.intake import inspect_zip, digest

KIT = 'generators/'
EXPECTED_ENGINE = 'c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'

def rebuild(kit, engine, out):
    if digest(engine/'kickmix.so') != EXPECTED_ENGINE:
        raise ValueError('Kickmix pin mismatch')
    inspect_zip(kit)
    sys.path.insert(0, str(engine.resolve()))
    import kickmix
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    with zipfile.ZipFile(kit) as z:
        expected = {n.removeprefix('./'):h for h,n in
                    (line.split() for line in z.read('EXPECTED_MEMBERS.sha256').decode().splitlines())}
        for k in range(15):
            name = f'angle_k_{k}'
            source = z.read(KIT+'thembones_generators/chem/loaders_kmx/'+name+'.kmx').decode()
            circuit = kickmix.Circuit(source)
            target = out/(name+'.kmb')
            circuit.to_file(str(target), format='kmb')
            if digest(target) != expected['dfthcsos/'+target.name]:
                raise ValueError(target.name)
            rows.append(dict(name=name, qubits=circuit.num_qubits,
                             toffoli_like=int(circuit.operation_statistics().num_toffoli_like)))
        name = 'dfthcsos/submission.npz'
        table = z.read(KIT+'thembones_set/set/'+name)
        if hashlib.sha256(table).hexdigest() != expected[name]:
            raise ValueError(name)
        (out/'submission.npz').write_bytes(table)
    return dict(matched_members=16, loaders=rows, official_task_verified=False)

if __name__ == '__main__':
    print(json.dumps(rebuild(*map(Path,sys.argv[1:])),indent=2))
