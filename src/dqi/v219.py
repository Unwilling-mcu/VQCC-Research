"""Control-parity common-product compiler for a complete DQI member."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from ..verification.intake import digest


def compile_candidate(official, source_kmb, target_kmb):
    official, source, target = map(Path, (official, source_kmb, target_kmb))
    if target.exists() or source.resolve() == target.resolve():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    compiler = shutil.which('g++') or shutil.which('clang++')
    if compiler is None:
        return dict(generated=False, blocked='C++17 compiler unavailable')
    sys.path.insert(0, str((official/'kickmix').resolve()))
    import kickmix as km
    if not Path(km.__file__).resolve().is_relative_to((official/'kickmix').resolve()):
        raise ValueError('Kickmix module came from a different installation')
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=target.parent, prefix='dqi-cse-') as tmp:
        workspace = Path(tmp)
        exe = workspace/'parity-cse'
        subprocess.run([compiler, '-std=c++17', '-O3', str(Path(__file__).with_name('v219_cse.cpp')),
                        '-o', str(exe)], check=True)
        circuit = km.Circuit.from_file(str(source), format='kmb')
        width = circuit.num_qubits
        charged = int(circuit.operation_statistics().num_toffoli_like)
        circuit.to_file(str(workspace/'before.kmx'), format='kmx')
        del circuit
        proc = subprocess.run([str(exe), str(workspace/'before.kmx'), str(workspace/'after.kmx')],
                              check=True, capture_output=True, text=True)
        result = json.loads(proc.stdout)
        result.update(generated=False, original_qubits=width, original_static_T=charged,
                      source_sha256=digest(source))
        expected = charged - result['common_products'] - 2 * result['cancelled_pairs']
        first = workspace/'after.kmx'
        original = workspace/'before.kmx'
        original.unlink()
        allocator = workspace/'allocate'
        subprocess.run([compiler,'-std=c++17','-O3',str(Path(__file__).with_name('v219_slots.cpp')),
                        '-o',str(allocator)],check=True)
        allocated = workspace/'allocated.kmx'
        trace = subprocess.run([str(allocator),str(first),str(allocated)],capture_output=True,text=True,check=True)
        slots = result['allocator'] = json.loads(trace.stdout)
        use_allocation = slots['allocated'] <= width and (
            slots['allocated'] < width or slots['zero_control_charged'] > 0)
        if use_allocation:
            expected -= slots['zero_control_charged']
        if expected < charged or use_allocation:
            selected = allocated if use_allocation else first
            new = km.Circuit.from_file(str(selected), format='kmx')
            observed = int(new.operation_statistics().num_toffoli_like)
            if new.num_qubits > width or observed != expected:
                raise ValueError('Native whole-circuit resource counts disagree with rewrite census')
            artifact = workspace/'candidate.kmb'
            new.to_file(str(artifact), format='kmb')
            result.update(generated=True, candidate_qubits=new.num_qubits, candidate_static_T=observed,
                          candidate_sha256=digest(artifact))
            os.link(artifact, target)
        result['elapsed_seconds'] = round(time.monotonic()-start, 2)
        return result
