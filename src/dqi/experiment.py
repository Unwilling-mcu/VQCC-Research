"""Run from repository root with python -m src.dqi.experiment."""
import hashlib
import json
import resource
import time
import platform
import tomllib
from pathlib import Path
from ..arithmetic import sparse, v213
from ..verification.replay import check_fifth


def run():
    config = tomllib.loads(Path('configs/v217.toml').read_text())
    results = {}
    for name, compile_fn in [('v213', lambda: v213.compile_kernel(5)), ('v217', sparse.compile_fifth)]:
        start = time.perf_counter()
        terms, linear, _ = compile_fn()
        gates = list(v213.emit(terms, linear))
        check_fifth(gates)
        results[name] = dict(CCX=len(terms), CX=len(gates)-len(terms), wires=24,
                             seconds=time.perf_counter()-start, exhaustive_inputs=4096,
                             gate_sha256=hashlib.sha256(repr(gates).encode()).hexdigest())
    return dict(config=config, python=platform.python_version(), results=results,
                process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                full_portfolio_verified=False)


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
