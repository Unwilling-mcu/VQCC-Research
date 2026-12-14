"""Diagnostic only. Run with the official verifier and Kickmix on PYTHONPATH."""
import json

import kickmix as km
import numpy as np
from dqi.verify_submission_dqi import FieldTables, ProblemSpecDQI, sample_shots
from src.dqi.v222 import Decoder


def main():
    tables = FieldTables(km.GF2Field(12))
    shots = sample_shots(ProblemSpecDQI.benchmark_instance(), tables,
                         np.random.default_rng(222910), 256)
    report = {}
    for normalized in (True, False):
        decoder = Decoder(tables, normalized)
        costs = []
        for syndrome, masks, expected in zip(*shots, strict=True):
            phase, _, restored = decoder.decode(syndrome, masks)
            if phase != expected or restored != syndrome.tolist():
                raise ValueError("Phase or syndrome mismatch")
            costs.append(42 * sum(v for k, v in decoder.work.items()
                                  if k not in ('inv', 'record_count')))
        report['normalized' if normalized else 'projective'] = dict(
            phase_and_restoration_checks=len(costs),
            mean_dense_product_ccx=float(np.mean(costs)),
            min_dense_product_ccx=min(costs), max_dense_product_ccx=max(costs))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
