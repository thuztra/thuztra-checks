# SPDX-License-Identifier: Apache-2.0
"""Write the parity fixture for one thuztra wheel.

The hosted Thuztra Checks route (a Python Worker or a Container) must give the
same answers as this library. This script runs `run_checks` on a fixed set of
seeded inputs with CPython and records, for each point, every check's value and
p-value as exact float reprs, plus the input's sha256 and the versions used
(Python, numpy, scipy, thuztra, and the wheel's sha256).

Usage: python -I parity/make_fixture.py OUT.json [--wheel-sha256 HEX]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys

import numpy as np
import scipy
import thuztra
from thuztra.report import run_checks

# rows, cols, n_boot, seed. Small enough for a 128 MB isolate; cols > 1 means a
# trial matrix (PBO and White's Reality Check run), cols == 1 means returns only.
POINTS = [
    (1000, 1, 1000, 0),
    (1000, 1, 100, 7),
    (5000, 1, 2000, 1),
    (2000, 16, 1000, 0),
    (1000, 64, 1000, 3),
    (250, 8, 500, 11),
]


def make_inputs(rows: int, cols: int, seed: int):
    """Same recipe as the hosted spike harness (web-builder workers/checks-py)."""
    rng = np.random.default_rng(seed)
    if cols <= 1:
        return rng.normal(0.0004, 0.01, rows), None
    m = rng.normal(0.0002, 0.01, (rows, cols))
    return m[:, 0].copy(), m


def input_sha256(returns, matrix) -> str:
    h = hashlib.sha256(np.ascontiguousarray(returns, dtype="<f8").tobytes())
    if matrix is not None:
        h.update(np.ascontiguousarray(matrix, dtype="<f8").tobytes())
    return h.hexdigest()


def point(rows: int, cols: int, n_boot: int, seed: int) -> dict:
    returns, matrix = make_inputs(rows, cols, seed)
    n_trials = cols if cols > 1 else 30
    results = run_checks(returns, n_trials, trial_matrix=matrix, n_boot=n_boot, seed=seed)
    checks = []
    for r in results:
        d = {"name": r.name, "passed": bool(r.passed),
             "value": repr(float(r.value)) if r.value is not None else None}
        details = getattr(r, "details", None) or {}
        if "p_value" in details:
            d["p_value"] = repr(float(details["p_value"]))
        checks.append(d)
    return {"rows": rows, "cols": cols, "n_boot": n_boot, "seed": seed,
            "n_trials": n_trials, "input_sha256": input_sha256(returns, matrix),
            "checks": checks}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--wheel-sha256", default=None,
                    help="sha256 of the thuztra wheel installed for this run")
    a = ap.parse_args(argv)
    fixture = {
        "schema": 1,
        "tolerance": 1e-12,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "thuztra": thuztra.__version__,
                     "thuztra_wheel_sha256": a.wheel_sha256},
        "points": [point(*p) for p in POINTS],
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(fixture, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"wrote {a.out}: {len(fixture['points'])} points, thuztra {thuztra.__version__}, "
          f"numpy {np.__version__}, scipy {scipy.__version__}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
