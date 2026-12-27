# SPDX-License-Identifier: Apache-2.0
"""Compare a hosted run's answers with the parity fixture.

Usage: python -I parity/compare.py FIXTURE.json CANDIDATE.json
CANDIDATE has the fixture's shape ("versions" and "points" with "checks").
Exit 0 only when: the numpy, scipy and thuztra versions match; every point's
input_sha256 matches; every value is within the fixture's tolerance (both NaN,
or the same infinity, also count as equal); the bootstrap p-values (the value
of the two bootstrap checks, and any "p_value" detail) are IDENTICAL; and
every passed flag matches. Each difference is printed.
"""
from __future__ import annotations

import json
import math
import sys


# Checks whose value IS a bootstrap p-value, p = (1 + #exceed) / (n_boot + 1):
# an exact rational of the resampling counts, so it must match exactly.
EXACT = {"Block-bootstrap luck check", "White's Reality Check"}


def _num(s):
    return None if s is None else float(s)


def _close(a, b, tol) -> bool:
    if a is None or b is None:
        return a is b
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def compare(fixture: dict, cand: dict) -> list[str]:
    errs = []
    tol = float(fixture.get("tolerance", 1e-12))
    for k in ("numpy", "scipy", "thuztra"):
        if fixture["versions"].get(k) != cand.get("versions", {}).get(k):
            errs.append(f"version {k}: fixture {fixture['versions'].get(k)} "
                        f"!= candidate {cand.get('versions', {}).get(k)}")
    fw = fixture["versions"].get("thuztra_wheel_sha256")
    cw = cand.get("versions", {}).get("thuztra_wheel_sha256")
    if fw and cw and fw != cw:
        errs.append(f"thuztra wheel sha256: fixture {fw} != candidate {cw}")
    by_key = {(p["rows"], p["cols"], p["n_boot"], p["seed"]): p for p in cand.get("points", [])}
    for fp in fixture["points"]:
        key = (fp["rows"], fp["cols"], fp["n_boot"], fp["seed"])
        cp = by_key.get(key)
        if cp is None:
            errs.append(f"{key}: missing in candidate")
            continue
        if fp["input_sha256"] != cp.get("input_sha256"):
            errs.append(f"{key}: input differs ({fp['input_sha256'][:12]} != "
                        f"{str(cp.get('input_sha256'))[:12]})")
        cchecks = {c["name"]: c for c in cp.get("checks", [])}
        for fc in fp["checks"]:
            cc = cchecks.get(fc["name"])
            if cc is None:
                errs.append(f"{key} {fc['name']}: missing")
                continue
            if fc["passed"] != cc.get("passed"):
                errs.append(f"{key} {fc['name']}: passed {fc['passed']} != {cc.get('passed')}")
            a, b = _num(fc.get("value")), _num(cc.get("value"))
            if fc["name"] in EXACT and not (a is not None and b is not None
                                            and math.isnan(a) and math.isnan(b)):
                if fc.get("value") != cc.get("value"):
                    errs.append(f"{key} {fc['name']}: bootstrap p-value "
                                f"{fc.get('value')} != {cc.get('value')} (must be identical)")
            elif not _close(a, b, tol):
                errs.append(f"{key} {fc['name']}: value {fc.get('value')} != {cc.get('value')}")
            if "p_value" in fc and fc["p_value"] != cc.get("p_value"):
                errs.append(f"{key} {fc['name']}: p_value {fc['p_value']} != {cc.get('p_value')}")
    return errs


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__)
        return 2
    with open(argv[0], encoding="utf-8") as f:
        fixture = json.load(f)
    with open(argv[1], encoding="utf-8") as f:
        cand = json.load(f)
    errs = compare(fixture, cand)
    for e in errs:
        print("DIFF", e)
    print(f"parity: {'PASS' if not errs else 'FAIL'} "
          f"({len(fixture['points'])} points, {len(errs)} differences)")
    return 0 if not errs else 1


if __name__ == "__main__":
    sys.exit(main())
