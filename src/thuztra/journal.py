# SPDX-License-Identifier: Apache-2.0
"""Reader and writer for the open trial-journal format (JSON Lines).

See docs/journal-format.md for the specification. One JSON object per line,
one line per trial. Strict: NaN/Infinity tokens, unknown versions, missing
or duplicate ``trial_id`` are rejected.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from ._validate import InputError

FORMAT_VERSION = 1
_ALLOWED = {"v", "trial_id", "ts", "params", "metrics", "returns", "selected", "note"}


def _reject_constant(token: str):
    raise InputError("journal contains a NaN or Infinity token")


def _is_num(v) -> bool:
    return (isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(v))


def validate_record(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Check one journal record against the spec; return it as a dict."""
    if not isinstance(rec, Mapping):
        raise InputError("journal record must be a JSON object")
    unknown = set(rec) - _ALLOWED
    if unknown:
        raise InputError("journal record has unknown fields")
    v = rec.get("v")
    if isinstance(v, bool) or v != FORMAT_VERSION:
        raise InputError("journal record has a missing or unsupported version 'v'")
    tid = rec.get("trial_id")
    if not isinstance(tid, str) or not tid:
        raise InputError("journal record needs a non-empty string 'trial_id'")
    if "ts" in rec and not isinstance(rec["ts"], str):
        raise InputError("'ts' must be an ISO 8601 string")
    if "params" in rec and not isinstance(rec["params"], Mapping):
        raise InputError("'params' must be an object")
    if "metrics" in rec:
        mt = rec["metrics"]
        if not isinstance(mt, Mapping) or not all(_is_num(v) for v in mt.values()):
            raise InputError("'metrics' must be an object of finite numbers")
    if "returns" in rec:
        r = rec["returns"]
        if not isinstance(r, list) or not all(_is_num(v) for v in r):
            raise InputError("'returns' must be a list of finite numbers")
    if "selected" in rec and not isinstance(rec["selected"], bool):
        raise InputError("'selected' must be true or false")
    if "note" in rec and not isinstance(rec["note"], str):
        raise InputError("'note' must be a string")
    return dict(rec)


def read_journal(path: str | os.PathLike) -> list[dict[str, Any]]:
    """Read and validate a journal file. Blank lines are skipped."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                rec = json.loads(line, parse_constant=_reject_constant)
            except json.JSONDecodeError as exc:
                raise InputError("journal line is not valid JSON") from exc
            rec = validate_record(rec)
            if rec["trial_id"] in seen:
                raise InputError("journal has a duplicate trial_id")
            seen.add(rec["trial_id"])
            out.append(rec)
    return out


def append_trial(path: str | os.PathLike, record: Mapping[str, Any]) -> None:
    """Validate ``record`` and append it as one line. Adds ``"v": 1`` if absent."""
    rec = dict(record)
    rec.setdefault("v", FORMAT_VERSION)
    rec = validate_record(rec)
    line = json.dumps(rec, allow_nan=False, ensure_ascii=False, sort_keys=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def write_journal(path: str | os.PathLike, records: Iterable[Mapping[str, Any]]) -> None:
    """Write ``records`` to a new journal file (overwrites)."""
    recs = []
    seen: set[str] = set()
    for r in records:
        rec = dict(r)
        rec.setdefault("v", FORMAT_VERSION)
        rec = validate_record(rec)
        if rec["trial_id"] in seen:
            raise InputError("journal has a duplicate trial_id")
        seen.add(rec["trial_id"])
        recs.append(json.dumps(rec, allow_nan=False, ensure_ascii=False, sort_keys=True))
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(line + "\n" for line in recs)


def trial_count(records: list[Mapping[str, Any]]) -> int:
    """Number of trials in the journal. Self-reported: the file is yours."""
    return len(records)


def returns_matrix(records: list[Mapping[str, Any]]) -> np.ndarray:
    """T x N matrix from every record that has ``returns`` (equal lengths)."""
    cols = [r["returns"] for r in records if "returns" in r]
    if len(cols) < 2:
        raise InputError("journal needs at least 2 trials with returns")
    if len({len(c) for c in cols}) != 1:
        raise InputError("journal trials have returns of different lengths")
    return np.asarray(cols, dtype=float).T
