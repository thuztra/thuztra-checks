# SPDX-License-Identifier: Apache-2.0
"""Class check for the ruling: no overall grade in any output."""
import ast
import contextlib
import io

import numpy as np
import pytest
from conftest import SRC, banned_hits

import thuztra
from thuztra import cli
from thuztra.report import render_report, run_checks


def _random_case(rng):
    kind = rng.integers(0, 6)
    n = int(rng.integers(0, 400))
    x = rng.normal(rng.normal(0, 0.003), 0.01, n)
    if kind == 1 and n:
        x[rng.integers(0, n)] = np.nan
    elif kind == 2:
        x = np.full(n, 0.001)
    elif kind == 3 and n:
        x[rng.integers(0, n)] = np.inf
    matrix = None
    if rng.random() < 0.6:
        t = int(rng.integers(0, 300))
        matrix = rng.normal(0, 0.01, (t, int(rng.integers(1, 12))))
        if rng.random() < 0.3:
            matrix[:, 0] += 0.01
    n_trials = None if rng.random() < 0.2 else int(rng.integers(1, 500))
    var = None if rng.random() < 0.5 else float(rng.choice([0.0, 1e-4, 0.01]))
    s = int(rng.choice([2, 4, 6, 8, 16]))
    return x, n_trials, matrix, var, s


def test_reports_over_random_inputs_have_no_grade_words():
    rng = np.random.default_rng(2026)
    for i in range(150):
        x, n_trials, matrix, var, s = _random_case(rng)
        results = run_checks(x, n_trials, trial_matrix=matrix, var_trial_sharpes=var,
                             seed=i, n_boot=200, n_partitions=s)
        text = render_report(results, n_trials, x.size)
        blob = text + "\n".join(repr(r) for r in results)
        assert banned_hits(blob) == [], (i, banned_hits(blob))
        assert "self-reported" in text
        assert text.rstrip("\n").splitlines()[-1] == thuztra.THUZTRA_LINK
        for r in results:
            if r.reason is not None or not np.isfinite(r.value):
                assert r.passed is False


def test_no_aggregate_api():
    # No helper that folds checks into one outcome.
    for name in dir(thuztra):
        low = name.lower()
        assert not any(w in low for w in ("all_passed", "overall", "summary", "score", "tally"))


def test_cli_help_and_errors_have_no_grade_words(tmp_path):
    for argv in (["--help"], ["check", "--help"]):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), pytest.raises(SystemExit):
            cli.main(argv)
        assert banned_hits(out.getvalue()) == []
    bad = tmp_path / "Robust_verdict.csv"
    bad.write_text("ret\n0.1\nnan\n")
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        assert cli.main(["check", str(bad), "--tries", "3"]) == 2
    assert banned_hits(err.getvalue()) == []


def _src_string_literals():
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                yield path.name, node.lineno, node.value


def test_src_string_literals_have_no_grade_words():
    hits = [(f, ln, banned_hits(s)) for f, ln, s in _src_string_literals() if banned_hits(s)]
    assert hits == []
