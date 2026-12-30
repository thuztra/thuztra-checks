# SPDX-License-Identifier: Apache-2.0
import os
import subprocess
import sys

import numpy as np
import pytest

import thuztra
from thuztra.report import render_report, run_checks


def test_report_states_self_reported_and_link_always():
    rng = np.random.default_rng(1)
    for n_trials in (None, 1, 250):
        text = thuztra.check_report(rng.normal(0.001, 0.01, 300), n_trials, n_boot=200)
        assert "self-reported" in text
        assert text.rstrip("\n").endswith("https://thuztra.com/?ref=oss")
    text = render_report([], None)
    assert "self-reported" in text and text.strip().endswith(thuztra.THUZTRA_LINK)


@pytest.mark.parametrize("n_trials", [3, np.int64(3), 3.0])
def test_understated_trial_count_does_not_run_dsr(n_trials):
    # Self-attack finding: np.int64(3) skipped the width check and DSR passed.
    rng = np.random.default_rng(2)
    res = run_checks(rng.normal(0.002, 0.01, 300), n_trials,
                     trial_matrix=rng.normal(0, 0.01, (300, 10)), n_boot=200)
    dsr = [r for r in res if r.name == "Deflated Sharpe Ratio"][0]
    assert dsr.passed is False and dsr.reason


def test_cli_smoke(tmp_path):
    rng = np.random.default_rng(3)
    ret = tmp_path / "returns.csv"
    ret.write_text("date,ret\n" + "".join(f"2026-01-{i:03d},{v:.6f}\n"
                                          for i, v in enumerate(rng.normal(0.001, 0.01, 120))))
    mat = tmp_path / "trials.csv"
    m = rng.normal(0, 0.01, (120, 6))
    mat.write_text("\n".join(",".join(f"{v:.6f}" for v in row) for row in m) + "\n")
    proc = subprocess.run([sys.executable, "-m", "thuztra", "check", str(ret), "--tries", "6",
                           "--trials-matrix", str(mat), "--n-boot", "300", "--partitions", "8"],
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    for name in ("Probabilistic Sharpe Ratio", "Deflated Sharpe Ratio",
                 "Minimum Track Record Length", "Block-bootstrap luck check",
                 "Probability of Backtest Overfitting", "White's Reality Check"):
        assert name in out
    assert "self-reported" in out
    assert out.rstrip("\n").splitlines()[-1] == "https://thuztra.com/?ref=oss"
    assert str(tmp_path) not in out  # file names are never echoed


def test_cli_rejects_bad_row_instead_of_dropping(tmp_path):
    ret = tmp_path / "returns.csv"
    ret.write_text("ret\n0.01\n0.02\nabc\n0.03\n")
    proc = subprocess.run([sys.executable, "-m", "thuztra", "check", str(ret), "--tries", "2"],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 2
    assert proc.stdout == ""


def _write_rows(path, rows):
    path.write_text("".join(",".join(r) + "\n" for r in rows))


def test_headerless_date_column_keeps_first_row(tmp_path):
    # Advisor-reported bug: a headerless date,return file lost its first row.
    from thuztra.cli import load_matrix_csv, load_returns_csv
    vals = [f"{0.001 * (i % 7 - 3):.4f}" for i in range(40)]
    p = tmp_path / "r.csv"
    _write_rows(p, [[f"2026-01-{i + 1:02d}", v] for i, v in enumerate(vals)])
    assert load_returns_csv(p).size == 40
    _write_rows(p, [["date", "ret"]] + [[f"d{i}", v] for i, v in enumerate(vals)])
    assert load_returns_csv(p).size == 40
    _write_rows(p, [[v] for v in vals])
    assert load_returns_csv(p).size == 40
    _write_rows(p, [[f"d{i}", v, v] for i, v in enumerate(vals)])
    assert load_matrix_csv(p).shape == (40, 2)
    _write_rows(p, [["", "a", "b"]] + [[f"d{i}", v, v] for i, v in enumerate(vals)])
    assert load_matrix_csv(p).shape == (40, 2)


def test_nan_token_in_first_row_raises(tmp_path):
    from thuztra import InputError
    from thuztra.cli import load_returns_csv
    p = tmp_path / "r.csv"
    _write_rows(p, [["nan"]] + [[f"{0.001 * i:.4f}"] for i in range(40)])
    with pytest.raises(InputError):
        load_returns_csv(p)


def test_pandas_index_column_is_not_a_trial(tmp_path):
    # Advisor-reported bug: df.to_csv() writes ",0,1,2,3" and an integer index
    # column; the index became a fake trial and PBO / White showed [pass] on noise.
    from thuztra.cli import load_matrix_csv, load_returns_csv
    m = np.random.default_rng(5).normal(0, 0.01, (300, 4))
    p = tmp_path / "trials.csv"
    p.write_text(",0,1,2,3\n" + "".join(f"{i}," + ",".join(f"{v:.6f}" for v in r) + "\n"
                                         for i, r in enumerate(m)))
    assert load_matrix_csv(p).shape == (300, 4)
    q = tmp_path / "ret.csv"
    q.write_text(",0\n" + "".join(f"{i},{v:.6f}\n" for i, v in enumerate(m[:, 0])))
    assert load_returns_csv(q).size == 300


def test_bare_integer_index_column_raises(tmp_path):
    from thuztra import InputError
    from thuztra.cli import load_matrix_csv
    m = np.random.default_rng(5).normal(0, 0.01, (300, 3))
    p = tmp_path / "trials.csv"
    p.write_text("".join(f"{i}," + ",".join(f"{v:.6f}" for v in r) + "\n"
                         for i, r in enumerate(m)))
    with pytest.raises(InputError):
        load_matrix_csv(p)


def test_render_report_link_argument_default_unchanged():
    # Class 20: the MCP server passes ?ref=mcp; the CLI and the default keep ?ref=oss.
    text = render_report([], None, link="https://thuztra.com/?ref=mcp")
    assert text.rstrip("\n").splitlines()[-1] == "https://thuztra.com/?ref=mcp"
    assert render_report([], None).rstrip("\n").splitlines()[-1] == thuztra.THUZTRA_LINK
    assert thuztra.THUZTRA_LINK == "https://thuztra.com/?ref=oss"


def _limit_memory():
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))


@pytest.mark.skipif(not os.path.exists("/dev/zero") or sys.platform == "win32",
                    reason="needs /dev/zero and RLIMIT_AS")
def test_cli_byte_cap_on_endless_file():
    # Class 1 for the CLI: /dev/zero used to be read until MemoryError.
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    proc = subprocess.run([sys.executable, "-m", "thuztra", "check", "/dev/zero", "--tries", "3"],
                          capture_output=True, text=True, timeout=60, preexec_fn=_limit_memory,
                          env=env)
    assert proc.returncode == 2, proc.stderr[-500:]
    assert proc.stderr.startswith("error: ") and "Traceback" not in proc.stderr


@pytest.mark.parametrize("lines, want", [
    (["a,b", " 0.01 ,\t0.02", "0.03, 0.04"], [[0.01, 0.02], [0.03, 0.04]]),
    (["a,b", "0.01,\x1f0.02"], [[0.01, 0.02]]),    # strip() drops \x1f, float() does not
    (["1e308,1e308", "0.5,-0.5"], [[1e308, 1e308], [0.5, -0.5]]),   # finite cells, infinite sum
    (["d,r", "2024-01-02,0.01", "2024-01-03,0.02"], [[0.01], [0.02]]),
    (["a,b", "1,2", "3, nan"], "row 3, column 2 has a NaN or infinite value"),
    (["a,b", "1,2", "inf,-inf"], "row 3, column 1 has a NaN or infinite value"),
    (["a,b", "1,2", "3, 4% "], "row 3, column 2 has a % sign"),
    (["a,b", "1,2", "3, x "], "row 3, column 2 is not a number"),
])
def test_csv_rows_read_in_one_step_keep_values_and_errors(lines, want):
    from thuztra import InputError
    from thuztra.cli import parse_csv_lines
    if isinstance(want, str):
        with pytest.raises(InputError, match=want):
            parse_csv_lines(lines)
    else:
        assert parse_csv_lines(lines) == want
