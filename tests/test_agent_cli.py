# SPDX-License-Identifier: Apache-2.0
"""Class 21: the command line for AI agents (0.3.0).

- `check --json` prints one JSON object in the versioned schema
  (schemas/check-output.v1.json); the text output stays the default.
- Exit codes: 0 the checks ran (whatever each check shows), 2 bad input or
  bad arguments, 3 internal error.
- Every user-facing error names what was wrong and the command or format
  that works, and never repeats the path, a header or a cell.
- `demo` runs the checks on bundled sample data, deterministically.
- `--version` and `doctor`.

Runs without the mcp extra (CI job base-install); the JSON Schema check uses
jsonschema, which the mcp extra brings, and skips without it.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import banned_hits

import thuztra
from thuztra import cli

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = ROOT / "schemas" / "check-output.v1.json"
RNG = np.random.default_rng(11)
GOOD = RNG.normal(0.001, 0.01, 120)
CHECK_KEYS = ["name", "status", "value", "cutoff", "direction", "reason", "source",
              "lesson_slug"]
REPORT_KEYS = ["schema_version", "thuztra_version", "note", "trial_count", "trial_count_note",
               "observations", "trial_matrix_columns", "checks", "link"]


def _run(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = cli.main(argv)
        except SystemExit as exc:  # argparse --help / --version
            code = exc.code
    return code, out.getvalue(), err.getvalue()


def _returns(path: Path, values=GOOD, header="ret") -> Path:
    path.write_text((header + "\n" if header else "") + "".join(f"{v:.6f}\n" for v in values))
    return path


def _strict(text: str):
    def bad(token):
        raise ValueError(token)
    return json.loads(text, parse_constant=bad)


# ------------------------------------------------------------------ --json

def test_check_json_is_one_strict_object(tmp_path):
    ret = _returns(tmp_path / "r.csv")
    mat = tmp_path / "t.csv"
    mat.write_text("".join(",".join(f"{v:.6f}" for v in row) + "\n"
                           for row in RNG.normal(0, 0.01, (120, 5))))
    code, out, err = _run(["check", str(ret), "--tries", "5", "--trials-matrix", str(mat),
                           "--n-boot", "200", "--partitions", "8", "--json"])
    assert code == 0, err
    data = _strict(out)
    assert list(data) == REPORT_KEYS
    assert data["schema_version"] == 1
    assert data["thuztra_version"] == thuztra.__version__
    assert data["trial_count"] == 5 and data["observations"] == 120
    assert data["trial_matrix_columns"] == 5
    assert len(data["checks"]) == 6
    assert all(list(c) == CHECK_KEYS for c in data["checks"])
    assert {c["status"] for c in data["checks"]} <= {"pass", "fail", "not run"}
    assert "self-reported" in data["trial_count_note"]
    assert data["link"] == thuztra.THUZTRA_LINK
    assert str(tmp_path) not in out
    assert banned_hits(out) == []


def test_check_json_null_for_not_run(tmp_path):
    ret = _returns(tmp_path / "r.csv")
    code, out, _ = _run(["check", str(ret), "--tries", "3", "--n-boot", "200", "--json"])
    assert code == 0
    data = _strict(out)
    pbo = next(c for c in data["checks"] if c["name"].startswith("Probability of Backtest"))
    assert pbo["status"] == "not run" and pbo["value"] is None and pbo["reason"]
    assert data["trial_matrix_columns"] is None


def test_text_output_stays_the_default(tmp_path):
    ret = _returns(tmp_path / "r.csv")
    code, out, _ = _run(["check", str(ret), "--tries", "3", "--n-boot", "200"])
    assert code == 0
    expected = thuztra.check_report(cli.load_returns_csv(ret), 3, n_boot=200)
    assert out == expected


def test_schema_file_matches_the_output(tmp_path):
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    report, error = schema["$defs"]["report"], schema["$defs"]["error"]
    assert list(report["properties"]) == REPORT_KEYS
    assert report["required"] == REPORT_KEYS
    assert list(schema["$defs"]["check"]["properties"]) == CHECK_KEYS
    assert report["properties"]["schema_version"]["const"] == 1
    assert error["properties"]["schema_version"]["const"] == 1
    assert cli.JSON_SCHEMA_VERSION == 1
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.Draft202012Validator.check_schema(schema)
    v = jsonschema.Draft202012Validator(schema)
    ret = _returns(tmp_path / "r.csv")
    for argv in (["check", str(ret), "--tries", "3", "--n-boot", "200", "--json"],
                 ["demo", "--json"],
                 ["check", str(tmp_path / "missing.csv"), "--tries", "3", "--json"],
                 ["check", str(ret), "--json"]):
        _, out, _ = _run(argv)
        errors = sorted(e.message for e in v.iter_errors(_strict(out)))
        assert errors == [], (argv, errors)


def test_docs_link_the_schema_and_exit_codes():
    for doc in ("README.md", "AGENTS.md", "llms.txt", "skills/thuztra-checks/SKILL.md"):
        text = (ROOT / doc).read_text(encoding="utf-8")
        assert "schemas/check-output.v1.json" in text, doc
        assert "--json" in text, doc
        for code in ("0", "2", "3"):
            assert re.search(rf"\b{code}\b", text), (doc, code)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert readme.index("## For AI agents") < readme.index("## Install")


# ------------------------------------------------------------- exit codes

def test_exit_codes(tmp_path, monkeypatch):
    ret = _returns(tmp_path / "r.csv")
    assert cli.EXIT_OK == 0 and cli.EXIT_BAD_INPUT == 2 and cli.EXIT_INTERNAL == 3
    # All checks fail: still 0.
    losing = _returns(tmp_path / "l.csv", RNG.normal(-0.003, 0.01, 120))
    assert _run(["check", str(losing), "--tries", "50", "--n-boot", "200"])[0] == 0
    assert _run(["check", str(tmp_path / "missing.csv"), "--tries", "3"])[0] == 2
    assert _run(["check", str(ret)])[0] == 2  # --tries missing

    def boom(*a, **k):
        raise RuntimeError("simulated bug")
    monkeypatch.setattr(cli, "check_report", boom)
    monkeypatch.setattr(cli, "run_checks", boom)
    code, out, err = _run(["check", str(ret), "--tries", "3"])
    assert code == 3 and out == ""
    assert "internal error" in err and "github.com/thuztra/thuztra-checks/issues" in err
    assert "Traceback" not in err
    code, out, _ = _run(["check", str(ret), "--tries", "3", "--json"])
    assert code == 3 and _strict(out)["error"]["code"] == "internal_error"


# --------------------------------------------------------- errors with fix

def _xlsx(p: Path) -> None:
    p.write_bytes(b"PK\x03\x04\x14\x00\x06\x00" + bytes(range(128, 256)))


def _prices(p: Path) -> None:
    p.write_text("close\n" + "".join(f"{100 * 1.001 ** i:.4f}\n" for i in range(120)))


def _gross(p: Path) -> None:
    p.write_text("".join(f"{1 + v:.6f}\n" for v in GOOD))


ERROR_CASES = {
    # name: (writer, extra argv, words in the error, words in the fix)
    "missing_file": (None, [], "cannot read the returns file", "thuztra-checks check"),
    "not_utf8": (lambda p: p.write_bytes(b"ret\n\xff\xfe0.01\n"), [],
                 "not UTF-8", "CSV UTF-8"),
    "xlsx": (_xlsx, [], "Excel", "CSV"),
    "empty": (lambda p: p.write_text("\n\n"), [], "no data rows", "date,ret"),
    "ragged": (lambda p: p.write_text("a,b\n0.1,0.2\n0.3\n"), [],
               "row 3 has 1 column", "same number"),
    "nan": (lambda p: p.write_text("ret\n0.01\nnan\n0.02\n"), [],
            "row 3, column 1", "dropna"),
    "text_cell": (lambda p: p.write_text("ret\n0.01\nabc\n0.03\n"), [],
                  "row 3, column 1 is not a number", "date,ret"),
    "percent_sign": (lambda p: p.write_text("ret\n1.2%\n-0.4%\n"), [],
                     "% sign", "0.012"),
    "semicolons": (lambda p: p.write_text("date;ret\n2024-01-02;0.01\n2024-01-03;0.02\n"), [],
                   "semicolons or tabs", "commas"),
    "index_column": (lambda p: p.write_text("".join(f"{i},{v:.6f}\n" for i, v in enumerate(GOOD))),
                     [], "counts up by 1", "index=False"),
    "several_columns": (lambda p: p.write_text("a,b,c\n" + "".join(
        f"{v:.6f},{v:.6f},{v:.6f}\n" for v in GOOD)), [], "3 value columns", "--trials-matrix"),
    "prices": (_prices, [], "look like prices", "pct_change"),
    "gross_returns": (_gross, [], "look like prices", "subtract 1"),
    "tries_zero": ("good", ["--tries", "0"], "--tries must be at least 1", "--tries 30"),
    "tries_missing": ("good", None, "--tries", "--tries 30"),
    "tries_text": ("good", ["--tries", "many"], "--tries", "--tries 30"),
    "bad_matrix": ("good", ["--tries", "3", "--trials-matrix", "MISSING"],
                   "cannot read the trials matrix file", "--trials-matrix"),
}


@pytest.mark.parametrize("case", sorted(ERROR_CASES))
@pytest.mark.parametrize("as_json", [False, True])
def test_every_error_names_the_fix(case, as_json, tmp_path):
    writer, extra, words, fix_words = ERROR_CASES[case]
    path = tmp_path / "CANARYzq7x_Robust_verdict.csv"
    if writer == "good":
        _returns(path)
    elif writer is not None:
        writer(path)
    if extra is None:
        argv = ["check", str(path)]
    else:
        extra = [str(tmp_path / "MISSING.csv") if a == "MISSING" else a for a in extra]
        argv = ["check", str(path), *(extra or ["--tries", "3"])]
    if as_json:
        argv.append("--json")
    code, out, err = _run(argv)
    assert code == 2, (case, code, err)
    assert words in err, (case, err)
    assert "fix: " in err and fix_words in err.split("fix: ", 1)[1], (case, err)
    for blob in (out, err):
        assert "CANARYzq7x" not in blob and str(tmp_path) not in blob
        assert banned_hits(blob) == [], (case, blob)
    if as_json:
        data = _strict(out)
        assert list(data) == ["schema_version", "error"]
        assert data["error"]["code"] == "bad_input"
        assert words in data["error"]["message"]
        assert fix_words in data["error"]["fix"]
    else:
        assert out == ""


def test_small_all_positive_returns_still_run(tmp_path):
    # A cash-like series: every return is above 0 but tiny. Not prices.
    ret = _returns(tmp_path / "r.csv", 0.0001 + np.abs(RNG.normal(0, 0.00002, 120)))
    assert _run(["check", str(ret), "--tries", "1", "--n-boot", "200"])[0] == 0
    # Percent returns give the same Sharpe-based results, so they are not refused.
    pct = _returns(tmp_path / "p.csv", GOOD * 100)
    assert _run(["check", str(pct), "--tries", "1", "--n-boot", "200"])[0] == 0


def test_prices_in_the_trials_matrix_are_refused(tmp_path):
    ret = _returns(tmp_path / "r.csv")
    mat = tmp_path / "t.csv"
    mat.write_text("".join(f"{100 * 1.001 ** i:.4f},{50 * 1.002 ** i:.4f}\n" for i in range(120)))
    code, _, err = _run(["check", str(ret), "--tries", "3", "--trials-matrix", str(mat)])
    assert code == 2 and "trials matrix" in err and "pct_change" in err


# ------------------------------------------------------------------- demo

def test_demo_runs_and_is_deterministic():
    code, out, err = _run(["demo"])
    assert code == 0, err
    assert _run(["demo"])[1] == out
    assert out.startswith("demo: ")
    assert out.rstrip("\n").splitlines()[-1] == thuztra.THUZTRA_LINK
    code, out, _ = _run(["demo", "--json"])
    data = _strict(out)
    assert code == 0 and list(data) == REPORT_KEYS
    assert data["observations"] == 252 and data["trial_matrix_columns"] == 8
    assert data["trial_count"] == 8
    assert {c["status"] for c in data["checks"]} <= {"pass", "fail"}
    # Closed-form checks: pinned values (the bootstrap ones depend on numpy's stream).
    by = {c["name"]: c for c in data["checks"]}
    assert round(by["Probabilistic Sharpe Ratio"]["value"], 4) == DEMO_PSR
    assert round(by["Minimum Track Record Length"]["value"], 1) == DEMO_MINTRL


# Closed-form values on the bundled data (numpy/scipy, no random numbers).
DEMO_PSR = 0.9636
DEMO_MINTRL = 212.1


def test_demo_data_ships_in_the_package():
    data = Path(thuztra.__file__).parent / "demo"
    assert (data / "returns.csv").is_file() and (data / "trials.csv").is_file()


# --------------------------------------------------------- version, doctor

def test_version_flag():
    code, out, _ = _run(["--version"])
    assert code == 0 and out.strip() == f"thuztra-checks {thuztra.__version__}"


FAKE_UV = """#!{python}
import json, os, sys
with open(os.environ["FAKE_UV_LOG"], "w") as f:
    json.dump(sys.argv[1:], f)
print(os.environ.get("FAKE_UV_VERSION", "uv 0.12.3 (x86_64-unknown-linux-gnu)"))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX fake uv script")
@pytest.mark.parametrize("uv_version,expect", [("uv 0.12.3 (x)", "0.12.3"),
                                               ("uv 0.8.3", "uv self update")])
def test_doctor_reports_versions_and_fixes(tmp_path, monkeypatch, uv_version, expect):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    uv = bindir / "uv"
    uv.write_text(FAKE_UV.format(python=sys.executable))
    uv.chmod(0o755)
    log = tmp_path / "uv.json"
    monkeypatch.setenv("PATH", str(bindir))
    monkeypatch.setenv("FAKE_UV_LOG", str(log))
    monkeypatch.setenv("FAKE_UV_VERSION", uv_version)
    code, out, _ = _run(["doctor"])
    assert code == 0
    assert f"python {sys.version_info.major}.{sys.version_info.minor}" in out
    assert f"thuztra {thuztra.__version__}" in out
    assert "mcp" in out and expect in out
    assert json.loads(log.read_text()) == ["--version"]
    # Evidence from the agent task eval: agents wrote `uvx thuztra-mcp` on a
    # machine without uv. Doctor names the server command that works here.
    routes = next(line for line in out.splitlines() if line.startswith("mcp server command"))
    if expect == "0.12.3":
        assert "uvx thuztra-mcp" in routes and "npx" not in routes  # no node on PATH
    else:
        assert "uvx thuztra-mcp" not in routes


def test_doctor_without_uv_or_mcp_gives_the_fixes(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setitem(sys.modules, "mcp", None)
    code, out, _ = _run(["doctor"])
    assert code == 0
    assert "https://astral.sh/uv/install.sh" in out
    assert "pip install 'thuztra[mcp]'" in out
    assert "none works here yet" in out and "pipx install thuztra-mcp" in out


def test_help_lists_the_new_commands():
    code, out, _ = _run(["--help"])
    assert code == 0
    for word in ("check", "demo", "doctor", "mcp", "--version"):
        assert word in out


def test_installed_command_demo_and_version():
    proc = subprocess.run([sys.executable, "-m", "thuztra", "demo", "--json"],
                          capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL,
                          env={**os.environ, "OPENBLAS_NUM_THREADS": "1"})
    assert proc.returncode == 0, proc.stderr
    assert _strict(proc.stdout)["schema_version"] == 1


def test_readme_library_example_runs_as_is(tmp_path):
    """Evidence from the agent task eval: an agent wrote a library script and
    said it ran when it did not. The README script must run exactly as written."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = readme[readme.index("## 60-second example"):]
    script = re.search(r"```python\n(.*?)```", section, re.DOTALL).group(1)
    assert script.startswith("import numpy as np\nimport thuztra\n")
    path = tmp_path / "example.py"
    path.write_text(script)
    proc = subprocess.run([sys.executable, str(path)], cwd=tmp_path, capture_output=True,
                          text=True, timeout=300, stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stderr
    assert "Probabilistic Sharpe Ratio" in proc.stdout
    assert proc.stdout.rstrip("\n").splitlines()[-1] == thuztra.THUZTRA_LINK
