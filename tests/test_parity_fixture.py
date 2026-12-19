# SPDX-License-Identifier: Apache-2.0
"""The parity fixture that the hosted Thuztra Checks route is compared against."""
import copy
import importlib.util
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "parity" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


make_fixture = _load("make_fixture")
compare = _load("compare")


def _fixture(tmp_path, name="f.json"):
    out = tmp_path / name
    assert make_fixture.main([str(out), "--wheel-sha256", "ab" * 32]) == 0
    return json.loads(out.read_text())


def test_fixture_is_deterministic(tmp_path):
    a, b = _fixture(tmp_path, "a.json"), _fixture(tmp_path, "b.json")
    assert a == b
    assert compare.compare(a, b) == []


def test_fixture_records_versions_and_inputs(tmp_path):
    f = _fixture(tmp_path)
    v = f["versions"]
    assert v["thuztra_wheel_sha256"] == "ab" * 32
    assert {"numpy", "scipy", "thuztra", "python"} <= set(v)
    assert len(f["points"]) == len(make_fixture.POINTS)
    for p in f["points"]:
        assert len(p["input_sha256"]) == 64
        assert len(p["checks"]) == 6


def test_value_outside_tolerance_fails(tmp_path):
    f = _fixture(tmp_path)
    c = copy.deepcopy(f)
    chk = next(x for x in c["points"][0]["checks"] if x["name"] == "Probabilistic Sharpe Ratio")
    chk["value"] = repr(float(chk["value"]) + 1e-9)
    assert any("Probabilistic Sharpe Ratio" in e for e in compare.compare(f, c))


def test_bootstrap_p_value_must_be_identical(tmp_path):
    f = _fixture(tmp_path)
    c = copy.deepcopy(f)
    chk = next(x for x in c["points"][0]["checks"] if x["name"] == "Block-bootstrap luck check")
    chk["value"] = repr(float(chk["value"]) + 1e-15)
    errs = compare.compare(f, c)
    assert any("must be identical" in e for e in errs)


def test_version_and_wheel_mismatch_fail(tmp_path):
    f = _fixture(tmp_path)
    c = copy.deepcopy(f)
    c["versions"]["numpy"] = "0.0.0"
    c["versions"]["thuztra_wheel_sha256"] = "cd" * 32
    errs = compare.compare(f, c)
    assert any(e.startswith("version numpy") for e in errs)
    assert any("wheel sha256" in e for e in errs)


def test_changed_input_fails(tmp_path):
    f = _fixture(tmp_path)
    c = copy.deepcopy(f)
    c["points"][1]["input_sha256"] = "0" * 64
    assert any("input differs" in e for e in compare.compare(f, c))


def test_every_check_is_finite_somewhere(tmp_path):
    # compare.py counts NaN == NaN as equal; a check that is NaN at every
    # point would pass parity without testing anything.
    import math
    f = _fixture(tmp_path)
    finite = {}
    for p in f["points"]:
        for c in p["checks"]:
            v = float(c["value"]) if c["value"] is not None else math.nan
            finite[c["name"]] = finite.get(c["name"], False) or math.isfinite(v)
    assert len(finite) == 6
    assert all(finite.values()), finite


def test_exact_names_exist_in_fixture(tmp_path):
    # A wrong name in EXACT would silently fall back to the 1e-12 tolerance.
    f = _fixture(tmp_path)
    names = {c["name"] for p in f["points"] for c in p["checks"]}
    assert compare.EXACT <= names
