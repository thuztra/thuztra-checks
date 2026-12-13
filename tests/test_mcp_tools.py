# SPDX-License-Identifier: Apache-2.0
"""Class 22: what an agent reads before it picks a tool.

- Each tool carries read-only annotations (readOnlyHint, idempotentHint,
  openWorldHint=false, destructiveHint=false). This ratchet was already true
  in 0.2.2; it keeps it true.
- Every input property has a description and at least one example that the
  schema itself accepts.
- The descriptions say what the tool takes and what it returns.
- The tool-selection eval cases (evals/tool_selection/cases.json) name only
  served tools and arguments the schema accepts.
- Prices passed as returns get a fixed error text that names the fix.
"""
import json
from pathlib import Path

import numpy as np
import pytest
from mcp_util import call, mcp_server, root_uri, session, text_of, write_returns

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "evals" / "tool_selection" / "cases.json"


def _tools():
    async def go(c):
        return await c.list_tools()
    return {t.name: t for t in session(go).tools}


def test_tools_have_read_only_annotations():
    for name, tool in _tools().items():
        a = tool.annotations
        assert a is not None, name
        assert a.read_only_hint is True, name
        assert a.idempotent_hint is True, name
        assert a.open_world_hint is False, name
        assert a.destructive_hint is False, name
        assert tool.title, name


def test_every_property_has_a_description_and_valid_examples():
    jsonschema = pytest.importorskip("jsonschema")
    for name, tool in _tools().items():
        schema = tool.input_schema
        jsonschema.Draft202012Validator.check_schema(schema)
        for prop, spec in schema.get("properties", {}).items():
            assert len(spec.get("description", "")) >= 20, (name, prop)
            assert spec.get("examples"), (name, prop)
            for ex in spec["examples"]:
                jsonschema.validate(ex, spec)
        for ex in schema.get("examples", []):
            jsonschema.validate(ex, schema)
    assert len(_tools()["check_returns"].input_schema["examples"]) >= 2


def test_descriptions_say_input_and_output():
    tools = _tools()
    d = tools["check_returns"].description
    for word in ("returns", "returns_csv_path", "tries", "trials_matrix_csv_path", "prices",
                 "list_checks", "pass", "not run", "isError", "self-reported"):
        assert word in d, word
    d = tools["list_checks"].description
    for word in ("no arguments", "check_returns", "cutoff", "source"):
        assert word in d, word
    for tool in tools.values():
        assert len(tool.description) <= 1200


def test_eval_cases_fit_the_served_tools():
    jsonschema = pytest.importorskip("jsonschema")
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    tools = _tools()
    assert len(cases) == 17
    assert len({c["id"] for c in cases}) == 17
    kinds = {c["expect"]["tool"] for c in cases}
    assert kinds == set(tools) | {None}
    for c in cases:
        assert c["request"].strip(), c["id"]
        tool = c["expect"]["tool"]
        if tool is None:
            continue
        schema = tools[tool].input_schema
        args = c["expect"].get("args", {})
        props = schema.get("properties", {})
        assert set(args) <= set(props), c["id"]
        sample = {k: v for k, v in args.items()}
        for k in schema.get("required", []):
            sample.setdefault(k, props[k]["examples"][0])
        jsonschema.validate(sample, schema)


def test_eval_grader():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "run_eval", ROOT / "evals" / "tool_selection" / "run_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    case = {"expect": {"tool": "check_returns", "args": {"tries": 40},
                       "one_of": ["returns_csv_path"]}}
    assert mod.grade(case, ("check_returns", {"tries": 40, "returns_csv_path": "/p/r.csv"}))
    assert not mod.grade(case, ("check_returns", {"tries": 4, "returns_csv_path": "/p/r.csv"}))
    assert not mod.grade(case, ("check_returns", {"tries": 40, "returns": [0.1]}))
    assert not mod.grade(case, ("list_checks", {}))
    assert not mod.grade(case, None)
    none_case = {"expect": {"tool": None}}
    assert mod.grade(none_case, None) and not mod.grade(none_case, ("list_checks", {}))
    # The eval allows, and can grade, every served tool.
    assert set(mod.TOOLS) == set(_tools()) and len(mod.TOOLS) == len(_tools())
    assert mod._decisive([("list_checks", {}), ("make_splits", {"n": 5})]) == \
        ("make_splits", {"n": 5})


def test_mcp_prices_get_the_fix(tmp_path):
    prices = [100 * 1.001 ** i for i in range(120)]
    res = call("check_returns", {"returns": prices, "tries": 3})
    assert res.is_error is True and "pct_change" in text_of(res)
    proj = tmp_path / "p"
    proj.mkdir()
    write_returns(proj / "close.csv", np.array(prices), header="close")
    res = call("check_returns", {"returns_csv_path": str(proj / "close.csv"), "tries": 3},
               roots=[root_uri(proj)])
    assert res.is_error is True and "pct_change" in text_of(res)
    assert text_of(res) == mcp_server.PRICES_ERROR
