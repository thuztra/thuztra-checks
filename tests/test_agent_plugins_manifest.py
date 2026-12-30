# SPDX-License-Identifier: Apache-2.0
"""Class 20: the Agent Plugins manifest (root plugin.json and mcp.json) cannot drift.

An agent client that follows the Agent Plugins spec (1.0.0,
https://github.com/agentplugins/agent-plugins-spec) installs this repo from the
root `plugin.json`: the MCP server from `mcp.json`, the skill from `skills/`.
The spec allows no inline MCP config in plugin.json, so the server entry is in
the root `mcp.json`.

Nothing here is written twice by hand. Each fact is read from its source and
compared: the version from `thuztra.__version__`, the text fields from the
Claude Code plugin manifest, the server command from the Claude plugin's
`.mcp.json`. The two schemas are vendored and pinned by sha256, so a changed
copy fails before it can approve a wrong manifest.
"""
import hashlib
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

import thuztra

ROOT = Path(__file__).resolve().parent.parent
VENDOR = Path(__file__).resolve().parent / "vendor" / "agent-plugins" / "1.0.0"
CLAUDE_DIR = ROOT / "plugins" / "thuztra-checks"
CLAUDE_MANIFEST = CLAUDE_DIR / ".claude-plugin" / "plugin.json"
CLAUDE_MCP = CLAUDE_DIR / ".mcp.json"

# sha256 of the schema files as published at agent-plugins.org/schemas/1.0.0/
# and in agentplugins/agent-plugins-spec (schemas/1.0.0/), fetched 2026-12-13.
SCHEMA_SHA256 = {
    "plugin.schema.json": "0a4aad95ce337878ad38802ebf0daa3fde76abe3f65400c86bcbb1ec0b3ab883",
    "mcp.schema.json": "6539175bfcdf43085855183e86da40ea94b166547a72b47ae9a0a390516d3acb",
}
PLUGIN_SCHEMA_ID = "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json"
MCP_SCHEMA_ID = "https://agent-plugins.org/schemas/1.0.0/mcp.schema.json"
# In this repo the plugin root is the repo root; the launcher lives below it.
LAUNCHER = "${PLUGIN_ROOT}/plugins/thuztra-checks"


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _schema(name: str) -> dict:
    return json.loads((VENDOR / name).read_text(encoding="utf-8"))


def _problems(name: str, doc) -> list[str]:
    validator = Draft202012Validator(_schema(name))
    return [f"{'/'.join(map(str, e.absolute_path)) or '(root)'}: {e.message}"
            for e in sorted(validator.iter_errors(doc), key=lambda e: list(map(str, e.absolute_path)))]


@pytest.mark.parametrize("name", sorted(SCHEMA_SHA256))
def test_vendored_schema_is_the_published_one(name):
    got = hashlib.sha256((VENDOR / name).read_bytes()).hexdigest()
    assert got == SCHEMA_SHA256[name], (
        f"{name} differs from the pinned Agent Plugins 1.0.0 schema. Re-fetch it from "
        f"agent-plugins.org/schemas/1.0.0/, compare it with agentplugins/agent-plugins-spec, "
        f"and only then change the sha256 in this test.")
    assert _schema(name)["$id"] == (PLUGIN_SCHEMA_ID if name.startswith("plugin") else MCP_SCHEMA_ID)
    Draft202012Validator.check_schema(_schema(name))


def test_root_plugin_json_matches_the_schema():
    assert _problems("plugin.schema.json", _load(ROOT / "plugin.json")) == []


def test_root_mcp_json_matches_the_schema():
    assert _problems("mcp.schema.json", _load(ROOT / "mcp.json")) == []


def test_the_schema_check_rejects_a_bad_manifest():
    """The validator is live: a closed schema refuses a field the spec does not allow."""
    good = _load(ROOT / "plugin.json")
    assert _problems("plugin.schema.json", {**good, "mcpServers": {}})  # inline MCP is not allowed
    assert _problems("plugin.schema.json", {**good, "name": "Thuztra Checks"})
    assert _problems("plugin.schema.json", {k: v for k, v in good.items() if k != "$schema"})


def test_plugin_version_is_the_package_version():
    """Class check: a release that bumps the package but not plugin.json fails here.
    Fix: set "version" in the root plugin.json to the package version."""
    plugin = _load(ROOT / "plugin.json")
    server = _load(ROOT / "server.json")
    assert plugin["version"] == thuztra.__version__, (
        f'plugin.json version {plugin["version"]} != package version {thuztra.__version__}: '
        f'set "version" in plugin.json (and mcp.json needs no edit)')
    # server.json's own version may be ahead: see LISTING_ONLY_VERSIONS in test_server_json.py.
    assert {p["version"] for p in server["packages"]} == {plugin["version"]}


def test_text_fields_come_from_the_claude_manifest():
    plugin = _load(ROOT / "plugin.json")
    claude = _load(CLAUDE_MANIFEST)
    for key in ("name", "description", "author", "repository", "license", "keywords"):
        assert plugin[key] == claude[key], key
    assert plugin["homepage"] == "https://thuztra.com"


def test_mcp_server_is_the_claude_plugins_command():
    """Same stdio command as plugins/thuztra-checks/.mcp.json, with the Claude
    placeholder swapped for the Agent Plugins one and the launcher folder named."""
    mcp = _load(ROOT / "mcp.json")
    claude = _load(CLAUDE_MCP)["mcpServers"]
    assert set(mcp["mcpServers"]) == set(claude) == {"thuztra-checks"}
    got = mcp["mcpServers"]["thuztra-checks"]
    want = claude["thuztra-checks"]
    assert got["type"] == "stdio"
    assert got["command"] == want["command"] == "uv"  # a bare executable name, as the spec requires
    assert got["args"] == [a.replace("${CLAUDE_PLUGIN_ROOT}", LAUNCHER) for a in want["args"]]
    assert set(got) == {"type", "command", "args"}


def test_every_path_the_manifest_names_exists():
    mcp = _load(ROOT / "mcp.json")["mcpServers"]["thuztra-checks"]
    paths = [a for a in mcp["args"] if a.startswith("${PLUGIN_ROOT}/")]
    assert paths, "no plugin paths in args"
    for a in paths:
        target = (ROOT / a.removeprefix("${PLUGIN_ROOT}/")).resolve()
        assert target == ROOT or ROOT in target.parents, a  # spec 4.1: stays in the plugin root
        assert target.exists(), a
    assert (ROOT / "plugins/thuztra-checks/uv.lock").is_file()
    # Skills are found in skills/<name>/SKILL.md (spec 6.1); the root copy exists.
    assert (ROOT / "skills" / "thuztra-checks" / "SKILL.md").is_file()


def test_gemini_extension_starts_the_same_server():
    """The Gemini CLI gallery reads the root `gemini-extension.json`. It must start
    the same hash-pinned server as `mcp.json` and carry the package version."""
    ext = _load(ROOT / "gemini-extension.json")
    server = _load(ROOT / "mcp.json")["mcpServers"]["thuztra-checks"]
    assert ext["name"] == "thuztra-checks"
    assert ext["version"] == thuztra.__version__
    assert ext["mcpServers"] == {"thuztra-checks": {
        "command": server["command"],
        "args": [a.replace("${PLUGIN_ROOT}", "${extensionPath}") for a in server["args"]],
        # `gemini mcp list` gives up after a few seconds otherwise, and a first start takes longer.
        "timeout": 600000}}
