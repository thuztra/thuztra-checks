# SPDX-License-Identifier: Apache-2.0
"""The Grok Build (Cursor) plugin manifest, `.cursor-plugin/plugin.json`, cannot drift.

Grok Build also loads the root `plugin.json` and `mcp.json` (the Agent Plugins
standard), but its docs say it does not expand the standard's `${PLUGIN_ROOT}`,
so the server in `mcp.json` cannot start there. It expands
`${CURSOR_PLUGIN_ROOT}` (https://cursor.com/docs/reference/plugins, read
2026-12-26). This manifest carries the same command with that placeholder.

Each fact is read from its source and compared, never written twice by hand.
"""
import importlib.util
import json
import re
from pathlib import Path

import thuztra

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / ".cursor-plugin" / "plugin.json"
CLAUDE_DIR = ROOT / "plugins" / "thuztra-checks"
PLACEHOLDER = "${CURSOR_PLUGIN_ROOT}"
LAUNCHER = f"{PLACEHOLDER}/plugins/thuztra-checks"

# The fields this manifest uses, all in the published schema (cursor/plugins,
# schemas/plugin.schema.json), which allows no others. A new field needs a
# check here first.
FIELDS = {"name", "displayName", "version", "description", "author", "homepage",
          "repository", "license", "keywords", "logo", "skills", "mcpServers"}


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _inside_repo(relative: str) -> Path:
    assert not relative.startswith("/") and ".." not in relative, relative
    target = (ROOT / relative).resolve()
    assert ROOT in target.parents, relative
    return target


def test_fields_are_the_checked_ones():
    data = _load(MANIFEST)
    assert set(data) == FIELDS
    assert re.fullmatch(r"[a-z0-9]([a-z0-9.-]*[a-z0-9])?", data["name"])
    assert set(data["author"]) == {"name"}  # the schema allows only name and email


def test_version_is_the_package_version():
    """A release that bumps the package but not this file fails here."""
    assert _load(MANIFEST)["version"] == thuztra.__version__


def test_text_fields_come_from_the_claude_manifest():
    data = _load(MANIFEST)
    claude = _load(CLAUDE_DIR / ".claude-plugin" / "plugin.json")
    for key in ("name", "homepage", "repository", "license", "keywords"):
        assert data[key] == claude[key], key
    assert data["author"]["name"] == claude["author"]["name"]
    # The same text without its last sentence, which names a Claude Code plugin.
    assert data["description"] == claude["description"].split(" The skill for the Thuztra")[0]


def test_server_is_the_claude_plugins_command():
    got = _load(MANIFEST)["mcpServers"]
    want = _load(CLAUDE_DIR / ".mcp.json")["mcpServers"]
    assert set(got) == set(want) == {"thuztra-checks"}
    # The app (3.36.4) also reads the root mcp.json and lets this manifest
    # replace a server of the same name. Another name would leave both.
    assert set(got) == set(_load(ROOT / "mcp.json")["mcpServers"])
    got, want = got["thuztra-checks"], want["thuztra-checks"]
    assert set(got) == set(want) == {"command", "args"}
    assert got["command"] == want["command"] == "uv"
    assert got["args"] == [a.replace("${CLAUDE_PLUGIN_ROOT}", LAUNCHER) for a in want["args"]]


def test_no_placeholder_grok_build_leaves_unexpanded():
    names = set(re.findall(r"\$\{[^}]*\}", MANIFEST.read_text(encoding="utf-8")))
    assert names == {PLACEHOLDER}


def test_every_path_exists():
    data = _load(MANIFEST)
    assert _inside_repo(data["logo"]).read_bytes().startswith(b"\x89PNG")
    skills = _inside_repo(data["skills"])
    assert [p.parent.name for p in skills.glob("*/SKILL.md")] == ["thuztra-checks"]
    args = [a for a in data["mcpServers"]["thuztra-checks"]["args"] if PLACEHOLDER in a]
    assert args
    for arg in args:
        assert _inside_repo(arg.removeprefix(PLACEHOLDER + "/")).exists(), arg


def test_marketplace_index_points_at_this_manifest():
    """Without this index the app (3.36.4) reads `.claude-plugin/marketplace.json`,
    which points at `plugins/thuztra-checks`, and never opens this manifest."""
    index = _load(ROOT / ".cursor-plugin" / "marketplace.json")
    claude = _load(ROOT / ".claude-plugin" / "marketplace.json")
    assert set(index) == {"name", "owner", "metadata", "plugins"}
    assert index["name"] == claude["name"]
    assert index["owner"] == {"name": claude["owner"]["name"]}  # the schema allows no url
    [entry] = index["plugins"]
    assert set(entry) == {"name", "source", "description"}
    assert entry["name"] == _load(MANIFEST)["name"]
    assert (ROOT / entry["source"] / ".cursor-plugin" / "plugin.json").resolve() == MANIFEST
    assert entry["description"] == claude["plugins"][0]["description"]


def test_smoke_script_reads_this_command():
    """`plugin_smoke.py normal --manifest cursor` starts this manifest's command."""
    spec = importlib.util.spec_from_file_location("plugin_smoke", ROOT / "scripts" / "plugin_smoke.py")
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    plugin = Path("/x y/plugins/thuztra-checks")
    assert smoke.command(plugin, "cursor") == smoke.command(plugin, "claude")
