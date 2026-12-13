# SPDX-License-Identifier: Apache-2.0
"""Class 19: the installed command and the agent plugin.

- The command is `thuztra-checks`. A command named `thuztra` would shadow the
  Thuztra desktop app, which owns /usr/bin/thuztra on Linux, and `uvx --from
  thuztra thuztra` would open the app. No packaging file may add it and no
  doc may tell anyone to run it.
- Every reference in the Claude Code plugin manifest resolves to a real file,
  command or package in this repo.
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import thuztra

ROOT = Path(__file__).resolve().parent.parent
PLUGIN_DIR = ROOT / "plugins" / "thuztra-checks"
PLUGIN = PLUGIN_DIR / ".claude-plugin" / "plugin.json"
SKILLS = ROOT / "skills"

# Text an agent or a person reads for install and run steps.
DOCS = [ROOT / "README.md", ROOT / "AGENTS.md", ROOT / "packages" / "thuztra-mcp" / "README.md",
        ROOT / "packages" / "thuztra-checks" / "README.md",
        *sorted((ROOT / "packages" / "npm").glob("*/README.md")),
        *sorted(SKILLS.glob("*/SKILL.md")), *sorted((PLUGIN_DIR / "skills").glob("*/SKILL.md"))]


def _scripts(pyproject: Path) -> dict[str, str]:
    text = pyproject.read_text(encoding="utf-8")
    m = re.search(r"^\[project\.scripts\]\n(.*?)(?=^\[|\Z)", text, re.MULTILINE | re.DOTALL)
    if not m:
        return {}
    return dict(re.findall(r'^([A-Za-z0-9_.-]+) = "([^"]+)"$', m.group(1), re.MULTILINE))


def test_packages_install_only_their_own_commands():
    assert _scripts(ROOT / "pyproject.toml") == {"thuztra-checks": "thuztra.cli:main"}
    assert _scripts(ROOT / "packages" / "thuztra-mcp" / "pyproject.toml") == {
        "thuztra-mcp": "thuztra_mcp:main"}
    assert _scripts(ROOT / "packages" / "thuztra-checks" / "pyproject.toml") == {
        "thuztra-checks": "thuztra_checks:main"}


# A shell line that runs the bare `thuztra` command, e.g. "thuztra check x.csv"
# or "$ thuztra mcp". `thuztra-checks`, `thuztra-mcp`, `thuztra[mcp]`,
# `import thuztra` and `python -m thuztra` do not match.
BARE_COMMAND = re.compile(r"(?:^|[`$;&|]\s*|\buvx\s+(?:--from\s+\S+\s+)?)thuztra(?![\w\-\[./])",
                          re.MULTILINE)


@pytest.mark.parametrize("text", [
    "thuztra check returns.csv --tries 3",
    "$ thuztra mcp",
    "run `thuztra check r.csv`",
    "uvx --from thuztra thuztra check r.csv",
    "uvx thuztra",
])
def test_bare_command_pattern_catches_the_clash(text):
    assert BARE_COMMAND.search(text), text


@pytest.mark.parametrize("text", [
    "thuztra-checks check returns.csv --tries 3",
    "uvx --from thuztra thuztra-checks check r.csv",
    "uvx thuztra-mcp",
    "pip install 'thuztra[mcp]'",
    "python -m thuztra check r.csv",
    "import thuztra",
    "thuztra.check_report(returns)",
    "# thuztra",
])
def test_bare_command_pattern_allows_safe_forms(text):
    assert not BARE_COMMAND.search(text), text


def _code(text: str) -> str:
    """Fenced blocks, and inline code spans with arguments: where commands are
    written. A one-word span such as `thuztra` names the package; it runs
    nothing."""
    blocks = re.findall(r"```[^\n]*\n(.*?)```", text, re.DOTALL)
    spans = re.findall(r"`([^`\n]+)`", re.sub(r"```.*?```", "", text, flags=re.DOTALL))
    return "\n".join(blocks + [s for s in spans if " " in s.strip()])


def test_code_reader_keeps_commands_and_drops_names():
    doc = "The package `thuztra`.\n\nRun `thuztra check r.csv`.\n\n```bash\n$ thuztra mcp\n```\n"
    assert sorted(BARE_COMMAND.findall(_code(doc))) == ["$ thuztra", "thuztra"]


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_docs_never_run_bare_thuztra(doc):
    hits = BARE_COMMAND.findall(_code(doc.read_text(encoding="utf-8")))
    assert not hits, f"{doc.name}: use `thuztra-checks`, not `thuztra` (the desktop app)"


def test_installed_command_runs_the_checks(tmp_path):
    exe = shutil.which("thuztra-checks", path=str(Path(sys.executable).parent))
    if exe is None:
        pytest.skip("package not installed into this venv (pip install -e .)")
    rng = __import__("numpy").random.default_rng(4)
    ret = tmp_path / "returns.csv"
    ret.write_text("".join(f"{v:.6f}\n" for v in rng.normal(0.001, 0.01, 100)))
    proc = subprocess.run([exe, "check", str(ret), "--tries", "3", "--n-boot", "200"],
                          capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stderr
    assert "Probabilistic Sharpe Ratio" in proc.stdout
    usage = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=60,
                           stdin=subprocess.DEVNULL)
    assert usage.returncode == 0 and usage.stdout.startswith("usage: thuztra-checks")


def test_module_form_keeps_its_own_name():
    proc = subprocess.run([sys.executable, "-m", "thuztra", "--help"], capture_output=True,
                          text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert proc.returncode == 0 and proc.stdout.startswith("usage: python -m thuztra")


def test_marketplace_lists_this_plugin():
    market = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
    plugin = json.loads(PLUGIN.read_text(encoding="utf-8"))
    (entry,) = market["plugins"]
    assert entry["source"] == "./plugins/thuztra-checks"
    assert entry["name"] == plugin["name"] == market["name"]
    # The plugin has its own version (tests/test_plugin_launcher.py).
    assert entry["version"] == plugin["version"]
    assert entry["license"] == plugin["license"]


def test_plugin_manifest_references_resolve():
    data = json.loads(PLUGIN.read_text(encoding="utf-8"))
    assert data["name"] == "thuztra-checks"
    assert data["repository"] == "https://github.com/thuztra/thuztra-checks"
    assert data["license"] == "Apache-2.0"
    # Only keys whose meaning is checked here; a new key needs a check first.
    assert set(data) == {"name", "version", "description", "author", "homepage",
                         "repository", "license", "keywords", "icon", "privacyPolicyUrl",
                         "network"}
    # The MCP server is in the plugin's .mcp.json (tests/test_plugin_launcher.py).
    # Skills: the default skills/ folder of the plugin, and the root copy for
    # `npx skills add` and Codex; each name matches its folder.
    skills = sorted(SKILLS.glob("*/SKILL.md")) + sorted((PLUGIN_DIR / "skills").glob("*/SKILL.md"))
    assert [p.parent.name for p in skills] == ["thuztra-checks", "thuztra-checks"]
    for path in skills:
        text = path.read_text(encoding="utf-8")
        front = re.match(r"^---\n(.*?)\n---\n", text, re.DOTALL)
        assert front, path
        fields = dict(re.findall(r"^(\w+): (.+)$", front.group(1), re.MULTILINE))
        assert fields["name"] == path.parent.name
        assert 1 <= len(fields["description"]) <= 1024
        assert "Use when" in fields["description"]
        # The tools the skill names exist in the server.
        src = (ROOT / "src" / "thuztra" / "mcp_server.py").read_text(encoding="utf-8")
        for tool in re.findall(r"`(check_\w+|list_checks|make_\w+|\w+_checks?)`", text):
            assert f'"{tool}"' in src or f"def {tool}" in src, tool


def test_codex_marketplace_and_manifest():
    """Codex reads .agents/plugins/marketplace.json (`codex plugin marketplace add
    thuztra/thuztra-checks`). Its docs require policy.installation,
    policy.authentication and category on each entry, and a source.path that
    starts with ./ and stays inside the marketplace root (the repo root)."""
    market = json.loads((ROOT / ".agents" / "plugins" / "marketplace.json").read_text(encoding="utf-8"))
    assert market["name"] == "thuztra-checks"
    (entry,) = market["plugins"]
    assert entry["name"] == "thuztra-checks"
    assert entry["source"]["source"] == "local"
    path = entry["source"]["path"]
    assert path.startswith("./")
    plugin_root = (ROOT / path).resolve()
    assert plugin_root == ROOT or ROOT in plugin_root.parents
    assert entry["policy"]["installation"] in {"AVAILABLE", "INSTALLED_BY_DEFAULT", "NOT_AVAILABLE"}
    assert entry["policy"]["authentication"] == "ON_INSTALL"
    assert isinstance(entry["category"], str) and entry["category"]
    manifest = json.loads((plugin_root / ".codex-plugin" / "plugin.json").read_text(encoding="utf-8"))
    claude = json.loads(PLUGIN.read_text(encoding="utf-8"))
    assert manifest["name"] == entry["name"] == claude["name"]
    assert manifest["version"] == thuztra.__version__
    assert manifest["skills"] == "./skills/"
    assert (plugin_root / "skills" / "thuztra-checks" / "SKILL.md").is_file()
    for key in ("license", "repository", "homepage"):
        assert manifest[key] == claude[key], key
