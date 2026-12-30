# SPDX-License-Identifier: Apache-2.0
"""Class 18: registry metadata stays consistent (name, versions, ownership line)."""
import json
import re
from pathlib import Path

import thuztra

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "packages" / "thuztra-mcp"
NAME = "io.github.thuztra/thuztra-checks"
# The registry needs `mcp-name: <name>` followed by a boundary; a longer name
# such as io.github.thuztra/thuztra-checks-x must not satisfy it.
MCP_NAME_LINE = re.compile(r"^<!-- mcp-name: " + re.escape(NAME) + r" -->$", re.MULTILINE)

# A published registry version cannot be changed. These numbers were used for a
# change to the listing alone (0.5.1 added the hosted address), so no package
# release may take one of them: the registry would refuse it.
LISTING_ONLY_VERSIONS = {"0.5.1"}


def _pyproject_field(path: Path, field: str) -> str:
    m = re.search(rf'^{field} = "([^"]+)"', path.read_text(encoding="utf-8"), re.MULTILINE)
    assert m, (path, field)
    return m.group(1)


def test_server_json_consistent():
    data = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
    version = thuztra.__version__
    assert data["name"] == NAME
    assert data["$schema"].startswith("https://static.modelcontextprotocol.io/schemas/")
    assert 1 <= len(data["description"]) <= 100
    assert version not in LISTING_ONLY_VERSIONS, "this number is taken in the registry"
    assert data["version"] == version or data["version"] in LISTING_ONLY_VERSIONS
    assert data["remotes"] == [{"type": "streamable-http", "url": "https://api.thuztra.com/mcp"}]
    assert _pyproject_field(ROOT / "pyproject.toml", "version") == version
    assert _pyproject_field(PKG / "pyproject.toml", "version") == version
    assert _pyproject_field(PKG / "pyproject.toml", "name") == "thuztra-mcp"
    pkg_toml = (PKG / "pyproject.toml").read_text(encoding="utf-8")
    assert f'"thuztra[mcp]=={version}"' in pkg_toml
    assert re.search(r'^thuztra-mcp = "thuztra_mcp:main"$', pkg_toml, re.MULTILINE)
    # Which package installs which command: test_command_and_plugin.py.
    # The same server from PyPI (uvx) and from npm (npx). The registry proves
    # ownership by the README `mcp-name:` line (PyPI) and `mcpName` (npm).
    pypi, npm = data["packages"]
    assert pypi == {"registryType": "pypi", "identifier": "thuztra-mcp", "version": version,
                    "runtimeHint": "uvx", "transport": {"type": "stdio"}}
    assert npm == {"registryType": "npm", "registryBaseUrl": "https://registry.npmjs.org",
                   "identifier": "thuztra-mcp", "version": version, "runtimeHint": "npx",
                   "transport": {"type": "stdio"}}
    npm_pkg = json.loads((ROOT / "packages" / "npm" / "thuztra-mcp" / "package.json")
                         .read_text(encoding="utf-8"))
    assert npm_pkg["mcpName"] == NAME and npm_pkg["version"] == version
    assert data["repository"]["url"] == "https://github.com/thuztra/thuztra-checks"
    for readme in (ROOT / "README.md", PKG / "README.md"):
        text = readme.read_text(encoding="utf-8")
        assert len(MCP_NAME_LINE.findall(text)) == 1, readme
        assert "mcp-name: io.github.thuztra/thuztra-checks-" not in text
    assert (PKG / "LICENSE").read_bytes() == (ROOT / "LICENSE").read_bytes()


def test_registry_workflow_runs_after_a_release_and_checks_both_packages():
    """v0.2.2 never reached the registry: its release run failed in publish-npm,
    so this workflow was skipped. It must run after every successful release
    run, and check that both packages it lists are live first."""
    wf = (ROOT / ".github" / "workflows" / "mcp-registry.yml").read_text(encoding="utf-8")
    assert re.search(r"workflow_run:\n\s+workflows: \[test-and-publish\]\n\s+types: \[completed\]", wf)
    assert "github.event.workflow_run.conclusion == 'success'" in wf
    assert "github.event.workflow_run.event == 'release'" in wf
    assert "https://pypi.org/pypi/thuztra-mcp/${v}/json" in wf
    assert "https://registry.npmjs.org/thuztra-mcp/${v}" in wf
    assert wf.index("registry.npmjs.org/thuztra-mcp") < wf.index("./mcp-publisher publish")
    publish = (ROOT / ".github" / "workflows" / "publish.yml").read_text(encoding="utf-8")
    assert "name: test-and-publish" in publish
    assert "release:\n    types: [published]" in publish
