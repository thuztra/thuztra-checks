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
    assert data["version"] == version
    assert _pyproject_field(ROOT / "pyproject.toml", "version") == version
    assert _pyproject_field(PKG / "pyproject.toml", "version") == version
    assert _pyproject_field(PKG / "pyproject.toml", "name") == "thuztra-mcp"
    pkg_toml = (PKG / "pyproject.toml").read_text(encoding="utf-8")
    assert f'"thuztra[mcp]=={version}"' in pkg_toml
    assert re.search(r'^thuztra-mcp = "thuztra_mcp:main"$', pkg_toml, re.MULTILINE)
    # Only the thuztra-mcp package installs the thuztra-mcp command.
    assert "[project.scripts]" not in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    (pkg,) = data["packages"]
    assert pkg["registryType"] == "pypi"
    assert pkg["identifier"] == "thuztra-mcp"
    assert pkg["version"] == version
    assert pkg["transport"] == {"type": "stdio"}
    assert data["repository"]["url"] == "https://github.com/thuztra/thuztra-checks"
    for readme in (ROOT / "README.md", PKG / "README.md"):
        text = readme.read_text(encoding="utf-8")
        assert len(MCP_NAME_LINE.findall(text)) == 1, readme
        assert "mcp-name: io.github.thuztra/thuztra-checks-" not in text
    assert (PKG / "LICENSE").read_bytes() == (ROOT / "LICENSE").read_bytes()
