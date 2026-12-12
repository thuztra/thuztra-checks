# SPDX-License-Identifier: Apache-2.0
"""Check that Thuztra still owns every package name agents type.

    python3 scripts/names_owned.py

An agent types `uvx thuztra-checks` or `npx -y thuztra-mcp`; if one of those
names were free or someone else's, it would run a stranger's code. For each
name below this checks the live registry:

- PyPI: the project exists and its newest release was uploaded by trusted
  publishing from github.com/thuztra/thuztra-checks (PEP 740 provenance).
- npm: the package exists and the npm account `team-thuztra` maintains it.

Exit 0 when every name holds, 1 with one line per problem. Runs weekly in CI
(.github/workflows/names.yml). Standard library only.
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable

PYPI_NAMES = ("thuztra", "thuztra-mcp", "thuztra-checks")
NPM_NAMES = ("thuztra", "thuztra-mcp", "thuztra-checks")
PYPI_REPO = "thuztra/thuztra-checks"
NPM_MAINTAINER = "team-thuztra"

Fetch = Callable[[str], "dict | None"]  # URL -> JSON, or None on HTTP 404


def fetch_json(url: str) -> dict | None:
    req = urllib.request.Request(url, headers={"Accept": "application/json",
                                               "User-Agent": "thuztra-names-check"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def check_pypi(name: str, fetch: Fetch) -> str | None:
    meta = fetch(f"https://pypi.org/pypi/{name}/json")
    if meta is None:
        return f"pypi {name}: not registered (anyone can claim it)"
    version = meta["info"]["version"]
    files = meta.get("urls") or []
    if not files:
        return f"pypi {name} {version}: no files"
    fname = files[0]["filename"]
    prov = fetch("https://pypi.org/integrity/"
                 f"{urllib.parse.quote(name)}/{urllib.parse.quote(version)}/{urllib.parse.quote(fname)}/provenance")
    if prov is None:
        return f"pypi {name} {version}: no provenance (not uploaded by trusted publishing)"
    repos = {b.get("publisher", {}).get("repository") for b in prov.get("attestation_bundles", [])}
    if repos != {PYPI_REPO}:
        return f"pypi {name} {version}: uploaded from {sorted(map(str, repos))}, expected {PYPI_REPO}"
    return None


def check_npm(name: str, fetch: Fetch) -> str | None:
    meta = fetch(f"https://registry.npmjs.org/{urllib.parse.quote(name, safe='@')}")
    if meta is None:
        return f"npm {name}: not registered (anyone can claim it)"
    maintainers = {m.get("name") for m in meta.get("maintainers", [])}
    if NPM_MAINTAINER not in maintainers:
        return f"npm {name}: maintainers {sorted(map(str, maintainers))}, expected {NPM_MAINTAINER}"
    return None


def run(fetch: Fetch) -> list[str]:
    problems = [check_pypi(n, fetch) for n in PYPI_NAMES]
    problems += [check_npm(n, fetch) for n in NPM_NAMES]
    return [p for p in problems if p]


def main() -> int:
    problems = run(fetch_json)
    for p in problems:
        print(p)
    if not problems:
        print(f"ok: {len(PYPI_NAMES)} PyPI and {len(NPM_NAMES)} npm names are Thuztra's")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
