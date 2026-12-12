# SPDX-License-Identifier: Apache-2.0
"""Check the built release files before anything is published.

    python3 scripts/check_dists.py dist

- No wheel installs a command named `thuztra`, and no npm tarball has a bin
  named `thuztra`: on Linux that name is the Thuztra desktop app (/usr/bin/
  thuztra), and a pip, pipx or npm command of that name would shadow it.
- Each npm tarball holds exactly package.json, index.js, README.md and LICENSE,
  has no lifecycle scripts and no dependencies of any kind, has only the bins
  it should, and is small.
- Every wheel and tarball carries one and the same version.

Exit 0 when all hold, 1 with one line per problem otherwise. Standard library
only, so it runs before any install.
"""

from __future__ import annotations

import configparser
import io
import json
import sys
import tarfile
import zipfile
from pathlib import Path

FORBIDDEN_COMMAND = "thuztra"
NPM_FILES = {"package/package.json", "package/index.js", "package/README.md", "package/LICENSE"}
NPM_BINS = {
    "thuztra": {"thuztra-checks"},
    "thuztra-checks": {"thuztra-checks"},
    "thuztra-mcp": {"thuztra-mcp"},
}
WHEEL_COMMANDS = {
    "thuztra": {"thuztra-checks"},
    "thuztra_checks": {"thuztra-checks"},
    "thuztra_mcp": {"thuztra-mcp"},
}
LIFECYCLE = {"preinstall", "install", "postinstall", "prepare", "prepack", "postpack",
             "prepublish", "prepublishOnly", "preuninstall", "uninstall", "postuninstall"}
DEP_FIELDS = ("dependencies", "optionalDependencies", "peerDependencies", "bundledDependencies",
              "bundleDependencies", "devDependencies")
MAX_NPM_BYTES = 20 * 1024


def check_wheel(path: Path, problems: list[str]) -> str | None:
    dist = path.name.split("-")[0]
    version = path.name.split("-")[1]
    with zipfile.ZipFile(path) as zf:
        eps = [n for n in zf.namelist() if n.endswith(".dist-info/entry_points.txt")]
        commands: set[str] = set()
        for n in eps:
            cp = configparser.ConfigParser()
            cp.optionxform = str  # keep case
            cp.read_string(zf.read(n).decode("utf-8"))
            for section in ("console_scripts", "gui_scripts"):
                if cp.has_section(section):
                    commands |= set(cp.options(section))
    if FORBIDDEN_COMMAND in commands:
        problems.append(f"{path.name}: installs a `{FORBIDDEN_COMMAND}` command (the desktop app's name)")
    want = WHEEL_COMMANDS.get(dist)
    if want is None:
        problems.append(f"{path.name}: unknown wheel")
    elif commands != want:
        problems.append(f"{path.name}: commands {sorted(commands)}, expected {sorted(want)}")
    return version


def check_npm(path: Path, problems: list[str]) -> str | None:
    if path.stat().st_size > MAX_NPM_BYTES:
        problems.append(f"{path.name}: {path.stat().st_size} bytes, over {MAX_NPM_BYTES}")
    with tarfile.open(path, "r:gz") as tf:
        members = tf.getmembers()
        names = {m.name for m in members}
        if names != NPM_FILES:
            problems.append(f"{path.name}: files {sorted(names)}, expected {sorted(NPM_FILES)}")
        for m in members:
            if not m.isfile():
                problems.append(f"{path.name}: {m.name} is not a regular file")
        try:
            pkg = json.load(io.TextIOWrapper(tf.extractfile("package/package.json"), "utf-8"))
        except (KeyError, AttributeError, ValueError) as e:
            problems.append(f"{path.name}: unreadable package.json ({e})")
            return None
    name = pkg.get("name")
    bins = pkg.get("bin") or {}
    if isinstance(bins, str):
        bins = {name: bins}
    if FORBIDDEN_COMMAND in bins:
        problems.append(f"{path.name}: has a `{FORBIDDEN_COMMAND}` bin (the desktop app's name)")
    want = NPM_BINS.get(name)
    if want is None:
        problems.append(f"{path.name}: unknown npm package {name!r}")
    elif set(bins) != want or any(v != "index.js" for v in bins.values()):
        problems.append(f"{path.name}: bins {bins}, expected {sorted(want)} -> index.js")
    scripts = set((pkg.get("scripts") or {}))
    if scripts & LIFECYCLE:
        problems.append(f"{path.name}: lifecycle scripts {sorted(scripts & LIFECYCLE)}")
    if scripts:
        problems.append(f"{path.name}: has scripts {sorted(scripts)}; the launcher needs none")
    for field in DEP_FIELDS:
        if pkg.get(field):
            problems.append(f"{path.name}: {field} is not empty")
    if pkg.get("gypfile"):
        problems.append(f"{path.name}: gypfile set (native build at install)")
    return pkg.get("version")


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: check_dists.py DIST_DIR", file=sys.stderr)
        return 2
    root = Path(argv[0])
    problems: list[str] = []
    versions: dict[str, str | None] = {}
    wheels = sorted(root.rglob("*.whl"))
    tarballs = sorted(root.rglob("*.tgz"))
    if not wheels:
        problems.append(f"{root}: no wheels found")
    if not tarballs:
        problems.append(f"{root}: no npm tarballs found")
    for w in wheels:
        versions[w.name] = check_wheel(w, problems)
    for t in tarballs:
        versions[t.name] = check_npm(t, problems)
    if len(set(versions.values())) > 1:
        problems.append(f"versions differ: {versions}")
    for p in problems:
        print(p)
    if not problems:
        print(f"ok: {len(wheels)} wheels, {len(tarballs)} npm tarballs, version {next(iter(versions.values()))}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
