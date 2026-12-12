# SPDX-License-Identifier: Apache-2.0
"""Starts the thuztra-checks MCP server on stdio for the Claude Code plugin.

Before it imports thuztra, it checks that the code about to run is the code
that uv.lock (beside this file) pins. It refuses to start, with one line on
stderr and exit code 2, when:
- sys.path holds a folder outside the Python install and this environment,
  for example from PYTHONPATH: a shadow thuztra or numpy there would run;
- thuztra would load from outside this environment;
- an installed package is missing from uv.lock or has another version, for
  example when a parent uv workspace's lock was used instead of this one.
Limits: sitecustomize and .pth files have already run before this file, and a
lock that pins the same versions with other files is not caught here.
"""
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))


def _norm(path):
    return os.path.normcase(os.path.realpath(path))


def _inside(path, root):
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def path_problem(entries, roots, here):
    """The first sys.path entry outside ``roots`` (``here`` aside), or None."""
    here = _norm(here)
    roots = [_norm(r) for r in roots]
    for entry in entries:
        real = _norm(entry or os.getcwd())
        if real == here:
            continue
        if not any(_inside(real, r) for r in roots):
            return entry or "(the current folder)"
    return None


def canonical(name):
    out = []
    for ch in name.lower():
        out.append("-" if ch in "-_." else ch)
    text = "".join(out)
    while "--" in text:
        text = text.replace("--", "-")
    return text


def version_problems(installed, locked):
    """Problems when ``installed`` {name: version} is not what ``locked``
    {name: set of versions} pins."""
    problems = []
    for name, version in sorted(installed.items()):
        want = locked.get(name)
        if want is None:
            problems.append(f"{name} {version} is not in uv.lock")
        elif version not in want:
            problems.append(f"{name} {version} is installed, uv.lock pins {' or '.join(sorted(want))}")
    if "thuztra" not in installed:
        problems.append("thuztra is not installed")
    return problems


def _refuse(why):
    sys.stderr.write(f"thuztra-checks plugin: refused to start: {why}\n")
    sys.exit(2)


def _locked(lock_path):
    import tomllib
    with open(lock_path, "rb") as f:
        data = tomllib.load(f)
    locked = {}
    for pkg in data.get("package", []):
        if "registry" in pkg.get("source", {}):
            locked.setdefault(canonical(pkg["name"]), set()).add(pkg["version"])
    return locked


def _installed(env_root):
    import importlib.metadata
    paths = [p for p in sys.path if p and _inside(_norm(p), env_root)]
    return {canonical(d.metadata["Name"]): d.version
            for d in importlib.metadata.distributions(path=paths)}


def check_environment():
    roots = {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix}
    bad = path_problem(sys.path, roots, HERE)
    if bad is not None:
        _refuse(f"{bad} is on the Python path but outside this plugin's environment "
                "(is PYTHONPATH set?). Start Claude Code without PYTHONPATH.")
    import importlib.util
    env_root = _norm(sys.prefix)
    spec = importlib.util.find_spec("thuztra")
    if spec is None or not spec.origin or not _inside(_norm(spec.origin), env_root):
        _refuse("thuztra would not load from this plugin's environment.")
    problems = version_problems(_installed(env_root), _locked(os.path.join(HERE, "uv.lock")))
    if problems:
        _refuse("the installed packages differ from the plugin's uv.lock: "
                + "; ".join(problems[:5]) + ". Is the plugin folder inside a uv workspace?")


def main():
    check_environment()
    from thuztra.mcp_server import build_server
    build_server(os.environ.get("CLAUDE_PROJECT_DIR") or None).run("stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
