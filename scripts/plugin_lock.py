#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pins, re-locks and checks the Claude Code plugin's uv.lock.

The plugin (plugins/thuztra-checks/) starts the MCP server with `uv run
--frozen` from a committed uv.lock. This script is the only thing that
changes that lock, and CI runs its checks.

  bump N            pin thuztra N. N must be a GitHub release of this repo
                    whose publish.yml run passed, and PyPI must list exactly
                    the files that run built, with the same sha256.
  relock            the monthly full re-lock: same thuztra, new cutoff.
  check             CI: the lock re-locks byte for byte from scratch, its
                    thuztra files are the ones in plugins/pin.json, and PyPI
                    still lists exactly those files.
  daily             CI on a schedule: a newer release of this repo is not yet
                    pinned (after 72 h), the cutoff is older than 45 days, a
                    locked version has a known vulnerability (OSV), or PyPI's
                    files for the pin changed.
  version-raised R  CI: if the plugin folder differs from git ref R, its
                    plugin.json version is higher than at R.

Every package except thuztra is locked with a cutoff 7 days before the lock
date (packages uploaded later are not used); thuztra's cutoff is the end of
its publish run, so files added to the release later are not used either.
The cutoffs are stored in the lock, so the lock can be rebuilt exactly.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import urllib.request
from pathlib import Path

REPO = "thuztra/thuztra-checks"
ROOT = Path(__file__).resolve().parent.parent
PLUGIN = ROOT / "plugins" / "thuztra-checks"
PIN = ROOT / "plugins" / "pin.json"
MARKET = ROOT / ".claude-plugin" / "marketplace.json"
MANIFEST = PLUGIN / ".claude-plugin" / "plugin.json"
INDEX = "https://pypi.org/simple"
FILES_HOST = "https://files.pythonhosted.org/packages/"
COOLDOWN = dt.timedelta(days=7)
RELOCK_AFTER = dt.timedelta(days=45)
GRACE = dt.timedelta(hours=72)
# A version with a published advisory, so an empty OSV answer is never
# mistaken for "no vulnerabilities" when the API itself is broken.
OSV_CONTROL = ("urllib3", "1.24.1")


# ------------------------------------------------------------ small helpers

def utc(text: str) -> dt.datetime:
    return dt.datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(dt.timezone.utc)


def iso(moment: dt.datetime) -> str:
    return moment.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def vtuple(version: str) -> tuple[int, ...]:
    if not re.fullmatch(r"\d+(\.\d+)*", version):
        raise SystemExit(f"not a plain release version: {version!r}")
    return tuple(int(p) for p in version.split("."))


def next_plugin_version(current: str, pinned: str) -> str:
    """The plugin version after a change: the pinned thuztra version if that
    is higher, else the current one with the last part raised."""
    if vtuple(pinned) > vtuple(current):
        return pinned
    parts = list(vtuple(current))
    parts[-1] += 1
    return ".".join(str(p) for p in parts)


def uv_env() -> dict[str, str]:
    """The environment for uv: no UV_* variable can move the index or cache."""
    return {k: v for k, v in os.environ.items() if not k.upper().startswith("UV_")}


def http_json(url: str, data: dict | None = None) -> dict:
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(url, data=body, headers={
        "User-Agent": "thuztra-checks-plugin-lock", "Accept": "application/json",
        **({"Content-Type": "application/json"} if body else {})})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def gh_json(path: str) -> dict:
    out = subprocess.run(["gh", "api", path], check=True, capture_output=True, text=True)
    return json.loads(out.stdout)


def load_pin() -> dict:
    return json.loads(PIN.read_text(encoding="utf-8"))


def load_lock(path: Path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def lock_files(lock: dict, name: str) -> dict[str, str]:
    """{filename: sha256} of every file the lock lists for ``name``."""
    out = {}
    for pkg in lock.get("package", []):
        if pkg["name"] != name:
            continue
        for f in [pkg.get("sdist"), *pkg.get("wheels", [])]:
            if f:
                out[f["url"].rsplit("/", 1)[1]] = f["hash"].removeprefix("sha256:")
    return out


def lock_versions(lock: dict, name: str) -> list[str]:
    return [p["version"] for p in lock.get("package", []) if p["name"] == name]


def lock_cutoffs(lock: dict) -> tuple[str | None, str | None]:
    opts = lock.get("options", {})
    pkg = opts.get("exclude-newer-package", {})
    return opts.get("exclude-newer"), pkg.get("thuztra")


def same_moment(a: str | None, b: str | None) -> bool:
    return a is not None and b is not None and utc(a) == utc(b)


def pypi_files(name: str, version: str, fetch=http_json) -> dict[str, str]:
    data = fetch(f"https://pypi.org/pypi/{name}/{version}/json")
    return {u["filename"]: u["digests"]["sha256"] for u in data["urls"]}


def compare_files(ours: dict[str, str], theirs: dict[str, str], what: str) -> list[str]:
    """Problems when ``theirs`` is not exactly ``ours`` (names and hashes)."""
    problems = []
    for name in sorted(set(theirs) - set(ours)):
        problems.append(f"{what} has {name}, which our release did not build")
    for name in sorted(set(ours) - set(theirs)):
        problems.append(f"{what} lacks {name}, which our release built")
    for name in sorted(set(ours) & set(theirs)):
        if ours[name] != theirs[name]:
            problems.append(f"{what} has another sha256 for {name}")
    return problems


def pick_publish_run(runs: list[dict], sha: str) -> dict | None:
    """The newest successful publish.yml run of a release event for ``sha``."""
    ok = [r for r in runs if r.get("head_sha") == sha and r.get("event") == "release"
          and r.get("conclusion") == "success"
          and r.get("path", "").endswith(".github/workflows/publish.yml")]
    return max(ok, key=lambda r: r["updated_at"]) if ok else None


def lock_diff(old: dict, new: dict) -> list[str]:
    """Readable package-level differences between two locks."""
    def table(lock):
        out = {}
        for p in lock.get("package", []):
            deps = sorted(d["name"] + (f" ({d['marker']})" if "marker" in d else "")
                          for d in p.get("dependencies", []))
            files = sorted(lock_files({"package": [p]}, p["name"]).items())
            out[(p["name"], p["version"])] = (deps, files)
        return out
    a, b = table(old), table(new)
    lines = []
    for key in sorted(set(a) - set(b)):
        lines.append(f"- {key[0]} {key[1]}")
    for key in sorted(set(b) - set(a)):
        lines.append(f"+ {key[0]} {key[1]}")
    for key in sorted(set(a) & set(b)):
        if a[key][0] != b[key][0]:
            lines.append(f"~ {key[0]} {key[1]}: dependencies {a[key][0]} -> {b[key][0]}")
        if a[key][1] != b[key][1]:
            lines.append(f"~ {key[0]} {key[1]}: files or hashes differ")
    if not lines and old.get("options") != new.get("options"):
        lines.append(f"~ [options] {old.get('options')} -> {new.get('options')}")
    return lines


# ---------------------------------------------------------------- locking

def check_uv(want: str) -> None:
    out = subprocess.run(["uv", "--version"], capture_output=True, text=True, env=uv_env())
    have = out.stdout.split()[1] if out.returncode == 0 and out.stdout.split()[1:] else "missing"
    if have != want:
        raise SystemExit(f"uv {want} makes the plugin lock (plugins/pin.json), found {have}. "
                         f"Install it with: uv self update {want}  (or pip install uv=={want})")


def make_lock(pyproject: Path, exclude_newer: str, thuztra_cutoff: str) -> bytes:
    """A from-scratch uv.lock for ``pyproject`` with the given cutoffs."""
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copyfile(pyproject, Path(tmp) / "pyproject.toml")
        subprocess.run(["uv", "lock", "--no-config", "--default-index", INDEX,
                        "--exclude-newer", exclude_newer,
                        "--exclude-newer-package", f"thuztra={thuztra_cutoff}"],
                       cwd=tmp, check=True, env=uv_env())
        return (Path(tmp) / "uv.lock").read_bytes()


def write_launcher(version: str) -> None:
    path = PLUGIN / "pyproject.toml"
    text = path.read_text(encoding="utf-8")
    text = re.sub(r'(?m)^version = "[^"]+"$', f'version = "{version}"', text)
    text = re.sub(r'"thuztra\[mcp\]==[^"]+"', f'"thuztra[mcp]=={version}"', text)
    path.write_text(text, encoding="utf-8")


def set_plugin_version(version: str) -> None:
    for path, get in ((MANIFEST, lambda d: d), (MARKET, lambda d: d["plugins"][0])):
        text = path.read_text(encoding="utf-8")
        old = get(json.loads(text))["version"]
        new_text = text.replace(f'"version": "{old}"', f'"version": "{version}"', 1)
        assert get(json.loads(new_text))["version"] == version, path
        path.write_text(new_text, encoding="utf-8")


def relock_and_write(pin: dict, now: dt.datetime) -> None:
    old_lock = load_lock(PLUGIN / "uv.lock") if (PLUGIN / "uv.lock").exists() else {}
    day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    pin["exclude_newer"] = iso(day - COOLDOWN)
    pin["locked_at"] = iso(now)
    write_launcher(pin["thuztra"])
    data = make_lock(PLUGIN / "pyproject.toml", pin["exclude_newer"], pin["exclude_newer_thuztra"])
    (PLUGIN / "uv.lock").write_bytes(data)
    lock = load_lock(PLUGIN / "uv.lock")
    problems = compare_files(pin["files"], lock_files(lock, "thuztra"), "the new uv.lock")
    if problems:
        raise SystemExit("refused: " + "; ".join(problems))
    PIN.write_text(json.dumps(pin, indent=2) + "\n", encoding="utf-8")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    set_plugin_version(next_plugin_version(manifest["version"], pin["thuztra"]))
    print("\n".join(lock_diff(old_lock, lock)) or "lock unchanged")


def cmd_bump(version: str, now: dt.datetime) -> None:
    pin = load_pin() if PIN.exists() else {"uv": "0.12.3"}
    check_uv(pin["uv"])
    release = gh_json(f"repos/{REPO}/releases/tags/v{version}")
    if release.get("draft") or release.get("prerelease"):
        raise SystemExit(f"refused: v{version} is a draft or prerelease")
    sha = gh_json(f"repos/{REPO}/commits/v{version}")["sha"]
    runs = gh_json(f"repos/{REPO}/actions/workflows/publish.yml/runs?event=release&head_sha={sha}"
                   "&per_page=50")["workflow_runs"]
    run = pick_publish_run(runs, sha)
    if run is None:
        raise SystemExit(f"refused: no successful publish.yml release run for v{version} ({sha})")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["gh", "run", "download", str(run["id"]), "--repo", REPO, "-n", "dists",
                        "-D", tmp], check=True)
        built = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in (Path(tmp) / "thuztra").iterdir()}
    problems = compare_files(built, pypi_files("thuztra", version), f"PyPI thuztra {version}")
    if problems:
        raise SystemExit("refused: " + "; ".join(problems))
    pin.update({"thuztra": version, "files": built,
                "release": {"tag": f"v{version}", "commit": sha, "publish_run": run["id"]},
                "exclude_newer_thuztra": iso(utc(run["updated_at"]))})
    relock_and_write(pin, now)


def cmd_relock(now: dt.datetime) -> None:
    pin = load_pin()
    check_uv(pin["uv"])
    problems = compare_files(pin["files"], pypi_files("thuztra", pin["thuztra"]),
                             f"PyPI thuztra {pin['thuztra']}")
    if problems:
        raise SystemExit("refused: " + "; ".join(problems))
    relock_and_write(pin, now)


# ----------------------------------------------------------------- checks

def static_problems(pin: dict, lock: dict) -> list[str]:
    """Checks that need no network: the lock agrees with plugins/pin.json."""
    problems = []
    if lock_versions(lock, "thuztra") != [pin["thuztra"]]:
        problems.append(f"uv.lock pins thuztra {lock_versions(lock, 'thuztra')}, pin.json {pin['thuztra']}")
    problems += compare_files(pin["files"], lock_files(lock, "thuztra"), "uv.lock")
    en, tc = lock_cutoffs(lock)
    if not same_moment(en, pin["exclude_newer"]):
        problems.append(f"uv.lock exclude-newer {en} != pin.json {pin['exclude_newer']}")
    if not same_moment(tc, pin["exclude_newer_thuztra"]):
        problems.append(f"uv.lock thuztra cutoff {tc} != pin.json {pin['exclude_newer_thuztra']}")
    if utc(pin["exclude_newer"]) > utc(pin["locked_at"]) - COOLDOWN:
        problems.append("the cutoff is less than 7 days before the lock date")
    return problems


def reproduce_problems(pin: dict) -> list[str]:
    committed = (PLUGIN / "uv.lock").read_bytes()
    fresh = make_lock(PLUGIN / "pyproject.toml", pin["exclude_newer"], pin["exclude_newer_thuztra"])
    if fresh == committed:
        return []
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "uv.lock").write_bytes(fresh)
        diff = lock_diff(tomllib.loads(committed.decode()), load_lock(Path(tmp) / "uv.lock"))
    return ["uv.lock is not what a from-scratch `uv lock` with its own cutoffs makes "
            "(edited by hand, or an upstream file was yanked or deleted):"] + (diff or ["  bytes differ"])


def cmd_check() -> int:
    pin = load_pin()
    check_uv(pin["uv"])
    lock = load_lock(PLUGIN / "uv.lock")
    problems = static_problems(pin, lock)
    problems += reproduce_problems(pin)
    problems += compare_files(pin["files"], pypi_files("thuztra", pin["thuztra"]),
                              f"PyPI thuztra {pin['thuztra']}")
    return report(problems, "plugin lock check")


def osv_problems(lock: dict, fetch=http_json) -> list[str]:
    pkgs = sorted({(p["name"], p["version"]) for p in lock.get("package", [])
                   if "registry" in p.get("source", {})})
    queries = [{"package": {"name": n, "ecosystem": "PyPI"}, "version": v}
               for n, v in [OSV_CONTROL, *pkgs]]
    results = fetch("https://api.osv.dev/v1/querybatch", {"queries": queries})["results"]
    if len(results) != len(queries) or not results[0].get("vulns"):
        return ["OSV answered without the known advisory for the control package; "
                "the vulnerability check did not run"]
    problems = []
    for (name, version), res in zip(pkgs, results[1:]):
        ids = sorted(v["id"] for v in res.get("vulns", []))
        if ids:
            problems.append(f"{name} {version} has known vulnerabilities: {', '.join(ids)}. "
                            "Run: python3 scripts/plugin_lock.py relock")
    return problems


def release_lag_problems(pin: dict, latest: dict, runs: list[dict], sha: str,
                         now: dt.datetime) -> list[str]:
    """A newer release of THIS repo, published by its own publish run, is
    not pinned 72 h after it came out. A version that exists only on PyPI
    never counts."""
    tag = latest.get("tag_name", "")
    if latest.get("draft") or latest.get("prerelease") or not tag.startswith("v"):
        return []
    version = tag[1:]
    if vtuple(version) <= vtuple(pin["thuztra"]):
        return []
    if pick_publish_run(runs, sha) is None:
        print(f"note: release {tag} has no successful publish run; not suggesting a bump")
        return []
    if now - utc(latest["published_at"]) < GRACE:
        print(f"note: release {tag} is newer than the pin; bump due by "
              f"{iso(utc(latest['published_at']) + GRACE)}")
        return []
    return [f"release {tag} of {REPO} (published by its own publish.yml run) is not pinned "
            f"after 72 h. Run: python3 scripts/plugin_lock.py bump {version}"]


def cmd_daily(now: dt.datetime) -> int:
    pin = load_pin()
    lock = load_lock(PLUGIN / "uv.lock")
    problems = []
    latest = gh_json(f"repos/{REPO}/releases/latest")
    sha = gh_json(f"repos/{REPO}/commits/{latest['tag_name']}")["sha"]
    runs = gh_json(f"repos/{REPO}/actions/workflows/publish.yml/runs?event=release&head_sha={sha}"
                   "&per_page=50")["workflow_runs"]
    problems += release_lag_problems(pin, latest, runs, sha, now)
    if now - utc(pin["exclude_newer"]) > RELOCK_AFTER:
        problems.append(f"the lock's cutoff {pin['exclude_newer']} is older than 45 days. "
                        "Run: python3 scripts/plugin_lock.py relock")
    problems += osv_problems(lock)
    problems += compare_files(pin["files"], pypi_files("thuztra", pin["thuztra"]),
                              f"PyPI thuztra {pin['thuztra']}")
    return report(problems, "plugin daily check")


def plugin_changed(base: str) -> bool:
    r = subprocess.run(["git", "diff", "--quiet", base, "--", "plugins/"], cwd=ROOT)
    if r.returncode not in (0, 1):
        raise SystemExit(f"git diff against {base} failed")
    return r.returncode == 1


def base_version(base: str) -> str | None:
    for path in ("plugins/thuztra-checks/.claude-plugin/plugin.json", ".claude-plugin/plugin.json"):
        r = subprocess.run(["git", "show", f"{base}:{path}"], cwd=ROOT, capture_output=True, text=True)
        if r.returncode == 0:
            return json.loads(r.stdout)["version"]
    return None


def cmd_version_raised(base: str) -> int:
    if not plugin_changed(base):
        print("plugins/ unchanged; no version raise needed")
        return 0
    old = base_version(base)
    new = json.loads(MANIFEST.read_text(encoding="utf-8"))["version"]
    if old is not None and vtuple(new) <= vtuple(old):
        return report([f"plugins/ changed but plugin.json version {new} is not above {old} at "
                       f"{base}. Installed users only update when the version rises."], "version")
    print(f"plugin version {old} -> {new}")
    return 0


def report(problems: list[str], what: str) -> int:
    for p in problems:
        print(f"FAIL: {p}")
    print(f"{what}: {'FAIL' if problems else 'ok'}")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bump").add_argument("version")
    sub.add_parser("relock")
    sub.add_parser("check")
    sub.add_parser("daily")
    sub.add_parser("version-raised").add_argument("base")
    args = ap.parse_args(argv)
    now = dt.datetime.now(dt.timezone.utc)
    if args.cmd == "bump":
        cmd_bump(args.version, now)
        return 0
    if args.cmd == "relock":
        cmd_relock(now)
        return 0
    if args.cmd == "check":
        return cmd_check()
    if args.cmd == "daily":
        return cmd_daily(now)
    return cmd_version_raised(args.base)


if __name__ == "__main__":
    sys.exit(main())
