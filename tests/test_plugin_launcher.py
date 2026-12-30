# SPDX-License-Identifier: Apache-2.0
"""The Claude Code plugin's launcher (plugins/thuztra-checks/).

Claude Code starts the MCP server with `uv run --frozen` from a committed
uv.lock. These offline tests hold the shape of every file that decides what
code runs on a user's machine; the network checks (the lock re-locks byte
for byte, PyPI still lists only our files) run in CI as
`python3 scripts/plugin_lock.py check`. Threat model and attack classes:
the PR that added this file.
"""
import datetime as dt
import hashlib
import json
import re
import struct
import sys
from pathlib import Path

import pytest

import thuztra

# tomllib is Python 3.11+; the plugin needs 3.12, the package supports 3.10.
tomllib = pytest.importorskip("tomllib")

ROOT = Path(__file__).resolve().parent.parent
PLUGIN = ROOT / "plugins" / "thuztra-checks"
LOCK_PATH = PLUGIN / "uv.lock"
PIN = json.loads((ROOT / "plugins" / "pin.json").read_text(encoding="utf-8"))
LOCK = tomllib.loads(LOCK_PATH.read_text(encoding="utf-8"))
MANIFEST = json.loads((PLUGIN / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
MARKET = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
WORKFLOWS = ROOT / ".github" / "workflows"

sys.path.insert(0, str(ROOT / "scripts"))
import plugin_lock  # noqa: E402  (needs tomllib: after the skip above)

R = "${CLAUDE_PLUGIN_ROOT}"
# The directory checklist's Python entry, word for word, options in its order.
DOC_ARGS = ["run", "--directory", R, "--project", R, "--frozen", "--isolated", "--no-dev",
            "--no-build", "--no-config", "--no-python-downloads", f"{R}/server.py"]
PLUGIN_FILES = {".claude-plugin/plugin.json", ".mcp.json", "pyproject.toml", "uv.lock",
                "server.py", "icon.png", "README.md", "LICENSE",
                "skills/thuztra-checks/SKILL.md"}
ICON_SHA256 = "ea3ee897e0e34a4da13267b163ea4d22e9a74a2870a53d1f957b5761737f47a7"


def _shim():
    """server.py as a module, without writing __pycache__ into the plugin."""
    path = PLUGIN / "server.py"
    ns = {"__name__": "plugin_server", "__file__": str(path)}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ns)
    return ns


def _launcher():
    return tomllib.loads((PLUGIN / "pyproject.toml").read_text(encoding="utf-8"))


# A3, A13: the command that runs -----------------------------------------
def test_mcp_entry_is_the_documented_form():
    mcp = json.loads((PLUGIN / ".mcp.json").read_text(encoding="utf-8"))
    assert mcp == {"mcpServers": {"thuztra-checks": {"command": "uv", "args": DOC_ARGS}}}
    assert "mcpServers" not in MANIFEST  # one place only: .mcp.json, as the checklist shows


def test_readme_says_what_runs_in_words():
    """The directory's policy check refuses commands in plugin text, so the
    plugin README states what the command does (test_mcp_entry_is_the_documented_form
    pins the command itself) and the root README names uv."""
    readme = (PLUGIN / "README.md").read_text(encoding="utf-8")
    runs = readme.split("## What it runs", 1)[1].split("\n## ", 1)[0]
    for fact in ("pins every package by version and SHA-256 hash", "only prebuilt wheels",
                 "never fetches a Python", "refuses\n  to start",
                 "release workflow built and published"):
        assert fact in runs, fact


# A3, A5, A8: nothing else in the plugin folder ---------------------------
def test_plugin_license_is_the_repo_license():
    assert (PLUGIN / "LICENSE").read_bytes() == (ROOT / "LICENSE").read_bytes()


def test_plugin_folder_holds_only_the_listed_files():
    found = set()
    for p in PLUGIN.rglob("*"):
        assert not p.is_symlink(), p
        if p.is_file():
            found.add(p.relative_to(PLUGIN).as_posix())
    assert found == PLUGIN_FILES


def test_server_shim_imports_only_os_and_sys_first():
    text = (PLUGIN / "server.py").read_text(encoding="utf-8")
    assert "# /// script" not in text
    top = [ln for ln in text.splitlines() if re.match(r"(import|from) ", ln)]
    assert top == ["import os", "import sys"]
    main = text[text.index("def main():"):]
    assert main.index("check_environment()") < main.index("from thuztra.mcp_server import")
    assert 'os.environ.get("CLAUDE_PROJECT_DIR")' in main


# M4: the shim refuses code that is not the locked code --------------------
def test_shim_flags_a_pythonpath_folder(tmp_path):
    shim = _shim()
    env = tmp_path / "env"
    base = tmp_path / "base"
    here = tmp_path / "plugin"
    for d in (env, base, here):
        d.mkdir()
    ok = [str(here), str(base / "lib"), str(env / "lib" / "site-packages")]
    assert shim["path_problem"](ok, [env, base], here) is None
    evil = str(tmp_path / "evil")
    assert shim["path_problem"]([str(here), evil, *ok[1:]], [env, base], here) == evil


def test_shim_flags_versions_that_differ_from_the_lock():
    shim = _shim()
    locked = shim["_locked"](str(LOCK_PATH))
    assert locked["thuztra"] == {PIN["thuztra"]}
    good = {"thuztra": PIN["thuztra"], "numpy": sorted(locked["numpy"])[0]}
    assert shim["version_problems"](good, locked) == []
    assert shim["version_problems"]({**good, "thuztra": "0.2.0"}, locked) == [
        f"thuztra 0.2.0 is installed, uv.lock pins {PIN['thuztra']}"]
    assert shim["version_problems"]({**good, "six": "1.17.0"}, locked) == [
        "six 1.17.0 is not in uv.lock"]
    assert shim["version_problems"]({"numpy": good["numpy"]}, locked) == [
        "thuztra is not installed"]
    assert shim["canonical"]("Typing_Extensions") == "typing-extensions"


# A4, A6, A11: the pins agree ----------------------------------------------
def test_launcher_project_shape():
    data = _launcher()
    assert set(data) == {"project"}  # no [build-system], no [tool]
    proj = data["project"]
    assert set(proj) == {"name", "version", "requires-python", "dependencies"}  # no dynamic
    assert proj["requires-python"] == ">=3.12"
    assert proj["dependencies"] == [f"thuztra[mcp]=={PIN['thuztra']}"]
    assert proj["version"] == PIN["thuztra"]


def test_pins_agree_and_never_run_ahead():
    assert plugin_lock.lock_versions(LOCK, "thuztra") == [PIN["thuztra"]]
    assert LOCK["requires-python"] == _launcher()["project"]["requires-python"]
    assert plugin_lock.vtuple(PIN["thuztra"]) <= plugin_lock.vtuple(thuztra.__version__)
    entry = MARKET["plugins"][0]
    assert entry["source"] == "./plugins/thuztra-checks"
    assert entry["version"] == MANIFEST["version"]
    assert plugin_lock.vtuple(MANIFEST["version"]) >= plugin_lock.vtuple(PIN["thuztra"])


# H2, H3, M3: the lock is the one pin.json records ---------------------------
def test_lock_agrees_with_pin_record():
    assert plugin_lock.static_problems(PIN, LOCK) == []
    assert PIN["release"]["tag"] == f"v{PIN['thuztra']}"
    assert re.fullmatch(r"[0-9a-f]{40}", PIN["release"]["commit"])
    assert set(PIN["files"]) == {f"thuztra-{PIN['thuztra']}-py3-none-any.whl",
                                 f"thuztra-{PIN['thuztra']}.tar.gz"}


def test_static_check_is_red_on_a_swapped_thuztra_file():
    bad = json.loads(json.dumps(LOCK))
    pkg = next(p for p in bad["package"] if p["name"] == "thuztra")
    pkg["wheels"][0]["hash"] = "sha256:" + "0" * 64
    assert any("another sha256" in p for p in plugin_lock.static_problems(PIN, bad))


def test_static_check_is_red_on_a_short_cooldown():
    pin = dict(PIN, locked_at=PIN["exclude_newer"])
    assert "the cutoff is less than 7 days before the lock date" in plugin_lock.static_problems(pin, LOCK)


# Round 2 (b): `check` re-runs bump's provenance and the cooldown -------------
# Half a day after the committed lock was made, so a bump never meets a stale fixed date.
NOW = dt.datetime.fromisoformat(PIN["locked_at"].replace("Z", "+00:00")) + dt.timedelta(hours=12)
TRUTH = {k: PIN[k] for k in plugin_lock.PROVENANCE_KEYS}  # what GitHub says for the pinned release
VER = PIN["thuztra"]  # the pinned version, so a release bump does not break these fakes


def _github(run_id=PIN["release"]["publish_run"], **run_kw):
    """A fake `gh api` for the pinned release and its publish run."""
    run = {"id": run_id, "head_sha": PIN["release"]["commit"], "event": "release",
           "conclusion": "success", "path": ".github/workflows/publish.yml",
           "head_branch": PIN["release"]["tag"], "updated_at": PIN["exclude_newer_thuztra"],
           "repository": {"full_name": plugin_lock.REPO},
           "head_repository": {"full_name": plugin_lock.REPO}, **run_kw}
    answers = {
        f"repos/{plugin_lock.REPO}/releases/tags/v{VER}": {"draft": False, "prerelease": False},
        f"repos/{plugin_lock.REPO}/commits/v{VER}": {"sha": PIN["release"]["commit"]},
        f"repos/{plugin_lock.REPO}/actions/runs/{PIN['release']['publish_run']}": run,
    }

    def gh(path):
        if path not in answers:
            raise plugin_lock.ProvenanceError(f"404 {path}")
        return answers[path]
    return gh


def _dists(run_id):
    return dict(PIN["files"])


def test_release_record_derives_exactly_the_provenance_fields():
    rec = plugin_lock.release_record(VER, PIN["release"]["publish_run"], _github(), _dists)
    assert rec == TRUTH


@pytest.mark.parametrize("run_kw", [
    {"conclusion": "failure"}, {"event": "push"}, {"head_sha": "0" * 40},
    {"head_branch": "main"}, {"path": ".github/workflows/other.yml"},
    {"head_repository": {"full_name": "someone/thuztra-checks"}},
])
def test_release_record_refuses_a_run_that_is_not_our_release_publish(run_kw):
    with pytest.raises(plugin_lock.ProvenanceError):
        plugin_lock.release_record(VER, PIN["release"]["publish_run"], _github(**run_kw), _dists)


def test_check_is_red_on_the_verifier_provenance_tamper():
    # verify-16/tamper.py provenance: the release record is replaced, the lock is untouched.
    pin = dict(PIN, release={"tag": "v0.3.0", "commit": "0" * 40, "publish_run": 1})
    derive = lambda v, r: plugin_lock.release_record(v, r, _github(), _dists)  # noqa: E731
    problems = plugin_lock.provenance_problems(pin, None, derive)
    assert problems and "cannot be re-derived" in problems[0]
    assert plugin_lock.provenance_problems(PIN, None, derive) == []


def test_provenance_is_skipped_only_when_unchanged_from_the_base():
    def derive(v, r):
        raise AssertionError("re-derived")
    assert plugin_lock.provenance_problems(PIN, dict(PIN), derive) == []
    changed = dict(PIN, files={**PIN["files"], f"thuztra-{VER}.tar.gz": "0" * 64})
    with pytest.raises(AssertionError):  # a changed record is always re-derived
        plugin_lock.provenance_problems(changed, dict(PIN), derive)
    # A base change to an unrelated field (a relock) does not skip re-checking a changed record.
    with pytest.raises(AssertionError):
        plugin_lock.provenance_problems(changed, dict(PIN, locked_at="2026-12-01T00:00:00Z"), derive)


def test_cooldown_is_measured_against_the_clock():
    assert plugin_lock.cooldown_problems(PIN, NOW) == []
    # verify-16/cooldown.sh: a consistent bump PR, cutoff = now, locked_at 8 days ahead.
    now = NOW
    pin = dict(PIN, exclude_newer=plugin_lock.iso(now),
               locked_at=plugin_lock.iso(now + dt.timedelta(days=8)))
    assert plugin_lock.static_problems(pin, _lock_for(pin)) == []  # the old check passed this
    problems = plugin_lock.cooldown_problems(pin, now)
    assert any("in the future" in p for p in problems)
    assert any("less than 7 days ago" in p for p in problems)
    # locked_at honest, cutoff 6 days old: still red.
    six = dict(PIN, exclude_newer=plugin_lock.iso(now - dt.timedelta(days=6)), locked_at=plugin_lock.iso(now))
    assert any("less than 7 days ago" in p for p in plugin_lock.cooldown_problems(six, now))


def _lock_for(pin):
    """The lock a matching PR would commit: its cutoffs and thuztra files agree with ``pin``."""
    lock = json.loads(json.dumps(LOCK))
    lock["options"]["exclude-newer"] = pin["exclude_newer"]
    lock["options"]["exclude-newer-package"]["thuztra"] = pin["exclude_newer_thuztra"]
    pkg = next(p for p in lock["package"] if p["name"] == "thuztra")
    pkg["version"] = pin["thuztra"]
    base = "https://files.pythonhosted.org/packages/00/00/"
    sd = next(n for n in pin["files"] if n.endswith(".tar.gz"))
    pkg["sdist"] = {"url": base + sd, "hash": "sha256:" + pin["files"][sd]}
    pkg["wheels"] = [{"url": base + n, "hash": "sha256:" + h}
                     for n, h in pin["files"].items() if n.endswith(".whl")]
    return lock


# Every pin.json field, with a hostile value a PR could commit together with a
# matching lock and a matching PyPI (a PyPI takeover). Class check: each one
# must turn `check` red. A new pin.json field must be added here and to
# plugin_lock.PIN_FIELDS with the check that re-derives it.
HOSTILE = {
    "uv": "0.11.0",
    "thuztra": "0.3.1",
    "files": {**PIN["files"], f"thuztra-{VER}-py3-none-any.whl": "e" * 64},
    "release": {"tag": "v0.3.0", "commit": "0" * 40, "publish_run": 1},
    "exclude_newer_thuztra": plugin_lock.iso(NOW - dt.timedelta(days=1)),
    "exclude_newer": plugin_lock.iso(NOW - dt.timedelta(days=1)),
    "locked_at": plugin_lock.iso(NOW + dt.timedelta(days=8)),
}


def test_every_pin_field_has_a_checker_and_a_hostile_case():
    assert set(PIN) == set(plugin_lock.PIN_FIELDS) == set(HOSTILE), (
        "a pin.json field changed: add it to plugin_lock.PIN_FIELDS with the check that "
        "re-derives it, and to HOSTILE here")


def _check_with(monkeypatch, pin):
    """cmd_check on ``pin`` with a matching lock and PyPI; GitHub tells the truth."""
    monkeypatch.setattr(plugin_lock, "load_pin", lambda: pin)
    monkeypatch.setattr(plugin_lock, "load_lock", lambda path: _lock_for(pin))
    monkeypatch.setattr(plugin_lock, "make_lock", lambda *a: LOCK_PATH.read_bytes())
    monkeypatch.setattr(plugin_lock, "pypi_files", lambda name, version: dict(pin["files"]))
    monkeypatch.setattr(plugin_lock, "release_record", lambda v, r: dict(TRUTH))

    def check_uv(want):  # CI installs exactly PIN["uv"]
        if want != PIN["uv"]:
            raise SystemExit(f"uv {want} wanted, {PIN['uv']} found")
    monkeypatch.setattr(plugin_lock, "check_uv", check_uv)
    try:
        return plugin_lock.cmd_check(NOW, None)
    except SystemExit as e:
        return e.code or 1


def test_check_harness_is_green_on_the_committed_pin(monkeypatch):
    assert _check_with(monkeypatch, dict(PIN)) == 0


@pytest.mark.parametrize("field", sorted(HOSTILE))
def test_check_is_red_on_every_hostile_pin_field(monkeypatch, field):
    assert _check_with(monkeypatch, dict(PIN, **{field: HOSTILE[field]})) != 0


def test_lock_diff_names_a_tampered_edge():
    bad = json.loads(json.dumps(LOCK))
    pkg = next(p for p in bad["package"] if p["name"] == "annotated-types")
    pkg["dependencies"] = [{"name": "six"}]
    assert any(line.startswith("~ annotated-types") for line in plugin_lock.lock_diff(LOCK, bad))


# A1, A2, A3: sources and hashes --------------------------------------------
def test_lock_sources_are_pypi_only():
    for pkg in LOCK["package"]:
        if pkg["name"] == "thuztra-checks-plugin":
            assert pkg["source"] == {"virtual": "."}
            continue
        assert pkg["source"] == {"registry": plugin_lock.INDEX}, pkg["name"]
        files = [f for f in [pkg.get("sdist"), *pkg.get("wheels", [])] if f]
        assert files, pkg["name"]
        for f in files:
            assert f["url"].startswith(plugin_lock.FILES_HOST), f["url"]
            assert re.fullmatch(r"sha256:[0-9a-f]{64}", f["hash"]), f
    assert "manifest" not in LOCK


# A7: a wheel for every supported platform and Python ------------------------
PLATFORMS = {
    "linux-x86_64": lambda t: "manylinux" in t and "x86_64" in t,
    "linux-aarch64": lambda t: "manylinux" in t and "aarch64" in t,
    "musl-x86_64": lambda t: "musllinux" in t and "x86_64" in t,
    "windows-amd64": lambda t: t == "win_amd64",
    "windows-arm64": lambda t: t == "win_arm64",
    "macos-arm64": lambda t: "macosx" in t and ("arm64" in t or "universal2" in t),
    # Intel Macs are not supported (Ted, 2026-12-12): cryptography has no wheel.
}
PYTHONS = [(3, 12), (3, 13), (3, 14)]


def _fits(py_tag, abi_tag, minor):
    if py_tag in ("py3", "py2.py3"):
        return True
    for tag in py_tag.split("."):
        m = re.fullmatch(r"cp3(\d+)", tag)
        if not m:
            continue
        if int(m.group(1)) == minor and not abi_tag.endswith("t"):
            return True
        if abi_tag == "abi3" and int(m.group(1)) <= minor:
            return True
    return False


def test_lock_has_wheels_for_every_supported_platform_and_python():
    windows_only = {d["name"] for p in LOCK["package"] for d in p.get("dependencies", [])
                    if "win32" in d.get("marker", "")}
    wheels = {}
    for pkg in LOCK["package"]:
        for w in pkg.get("wheels", []):
            name = w["url"].rsplit("/", 1)[1][:-4]
            py, abi, plat = name.split("-")[-3:]
            wheels.setdefault(pkg["name"], []).append((py, abi, plat))
    missing = []
    for name, tags in wheels.items():
        if all(plat == "any" for _, _, plat in tags):
            continue
        for label, ok in PLATFORMS.items():
            if name in windows_only and not label.startswith("windows"):
                continue
            for major, minor in PYTHONS:
                if not any(any(ok(p) for p in plat.split(".")) and _fits(py, abi, minor)
                           for py, abi, plat in tags):
                    missing.append(f"{name} {label} {major}.{minor}")
    assert missing == []


def test_lock_stays_under_the_directory_file_limit():
    assert LOCK_PATH.stat().st_size < 256 * 1024


# A14, A15: the plugin's skill runs nothing unpinned ------------------------
def _front(path):
    text = path.read_text(encoding="utf-8")
    m = re.match(r"^---\n(.*?)\n---\n", text, re.DOTALL)
    assert m, path
    return dict(re.findall(r"^(\w+): (.+)$", m.group(1), re.MULTILINE)), text


def test_plugin_skill_matches_root_skill_and_runs_nothing_unpinned():
    front, text = _front(PLUGIN / "skills" / "thuztra-checks" / "SKILL.md")
    root_front, _ = _front(ROOT / "skills" / "thuztra-checks" / "SKILL.md")
    assert front == root_front
    assert "!`" not in text
    assert not re.search(r"\b(uvx|pipx|npx|pip install|thuztra-checks (check|demo|doctor))\b", text)
    for phrase in ("self-reported and not verified", "No check can promise"):
        assert phrase in text


# Listing fields --------------------------------------------------------------
def test_icon_is_the_app_tile():
    data = (PLUGIN / "icon.png").read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR"
    width, height = struct.unpack(">II", data[16:24])
    assert width == height and 512 <= width <= 2048
    assert len(data) < 2 * 1024 * 1024
    assert hashlib.sha256(data).hexdigest() == ICON_SHA256
    assert MANIFEST["icon"] == "./icon.png"


def test_network_hosts_declared():
    assert MANIFEST["network"] == {"hosts": ["files.pythonhosted.org"]}


def test_privacy_policy_and_requirements_in_readme():
    readme = (PLUGIN / "README.md").read_text(encoding="utf-8")
    words = len(re.sub(r"```.*?```", "", readme, flags=re.DOTALL).split())
    assert words >= 40
    policy = readme.split("## Privacy Policy", 1)[1].split("\n## ", 1)[0]
    for part in ("Data collection", "Use", "Storage", "Third-party sharing", "Retention", "Contact"):
        assert f"**{part}.**" in policy, part
    # The link lives in plugin.json's link field: the policy check refuses
    # web addresses in plugin text.
    assert "Thuztra privacy policy" in policy
    assert MANIFEST["privacyPolicyUrl"] == "https://thuztra.com/privacy"
    for fact in ("Python Package Index's file host", "User-Agent", "after each plugin\nupdate"):
        assert fact in policy, fact
    for fact in ("version 0.6.12 or newer", "Python 3.12 or newer", "Intel Macs are not supported",
                 "longer MCP start-up time\nlimit"):
        assert fact in readme, fact
    root = (ROOT / "README.md").read_text(encoding="utf-8")
    for fact in ("uv 0.6.12 or newer", "MCP_TIMEOUT=120000"):
        assert fact in root, fact
    assert readme.count('\n- "') >= 3  # three example prompts


def test_lock_has_no_opentelemetry_sdk():
    names = {p["name"] for p in LOCK["package"]}
    assert "opentelemetry-api" in names
    assert not any(n.startswith("opentelemetry-sdk") or "exporter" in n for n in names)


# H3: a bump trusts only this repo's release --------------------------------
OURS = {"thuztra-0.4.0-py3-none-any.whl": "a" * 64, "thuztra-0.4.0.tar.gz": "b" * 64}


def test_bump_refuses_an_extra_or_changed_file():
    assert plugin_lock.compare_files(OURS, dict(OURS), "PyPI") == []
    extra = {**OURS, "thuztra-0.4.0-cp312-cp312-manylinux_2_17_x86_64.whl": "c" * 64}
    assert plugin_lock.compare_files(OURS, extra, "PyPI") == [
        "PyPI has thuztra-0.4.0-cp312-cp312-manylinux_2_17_x86_64.whl, which our release did not build"]
    changed = {**OURS, "thuztra-0.4.0.tar.gz": "d" * 64}
    assert plugin_lock.compare_files(OURS, changed, "PyPI") == [
        "PyPI has another sha256 for thuztra-0.4.0.tar.gz"]


def _run(**kw):
    return {"id": 1, "head_sha": "s" * 40, "event": "release", "conclusion": "success",
            "path": ".github/workflows/publish.yml", "updated_at": "2026-12-01T00:00:00Z", **kw}


def test_bump_needs_a_successful_publish_run_of_this_release():
    sha = "s" * 40
    assert plugin_lock.pick_publish_run([_run()], sha)["id"] == 1
    for bad in (_run(conclusion="failure"), _run(event="push"), _run(head_sha="t" * 40),
                _run(path=".github/workflows/other.yml")):
        assert plugin_lock.pick_publish_run([bad], sha) is None


def test_daily_suggests_only_our_published_releases():
    sha = "s" * 40
    now = dt.datetime(2026, 12, 20, tzinfo=dt.timezone.utc)
    latest = {"tag_name": "v9.0.0", "published_at": "2026-12-10T00:00:00Z"}
    assert "bump 9.0.0" in plugin_lock.release_lag_problems(PIN, latest, [_run()], sha, now)[0]
    # No successful publish run of this repo: never a bump suggestion.
    assert plugin_lock.release_lag_problems(PIN, latest, [_run(conclusion="failure")], sha, now) == []
    # Inside the 72-hour grace: not red.
    fresh = dict(latest, published_at="2026-12-19T00:00:00Z")
    assert plugin_lock.release_lag_problems(PIN, fresh, [_run()], sha, now) == []
    # Not newer than the pin: nothing.
    old = dict(latest, tag_name=f"v{PIN['thuztra']}")
    assert plugin_lock.release_lag_problems(PIN, old, [_run()], sha, now) == []


# M2: the vulnerability check fails closed -----------------------------------
def test_osv_check_flags_a_vulnerable_lock_and_a_broken_api():
    def fetch_with(vulnerable):
        def fetch(url, data):
            out = []
            for q in data["queries"]:
                key = (q["package"]["name"], q["version"])
                hit = key == plugin_lock.OSV_CONTROL or key == vulnerable
                out.append({"vulns": [{"id": "GHSA-test"}]} if hit else {})
            return {"results": out}
        return fetch
    assert plugin_lock.osv_problems(LOCK, fetch_with(None)) == []
    probs = plugin_lock.osv_problems(LOCK, fetch_with(("numpy", plugin_lock.lock_versions(LOCK, "numpy")[0])))
    assert len(probs) == 1 and "GHSA-test" in probs[0]
    assert "did not run" in plugin_lock.osv_problems(LOCK, lambda u, d: {"results": []})[0]


# Version rule: every plugin change reaches installed users ------------------
def test_next_plugin_version():
    assert plugin_lock.next_plugin_version("0.3.0", "0.3.0") == "0.3.1"
    assert plugin_lock.next_plugin_version("0.3.1", "0.4.0") == "0.4.0"
    assert plugin_lock.next_plugin_version("0.4.2", "0.4.0") == "0.4.3"
    with pytest.raises(SystemExit):
        plugin_lock.vtuple("0.4.0rc1")


# M5, M8: the plugin workflow ---------------------------------------------------
def test_plugin_workflow_is_read_only_and_pins_uv():
    text = (WORKFLOWS / "plugin.yml").read_text(encoding="utf-8")
    code = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))
    assert "id-token" not in code and "write" not in code
    assert re.search(r"^permissions:\n  contents: read\n  actions: read\n", text, re.MULTILINE)
    for job in ("plugin-lock:", "plugin-run:", "plugin-daily:"):
        assert f"\n  {job}\n" in text, job
    assert f'version: "{PIN["uv"]}"' in text  # the lock is checked with the uv that made it
    assert f'uv: "{PIN["uv"]}"' in text and 'uv: "0.6.12"' in text  # and the README's floor runs
    assert 'python3 scripts/plugin_lock.py check --base "$BASE"' in text
    lock_job = text.split("\n  plugin-lock:\n", 1)[1].split("\n  plugin-run:\n", 1)[0]
    assert "GH_TOKEN: ${{ github.token }}" in lock_job  # check re-derives the release record
    assert "python3 scripts/plugin_lock.py daily" in text
    assert "python3 scripts/plugin_lock.py version-raised" in text


def test_publish_workflow_triggers_unchanged():
    text = (WORKFLOWS / "publish.yml").read_text(encoding="utf-8")
    on = text.split("\non:\n", 1)[1].split("\n\n", 1)[0]
    assert re.findall(r"^  (\w+):", on, re.MULTILINE) == ["push", "pull_request", "release"]


# Round 1 finding: `macos-14` was no longer served ("The configuration
# 'macos-14-arm64-us-default' is not supported"), so the job was cancelled.
# Class check: every runner label in every workflow is one GitHub keeps
# serving as images move on.
RUNNERS = {"ubuntu-latest", "macos-latest", "windows-latest"}


def runner_labels(text):
    return set(re.findall(r"runs-on: ([\w.-]+)", text)) | set(re.findall(r"\bos: ([\w.-]+)", text))


@pytest.mark.parametrize("wf", sorted(WORKFLOWS.glob("*.yml")), ids=lambda p: p.name)
def test_workflows_use_only_served_runner_labels(wf):
    labels = runner_labels(wf.read_text(encoding="utf-8")) - {"${{"}
    assert labels <= RUNNERS, labels - RUNNERS


def test_runner_label_check_catches_the_round_1_label():
    assert runner_labels("        - { os: macos-14, uv: x }\n") - RUNNERS == {"macos-14"}


# Round 1 finding: test(3.10) failed with "No module named 'tomllib'" because
# this file imported it at the top. Class check: no test module imports a
# stdlib module that Python 3.10 (the package's floor) lacks, except through
# pytest.importorskip.
NEWER_THAN_310 = {"tomllib"}


def top_level_new_imports(source):
    import ast
    hits = []
    for node in ast.parse(source).body:
        names = []
        if isinstance(node, ast.Import):
            names = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [node.module.split(".")[0]]
        hits += [n for n in names if n in NEWER_THAN_310]
    return hits


@pytest.mark.parametrize("path", sorted((ROOT / "tests").glob("*.py")), ids=lambda p: p.name)
def test_tests_import_nothing_python_310_lacks(path):
    assert top_level_new_imports(path.read_text(encoding="utf-8")) == []


def test_new_import_check_catches_the_round_1_import():
    assert top_level_new_imports("import sys\nimport tomllib\n") == ["tomllib"]
