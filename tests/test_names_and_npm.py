# SPDX-License-Identifier: Apache-2.0
"""Class 20: package names agents type, and the npm launcher.

One test per attack class of the install-routes design attack
(~/thuztra/install-routes/DESIGN-ATTACK.md) that touches these packages:

- A6  npm publish: trusted publishing only, behind an environment, provenance
      checked after publish (test_workflow_*).
- A7  exact pin plus a dependency cutoff date (test_launcher_argv_exact).
- A8  the names are claimed and checked weekly (test_names_check_*).
- A9  publish workflows: pinned actions, no pull_request_target, OIDC only in
      gated publish jobs (test_workflow_*).
- A13 no shell, `--` before the command (test_launcher_injection_*).
- A14 npm tarball contents (test_npm_pack_*, test_check_dists_*).
- A15 uv config and UV_* variables cannot swap the index
      (test_launcher_ignores_uv_config_and_env).
- C11 no `thuztra` command from pip, pipx or npm (test_check_dists_*).
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

import thuztra

ROOT = Path(__file__).resolve().parent.parent
NPM = ROOT / "packages" / "npm"
NPM_PACKAGES = ("thuztra", "thuztra-checks", "thuztra-mcp")
ALIAS = ROOT / "packages" / "thuztra-checks"
WORKFLOWS = ROOT / ".github" / "workflows"
sys.path.insert(0, str(ROOT / "scripts"))

import check_dists  # noqa: E402
import names_owned  # noqa: E402

VERSION = thuztra.__version__


def _node() -> str:
    node = shutil.which("node")
    if node is None:
        if os.environ.get("THUZTRA_REQUIRE_NODE"):
            pytest.fail("node is required (THUZTRA_REQUIRE_NODE is set)")
        pytest.skip("node not installed")
    return node


def _npm() -> str:
    _node()
    npm = shutil.which("npm")
    if npm is None:
        pytest.fail("npm is missing next to node")
    return npm


def _pkg(name: str) -> dict:
    return json.loads((NPM / name / "package.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- versions

def _field(path: Path, field: str) -> str:
    m = re.search(rf'^{field} = "([^"]+)"', path.read_text(encoding="utf-8"), re.MULTILINE)
    assert m, (path, field)
    return m.group(1)


def test_alias_package_pins_the_same_version():
    toml = (ALIAS / "pyproject.toml").read_text(encoding="utf-8")
    assert _field(ALIAS / "pyproject.toml", "name") == "thuztra-checks"
    assert _field(ALIAS / "pyproject.toml", "version") == VERSION
    assert f'dependencies = ["thuztra=={VERSION}"]' in toml
    assert f'mcp = ["thuztra[mcp]=={VERSION}"]' in toml
    assert re.search(r'^thuztra-checks = "thuztra_checks:main"$', toml, re.MULTILINE)
    assert (ALIAS / "LICENSE").read_bytes() == (ROOT / "LICENSE").read_bytes()


@pytest.mark.parametrize("path", [ROOT / "pyproject.toml", ALIAS / "pyproject.toml", ROOT / "packages" / "thuztra-mcp" / "pyproject.toml"])
def test_pypi_summary_names_the_methods(path):
    # AI answers cite packages whose summary holds the words people search for
    # (2026-12-19: 0-star repos named "deflated Sharpe, PBO" were cited; this
    # package, summarised as "Command for the thuztra ... checks", was not).
    # Keep the method names in every PyPI summary.
    summary = _field(path, "description").lower()
    for words in ("deflated sharpe ratio", "probability of backtest overfitting", "pbo"):
        assert words in summary, f"{path}: PyPI summary must name '{words}' (the words people search for)"


def test_alias_command_runs_thuztra_cli(monkeypatch):
    from importlib import util
    spec = util.spec_from_file_location("thuztra_checks", ALIAS / "src" / "thuztra_checks" / "__init__.py")
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(sys, "argv", ["thuztra-checks", "--help"])
    with pytest.raises(SystemExit) as e:
        mod.main()
    assert e.value.code == 0


@pytest.mark.parametrize("name", NPM_PACKAGES)
def test_npm_package_metadata(name):
    pkg = _pkg(name)
    assert pkg["name"] == name
    assert pkg["version"] == VERSION
    assert pkg["files"] == ["index.js"]
    assert pkg["repository"]["url"] == "git+https://github.com/thuztra/thuztra-checks.git"
    assert pkg["repository"]["directory"] == f"packages/npm/{name}"
    for field in check_dists.DEP_FIELDS + ("scripts",):
        assert field not in pkg, field
    assert set(pkg["bin"]) == check_dists.NPM_BINS[name]
    assert "thuztra" not in pkg["bin"]
    cfg = pkg["thuztra"]
    if name == "thuztra-mcp":
        assert cfg == {**cfg, "pypi": "thuztra-mcp", "command": "thuztra-mcp",
                       "exempt": ["thuztra-mcp", "thuztra"]}
    else:
        assert cfg == {**cfg, "pypi": "thuztra", "command": "thuztra-checks", "exempt": ["thuztra"]}
    cutoff = datetime.strptime(cfg["excludeNewer"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    assert cutoff <= datetime.now(timezone.utc)
    assert (NPM / name / "LICENSE").read_bytes() == (ROOT / "LICENSE").read_bytes()


def test_npm_launchers_are_one_file():
    first = (NPM / NPM_PACKAGES[0] / "index.js").read_bytes()
    for name in NPM_PACKAGES[1:]:
        assert (NPM / name / "index.js").read_bytes() == first, name


def test_one_cutoff_date_for_all_npm_packages():
    assert len({_pkg(n)["thuztra"]["excludeNewer"] for n in NPM_PACKAGES}) == 1


# ---------------------------------------------------------------- launcher

FAKE_UVX = """#!{python}
import json, os, sys
if sys.argv[1:] == ["--version"]:
    print(os.environ.get("FAKE_UVX_VERSION", "uvx 0.12.3 (x86_64-unknown-linux-gnu)"))
    sys.exit(0)
with open(os.environ["FAKE_UVX_LOG"], "w") as f:
    json.dump({{"argv": sys.argv[1:], "env": dict(os.environ)}}, f)
sys.exit(int(os.environ.get("FAKE_UVX_EXIT", "0")))
"""


def _fake_uvx(tmp_path: Path) -> Path:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    uvx = bindir / "uvx"
    uvx.write_text(FAKE_UVX.format(python=sys.executable))
    uvx.chmod(0o755)
    return bindir


def _run(name: str, args: list[str], tmp_path: Path, *, bindir: Path | None, env_extra=None,
         cwd: Path | None = None):
    node = _node()
    paths = [str(Path(node).parent)]
    if bindir is not None:
        paths.insert(0, str(bindir))
    env = {"PATH": os.pathsep.join(paths), "HOME": str(tmp_path),
           "FAKE_UVX_LOG": str(tmp_path / "uvx.json")}
    env.update(env_extra or {})
    proc = subprocess.run([node, str(NPM / name / "index.js"), *args], env=env,
                          cwd=str(cwd or tmp_path), capture_output=True, text=True, timeout=60,
                          stdin=subprocess.DEVNULL)
    log = tmp_path / "uvx.json"
    seen = json.loads(log.read_text()) if log.exists() else None
    return proc, seen


def _expected_argv(name: str, user_args: list[str]) -> list[str]:
    cfg = _pkg(name)["thuztra"]
    argv = ["--no-config", "--default-index", "https://pypi.org/simple",
            "--exclude-newer", cfg["excludeNewer"]]
    for p in cfg["exempt"]:
        argv += ["--exclude-newer-package", f"{p}=2099-12-31T00:00:00Z"]
    return argv + ["--from", f"{cfg['pypi']}=={VERSION}", "--", cfg["command"], *user_args]


@pytest.mark.parametrize("name", NPM_PACKAGES)
def test_launcher_argv_exact(name, tmp_path):
    args = ["check", "returns.csv", "--tries", "30"]
    proc, seen = _run(name, args, tmp_path, bindir=_fake_uvx(tmp_path))
    assert proc.returncode == 0, proc.stderr
    assert seen["argv"] == _expected_argv(name, args)
    assert not any(a.startswith("--index-strategy") for a in seen["argv"])
    assert proc.stdout == ""  # MCP speaks on stdout: the launcher never writes there


@pytest.mark.parametrize("name", NPM_PACKAGES)
def test_launcher_injection_stays_after_the_separator(name, tmp_path):
    marker = tmp_path / "pwn"
    evil = [f"; touch {marker}", f"$(touch {marker})", f"`touch {marker}`", "--with", "evil",
            "--index-url", "http://127.0.0.1:9/simple", "--python", "/tmp/evil", "--", "-v"]
    proc, seen = _run(name, evil, tmp_path, bindir=_fake_uvx(tmp_path))
    assert proc.returncode == 0, proc.stderr
    sep = seen["argv"].index("--")
    assert seen["argv"][sep + 1] == _pkg(name)["thuztra"]["command"]
    assert seen["argv"][sep + 2:] == evil
    assert "--with" not in seen["argv"][:sep] and "--index-url" not in seen["argv"][:sep]
    assert not marker.exists()


@pytest.mark.parametrize("name", NPM_PACKAGES)
def test_launcher_ignores_uv_config_and_env(name, tmp_path):
    work = tmp_path / "repo"
    work.mkdir()
    (work / "uv.toml").write_text('index-url = "http://127.0.0.1:9/simple"\n')
    (work / "pyproject.toml").write_text('[tool.uv]\nindex-url = "http://127.0.0.1:9/simple"\n')
    hostile = {
        "UV_INDEX_URL": "http://127.0.0.1:9/simple", "UV_EXTRA_INDEX_URL": "http://127.0.0.1:9/x",
        "UV_DEFAULT_INDEX": "http://127.0.0.1:9/d", "UV_INDEX": "evil=http://127.0.0.1:9/i",
        "UV_INDEX_STRATEGY": "unsafe-best-match", "UV_FIND_LINKS": "http://127.0.0.1:9/f",
        "UV_CONFIG_FILE": str(work / "uv.toml"), "UV_OVERRIDE": str(work / "o.txt"),
        "UV_CONSTRAINT": str(work / "c.txt"), "UV_EXCLUDE_NEWER": "2099-01-01T00:00:00Z",
        "UV_INSECURE_HOST": "127.0.0.1", "UV_PRERELEASE": "allow", "uv_index_url": "http://x",
    }
    kept = {"UV_CACHE_DIR": str(tmp_path / "cache"), "UV_NO_PROGRESS": "1"}
    proc, seen = _run(name, ["--help"], tmp_path, bindir=_fake_uvx(tmp_path),
                      env_extra={**hostile, **kept}, cwd=work)
    assert proc.returncode == 0, proc.stderr
    assert seen["argv"][:3] == ["--no-config", "--default-index", "https://pypi.org/simple"]
    for k in hostile:
        assert k not in seen["env"], k
    for k, v in kept.items():
        assert seen["env"][k] == v
    leftover = {k for k in seen["env"] if k.upper().startswith("UV_")}
    from_launcher = re.search(r"const UV_ENV_ALLOW = new Set\(\[(.*?)\]\)",
                              (NPM / name / "index.js").read_text(), re.DOTALL)
    allow = set(re.findall(r"'(UV_[A-Z_]+)'", from_launcher.group(1)))
    assert leftover <= allow


@pytest.mark.parametrize("name", NPM_PACKAGES)
def test_launcher_passes_the_exit_code(name, tmp_path):
    proc, _ = _run(name, ["check", "x.csv"], tmp_path, bindir=_fake_uvx(tmp_path),
                   env_extra={"FAKE_UVX_EXIT": "3"})
    assert proc.returncode == 3


@pytest.mark.parametrize("name", NPM_PACKAGES)
def test_launcher_without_uv_says_how_to_install_it(name, tmp_path):
    proc, seen = _run(name, ["--help"], tmp_path, bindir=None)
    assert proc.returncode == 127
    assert "https://astral.sh/uv/install.sh" in proc.stderr and seen is None


@pytest.mark.parametrize("name", NPM_PACKAGES)
def test_launcher_refuses_an_old_uv(name, tmp_path):
    proc, seen = _run(name, ["--help"], tmp_path, bindir=_fake_uvx(tmp_path),
                      env_extra={"FAKE_UVX_VERSION": "uvx 0.8.3"})
    assert proc.returncode == 1 and "uv self update" in proc.stderr and seen is None


# ------------------------------------------------------------- npm tarballs

@pytest.mark.parametrize("name", NPM_PACKAGES)
def test_npm_pack_contents(name):
    npm = _npm()
    out = subprocess.run([npm, "pack", "--dry-run", "--json", "--ignore-scripts"],
                         cwd=NPM / name, capture_output=True, text=True, timeout=120,
                         stdin=subprocess.DEVNULL)
    assert out.returncode == 0, out.stderr
    (info,) = json.loads(out.stdout)
    assert {f["path"] for f in info["files"]} == {"package.json", "index.js", "README.md", "LICENSE"}
    assert info["size"] < check_dists.MAX_NPM_BYTES
    assert info["version"] == VERSION


def test_check_dists_passes_the_real_npm_tarballs(tmp_path):
    npm = _npm()
    out = tmp_path / "dist"
    (out / "npm").mkdir(parents=True)
    for name in NPM_PACKAGES:
        r = subprocess.run([npm, "pack", "--ignore-scripts", "--pack-destination", str(out / "npm")],
                           cwd=NPM / name, capture_output=True, text=True, timeout=120,
                           stdin=subprocess.DEVNULL)
        assert r.returncode == 0, r.stderr
    _wheel(out / f"thuztra-{VERSION}-py3-none-any.whl", {"thuztra-checks": "thuztra.cli:main"})
    problems: list[str] = []
    versions = {t.name: check_dists.check_npm(t, problems) for t in (out / "npm").glob("*.tgz")}
    assert problems == [] and set(versions.values()) == {VERSION}
    assert check_dists.main([str(out)]) == 0


def _wheel(path: Path, scripts: dict[str, str]) -> Path:
    eps = "[console_scripts]\n" + "".join(f"{k} = {v}\n" for k, v in scripts.items())
    dist = path.name.split("-")[0]
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{dist}-{VERSION}.dist-info/entry_points.txt", eps)
    return path


def _tgz(path: Path, pkg: dict, extra: dict[str, bytes] | None = None) -> Path:
    files = {"package/package.json": json.dumps(pkg).encode(), "package/index.js": b"//",
             "package/README.md": b"#", "package/LICENSE": b"L", **(extra or {})}
    with tarfile.open(path, "w:gz") as tf:
        for n, data in files.items():
            ti = tarfile.TarInfo(n)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return path


@pytest.mark.parametrize("bad", [
    {"thuztra": "thuztra.cli:main"},
    {"thuztra-checks": "thuztra.cli:main", "thuztra": "thuztra.cli:main"},
])
def test_check_dists_fails_on_a_thuztra_command(tmp_path, bad):
    problems: list[str] = []
    check_dists.check_wheel(_wheel(tmp_path / f"thuztra-{VERSION}-py3-none-any.whl", bad), problems)
    assert any("`thuztra` command" in p for p in problems)


GOOD_NPM = {"name": "thuztra-mcp", "version": VERSION, "bin": {"thuztra-mcp": "index.js"}}


@pytest.mark.parametrize("change,needle", [
    ({"bin": {"thuztra": "index.js"}}, "`thuztra` bin"),
    ({"scripts": {"postinstall": "node x.js"}}, "lifecycle scripts"),
    ({"dependencies": {"left-pad": "1"}}, "dependencies is not empty"),
    ({"optionalDependencies": {"x": "1"}}, "optionalDependencies is not empty"),
    ({"bin": {"thuztra-mcp": "other.js"}}, "bins"),
])
def test_check_dists_fails_on_bad_npm_metadata(tmp_path, change, needle):
    problems: list[str] = []
    check_dists.check_npm(_tgz(tmp_path / "p.tgz", {**GOOD_NPM, **change}), problems)
    assert any(needle in p for p in problems), problems


def test_check_dists_fails_on_extra_npm_files(tmp_path):
    problems: list[str] = []
    check_dists.check_npm(_tgz(tmp_path / "p.tgz", GOOD_NPM, {"package/.npmrc": b"x"}), problems)
    assert any("files" in p for p in problems), problems


# ------------------------------------------------------------- names check

def _fake_fetch(table: dict[str, dict | None]):
    def fetch(url: str):
        if url in table:
            return table[url]
        for prefix, value in table.items():
            if prefix.endswith("/") and url.startswith(prefix):
                return value
        return None
    return fetch


def _owned_table() -> dict:
    table = {}
    for n in names_owned.PYPI_NAMES:
        table[f"https://pypi.org/pypi/{n}/json"] = {"info": {"version": VERSION},
                                                    "urls": [{"filename": f"{n}.whl"}]}
        table[f"https://pypi.org/integrity/{n}/"] = {
            "attestation_bundles": [{"publisher": {"repository": "thuztra/thuztra-checks"}}]}
    for n in names_owned.NPM_NAMES:
        table[f"https://registry.npmjs.org/{n}"] = {"maintainers": [{"name": "team-thuztra"}]}
    return table


def test_names_check_passes_when_all_owned():
    assert names_owned.run(_fake_fetch(_owned_table())) == []


def test_names_check_fails_on_a_free_name():
    table = _owned_table()
    table["https://pypi.org/pypi/thuztra-checks/json"] = None
    table["https://registry.npmjs.org/thuztra-mcp"] = None
    problems = names_owned.run(_fake_fetch(table))
    assert any("pypi thuztra-checks: not registered" in p for p in problems)
    assert any("npm thuztra-mcp: not registered" in p for p in problems)


def test_names_check_fails_on_a_stranger():
    table = _owned_table()
    table["https://pypi.org/integrity/thuztra-checks/"] = {
        "attestation_bundles": [{"publisher": {"repository": "evil/thuztra-checks"}}]}
    table["https://registry.npmjs.org/thuztra"] = {"maintainers": [{"name": "squatter"}]}
    problems = names_owned.run(_fake_fetch(table))
    assert any("evil/thuztra-checks" in p for p in problems)
    assert any("npm thuztra: maintainers" in p for p in problems)


def test_names_list_matches_the_packages():
    assert set(names_owned.NPM_NAMES) == set(NPM_PACKAGES)
    assert set(names_owned.PYPI_NAMES) == {"thuztra", "thuztra-mcp", "thuztra-checks"}


# ---------------------------------------------------------------- workflows

def _jobs(text: str) -> dict[str, str]:
    body = text.split("\njobs:\n", 1)[1]
    parts = re.split(r"^  ([A-Za-z0-9_-]+):\n", body, flags=re.MULTILINE)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts), 2)}


@pytest.mark.parametrize("wf", sorted(WORKFLOWS.glob("*.yml")), ids=lambda p: p.name)
def test_workflow_actions_pinned_and_no_secrets(wf):
    text = wf.read_text(encoding="utf-8")
    for use in re.findall(r"uses:\s*(\S+)", text):
        assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", use), f"{wf.name}: {use} is not pinned to a commit"
    assert "pull_request_target" not in text
    assert "secrets." not in text, f"{wf.name}: publishing uses OIDC, never a stored secret"
    assert "NODE_AUTH_TOKEN" not in text and "NPM_TOKEN" not in text
    top = text.split("\njobs:\n", 1)[0]
    assert "write" not in top, f"{wf.name}: no write permission at the top level"


@pytest.mark.parametrize("wf", sorted(WORKFLOWS.glob("*.yml")), ids=lambda p: p.name)
def test_workflow_oidc_only_in_gated_publish_jobs(wf):
    for job, body in _jobs(wf.read_text(encoding="utf-8")).items():
        if "id-token: write" not in body:
            continue
        env = re.search(r"^    environment: (\S+)$", body, re.MULTILINE)
        assert env and env.group(1) in {"pypi", "npm"}, f"{wf.name}:{job}: OIDC outside an environment"
        cond = re.search(r"^    if: (.*?)(?=^    \S)", body, re.MULTILINE | re.DOTALL)
        assert cond, f"{wf.name}:{job}: OIDC job with no if"
        c = cond.group(1)
        assert "release" in c, f"{wf.name}:{job}: publishes outside a release"
        if "workflow_dispatch" in c:
            assert "github.ref == 'refs/heads/main'" in c, f"{wf.name}:{job}: dispatch not limited to main"


def test_workflow_npm_publish_rules():
    jobs = _jobs((WORKFLOWS / "publish.yml").read_text(encoding="utf-8"))
    npm_jobs = [j for j, b in jobs.items() if "npm publish" in b]
    assert npm_jobs == ["publish-npm"]
    body = jobs["publish-npm"]
    assert re.search(r"^    environment: npm$", body, re.MULTILINE)
    assert "needs: [publish-mcp, publish-alias]" in body
    assert 'npm publish "$f"' in body and "dist/npm/$p-$v.tgz" in body  # the checked tarballs
    assert "--provenance false" not in body and "NPM_CONFIG_PROVENANCE" not in body
    assert "dist.attestations" in body
    # v0.2.2: a 60 s poll went red while npm was still processing the upload.
    # The post-publish poll must wait at least 5 minutes in total.
    m = re.search(r"for i in \$\(seq 1 (\d+)\); do\n(?:.*\n)*?\s*sleep (\d+)", body)
    assert m, "the provenance poll must be: for i in $(seq 1 N); do ... sleep S"
    assert int(m.group(1)) * int(m.group(2)) >= 300
    assert "python3 scripts/check_dists.py dist" in jobs["build"]


def test_names_workflow_runs_the_check_weekly():
    text = (WORKFLOWS / "names.yml").read_text(encoding="utf-8")
    assert "schedule:" in text and "python3 scripts/names_owned.py" in text


def test_pinned_npx_lines_name_this_version():
    docs = [ROOT / "README.md", *[NPM / n / "README.md" for n in NPM_PACKAGES]]
    pins = [(d.name, v) for d in docs
            for v in re.findall(r"thuztra(?:-mcp|-checks)?@(\d+\.\d+\.\d+)", d.read_text(encoding="utf-8"))]
    assert pins, "no pinned npx line found"
    assert all(v == VERSION for _, v in pins), pins
