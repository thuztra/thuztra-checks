# SPDX-License-Identifier: Apache-2.0
"""Class 16: `pip install thuztra` stays numpy + scipy; mcp is only an extra.

CI runs this file in a venv WITHOUT the mcp extra (job base-install). In a
venv with the extra, the missing SDK is simulated with sys.modules['mcp'] = None.
"""
import importlib.metadata
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
HAS_MCP = importlib.util.find_spec("mcp") is not None

_RUN_MCP_WITHOUT_SDK = """
import sys
sys.modules["mcp"] = None   # import mcp now raises ImportError, as when it is absent
from thuztra.cli import main
sys.exit(main(["mcp"]))
"""


def test_base_install_has_no_mcp(tmp_path):
    # Base requirements are numpy and scipy only; mcp appears only behind an extra.
    reqs = importlib.metadata.requires("thuztra") or []
    base = sorted(re.split(r"[<>=!~ ;\[]", r)[0].lower() for r in reqs if "extra ==" not in r)
    assert base == ["numpy", "scipy"], reqs
    mcp_reqs = [r.replace("'", '"') for r in reqs if r.lower().startswith("mcp")]
    assert mcp_reqs and all('extra == "mcp"' in r for r in mcp_reqs), reqs
    assert any(re.search(r"mcp\s*(\(|)\s*<3\s*,\s*>=2\.2|mcp\s*(\(|)\s*>=2\.2\s*,\s*<3", r)
               for r in mcp_reqs), mcp_reqs

    # Importing every thuztra module never imports mcp.
    probe = ("import sys, pkgutil, thuztra\n"
             "for m in pkgutil.walk_packages(thuztra.__path__, 'thuztra.'):\n"
             "    if m.name != 'thuztra.__main__': __import__(m.name)\n"
             "bad = [m for m in sys.modules if m == 'mcp' or m.startswith(('mcp.', 'anyio', 'pydantic'))]\n"
             "assert not bad, bad\n")
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True,
                          timeout=120)
    assert proc.returncode == 0, proc.stderr

    # `check` works.
    ret = tmp_path / "returns.csv"
    ret.write_text("ret\n" + "".join(f"{v:.6f}\n" for v in
                                     np.random.default_rng(0).normal(0.001, 0.01, 60)))
    proc = subprocess.run([sys.executable, "-m", "thuztra", "check", str(ret), "--tries", "3",
                           "--n-boot", "200"], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.rstrip("\n").splitlines()[-1] == "https://thuztra.com/?ref=oss"

    # `mcp` without the SDK exits 2 with an install hint on stderr and nothing on stdout.
    argv = ([sys.executable, "-m", "thuztra", "mcp"] if not HAS_MCP
            else [sys.executable, "-c", _RUN_MCP_WITHOUT_SDK])
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=120,
                          stdin=subprocess.DEVNULL)
    assert proc.returncode == 2, (proc.returncode, proc.stderr)
    assert proc.stdout == ""
    assert "pip install 'thuztra[mcp]'" in proc.stderr
    assert "Traceback" not in proc.stderr
