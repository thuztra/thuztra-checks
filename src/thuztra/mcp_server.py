# SPDX-License-Identifier: Apache-2.0
"""MCP server: ``thuztra-checks mcp``, ``python -m thuztra mcp`` or the ``thuztra-mcp`` command.

Two tools, ``check_returns`` and ``list_checks``. Each check is reported on
its own; the server never combines them. ``isError`` is set only when the
input could not be used, never because a check failed.

Threat model: the caller is an agent, and text injected into the agent can
choose every argument. So:

- Files are read only from the project folder: the client's MCP roots, or the
  folder the server started in when the client gives no roots (never the
  filesystem root, the home folder or a folder above it). Absolute ``.csv`` paths only, regular
  files only, at most 32 MiB, opened without following a final symlink.
- Every failure before parsing gives the same fixed text, which never holds
  the path, file content or the exception text.
- Sizes are capped and one call runs at a time.

The ``mcp`` SDK is imported only inside ``build_server``, so ``import
thuztra`` keeps needing numpy and scipy only.
"""

import os
import stat
import sys
import threading
from functools import partial
from pathlib import PureWindowsPath
from typing import Any

import numpy as np

from . import __version__
from ._validate import PRICES_FIX, InputError, refuse_prices
from .bootstrap import BOOT_SOURCE, WHITE_SOURCE
from .cli import decode_csv_bytes, parse_csv_lines, returns_from_rows
from .pbo import PBO_CUTOFF, PBO_SOURCE
from .report import SELF_REPORTED_NOTE, render_report, report_data, run_checks
from .sharpe import DSR_SOURCE, MINTRL_SOURCE, PSR_SOURCE

MCP_LINK = "https://thuztra.com/?ref=mcp"

# Caps. Derived from measured run times (see the PR); they bound one call to
# roughly 20 s of CPU and a few hundred MB.
MAX_FILE_BYTES = 32 * 1024 * 1024
MAX_ROWS = 100_000
MAX_COLUMNS = 256
MAX_CELLS = 2_000_000
MAX_INLINE = 100_000
MAX_ABS_RETURN = 100
MAX_TRIES = 10**9
MAX_PATH_CHARS = 4096
MAX_ROOTS = 64
LOCK_WAIT_SECONDS = 60.0
ROOTS_TIMEOUT_SECONDS = 10.0

FILE_ERROR = ("A CSV file could not be used. Give the absolute path of a regular .csv file, "
              "at most 32 MiB, inside the project folder (the client's MCP roots, or the "
              "folder the server started in).")
BUSY_ERROR = "Another check is still running. Try again in a minute."
INTERNAL_ERROR = "Internal error. The checks did not run."
ONE_OF_ERROR = "Give exactly one of returns (a list of numbers) and returns_csv_path."
TRIES_ERROR = "tries must be a JSON integer from 1 to 1000000000."
RETURNS_ERROR = ("returns must be a list of 1 to 100000 JSON numbers "
                 "(not strings, booleans or nested lists).")
RANGE_ERROR = ("Returns must be finite per-period returns between -100 and 100 "
               "(0.01 means 1%). Larger values are refused.")
ROWS_ERROR = "A file has more than 100000 data rows."
COLUMNS_ERROR = "The trial matrix has more than 256 columns."
CELLS_ERROR = "The trial matrix has more than 2000000 cells."
PRICES_ERROR = ("the returns values look like prices or gross returns (1 + r), not per-period "
                "returns: every value is above 0 and the median is above 0.5. Fix: "
                + PRICES_FIX)

INSTRUCTIONS = (
    "Published overfitting checks for a strategy's per-period returns, run locally. To run "
    "them, call check_returns directly; list_checks only describes the checks and runs "
    "nothing. Report each check on its own; do not combine them into one result. The trial "
    "count (tries) is self-reported and unverified: pass the number of variants really "
    "tried, and ask the user when you do not know it.")

CHECK_RETURNS_DESCRIPTION = (
    "Runs six published overfitting checks on one strategy's per-period returns: "
    "Probabilistic and Deflated Sharpe Ratio, Minimum Track Record Length, block-bootstrap "
    "luck check, PBO (CSCV) and White's Reality Check.\n"
    "Input: tries (required) and exactly one of returns (an inline list of numbers, oldest "
    "first, 0.01 = 1%) or returns_csv_path (absolute path of a .csv file inside the project "
    "folder). Optional trials_matrix_csv_path: one column of returns per variant tried; PBO "
    "and White's Reality Check need it and show 'not run' without it. Give returns, not "
    "prices: prices or an equity curve are refused with the fix. Needs 30+ returns.\n"
    "tries is how many variants were tried in total, including discarded ones. It is "
    "self-reported and not verified; a smaller count makes the Deflated Sharpe Ratio look "
    "better than it is, so ask the user rather than guess.\n"
    "Returns: per check its name, status (pass, fail or not run), value, cutoff, reason "
    "and source, as text and structured content. No overall result. isError is set only "
    "when the input could not be used, with the fix; a failing check is not an error. "
    "To describe the checks without running them, use list_checks.")

LIST_CHECKS_DESCRIPTION = (
    "Describes the six checks that check_returns runs, without running them: for each, what "
    "it computes, what input it needs, its cutoff and direction, and its published source. "
    "Takes no arguments. Use it to answer questions about the checks, their cutoffs or "
    "their papers; to run the checks on data, call check_returns.")

_NUM = {"type": "number", "minimum": -MAX_ABS_RETURN, "maximum": MAX_ABS_RETURN}
CHECK_RETURNS_SCHEMA = {
    "type": "object",
    "properties": {
        "returns": {
            "type": "array", "items": _NUM, "minItems": 1, "maxItems": MAX_INLINE,
            "description": "Per-period returns of the selected strategy as numbers "
                           "(0.01 = 1%), oldest first; 30 or more for the checks to run. "
                           "Use this or returns_csv_path, not both.",
            "examples": [[0.0012, -0.0040, 0.0031, 0.0007, -0.0015]]},
        "returns_csv_path": {
            "type": "string", "maxLength": MAX_PATH_CHARS,
            "description": "Absolute path of a .csv file inside the project folder: one "
                           "column of per-period returns, with an optional first date "
                           "column and an optional header row. Use this or returns.",
            "examples": ["/home/me/project/returns.csv"]},
        "tries": {
            "type": "integer", "minimum": 1, "maximum": MAX_TRIES,
            "description": "How many strategy variants were tried in total, including "
                           "discarded ones (self-reported, not verified). Ask the user when "
                           "unknown.",
            "examples": [30]},
        "trials_matrix_csv_path": {
            "type": "string", "maxLength": MAX_PATH_CHARS,
            "description": "Optional. Absolute path of a .csv file inside the project "
                           "folder: rows = time, one column of returns per variant tried "
                           f"(at most {MAX_COLUMNS} columns). Needed for PBO and White's "
                           "Reality Check.",
            "examples": ["/home/me/project/trials.csv"]},
    },
    "required": ["tries"],
    "additionalProperties": False,
    "examples": [
        {"returns_csv_path": "/home/me/project/returns.csv", "tries": 30,
         "trials_matrix_csv_path": "/home/me/project/trials.csv"},
        {"returns": [0.0012, -0.0040, 0.0031, 0.0007, -0.0015], "tries": 1},
    ],
}

LIST_CHECKS_SCHEMA = {"type": "object", "properties": {}, "additionalProperties": False}

CHECKS_INFO = [
    {"name": "Probabilistic Sharpe Ratio",
     "computes": "Probability that the true Sharpe ratio is above 0, from the sample Sharpe "
                 "ratio, skewness, kurtosis and length.",
     "needs": "returns (30 or more)", "cutoff": 0.95, "direction": ">=",
     "source": PSR_SOURCE, "lesson_slug": "probabilistic-sharpe-ratio"},
    {"name": "Deflated Sharpe Ratio",
     "computes": "The Probabilistic Sharpe Ratio measured against the highest Sharpe ratio "
                 "expected by chance from tries variants.",
     "needs": "returns, tries and a trial matrix (for the variance of trial Sharpe ratios); "
              "not run when tries is below the matrix column count",
     "cutoff": 0.95, "direction": ">=", "source": DSR_SOURCE,
     "lesson_slug": "deflated-sharpe-ratio"},
    {"name": "Minimum Track Record Length",
     "computes": "Fewest observations needed for the Sharpe ratio to be above 0 at 95% "
                 "confidence. The cutoff is the number of observations given.",
     "needs": "returns (30 or more)", "cutoff": None, "direction": "<=",
     "source": MINTRL_SOURCE, "lesson_slug": "minimum-track-record-length"},
    {"name": "Block-bootstrap luck check",
     "computes": "Stationary block-bootstrap p-value for a mean return above 0.",
     "needs": "returns (30 or more)", "cutoff": 0.05, "direction": "<=",
     "source": BOOT_SOURCE, "lesson_slug": "block-bootstrap-luck-check"},
    {"name": "Probability of Backtest Overfitting (CSCV)",
     "computes": "Share of combinatorial splits where the best in-sample variant ranks at "
                 "or below the median out of sample.",
     "needs": "a trial matrix (2 or more columns)", "cutoff": PBO_CUTOFF, "direction": "<=",
     "source": PBO_SOURCE, "lesson_slug": "probability-of-backtest-overfitting"},
    {"name": "White's Reality Check",
     "computes": "Bootstrap p-value for the best variant's mean return above 0, allowing "
                 "for the number of variants.",
     "needs": "a trial matrix", "cutoff": 0.05, "direction": "<=",
     "source": WHITE_SOURCE, "lesson_slug": "whites-reality-check"},
]

_LOCK = threading.Lock()

_RESERVED = ({"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", "CLOCK$"}
             | {f"{d}{n}" for d in ("COM", "LPT") for n in "0123456789¹²³"})
_HEX = set("0123456789abcdefABCDEF")


class Unusable(Exception):
    """Input that cannot be used. ``message`` is a fixed text from this module."""

    def __init__(self, message: str = FILE_ERROR):
        super().__init__(message)
        self.message = message


# ---------------------------------------------------------------- paths ---

def _classify_path(raw: Any, windows: bool | None = None) -> str:
    """String-only checks, made before any filesystem call.

    Refuses UNC and device paths (which on Windows open a network or device
    connection even for a stat), relative paths, reserved device names and
    anything but a ``.csv`` suffix.
    """
    if windows is None:
        windows = os.name == "nt"
    if not isinstance(raw, str) or not 0 < len(raw) <= MAX_PATH_CHARS:
        raise Unusable()
    if any(ord(c) < 32 or ord(c) == 127 for c in raw):
        raise Unusable()
    if raw[:2] in ("\\\\", "//", "\\/", "/\\"):
        raise Unusable()
    if not raw.lower().endswith(".csv"):
        raise Unusable()
    if windows:
        p = PureWindowsPath(raw)
        if len(p.drive) != 2 or p.drive[1] != ":" or not p.root or ":" in raw[2:]:
            raise Unusable()
        for part in p.parts[1:]:
            if part.split(".")[0].rstrip(" ").upper() in _RESERVED:
                raise Unusable()
    elif "\\" in raw or not raw.startswith("/"):
        raise Unusable()
    return raw


def _inside(real: str, root: str) -> bool:
    real, root = os.path.normcase(real), os.path.normcase(root)
    try:
        return os.path.commonpath([root, real]) == root
    except ValueError:
        return False


def _resolve_path(raw: Any, roots: list[str]) -> str:
    """Real path of ``raw`` if it is a .csv path inside one of ``roots``."""
    path = _classify_path(raw)
    try:
        real = os.path.realpath(path)
    except (OSError, ValueError):
        raise Unusable() from None
    if not real.lower().endswith(".csv") or not any(_inside(real, r) for r in roots):
        raise Unusable()
    return real


def _read_regular_file(path: str) -> bytes:
    """Bytes of a regular file of at most MAX_FILE_BYTES, or Unusable.

    Non-blocking open (a FIFO cannot hang the call), no final symlink, and
    fstat on the open descriptor, so devices, pipes and folders are refused.
    """
    flags = (os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
             | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOCTTY", 0)
             | getattr(os, "O_BINARY", 0))
    try:
        fd = os.open(path, flags)
    except (OSError, ValueError):
        raise Unusable() from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_FILE_BYTES:
            raise Unusable()
        chunks, total = [], 0
        while True:
            block = os.read(fd, min(1 << 20, MAX_FILE_BYTES + 1 - total))
            if not block:
                break
            chunks.append(block)
            total += len(block)
            if total > MAX_FILE_BYTES:
                raise Unusable()
        return b"".join(chunks)
    except OSError:
        raise Unusable() from None
    finally:
        os.close(fd)


def _fallback_root(launch_dir: str | None) -> str | None:
    """The launch folder as the project folder, unless it is /, the home folder,
    or any folder that contains the home folder (such as /home or /Users)."""
    if not launch_dir:
        return None
    real = os.path.normcase(os.path.realpath(launch_dir))
    home = os.path.normcase(os.path.realpath(os.path.expanduser("~")))
    if os.path.dirname(real) == real:
        return None
    if home == real or home.startswith(real.rstrip(os.sep) + os.sep):
        return None
    return os.path.realpath(launch_dir)


def _pct_decode(s: str) -> str:
    out = bytearray()
    i = 0
    while i < len(s):
        if s[i] == "%":
            pair = s[i + 1:i + 3]
            if len(pair) != 2 or not set(pair) <= _HEX:
                raise ValueError("bad percent escape")
            out.append(int(pair, 16))
            i += 3
        else:
            out += s[i].encode("utf-8")
            i += 1
    return out.decode("utf-8")


def _path_from_file_uri(uri: str) -> str | None:
    """Local path of a ``file://`` root URI, or None."""
    if not uri.lower().startswith("file://"):
        return None
    host, _, rest = uri[7:].partition("/")
    if host.lower() not in ("", "localhost") or "?" in rest or "#" in rest:
        return None
    try:
        path = _pct_decode("/" + rest)
    except (ValueError, UnicodeDecodeError):
        return None
    if "\x00" in path:
        return None
    if os.name == "nt":
        if len(path) < 4 or path[2] != ":" or not path[1].isalpha():
            return None
        path = path[1:].replace("/", "\\")
    return path


async def _client_roots(ctx: Any) -> list[str] | None:
    """Root paths the client declares, or None when it gives none."""
    import warnings

    import anyio
    try:
        caps = ctx.client_capabilities
        if caps is None or caps.roots is None:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # roots are deprecated in protocol 2026-07-28
            with anyio.fail_after(ROOTS_TIMEOUT_SECONDS):
                listed = await ctx.session.list_roots()
        uris = [str(r.uri) for r in listed.roots[:MAX_ROOTS]]
    except Exception:  # noqa: BLE001  (no back-channel, timeout, client error)
        return None
    paths = [p for p in (_path_from_file_uri(u) for u in uris) if p]
    return paths or None


# ---------------------------------------------------------------- input ---

def _strict_tries(v: Any) -> int:
    if type(v) is not int or not 1 <= v <= MAX_TRIES:
        raise Unusable(TRIES_ERROR)
    return v


def _check_range(arr: np.ndarray) -> None:
    if arr.size and not np.all(np.abs(arr) <= MAX_ABS_RETURN):
        raise Unusable(RANGE_ERROR)


def _inline_returns(v: Any) -> np.ndarray:
    if not isinstance(v, list) or not 1 <= len(v) <= MAX_INLINE:
        raise Unusable(RETURNS_ERROR)
    for x in v:
        if type(x) not in (int, float):
            raise Unusable(RETURNS_ERROR)
        if not -1e300 <= x <= 1e300:  # NaN, inf and huge ints, before any float conversion
            raise Unusable(RANGE_ERROR)
    x = np.asarray(v, dtype=float)
    # Prices first: their usual fault is being above the range cap, and the
    # prices text names the fix.
    _refuse_prices(x, "returns")
    _check_range(x)
    return x


def _unusable(exc: InputError) -> Unusable:
    """An Unusable from an InputError: its fixed text and its fix, no file content."""
    return Unusable(f"{exc}. Fix: {exc.fix}" if exc.fix else str(exc))


def _refuse_prices(arr: np.ndarray, what: str) -> None:
    try:
        refuse_prices(arr, what)
    except InputError as exc:
        raise _unusable(exc) from None


def _file_rows(raw: Any, roots: list[str], what: str) -> list[list[float]]:
    data = _read_regular_file(_resolve_path(raw, roots))
    # The text reader also ends lines at a lone "\r", so normalise first and
    # count on the same bytes that get parsed.
    data = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    # Bound the work before splitting into Python lists.
    lines = data.count(b"\n") + 1
    if lines > MAX_ROWS + 2:
        raise Unusable(ROWS_ERROR)
    first = data.split(b"\n", 1)[0]
    if first.count(b",") > MAX_COLUMNS:
        raise Unusable(COLUMNS_ERROR)
    if data.count(b",") > MAX_CELLS + lines:
        raise Unusable(CELLS_ERROR)
    try:
        rows = parse_csv_lines(decode_csv_bytes(data, what), what)
    except InputError as exc:  # fixed texts from thuztra.cli, no file content
        raise _unusable(exc) from None
    if len(rows) > MAX_ROWS:
        raise Unusable(ROWS_ERROR)
    return rows


def _file_returns(raw: Any, roots: list[str]) -> np.ndarray:
    rows = _file_rows(raw, roots, "returns file")
    try:
        x = returns_from_rows(rows)
    except InputError as exc:
        raise _unusable(exc) from None
    _refuse_prices(x, "returns")
    _check_range(x)
    return x


def _file_matrix(raw: Any, roots: list[str]) -> np.ndarray:
    m = np.asarray(_file_rows(raw, roots, "trials matrix file"), dtype=float)
    if m.shape[1] > MAX_COLUMNS:
        raise Unusable(COLUMNS_ERROR)
    if m.size > MAX_CELLS:
        raise Unusable(CELLS_ERROR)
    _refuse_prices(m, "trials matrix")
    _check_range(m)
    return m


def _check_returns(returns: Any, returns_csv_path: Any, tries: Any,
                   trials_matrix_csv_path: Any, client_roots: list[str] | None,
                   launch_root: str | None) -> tuple[str, dict | None]:
    """Run one call. Returns (text, structured) or (error text, None)."""
    try:
        n_trials = _strict_tries(tries)
        if (returns is None) == (returns_csv_path is None):
            raise Unusable(ONE_OF_ERROR)
        x = _inline_returns(returns) if returns is not None else None
        roots = [os.path.realpath(r) for r in (client_roots or [])]
        if not roots and launch_root:
            roots = [launch_root]
        if not _LOCK.acquire(timeout=LOCK_WAIT_SECONDS):
            return BUSY_ERROR, None
        try:
            if x is None:
                x = _file_returns(returns_csv_path, roots)
            m = (None if trials_matrix_csv_path is None
                 else _file_matrix(trials_matrix_csv_path, roots))
            results = run_checks(x, n_trials, trial_matrix=m)
        finally:
            _LOCK.release()
    except Unusable as exc:
        return exc.message, None
    except Exception:  # noqa: BLE001  (never echo exception text)
        return INTERNAL_ERROR, None
    text = render_report(results, n_trials, int(x.size), link=MCP_LINK)
    data = report_data(results, n_trials, int(x.size),
                       None if m is None else int(m.shape[1]), link=MCP_LINK)
    return text, data


def _list_checks_text() -> str:
    lines = ["thuztra checks (each is reported on its own; there is no overall result)", ""]
    for c in CHECKS_INFO:
        cutoff = "the number of observations" if c["cutoff"] is None else c["cutoff"]
        lines += [c["name"], f"    computes: {c['computes']}", f"    needs: {c['needs']}",
                  f"    cutoff: {c['direction']} {cutoff}", f"    source: {c['source']}", ""]
    lines += [SELF_REPORTED_NOTE, MCP_LINK]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------- server ---

def build_server(launch_dir: str | None = None):
    """Build the MCP server. ``launch_dir`` is the fallback project folder."""
    from typing import Annotated, Literal

    import anyio
    from mcp.server.mcpserver import Context, MCPServer
    from mcp.server.mcpserver.tools import Tool
    from mcp_types import CallToolResult, TextContent, ToolAnnotations
    from pydantic import BaseModel, ConfigDict

    class _Strict(BaseModel):
        model_config = ConfigDict(extra="forbid")

    class CheckOut(_Strict):
        name: str
        status: Literal["pass", "fail", "not run"]
        value: float | None
        cutoff: float | None
        direction: Literal[">=", "<="]
        reason: str | None
        source: str
        lesson_slug: str

    class CheckReport(_Strict):
        thuztra_version: str
        note: str
        trial_count: int
        trial_count_note: str
        observations: int
        trial_matrix_columns: int | None
        checks: list[CheckOut]
        link: str

    class CheckInfo(_Strict):
        name: str
        computes: str
        needs: str
        cutoff: float | None
        direction: Literal[">=", "<="]
        source: str
        lesson_slug: str

    class CheckList(_Strict):
        checks: list[CheckInfo]
        trial_count_note: str
        link: str

    launch_root = _fallback_root(launch_dir)

    def _result(text: str, data: dict | None) -> CallToolResult:
        if data is None:
            return CallToolResult(content=[TextContent(type="text", text=text)], is_error=True)
        return CallToolResult(content=[TextContent(type="text", text=text)],
                              structured_content=data)

    # Arguments are typed Any on purpose: the SDK's own validation error
    # quotes the rejected value, so every check is done here with fixed texts.
    # The published input schema is set by hand below.
    async def check_returns(returns: Any = None, returns_csv_path: Any = None,
                            tries: Any = None, trials_matrix_csv_path: Any = None,
                            ctx: Context = None) -> Annotated[CallToolResult, CheckReport]:
        roots = None
        if returns_csv_path is not None or trials_matrix_csv_path is not None:
            roots = await _client_roots(ctx)
        text, data = await anyio.to_thread.run_sync(partial(
            _check_returns, returns, returns_csv_path, tries, trials_matrix_csv_path,
            roots, launch_root))
        return _result(text, data)

    def list_checks() -> Annotated[CallToolResult, CheckList]:
        data = {"checks": [dict(c) for c in CHECKS_INFO], "trial_count_note": SELF_REPORTED_NOTE,
                "link": MCP_LINK}
        return _result(_list_checks_text(), data)

    read_only = ToolAnnotations(read_only_hint=True, destructive_hint=False,
                                idempotent_hint=True, open_world_hint=False)
    tools = [
        Tool.from_function(check_returns, name="check_returns", title="Run the checks",
                           description=CHECK_RETURNS_DESCRIPTION, annotations=read_only),
        Tool.from_function(list_checks, name="list_checks", title="List the checks",
                           description=LIST_CHECKS_DESCRIPTION, annotations=read_only),
    ]
    tools[0] = tools[0].model_copy(update={"parameters": CHECK_RETURNS_SCHEMA})
    tools[1] = tools[1].model_copy(update={"parameters": LIST_CHECKS_SCHEMA})
    return MCPServer("thuztra-checks", title="thuztra checks", version=__version__,
                     instructions=INSTRUCTIONS, website_url=MCP_LINK, tools=tools,
                     log_level="WARNING")


def main() -> int:
    """Run the server on stdio. Exit 2 with a hint when the mcp extra is missing."""
    try:
        import mcp  # noqa: F401
    except ImportError:
        sys.stderr.write("error: the MCP server needs the mcp extra: "
                         "pip install 'thuztra[mcp]'  (or run: uvx thuztra-mcp)\n")
        return 2
    build_server(os.getcwd()).run("stdio")
    return 0
