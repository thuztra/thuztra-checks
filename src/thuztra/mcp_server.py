# SPDX-License-Identifier: Apache-2.0
"""MCP server: ``thuztra-checks mcp``, ``python -m thuztra mcp`` or the ``thuztra-mcp`` command.

Four tools: ``check_returns`` (the six published checks), ``list_checks``
(describes them), ``check_parameter_stability`` (a heuristic scan of a
parameter grid) and ``make_splits`` (train/test index ranges, no check).
Each check is reported on its own; the server never combines them.
``isError`` is set only when the input could not be used, never because a
check failed.

Threat model: the caller is an agent, and text injected into the agent can
choose every argument. So:

- Files are read only from the project folder: the client's MCP roots, or the
  folder the server started in when the client gives no roots (never the
  filesystem root, the home folder or a folder above it). Absolute ``.csv`` paths only, regular
  files only, at most 32 MiB, opened without following a final symlink.
- Every failure before parsing gives the same fixed text, which never holds
  the path, file content or the exception text.
- Sizes are capped and one call runs at a time.
- ``make_splits`` and ``check_parameter_stability`` take inline numbers only
  (no paths). Their sizes are checked before the library allocates anything:
  ``n`` and the fold count for the splits, the point count, parameter count
  and dense grid size for the scan. Splits come back as index ranges, never
  as full index lists, so the reply stays small for any allowed ``n``.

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
from .lean import parse_lean_json, returns_from_lean_result
from .pbo import PBO_CUTOFF, PBO_SOURCE
from .report import (SELF_REPORTED_NOTE, _fmt, _num, _status, render_report, report_data,
                     run_checks)
from .sharpe import DSR_SOURCE, MINTRL_SOURCE, PSR_SOURCE
from .splits import SPLITS_SOURCE, purged_kfold_splits, walk_forward_splits
from .stability import parameter_stability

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
MAX_SPLIT_N = MAX_ROWS     # the same as the row cap for a returns file
MAX_FOLDS = 100
MAX_GRID_POINTS = 10_000
MAX_GRID_PARAMS = 4        # 3**4 - 1 = 80 neighbours at most
MAX_GRID_CELLS = 1_000_000  # the dense grid: product of distinct values per parameter
MAX_ABS_NUMBER = 1e300
LOCK_WAIT_SECONDS = 60.0
ROOTS_TIMEOUT_SECONDS = 10.0

FILE_ERROR = ("A file could not be used. Give the absolute path of a regular file, at most "
              "32 MiB, inside the project folder (the client's MCP roots, or the folder the "
              "server started in): a .csv file, or for lean_result_json_path the LEAN "
              "backtest result .json file.")
BUSY_ERROR = "Another check is still running. Try again in a minute."
INTERNAL_ERROR = "Internal error. The checks did not run."
ONE_OF_ERROR = ("Give exactly one of returns (a list of numbers), returns_csv_path and "
                "lean_result_json_path.")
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

METHOD_ERROR = 'method must be "walk_forward" or "purged_kfold".'
SPLIT_N_ERROR = ("n must be a JSON integer from 2 to 100000: the number of time-ordered "
                 "observations.")
SPLIT_SIZE_ERROR = ("train_size, test_size and step must be JSON integers from 1 to 100000, "
                    "and embargo a JSON integer from 0 to 100000.")
EXPANDING_ERROR = "expanding must be true or false."
WF_NEEDS_ERROR = ("method walk_forward needs train_size and test_size. Fix: give both, for "
                  "example train_size 500 and test_size 100.")
WF_ONLY_ERROR = ("train_size, test_size, step and expanding are for method walk_forward only. "
                 "Fix: for purged_kfold give only n, n_splits and embargo.")
KF_ONLY_ERROR = ("n_splits is for method purged_kfold only. Fix: for walk_forward give n, "
                 "train_size, test_size and optionally step, expanding and embargo.")
WF_TOO_LONG_ERROR = ("train_size + embargo + test_size is larger than n, so no fold fits. Fix: "
                     "lower train_size, test_size or embargo until their sum is at most n.")
N_SPLITS_ERROR = ("n_splits must be a JSON integer from 2 to 100, and at most n. Fix: lower "
                  "n_splits.")
FOLDS_ERROR = ("These settings give {folds} walk-forward folds; the limit is 100. Fix: raise "
               "step or test_size, or lower n, so that at most 100 folds remain.")
GRID_ERROR = ("grid must be a list of 1 to 10000 points, each an object with exactly two "
              "keys: params (a list of 1 to 4 numbers, the same length for every point) and "
              "metric (a number, higher is better). Example: "
              '[{"params": [10, 50], "metric": 1.2}, {"params": [10, 100], "metric": 1.1}].')
GRID_NUMBER_ERROR = ("Every params value and metric must be a finite JSON number between "
                     "-1e300 and 1e300 (not a string, boolean or null).")
GRID_DUPLICATE_ERROR = ("Two grid points have the same params. Fix: give each parameter set "
                        "once, with its one metric.")
GRID_CELLS_ERROR = ("The grid spans more than 1000000 cells (the product of the number of "
                    "distinct values of each parameter). Fix: scan a smaller part of the "
                    "grid, or round the parameter values so that fewer distinct values remain.")
TOLERANCE_ERROR = ("tolerance must be a JSON number strictly between 0 and 1 (0.10 means "
                   "within 10% of the best metric).")
STABILITY_NOTE = ("A heuristic, not a published test, reported on its own. Do not combine it "
                  "with other checks into one overall result.")
SPLITS_NOTE = ("Index ranges only: no check is run and nothing passes or fails. Indexes are "
               "0-based; start and end are both included. No training index lies within "
               "embargo observations of a test index, on either side of each test block "
               "(stricter than the book, which embargoes only after it).")

INSTRUCTIONS = (
    "Published overfitting checks for a strategy's per-period returns, run locally. To run "
    "them, call check_returns directly; list_checks only describes the checks and runs "
    "nothing. check_parameter_stability runs a heuristic scan on a parameter grid, and "
    "make_splits gives train/test index ranges and runs no check. Report each check on its "
    "own; do not combine them into one result. The trial "
    "count (tries) is self-reported and unverified: pass the number of variants really "
    "tried, and ask the user when you do not know it.")

CHECK_RETURNS_DESCRIPTION = (
    "Runs six published overfitting checks on one strategy's per-period returns: "
    "Probabilistic and Deflated Sharpe Ratio, Minimum Track Record Length, block-bootstrap "
    "luck check, PBO (CSCV) and White's Reality Check.\n"
    "Input: tries (required) and exactly one of returns (inline numbers, oldest first, "
    "0.01 = 1%), returns_csv_path (absolute .csv path in the project folder) or "
    "lean_result_json_path (a LEAN/QuantConnect backtest result .json, read as daily "
    "returns). Optional trials_matrix_csv_path: one column of returns per "
    "variant tried; PBO and White's Reality Check need it. Give returns, not prices; a "
    "price or equity curve CSV is refused with the fix. Needs 30+ returns.\n"
    "tries is how many variants were tried, including discarded ones. It is "
    "self-reported, not verified; too small a count flatters the Deflated Sharpe "
    "Ratio; ask the user rather than guess.\n"
    "Returns: per check its name, status (pass, fail or not run), value, cutoff, reason "
    "and source. No overall result. isError is set only when the input could not be used, "
    "with the fix; a failing check is not an error.\n"
    "list_checks only describes these checks; check_parameter_stability scans a parameter "
    "grid; make_splits gives train/test ranges.")

LIST_CHECKS_DESCRIPTION = (
    "Describes the six checks that check_returns runs, without running them: for each, what "
    "it computes, what input it needs, its cutoff and direction, and its published source. "
    "Takes no arguments. Use it to answer questions about the checks, their cutoffs or "
    "their papers; to run the checks on data, call check_returns. The parameter-stability "
    "scan and the train/test splits are not listed here: their own tools, "
    "check_parameter_stability and make_splits, describe them.")

MAKE_SPLITS_DESCRIPTION = (
    "Computes train/test index ranges for time-ordered data, with an optional embargo gap, "
    "so a strategy is fitted on one period and tested on a later or separate one. Runs no "
    "check: nothing passes or fails.\n"
    "Input: method and n (the number of observations, at most 100000); every number is an "
    "integer, and no files. method \"walk_forward\": train_size and test_size (required), optional step "
    "(default test_size) and expanding (true keeps the training start at 0). method "
    "\"purged_kfold\": optional n_splits (default 5); the test folds are contiguous blocks. "
    "Optional embargo (default 0): no training index lies within embargo observations of a "
    "test index, on either side. At most 100 folds; more is refused with the fix.\n"
    "Returns: the fold count and, per fold, the train and test sets as 0-based index ranges "
    "(start and end both included, with a count), never full index lists, and the source "
    "(López de Prado 2018). isError is set only when the input could not be used, with "
    "the fix.\n"
    "To run the overfitting checks on returns, use check_returns; to scan a parameter grid, "
    "use check_parameter_stability; list_checks describes the published checks.")

CHECK_PARAMETER_STABILITY_DESCRIPTION = (
    "Runs the parameter-stability scan on a grid search: of the best grid point's "
    "neighbours (at most one grid step away on every parameter), the share whose metric is "
    "within tolerance of the best. An isolated peak often means the backtest fits noise. "
    "A heuristic, not a published test.\n"
    "Input: grid, a list of points, each {params: one number per parameter, metric: a "
    "number, higher is better, such as a Sharpe ratio}; 1 to 10000 points, 1 to 4 "
    "parameters, no files. Give every point tried, not only the good ones. Optional "
    "tolerance (default 0.10 = within 10% of the best).\n"
    "Returns: one check with status (pass, fail or not run), value (the share), cutoff "
    "(0.5), reason and source, plus the best metric and the neighbour count. No overall "
    "result. Not run when the best point has no neighbours or its metric is 0 or below. "
    "isError is set only when the input could not be used, with the fix.\n"
    "For the published checks on returns, use check_returns; for train/test splits, use "
    "make_splits; list_checks describes the published checks.")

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
        "lean_result_json_path": {
            "type": "string", "maxLength": MAX_PATH_CHARS,
            "description": "Absolute path of a QuantConnect/LEAN backtest result .json file "
                           "(the full <id>.json, not a resampled one) inside the project folder, at "
                           "most 32 MiB. Daily returns are taken from its \"Strategy Equity\" "
                           "chart. Use this instead of returns or returns_csv_path.",
            "examples": ["/home/me/project/backtests/2026-01-01_00-00-00/123.json"]},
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


def _int_prop(minimum: int, maximum: int, description: str, example: int) -> dict:
    return {"type": "integer", "minimum": minimum, "maximum": maximum,
            "description": description, "examples": [example]}


MAKE_SPLITS_SCHEMA = {
    "type": "object",
    "properties": {
        "method": {
            "type": "string", "enum": ["walk_forward", "purged_kfold"],
            "description": "walk_forward: each test window follows its training window. "
                           "purged_kfold: n is cut into n_splits contiguous test folds, and "
                           "the rest (less the embargo) is training data.",
            "examples": ["walk_forward"]},
        "n": _int_prop(2, MAX_SPLIT_N, "Number of time-ordered observations (rows) to split, "
                       f"2 to {MAX_SPLIT_N}.", 1000),
        "train_size": _int_prop(1, MAX_SPLIT_N, "walk_forward only, required: observations "
                                "in each training window (the first one when expanding).",
                                500),
        "test_size": _int_prop(1, MAX_SPLIT_N, "walk_forward only, required: observations in "
                               "each test window.", 100),
        "step": _int_prop(1, MAX_SPLIT_N, "walk_forward only, optional: how far each test "
                          "window moves on. Default test_size (test windows do not overlap).",
                          100),
        "expanding": {
            "type": "boolean",
            "description": "walk_forward only, optional: true keeps every training window "
                           "starting at 0; false (default) rolls a fixed train_size window.",
            "examples": [False]},
        "n_splits": _int_prop(2, MAX_FOLDS, "purged_kfold only, optional: number of test "
                              f"folds, 2 to {MAX_FOLDS} and at most n. Default 5.", 5),
        "embargo": _int_prop(0, MAX_SPLIT_N, "Optional, both methods: observations dropped "
                             "from training on each side of every test block. Default 0.", 5),
    },
    "required": ["method", "n"],
    "additionalProperties": False,
    "examples": [
        {"method": "walk_forward", "n": 1000, "train_size": 500, "test_size": 100,
         "embargo": 5},
        {"method": "purged_kfold", "n": 1000, "n_splits": 5, "embargo": 10},
    ],
}

_GRID_NUM = {"type": "number", "minimum": -MAX_ABS_NUMBER, "maximum": MAX_ABS_NUMBER}
CHECK_PARAMETER_STABILITY_SCHEMA = {
    "type": "object",
    "properties": {
        "grid": {
            "type": "array", "minItems": 1, "maxItems": MAX_GRID_POINTS,
            "items": {
                "type": "object",
                "properties": {
                    "params": {"type": "array", "items": _GRID_NUM, "minItems": 1,
                               "maxItems": MAX_GRID_PARAMS},
                    "metric": _GRID_NUM,
                },
                "required": ["params", "metric"],
                "additionalProperties": False,
            },
            "description": "Every grid point tried: params holds one number per parameter "
                           "(the same order and length for every point) and metric its "
                           "result, higher is better (such as a Sharpe ratio). Leave out "
                           "points that were not run.",
            "examples": [[{"params": [10, 50], "metric": 1.21}, {"params": [10, 100], "metric": 1.15},
                          {"params": [20, 50], "metric": 1.18}, {"params": [20, 100], "metric": 0.42}]]},
        "tolerance": {
            "type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1,
            "description": "Optional: how far below the best metric a neighbour may be and "
                           "still count, as a fraction. Default 0.10 (within 10%).",
            "examples": [0.1]},
    },
    "required": ["grid"],
    "additionalProperties": False,
    "examples": [
        {"grid": [{"params": [10, 50], "metric": 1.21}, {"params": [10, 100], "metric": 1.15},
                  {"params": [20, 50], "metric": 1.18}, {"params": [20, 100], "metric": 0.42}]},
        {"grid": [{"params": [5], "metric": 0.8}, {"params": [10], "metric": 1.0},
                  {"params": [15], "metric": 0.95}], "tolerance": 0.2},
    ],
}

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

def _classify_path(raw: Any, windows: bool | None = None, suffix: str = ".csv") -> str:
    """String-only checks, made before any filesystem call.

    Refuses UNC and device paths (which on Windows open a network or device
    connection even for a stat), relative paths, reserved device names and
    anything but the given suffix (``.csv`` by default).
    """
    if windows is None:
        windows = os.name == "nt"
    if not isinstance(raw, str) or not 0 < len(raw) <= MAX_PATH_CHARS:
        raise Unusable()
    if any(ord(c) < 32 or ord(c) == 127 for c in raw):
        raise Unusable()
    if raw[:2] in ("\\\\", "//", "\\/", "/\\"):
        raise Unusable()
    if not raw.lower().endswith(suffix):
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


def _resolve_path(raw: Any, roots: list[str], suffix: str = ".csv") -> str:
    """Real path of ``raw`` if it is a ``suffix`` path inside one of ``roots``."""
    path = _classify_path(raw, suffix=suffix)
    try:
        real = os.path.realpath(path)
    except (OSError, ValueError):
        raise Unusable() from None
    if not real.lower().endswith(suffix) or not any(_inside(real, r) for r in roots):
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


def _file_lean(raw: Any, roots: list[str]) -> np.ndarray:
    data = _read_regular_file(_resolve_path(raw, roots, suffix=".json"))
    try:
        x = returns_from_lean_result(parse_lean_json(data))
    except InputError as exc:  # fixed texts from thuztra.lean, no file content
        raise _unusable(exc) from None
    if x.size > MAX_ROWS:
        raise Unusable(ROWS_ERROR)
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
                   launch_root: str | None,
                   lean_result_json_path: Any = None) -> tuple[str, dict | None]:
    """Run one call. Returns (text, structured) or (error text, None)."""
    try:
        n_trials = _strict_tries(tries)
        given = [v is not None for v in (returns, returns_csv_path, lean_result_json_path)]
        if sum(given) != 1:
            raise Unusable(ONE_OF_ERROR)
        x = _inline_returns(returns) if returns is not None else None
        roots = [os.path.realpath(r) for r in (client_roots or [])]
        if not roots and launch_root:
            roots = [launch_root]
        if not _LOCK.acquire(timeout=LOCK_WAIT_SECONDS):
            return BUSY_ERROR, None
        try:
            if x is None and lean_result_json_path is not None:
                x = _file_lean(lean_result_json_path, roots)
            elif x is None:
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


# --------------------------------------------------------------- splits ---

def _strict_int(v: Any, lo: int, hi: int, message: str) -> int:
    if type(v) is not int or not lo <= v <= hi:
        raise Unusable(message)
    return v


def _ranges(idx: np.ndarray) -> list[dict]:
    """Sorted indexes as runs of consecutive values: start and end both included."""
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) != 1)
    starts = idx[np.r_[0, breaks + 1]]
    ends = idx[np.r_[breaks, idx.size - 1]]
    return [{"start": int(s), "end": int(e), "count": int(e - s + 1)}
            for s, e in zip(starts, ends)]


def _ranges_text(ranges: list[dict]) -> str:
    if not ranges:
        return "none (0)"
    return ", ".join(f"{r['start']}-{r['end']}" for r in ranges) + \
        f" ({sum(r['count'] for r in ranges)})"


def _make_splits(method: Any, n: Any, train_size: Any, test_size: Any, step: Any,
                 expanding: Any, n_splits: Any, embargo: Any) -> tuple[str, dict | None]:
    """Run one make_splits call. Returns (text, structured) or (error text, None)."""
    try:
        if type(method) is not str or method not in ("walk_forward", "purged_kfold"):
            raise Unusable(METHOD_ERROR)
        n = _strict_int(n, 2, MAX_SPLIT_N, SPLIT_N_ERROR)
        emb = 0 if embargo is None else _strict_int(embargo, 0, MAX_SPLIT_N, SPLIT_SIZE_ERROR)
        if method == "walk_forward":
            if n_splits is not None:
                raise Unusable(KF_ONLY_ERROR)
            if train_size is None or test_size is None:
                raise Unusable(WF_NEEDS_ERROR)
            tr = _strict_int(train_size, 1, MAX_SPLIT_N, SPLIT_SIZE_ERROR)
            te = _strict_int(test_size, 1, MAX_SPLIT_N, SPLIT_SIZE_ERROR)
            st = te if step is None else _strict_int(step, 1, MAX_SPLIT_N, SPLIT_SIZE_ERROR)
            if expanding is not None and type(expanding) is not bool:
                raise Unusable(EXPANDING_ERROR)
            grow = bool(expanding)
            if tr + emb + te > n:
                raise Unusable(WF_TOO_LONG_ERROR)
            count = (n - tr - emb - te) // st + 1  # the library's loop, in closed form
            if count > MAX_FOLDS:
                raise Unusable(FOLDS_ERROR.format(folds=count))
            settings = {"train_size": tr, "test_size": te, "step": st, "expanding": grow,
                        "n_splits": None}
            gen = walk_forward_splits(n, tr, te, embargo=emb, expanding=grow, step=st)
        else:
            if any(v is not None for v in (train_size, test_size, step, expanding)):
                raise Unusable(WF_ONLY_ERROR)
            k = 5 if n_splits is None else _strict_int(n_splits, 2, MAX_FOLDS, N_SPLITS_ERROR)
            if k > n:
                raise Unusable(N_SPLITS_ERROR)
            settings = {"train_size": None, "test_size": None, "step": None,
                        "expanding": None, "n_splits": k}
            gen = purged_kfold_splits(n, k, embargo=emb)
        if not _LOCK.acquire(timeout=LOCK_WAIT_SECONDS):
            return BUSY_ERROR, None
        try:
            folds = []
            for i, (train, test) in enumerate(gen):
                if i >= MAX_FOLDS:  # unreachable after the checks above; never emit more
                    return INTERNAL_ERROR, None
                folds.append({"fold": i + 1, "train": _ranges(train), "test": _ranges(test),
                              "train_count": int(train.size), "test_count": int(test.size)})
        finally:
            _LOCK.release()
    except Unusable as exc:
        return exc.message, None
    except InputError as exc:
        return _unusable(exc).message, None
    except Exception:  # noqa: BLE001  (never echo exception text)
        return INTERNAL_ERROR, None
    data = {"thuztra_version": __version__, "note": SPLITS_NOTE, "method": method, "n": n,
            "embargo": emb, **settings, "fold_count": len(folds), "max_folds": MAX_FOLDS,
            "folds": folds, "source": SPLITS_SOURCE, "link": MCP_LINK}
    if method == "walk_forward":
        how = (f"train_size {settings['train_size']}, test_size {settings['test_size']}, "
               f"step {settings['step']}, "
               f"{'expanding' if settings['expanding'] else 'rolling'} training window")
    else:
        how = f"n_splits {settings['n_splits']}"
    lines = [f"thuztra {__version__} - {method} splits", SPLITS_NOTE, "",
             f"n {n}, {how}, embargo {emb}",
             f"Folds: {len(folds)} (limit {MAX_FOLDS})", ""]
    for f in folds:
        lines.append(f"fold {f['fold']}: train {_ranges_text(f['train'])}; "
                     f"test {_ranges_text(f['test'])}")
    lines += ["", f"source: {SPLITS_SOURCE}", MCP_LINK]
    return "\n".join(lines) + "\n", data


# ------------------------------------------------------------ stability ---

def _grid_number(x: Any) -> float:
    if type(x) not in (int, float) or not -MAX_ABS_NUMBER <= x <= MAX_ABS_NUMBER:
        raise Unusable(GRID_NUMBER_ERROR)  # NaN fails the comparison too
    return float(x)


def _grid_points(grid: Any) -> tuple[dict, int]:
    """The grid as {params tuple: metric}, after every size check, and its parameter count."""
    if not isinstance(grid, list) or not 1 <= len(grid) <= MAX_GRID_POINTS:
        raise Unusable(GRID_ERROR)
    dims = None
    points: dict = {}
    for p in grid:
        if type(p) is not dict or set(p) != {"params", "metric"}:
            raise Unusable(GRID_ERROR)
        params = p["params"]
        if type(params) is not list or not 1 <= len(params) <= MAX_GRID_PARAMS:
            raise Unusable(GRID_ERROR)
        if dims is None:
            dims = len(params)
        elif len(params) != dims:
            raise Unusable(GRID_ERROR)
        key = tuple(_grid_number(x) for x in params)
        metric = _grid_number(p["metric"])
        if key in points:
            raise Unusable(GRID_DUPLICATE_ERROR)
        points[key] = metric
    cells = 1
    for j in range(dims):
        cells *= len({k[j] for k in points})
    if cells > MAX_GRID_CELLS:  # the library allocates the dense grid
        raise Unusable(GRID_CELLS_ERROR)
    return points, dims


def _check_parameter_stability(grid: Any, tolerance: Any) -> tuple[str, dict | None]:
    """Run one scan. Returns (text, structured) or (error text, None)."""
    try:
        if tolerance is None:
            tol = 0.10
        elif type(tolerance) not in (int, float) or not 0.0 < tolerance < 1.0:
            raise Unusable(TOLERANCE_ERROR)
        else:
            tol = float(tolerance)
        points, dims = _grid_points(grid)
        if not _LOCK.acquire(timeout=LOCK_WAIT_SECONDS):
            return BUSY_ERROR, None
        try:
            r = parameter_stability(points, tolerance=tol)
        finally:
            _LOCK.release()
    except Unusable as exc:
        return exc.message, None
    except InputError as exc:
        return _unusable(exc).message, None
    except Exception:  # noqa: BLE001  (never echo exception text)
        return INTERNAL_ERROR, None
    best = max(points.values())
    neighbours = int(r.details.get("n_neighbours", 0))
    check = {"name": r.name, "status": _status(r), "value": _num(r.value),
             "cutoff": _num(r.cutoff), "direction": r.direction, "reason": r.reason,
             "source": r.source, "lesson_slug": r.lesson_slug}
    data = {"thuztra_version": __version__, "note": STABILITY_NOTE,
            "grid_points": len(points), "parameters": dims, "tolerance": tol,
            "best_metric": best, "neighbours": neighbours, "checks": [check],
            "link": MCP_LINK}
    lines = [f"thuztra {__version__} - parameter-stability scan", STABILITY_NOTE, "",
             f"Grid points: {len(points)}   Parameters: {dims}   Tolerance: {tol:g}",
             f"Best metric: {_fmt(best)}   Neighbours of the best point: {neighbours}", "",
             f"[{check['status']}] {r.name}",
             f"    value {_fmt(r.value)}   cutoff {r.direction} {_fmt(r.cutoff)}"]
    if r.reason is not None:
        lines.append(f"    reason: {r.reason}")
    lines += [f"    source: {r.source}", f"    lesson: {r.lesson_slug}", "", MCP_LINK]
    return "\n".join(lines) + "\n", data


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

    class IndexRange(_Strict):
        start: int
        end: int
        count: int

    class Fold(_Strict):
        fold: int
        train: list[IndexRange]
        test: list[IndexRange]
        train_count: int
        test_count: int

    class Splits(_Strict):
        thuztra_version: str
        note: str
        method: Literal["walk_forward", "purged_kfold"]
        n: int
        embargo: int
        train_size: int | None
        test_size: int | None
        step: int | None
        expanding: bool | None
        n_splits: int | None
        fold_count: int
        max_folds: int
        folds: list[Fold]
        source: str
        link: str

    class StabilityReport(_Strict):
        thuztra_version: str
        note: str
        grid_points: int
        parameters: int
        tolerance: float
        best_metric: float
        neighbours: int
        checks: list[CheckOut]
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
                            lean_result_json_path: Any = None,
                            ctx: Context = None) -> Annotated[CallToolResult, CheckReport]:
        roots = None
        if (returns_csv_path is not None or trials_matrix_csv_path is not None
                or lean_result_json_path is not None):
            roots = await _client_roots(ctx)
        text, data = await anyio.to_thread.run_sync(partial(
            _check_returns, returns, returns_csv_path, tries, trials_matrix_csv_path,
            roots, launch_root, lean_result_json_path))
        return _result(text, data)

    def list_checks() -> Annotated[CallToolResult, CheckList]:
        data = {"checks": [dict(c) for c in CHECKS_INFO], "trial_count_note": SELF_REPORTED_NOTE,
                "link": MCP_LINK}
        return _result(_list_checks_text(), data)

    async def check_parameter_stability(
            grid: Any = None, tolerance: Any = None) -> Annotated[CallToolResult, StabilityReport]:
        text, data = await anyio.to_thread.run_sync(partial(
            _check_parameter_stability, grid, tolerance))
        return _result(text, data)

    async def make_splits(method: Any = None, n: Any = None, train_size: Any = None,
                          test_size: Any = None, step: Any = None, expanding: Any = None,
                          n_splits: Any = None,
                          embargo: Any = None) -> Annotated[CallToolResult, Splits]:
        text, data = await anyio.to_thread.run_sync(partial(
            _make_splits, method, n, train_size, test_size, step, expanding, n_splits, embargo))
        return _result(text, data)

    read_only = ToolAnnotations(read_only_hint=True, destructive_hint=False,
                                idempotent_hint=True, open_world_hint=False)
    specs = [
        (check_returns, "check_returns", "Run the checks", CHECK_RETURNS_DESCRIPTION,
         CHECK_RETURNS_SCHEMA),
        (list_checks, "list_checks", "List the checks", LIST_CHECKS_DESCRIPTION,
         LIST_CHECKS_SCHEMA),
        (check_parameter_stability, "check_parameter_stability",
         "Scan a parameter grid", CHECK_PARAMETER_STABILITY_DESCRIPTION,
         CHECK_PARAMETER_STABILITY_SCHEMA),
        (make_splits, "make_splits", "Make train/test splits", MAKE_SPLITS_DESCRIPTION,
         MAKE_SPLITS_SCHEMA),
    ]
    # The published input schema is set by hand (see the note above check_returns).
    tools = [Tool.from_function(fn, name=name, title=title, description=desc,
                                annotations=read_only).model_copy(update={"parameters": schema})
             for fn, name, title, desc, schema in specs]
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
