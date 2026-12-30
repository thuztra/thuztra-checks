# SPDX-License-Identifier: Apache-2.0
"""Command line: ``thuztra-checks check returns.csv --tries N [--json]``.

``check --from-lean <id>.json`` reads daily returns from a QuantConnect/LEAN
backtest result instead of a CSV (see thuztra.lean).

``python -m thuztra`` runs the same command. Other subcommands: ``demo``
(the checks on bundled sample data), ``doctor`` (versions and fixes) and
``mcp`` (the MCP server, needs the ``mcp`` extra).

Exit codes (EXIT_*): 0 when the checks ran, whatever each check shows; 2 when
the input or the arguments could not be used; 3 on an internal error. The
exit code never encodes check outcomes. ``--json`` output follows
schemas/check-output.v1.json (JSON_SCHEMA_VERSION).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
from pathlib import Path

import numpy as np

from ._validate import InputError, refuse_prices
from . import __version__
from .lean import RUN_EXAMPLE as LEAN_RUN_EXAMPLE, returns_from_lean
from .report import check_report, report_data, run_checks


# What a usable file looks like. Errors about the layout point here.
FORMAT_FIX = ("Give a CSV file of numbers: an optional header row, an optional first date "
              "column, then one column of per-period returns (0.01 = 1%). For example: "
              "date,ret / 2024-01-02,0.0012 / 2024-01-03,-0.0040")
RUN_EXAMPLE = "thuztra-checks check returns.csv --tries 30"


def _parse_float(cell: str, row: int, col: int) -> float | None:
    """Float value of a cell, None for text. NaN/inf tokens raise."""
    try:
        v = float(cell)
    except ValueError:
        return None
    if not math.isfinite(v):
        raise InputError(f"row {row}, column {col} has a NaN or infinite value",
                         fix="Drop rows with missing values first (pandas: df.dropna()). "
                             "The first row of pct_change() is always NaN.")
    return v


def _parse_row(cells: list[str], row: int) -> list[float | None]:
    """``_parse_float`` of every cell. A row of finite numbers is read in one step."""
    try:
        values = list(map(float, cells))
    except ValueError:
        pass
    else:
        if math.isfinite(sum(values)):
            return values
    # Text, NaN, infinity, or a sum too large for a float: look at each cell.
    return [_parse_float(c.strip(), row, j + 1) for j, c in enumerate(cells)]


# Largest input file read, in bytes. Without a cap, /dev/zero or a huge file
# was read until the machine ran out of memory.
MAX_FILE_BYTES = 32 * 1024 * 1024


def _read_capped(path: str, what: str = "returns file") -> bytes:
    try:
        with open(path, "rb") as fh:
            data = fh.read(MAX_FILE_BYTES + 1)
    except OSError as exc:
        fix = (f"Check the path, then run: {RUN_EXAMPLE}" if what == "returns file" else
               "Check the path given to --trials-matrix: a CSV file with one column of "
               "returns per variant tried.")
        raise InputError(f"cannot read the {what} (missing, a folder, or no permission)",
                         fix=fix) from exc
    if len(data) > MAX_FILE_BYTES:
        raise InputError(f"the {what} is larger than 32 MiB",
                         fix="Use one row per period and one column per return series.")
    return data


def decode_csv_bytes(data: bytes, what: str = "returns file") -> list[str]:
    """Split file bytes into stripped text lines (UTF-8, optional BOM)."""
    if data.startswith(b"PK\x03\x04"):
        raise InputError(f"the {what} looks like an Excel workbook (.xlsx), not a CSV file",
                         fix="Export it as CSV: in Excel, File > Save As > CSV UTF-8; in "
                             "pandas, pd.read_excel(path).to_csv('returns.csv', index=False).")
    try:
        with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig") as fh:
            return [line.strip() for line in fh]
    except UnicodeDecodeError as exc:
        raise InputError(f"the {what} is not UTF-8 text",
                         fix="Save it as CSV UTF-8 (comma-separated plain text).") from exc


def read_csv_numbers(path: str, what: str = "returns file") -> list[list[float]]:
    """Read a comma-separated file into rows of floats (see ``parse_csv_lines``)."""
    return parse_csv_lines(decode_csv_bytes(_read_capped(path, what), what), what)


def _not_a_number(cell: str, row: int, col: int, what: str) -> InputError:
    """The error for a text cell in a data row. Never repeats the cell."""
    if ";" in cell or "\t" in cell:
        return InputError(f"the {what} seems to use semicolons or tabs between cells",
                          fix="Use commas between cells (pandas: "
                              "df.to_csv('returns.csv', index=False)).")
    if cell.endswith("%"):
        return InputError(f"row {row}, column {col} has a % sign",
                          fix="Write returns as plain numbers: 1.2% is 0.012.")
    return InputError(f"row {row}, column {col} is not a number", fix=FORMAT_FIX)


def parse_csv_lines(raw: list[str], what: str = "returns file") -> list[list[float]]:
    """Parse comma-separated text lines into rows of floats.

    Optional first column of labels (dates): detected when every row after
    the first has a non-numeric first cell. Optional header row: the first
    row is a header only if a cell outside the label column is non-numeric.
    No data row is ever dropped silently; any other non-numeric cell raises.
    Errors name rows and columns by their 1-based position in the file.
    """
    numbered = [(i + 1, line) for i, line in enumerate(raw) if line]
    if not numbered:
        raise InputError(f"the {what} has no data rows", fix=FORMAT_FIX)
    lines = [n for n, _ in numbered]
    cells = [line.split(",") for _, line in numbered]
    cells[0] = [c.strip() for c in cells[0]]        # float() ignores spaces around a number
    width = len(cells[0])
    for n, r in zip(lines, cells):
        if len(r) != width:
            raise InputError(
                f"row {n} has {len(r)} column{'s' if len(r) != 1 else ''}; row {lines[0]} "
                f"has {width}",
                fix="Every row needs the same number of comma-separated cells. Fill or drop "
                    "incomplete rows (pandas: df.dropna()).")
    # pandas to_csv writes an index: header row starts with an empty cell.
    index_header = width > 1 and cells[0][0] == ""
    rows = [_parse_row(r, n) for n, r in zip(lines[1:], cells[1:])]
    first_row = cells[0]
    body = rows if rows else [_parse_row(first_row, lines[0])]
    label = index_header or (width > 1 and all(r[0] is None for r in body))
    first = 1 if label else 0
    head = [None if c == "" else c for c in first_row[first:]]
    header = index_header or any(c is None or _parse_float(c, lines[0], j + 1 + first) is None
                                 for j, c in enumerate(head))
    data_lines, data_cells = lines[1:], cells[1:]
    if not header:
        rows = [_parse_row(first_row, lines[0])] + rows
        data_lines, data_cells = lines, cells
    if not rows:
        raise InputError(f"the {what} has no data rows", fix=FORMAT_FIX)
    for n, raw_row, r in zip(data_lines, data_cells, rows):
        if None in r:
            for j in range(first, width):
                if r[j] is None:
                    raise _not_a_number(raw_row[j].strip(), n, j + 1, what)
    if first:
        rows = [r[first:] for r in rows]
    arr = np.asarray(rows, dtype=float)
    if arr.shape[0] > 2:
        steps = np.diff(arr, axis=0)
        counting = np.flatnonzero(np.all(steps == 1.0, axis=0))
        if counting.size:
            raise InputError(f"column {int(counting[0]) + 1 + first} counts up by 1 on every "
                             "row; it looks like an index, not returns",
                             fix="Remove the index column (pandas: "
                                 "df.to_csv('returns.csv', index=False)).")
    return rows


def load_returns_csv(path: str) -> np.ndarray:
    """One column of returns, or two columns (date, return)."""
    x = returns_from_rows(read_csv_numbers(path))
    refuse_prices(x, "returns")
    return x


def returns_from_rows(rows: list[list[float]]) -> np.ndarray:
    """The single return column of parsed rows."""
    if len(rows[0]) != 1:
        raise InputError(f"the returns file has {len(rows[0])} value columns; it needs "
                         "exactly 1 (an optional date column first is fine)",
                         fix="Keep only the chosen strategy's return column. Pass the returns "
                             "of every variant as the trials matrix (--trials-matrix on the "
                             "command line, trials_matrix_csv_path in MCP), one column each.")
    return np.array([r[0] for r in rows], dtype=float)


def load_matrix_csv(path: str) -> np.ndarray:
    """T x N trial returns: numeric columns, optional header and date column."""
    m = np.array(read_csv_numbers(path, "trials matrix file"), dtype=float)
    refuse_prices(m, "trials matrix")
    return m


# The installed command. It is not `thuztra`: the desktop app owns that name.
COMMAND = "thuztra-checks"

EXIT_OK = 0
EXIT_BAD_INPUT = 2
EXIT_INTERNAL = 3
JSON_SCHEMA_VERSION = 1
ISSUES_URL = "https://github.com/thuztra/thuztra-checks/issues"

DEMO_DIR = Path(__file__).resolve().parent / "demo"
DEMO_TRIES = 8
DEMO_NOTE = ("demo: bundled sample data, not yours: 252 daily returns of the best of 8 "
             "made-up strategy variants (the 8 are in the trials matrix).")


class UsageError(Exception):
    """A command-line argument could not be used (argparse's error)."""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str):  # noqa: D102  (argparse hook)
        raise UsageError(message)


def _usage_fix(message: str) -> str:
    if "--tries" in message:
        return ("Pass how many strategy variants you tried in total, as a whole number: "
                f"{RUN_EXAMPLE}")
    return (f"Run: {RUN_EXAMPLE}  (or `{COMMAND} demo` to see it work on sample data; "
            f"`{COMMAND} --help` lists every option).")


def build_parser(prog: str = COMMAND) -> argparse.ArgumentParser:
    p = _Parser(
        prog=prog,
        description="Run published overfitting checks on a return series. "
                    "Each check is shown on its own.",
        epilog="Exit codes: 0 the checks ran (whatever each check shows), 2 bad input or "
               "arguments, 3 internal error. --json output: "
               "https://github.com/thuztra/thuztra-checks/blob/main/schemas/check-output.v1.json")
    p.add_argument("--version", action="version", version=f"{COMMAND} {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="run the checks on a returns CSV")
    c.add_argument("returns_csv", nargs="?", default=None,
                   help="CSV of per-period returns of the selected strategy")
    c.add_argument("--from-lean", metavar="RESULT_JSON", default=None,
                   help="read daily returns from a QuantConnect/LEAN backtest result "
                        "<id>.json instead of a returns CSV")
    c.add_argument("--tries", type=int, required=True,
                   help="how many strategy variants you tried (self-reported, not verified)")
    c.add_argument("--trials-matrix", default=None,
                   help="CSV of all trials' returns, time x trials (for PBO and White)")
    c.add_argument("--sharpe-variance", type=float, default=None,
                   help="variance of the trials' per-period Sharpe ratios (for DSR)")
    c.add_argument("--seed", type=int, default=0, help="bootstrap seed (default 0)")
    c.add_argument("--n-boot", type=int, default=5000, help="bootstrap samples")
    c.add_argument("--partitions", type=int, default=16, help="CSCV partitions S (even)")
    c.add_argument("--json", action="store_true",
                   help="print one JSON object (schemas/check-output.v1.json) instead of text")
    d = sub.add_parser("demo", help="run the checks on bundled sample data (no files needed)")
    d.add_argument("--json", action="store_true", help="print JSON instead of text")
    sub.add_parser("doctor", help="print the Python, package, MCP and uv versions, with fixes")
    sub.add_parser("mcp", help="run the MCP server on stdio (needs: pip install 'thuztra[mcp]')")
    return p


def _print_json(data: dict) -> None:
    sys.stdout.write(json.dumps({"schema_version": JSON_SCHEMA_VERSION, **data},
                                allow_nan=False) + "\n")


def _fail(code: int, kind: str, message: str, fix: str | None, as_json: bool) -> int:
    print(f"error: {message}", file=sys.stderr)
    if fix:
        print(f"fix: {fix}", file=sys.stderr)
    if as_json:
        _print_json({"error": {"code": kind, "message": message, "fix": fix}})
    return code


def _run(returns: np.ndarray, tries: int, matrix: np.ndarray | None, as_json: bool,
         **kwargs) -> None:
    if not as_json:
        sys.stdout.write(check_report(returns, tries, trial_matrix=matrix, **kwargs))
        return
    results = run_checks(returns, tries, trial_matrix=matrix, **kwargs)
    _print_json(report_data(results, tries, int(returns.size),
                            None if matrix is None else int(matrix.shape[1])))


def _check(args) -> None:
    if (args.returns_csv is None) == (args.from_lean is None):
        raise InputError("give exactly one of a returns CSV and --from-lean",
                         fix=f"Run: {RUN_EXAMPLE}  or: {LEAN_RUN_EXAMPLE}")
    if args.from_lean is not None:
        returns = returns_from_lean(args.from_lean)
    else:
        returns = load_returns_csv(args.returns_csv)
    matrix = load_matrix_csv(args.trials_matrix) if args.trials_matrix else None
    if args.tries < 1:
        raise InputError("--tries must be at least 1",
                         fix="--tries is how many strategy variants you tried in total, "
                             "e.g. --tries 30")
    _run(returns, args.tries, matrix, args.json, var_trial_sharpes=args.sharpe_variance,
         seed=args.seed, n_boot=args.n_boot, n_partitions=args.partitions)


def _demo(args) -> None:
    returns = load_returns_csv(str(DEMO_DIR / "returns.csv"))
    matrix = load_matrix_csv(str(DEMO_DIR / "trials.csv"))
    if not args.json:
        print(DEMO_NOTE)
    _run(returns, DEMO_TRIES, matrix, args.json)


def main(argv: list[str] | None = None, prog: str = COMMAND) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    as_json = "--json" in argv
    try:
        args = build_parser(prog).parse_args(argv)
    except UsageError as exc:
        return _fail(EXIT_BAD_INPUT, "bad_input", str(exc), _usage_fix(str(exc)), as_json)
    if args.command == "mcp":
        from .mcp_server import main as mcp_main
        return mcp_main()
    try:
        if args.command == "doctor":
            from .doctor import report
            sys.stdout.write(report())
        elif args.command == "demo":
            _demo(args)
        else:
            _check(args)
    except InputError as exc:
        return _fail(EXIT_BAD_INPUT, "bad_input", str(exc), exc.fix, as_json)
    except Exception as exc:  # noqa: BLE001  (a bug: say so, with where to report it)
        return _fail(EXIT_INTERNAL, "internal_error",
                     f"internal error ({type(exc).__name__}); the checks did not finish",
                     f"Please report it, with the command you ran, at {ISSUES_URL}", as_json)
    return EXIT_OK
