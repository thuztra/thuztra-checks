# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["thuztra==0.5.0", "numpy==2.2.6", "scipy==1.15.3"]
# ///
"""Did the backtest find an edge, or did we just try 40 times?

Two synthetic markets, five years of daily prices each. Neither is real data.
  noise.csv  pure luck, there is nothing to find
  trend.csv  a real trend is hidden in it

The same 40 moving-average strategies run on both. We pick the best one and ask
five published checks about it. Then we run the winner on five fresh years made
the same way, which is something you can only do with a synthetic market.

  uv run demo.py                          one market of each kind
  uv run demo.py --repeat 100             100 markets of each kind
  uv run demo.py --repeat 100 --start 100 the next 100, for a second machine
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from thuztra import (deflated_sharpe_ratio, luck_check, pbo_cscv,
                     probabilistic_sharpe_ratio, white_reality_check)

DAYS = 1260    # five years
COST = 0.0002  # 2 basis points for each unit traded
FAST = [2, 5, 10, 15, 20]
SLOW = [30, 40, 50, 75, 100, 125, 150, 200]
VARIANTS = [(f, s) for f in FAST for s in SLOW]
HERE = Path(__file__).parent


def make_prices(kind, seed, fresh=False):
    rng = np.random.default_rng([seed, kind == "trend"] + [1] * fresh)
    daily = rng.normal(0, 0.01, DAYS)
    if kind == "trend":  # a slow drift that changes direction now and then
        flips = rng.random(DAYS) < 1 / 120
        daily += 0.0015 * rng.choice([-1, 1]) * np.where(np.cumsum(flips) % 2, -1, 1)
    return 100 * np.exp(np.cumsum(daily))


def moving_average(prices, days):
    out = np.full(len(prices), np.nan)
    out[days - 1:] = np.convolve(prices, np.ones(days) / days, "valid")
    return out


def backtest(prices, fast, slow):
    """Daily returns: long when the fast average is above the slow one, else short."""
    signal = np.nan_to_num(np.sign(moving_average(prices, fast) - moving_average(prices, slow)))
    held = np.concatenate([[0.0], signal[:-1]])  # today's signal trades tomorrow
    returns = np.concatenate([[0.0], prices[1:] / prices[:-1] - 1])
    traded = np.abs(np.diff(held, prepend=0.0))
    return (held * returns - traded * COST)[max(SLOW):]  # same days for every variant


def sharpe(returns):
    return returns.mean(0) / returns.std(0, ddof=1)


def study(prices):
    runs = np.column_stack([backtest(prices, f, s) for f, s in VARIANTS])
    sharpes = sharpe(runs)
    best = int(sharpes.argmax())
    winner = runs[:, best]
    checks = {
        "Probabilistic Sharpe (ignores the 40 tries)": probabilistic_sharpe_ratio(winner),
        "Luck check (ignores the 40 tries)": luck_check(winner),
        "Deflated Sharpe": deflated_sharpe_ratio(winner, len(VARIANTS), sharpes.var(ddof=1)),
        "White's Reality Check": white_reality_check(runs),
        "Probability of overfitting (PBO)": pbo_cscv(runs),
    }
    return best, sharpes * np.sqrt(252), winner, checks


def fresh_sharpe(kind, seed, best):
    return sharpe(backtest(make_prices(kind, seed, fresh=True), *VARIANTS[best])) * np.sqrt(252)


def one_repeat(job):
    best, sharpes, _, checks = study(make_prices(*job))
    return [sharpes[best], fresh_sharpe(*job, best)] + [c.passed for c in checks.values()]


def load_prices(kind):
    path = HERE / f"{kind}.csv"
    if not path.exists():
        with path.open("w", newline="") as out:
            csv.writer(out).writerows([["day", "close"]] + [
                [i, f"{p:.4f}"] for i, p in enumerate(make_prices(kind, 0))])
    return np.loadtxt(path, delimiter=",", skiprows=1, usecols=1)


def show_one(kind):
    best, sharpes, winner, checks = study(load_prices(kind))
    print(f"\n{kind}.csv: yearly Sharpe of all {len(VARIANTS)} runs")
    print("  fast\\slow" + "".join(f"{s:>7}" for s in SLOW))
    for f, row in zip(FAST, sharpes.reshape(len(FAST), len(SLOW))):
        print(f"  {f:>9}" + "".join(f"{v:>7.2f}" for v in row))
    fast, slow = VARIANTS[best]
    print(f"  Best run: {fast}/{slow} days, Sharpe {sharpes[best]:.2f}, "
          f"total return {(np.prod(1 + winner) - 1) * 100:.0f}%. Middle run: {np.median(sharpes):.2f}.")
    for name, c in checks.items():
        print(f"  {'pass' if c.passed else 'FAIL'}  {name}: {c.value:.3f}, needs {c.direction} {c.cutoff:.2f}")
    print(f"  The same strategy on five fresh years: Sharpe {fresh_sharpe(kind, 0, best):.2f}")


def show_repeats(kind, start, count, workers):
    with ProcessPoolExecutor(workers) as pool:
        rows = np.array(list(pool.map(one_repeat, [(kind, s) for s in range(start, start + count)])), float)
    print(f"\n{kind}: {count} markets, seeds {start} to {start + count - 1}")
    print(f"  Middle Sharpe of the best run: {np.median(rows[:, 0]):.2f}. "
          f"On five fresh years: {np.median(rows[:, 1]):.2f}.")
    for name, passed in zip(study(make_prices(kind, start))[3], rows[:, 2:].sum(0)):
        print(f"  passed in {int(passed):>3} of {count}  {name}")


def main():
    parser = argparse.ArgumentParser(description="Compare 40 backtests and check the best one for overfitting.")
    parser.add_argument("--repeat", type=int, default=0, help="how many markets of each kind")
    parser.add_argument("--start", type=int, default=0, help="first seed, to split the work over machines")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    for kind in ("noise", "trend"):
        if args.repeat:
            show_repeats(kind, args.start, args.repeat, args.workers)
        else:
            show_one(kind)


if __name__ == "__main__":
    main()
