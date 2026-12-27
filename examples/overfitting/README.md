<!-- SPDX-License-Identifier: Apache-2.0 -->
# Did the backtest find an edge, or did we just try 40 times?

I ran 40 moving-average strategies on a market that is pure luck. The best one made 31% over the test. If you hadn't seen the other 39, you might trade it.

This example compares those 40 runs, picks the winner and checks it for overfitting. Then it does the same on a market that has a real trend in it, so you can see what the checks say when there is something to find.

Both markets are synthetic. No real prices are used, and nothing here is trading advice.

## Run it

You need [uv](https://docs.astral.sh/uv/). It installs the exact versions we used.

```bash
git clone https://github.com/thuztra/thuztra-checks
cd thuztra-checks/examples/overfitting
uv run demo.py
```

The data is in `noise.csv` and `trend.csv`: 1,260 daily closes each, about five years.

## Step 1: compare the runs

This is the yearly Sharpe ratio (return divided by risk) of all 40 runs on the luck-only market. Each row is a fast average, each column a slow one.

```text
  fast\slow     30     40     50     75    100    125    150    200
          2   0.27   0.08   0.02  -0.00   0.02   0.22   0.20  -0.23
          5   0.49   0.21   0.22   0.23   0.18   0.21   0.13   0.06
         10   0.27  -0.10   0.08  -0.19   0.02   0.23   0.33  -0.07
         15  -0.35  -0.14   0.05  -0.39  -0.10   0.08   0.04  -0.03
         20  -0.21  -0.31  -0.36  -0.46  -0.03   0.03   0.08   0.04
```

The winner is 5/30 at 0.49. The middle run is at 0.04.

## Step 2: check the winner

| Check | Needs | Luck only | Real trend |
|---|---|---|---|
| Best run | | 5/30 days, Sharpe 0.49 | 10/75 days, Sharpe 1.78 |
| Probabilistic Sharpe | at least 0.95 | 0.843, fail | 1.000, pass |
| Luck check | at most 0.05 | 0.152, fail | 0.001, pass |
| Deflated Sharpe | at least 0.95 | 0.517, fail | 0.995, pass |
| White's Reality Check | at most 0.05 | 0.591, fail | 0.007, pass |
| Probability of overfitting (PBO) | at most 0.05 | 0.744, fail | 0.603, fail |
| Same strategy on five fresh years | | Sharpe -0.26 | Sharpe 2.01 |

The last row is the answer key. We made these markets, so we can make five more years of each and see what the winner does next. You can't do that with a real market, which is why the checks exist.

## Step 3: repeat it on 100 markets

One market proves little, so run 100 of each kind:

```bash
uv run demo.py --repeat 100
```

![How often the best of 40 runs passed each check](results.svg)

| The best run passed | Luck only | Real trend |
|---|---|---|
| Probabilistic Sharpe, ignores the 40 tries | 30 of 100 | 96 of 100 |
| Luck check, ignores the 40 tries | 29 of 100 | 94 of 100 |
| Deflated Sharpe | 2 of 100 | 62 of 100 |
| White's Reality Check | 3 of 100 | 75 of 100 |
| Probability of overfitting (PBO) | 0 of 100 | 1 of 100 |

The first two checks only see the winner. Nobody tells them about the other 39 runs, and they get fooled on about 3 luck-only markets in 10. Deflated Sharpe and White's Reality Check know about all 40, and that drops to 2 or 3 in 100.

Being strict costs something. Deflated Sharpe turned down 38 of the 100 markets where the trend was real.

PBO fails almost everywhere here, and that isn't a bug. It asks: if you pick the best run on half of the days, does it still land in the top half of the 40 on the other days? So it judges the way of picking, not the 10/75 run itself. On the trend market most of the 40 runs make money, so which one comes out on top is largely chance.

On the luck-only markets the middle winner had a Sharpe of 0.60 in the test and -0.03 on five fresh years. With a real trend it went from 1.56 to 1.16.

## Split it over machines

Every market has its own seed, so the work splits cleanly. Give each machine its own range:

```bash
uv run demo.py --repeat 100              # machine 1, seeds 0 to 99
uv run demo.py --repeat 100 --start 100  # machine 2, seeds 100 to 199
```

100 markets of each kind took 2 minutes 13 seconds with two processes on a busy laptop. We have not timed it on more than one machine.

## What this does not show

- Real prices are messier than these. The trend here was made to be findable by a moving average.
- The checks trust the number of tries you give them. If you ran 400 and say 40, they can't tell.
- Costs are 2 basis points for each unit traded, so a flip from long to short pays twice. There is no slippage model.
