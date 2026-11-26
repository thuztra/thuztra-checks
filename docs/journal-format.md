# Trial journal format, version 1

<!-- SPDX-License-Identifier: Apache-2.0 -->

A trial journal records every strategy variant you tried, so the number of
trials behind a backtest is written down instead of remembered. It is an
open format: any tool may read or write it.

## File

- Encoding: UTF-8.
- JSON Lines: one JSON object per line, one line per trial.
- Blank lines are ignored.
- Suggested extension: `.jsonl`.

## Fields

| Field      | Type                      | Required | Meaning |
|------------|---------------------------|----------|---------|
| `v`        | integer, must be `1`      | yes      | Format version. |
| `trial_id` | non-empty string          | yes      | Unique within the file. |
| `ts`       | string (ISO 8601)         | no       | When the trial ran, e.g. `2026-11-26T10:00:00Z`. |
| `params`   | object                    | no       | Parameter values of this variant. |
| `metrics`  | object of finite numbers  | no       | E.g. `{"sharpe": 0.08}` (per period). |
| `returns`  | array of finite numbers   | no       | Per-period returns of this trial. |
| `selected` | boolean                   | no       | `true` on the variant you picked. |
| `note`     | string                    | no       | Free text. |

No other fields are allowed in version 1. `NaN`, `Infinity` and `-Infinity`
tokens are rejected anywhere in the line.

## Example

```jsonl
{"v": 1, "trial_id": "ma-10-50", "params": {"fast": 10, "slow": 50}, "metrics": {"sharpe": 0.041}}
{"v": 1, "trial_id": "ma-20-100", "params": {"fast": 20, "slow": 100}, "metrics": {"sharpe": 0.063}, "selected": true}
```

## Trial count

The trial count is the number of lines (trials) in the journal. It is
**self-reported**: the file is written by you, so nothing proves it lists
every variant you tried. The `thuztra` library treats it that way and says
so in every report. A verified trial count needs the Thuztra app.

## Python

```python
from thuztra.journal import append_trial, read_journal, trial_count, returns_matrix

append_trial("trials.jsonl", {"trial_id": "ma-10-50", "params": {"fast": 10, "slow": 50}})
records = read_journal("trials.jsonl")
n = trial_count(records)
```
