# SPDX-License-Identifier: Apache-2.0
import pytest

from thuztra import InputError
from thuztra.journal import append_trial, read_journal, returns_matrix, trial_count, write_journal


def test_round_trip(tmp_path):
    p = tmp_path / "j.jsonl"
    append_trial(p, {"trial_id": "a", "params": {"x": 1}, "metrics": {"sharpe": 0.1},
                     "returns": [0.01, -0.02, 0.03, 0.0]})
    append_trial(p, {"trial_id": "b", "returns": [0.0, 0.01, 0.02, -0.01], "selected": True})
    recs = read_journal(p)
    assert trial_count(recs) == 2
    assert returns_matrix(recs).shape == (4, 2)


def test_rejects_nan_token_duplicate_and_unknown(tmp_path):
    p = tmp_path / "j.jsonl"
    p.write_text('{"v": 1, "trial_id": "a", "metrics": {"sharpe": NaN}}\n')
    with pytest.raises(InputError):
        read_journal(p)
    p.write_text('{"v": 1, "trial_id": "a"}\n{"v": 1, "trial_id": "a"}\n')
    with pytest.raises(InputError):
        read_journal(p)
    p.write_text('{"v": 1, "trial_id": "a", "extra": 1}\n')
    with pytest.raises(InputError):
        read_journal(p)
    p.write_text('{"v": true, "trial_id": "a"}\n')
    with pytest.raises(InputError):
        read_journal(p)
    p.write_text('{"v": 2, "trial_id": "a"}\n')
    with pytest.raises(InputError):
        read_journal(p)
    with pytest.raises(InputError):
        write_journal(p, [{"trial_id": "a", "returns": [float("nan")]}])
