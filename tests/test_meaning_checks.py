"""Checks on the preference ladder and agreement arithmetic, on mock data"""

import numpy as np
import pandas as pd
import pytest

from capstone.meaning_checks import agreement_rate, flag_agreement, ladder_pick, score_pick


def frame(fluent_flags, n_edits, cers):
    return pd.DataFrame({"meaning_error_fluent": fluent_flags, "n_meaning_edits": n_edits, "cer": cers})


def test_ladder_rungs():
    a = frame([True, False, False, False], [2, 1, 1, 1], [0.3, 0.2, 0.1, 0.2])
    b = frame([False, False, False, False], [0, 3, 1, 1], [0.1, 0.1, 0.3, 0.2])
    pick, rung = ladder_pick(a, b)
    assert list(rung) == [1, 2, 3, 0]          # fluent flag, edit count, CER, tie
    assert list(pick) == [2, 1, 1, 0]          # non-flagged side wins; fewer edits wins; lower CER wins
    pick_no_fallback, rung_no_fallback = ladder_pick(a, b, fallback=None)
    assert list(rung_no_fallback) == [1, 2, 0, 0] and pick_no_fallback[2] == 0


def test_score_pick_and_agreement():
    assert list(score_pick([0.1, 0.5, 0.2], [0.2, 0.1, 0.2])) == [1, 2, 0]
    assert agreement_rate([1, 2, 0, 1], [1, 2, 1, 2]) == pytest.approx((1 + 1 + 0.5 + 0) / 4)
    assert agreement_rate([1, 2, 0, 1], [1, 2, 1, 2], ties_half=False) == 0.5
    assert np.isnan(agreement_rate([], []))


def test_flag_agreement():
    a = flag_agreement([True, True, False, False], [True, False, False, False])
    assert a["precision"] == 0.5 and a["recall"] == 1.0 and 0 < a["kappa"] < 1 and a["rate"] == 0.5
    assert np.isnan(flag_agreement([True, True], [True, True])["kappa"])  # kappa undefined when the truth is constant
