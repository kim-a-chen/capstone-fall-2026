"""Checks on the pipeline scoring (gate plus corrector as delivered transcripts) on mock rows; no data files needed."""

import numpy as np
import pandas as pd
import pytest

from capstone.pipeline import EXIT_ROWS, SETTINGS, delivered, exit_check, score_layer, standin_outputs, table, verdict


@pytest.fixture
def rows():
    # six utterances, three speakers; p is the gate's score (higher = more suspect)
    return pd.DataFrame({
        "id": list("abcdef"),
        "speaker_id": ["s1", "s1", "s2", "s2", "s3", "s3"],
        "hyps": [["the cat sat on the mat"] * 5,                                   # right, trusted
                 ["the dog ran home today", "the dog ran home", "a dog ran home today", "the dog ran home today", "the dog ran home today"],  # right, suspect
                 ["see you later then", "see you late then", "sea you later then", "see you later then", "see you later then"],  # wrong, suspect, fixable
                 ["I'm going home", "im going home", "going home", "I'm going home", "I'm going home"],   # wrong, short (3 words)
                 ["take the red pill now", "take the bed pill now", "take the red pill", "take the red pill now", "take the red pill now"],  # wrong, trusted
                 ["call me tomorrow morning please"] * 5],                         # right, suspect
        "ref": ["the cat sat on the mat", "the dog ran home today", "see you late then", "I'm going home now", "take the bed pill now", "call me tomorrow morning please"],
    })


@pytest.fixture
def p():
    return np.array([0.05, 0.6, 0.9, 0.7, 0.1, 0.55])


def test_delivered_routes_by_score_and_length(rows, p):
    out = ["the cat sat on the mat", "the dog ran home", "see you late then", "I'm going home now", "take the bed pill now", "call me tomorrow morning please"]
    d = delivered(rows, out, p, route=0.5, min_words=4)
    assert d["out_top1"].tolist() == rows.hyps.str[0].tolist()
    assert d["out_everything"].tolist() == out
    assert d["out_length_rule"].tolist()[3] == "I'm going home" and d["out_length_rule"].tolist()[4] == "take the bed pill now"  # short: top-1 kept
    routed = d["out_routed"].tolist()
    assert routed[0] == "the cat sat on the mat" and routed[4] == "take the red pill now"   # trusted: not sent to the corrector
    assert routed[1] == "the dog ran home" and routed[2] == "see you late then"             # suspect and long enough: corrected
    assert routed[3] == "I'm going home"                                                     # suspect but short: never corrected


def test_score_layer_settings_and_coverage(rows, p):
    out = ["the cat sat on the mat", "the dog ran home", "see you late then", "I'm going home now", "take the bed pill now", ""]
    r = score_layer(rows, out, p, normalizer="ours", n_boot=0)
    assert set(SETTINGS) <= set(r) and r["paired"] == {} and r["_n"] == {"utterances": 6, "speakers": 3}
    assert r["top1"]["wer_output"] == r["top1"]["wer_top1"] and r["top1"]["corrected_share"] == 0
    assert r["everything"]["fixed"] == pytest.approx(3 / 6) and r["everything"]["broken"] == pytest.approx(2 / 6)   # c, d, e fixed; b and f (emptied) broken
    assert r["everything"]["empty_output"] == pytest.approx(1 / 6) and r["routed"]["empty_output"] == pytest.approx(1 / 6)
    assert r["routed"]["corrected_share"] == pytest.approx(3 / 6)      # b, c and f are routed (f to an empty output)
    # at 80% coverage (5 of 6): the empty output is held back first, then the most suspect; no SemScore columns without the measure
    assert "wer@80%" in r["routed"] and "not_exact@80%" in r["routed"] and "semscore@80%" not in r["routed"]
    assert r["everything"]["wer@80%"] <= r["everything"]["wer_output"] + 1e-9


def test_intervals_and_exit_check(rows, p):
    out = ["the cat sat on the mat", "the dog ran home today", "see you late then", "I'm going home now", "take the bed pill now", "call me tomorrow morning please"]
    r = score_layer(rows, out, p, normalizer="ours", n_boot=20, thresholds={"abstain": 0.8, "route": 0.5, "min_words": 4})
    assert {"wer@80%:routed_minus_top1", "wer@80%:routed_minus_everything", "empty:routed_minus_top1"} <= set(r["paired"])
    for v in r["paired"].values():
        assert v["lo"] <= v["estimate"] <= v["hi"]
    th = r["at_threshold"]
    assert th["coverage_reached"] == pytest.approx(5 / 6) and th["corrected_share"] == pytest.approx(2 / 6)   # c abstained; b, f corrected
    ec = exit_check(r)
    assert list(ec["kind"]) == ["guard", "reported", "reported"]   # without the measure: the empty-rate guard, exact match and WER
    assert ec.index[0].startswith("empty rate") and ec.index[2].startswith("WER at 80%") and ec["verdict"].iloc[0] == "passes"
    t = table(r)
    assert list(t.index) == list(SETTINGS) and "WER@80" in t.columns


def test_verdicts():
    assert verdict({"lo": 0.01, "hi": 0.05}, "headline") == "holds" and verdict({"lo": 0.0, "hi": 0.05}, "headline") == "does not hold"   # SemScore: higher is better
    assert verdict({"lo": -0.05, "hi": -0.01}, "guard_higher") == "fails" and verdict({"lo": -0.05, "hi": 0.01}, "guard_higher") == "passes"
    assert verdict({"lo": 0.01, "hi": 0.05}, "guard") == "fails" and verdict({"lo": -0.01, "hi": 0.05}, "guard") == "passes"
    assert verdict({"lo": 0.1, "hi": 0.2}, "reported") == "reported"
    assert [k for k, _, _ in EXIT_ROWS][0] == "semscore@80%:routed_minus_top1"


def test_standins(rows):
    assert standin_outputs(rows, "top1") == rows.hyps.str[0].tolist()
    assert standin_outputs(rows, "reference") == rows.ref.tolist()
    assert standin_outputs(rows, "empty") == [""] * 6
    assert standin_outputs(rows, "oracle")[2] == "see you late then"
    with pytest.raises(ValueError):
        standin_outputs(rows, "best")


def test_a_score_flows_through(rows, p):
    # a stand-in for SemScore: the share of reference words present in the output (1 for the reference itself)
    def overlap(outputs, refs):
        return np.array([len(set(o.split()) & set(r.split())) / max(len(set(r.split())), 1) for o, r in zip(outputs, refs)])

    out = rows.ref.tolist()
    r = score_layer(rows, out, p, normalizer="ours", scores={"semscore": overlap}, n_boot=10)
    assert r["everything"]["semscore_output"] == 1.0 and r["top1"]["semscore_output"] < 1   # the reference as output scores 1
    assert r["everything"]["semscore_closer"] == pytest.approx(3 / 6) and r["everything"]["semscore_further"] == 0
    assert "semscore@80%" in r["routed"] and "semscore@80%:routed_minus_top1" in r["paired"]
    ec = exit_check(r)
    assert ec.loc[[i for i in ec.index if i.startswith("SemScore at 80%: gate+corrector minus gated top-1")][0], "kind"] == "headline"
    assert "SemScore@80" in table(r).columns
