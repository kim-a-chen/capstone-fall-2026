"""The demo's view of one utterance and its tally (capstone.demo), the words in doubt (capstone.features) and the
listener's state (capstone.pipeline). Hand-made lists; no model and no data."""

import numpy as np
import pandas as pd
import pytest

from capstone.asr import build_list
from capstone.demo import layer_view, needs_corrector, outcome, tally
from capstone.features import disputed_counts, featurize
from capstone.pipeline import listener_state

T = dict(abstain=0.8, flag=0.5, route=0.5, min_words=4)


def test_disputed_counts_marks_substituted_and_deleted_words_only():
    counts = disputed_counts("turn on the kitchen lights", ["turn off the kitchen lights", "turn on the lights", "turn on the kitchen lights now"])
    assert counts.tolist() == [0, 1, 0, 1, 0]   # "on" substituted once, "kitchen" deleted once; an insertion marks nothing


def test_disputed_counts_empty_cases():
    assert disputed_counts("", ["a b"]).tolist() == []
    assert disputed_counts("a b", []).tolist() == [0, 0]
    assert disputed_counts("a b", [""]).tolist() == [0, 0]


def test_share_dis_words_is_the_share_of_marked_words():
    hyps = ["turn on the kitchen lights", "turn off the kitchen lights", "turn on the lights"]
    feats = featurize(pd.DataFrame([{"hyps": hyps, "scores": [-0.1, -0.2, -0.3]}]), ["share_dis_words"])
    assert feats["share_dis_words"].iloc[0] == pytest.approx((disputed_counts(hyps[0], hyps[1:]) > 0).mean())


@pytest.mark.parametrize("p, n_words, expected", [
    (0.80, 6, ("not_sure", False)),     # reaches abstain: held back, the corrector's answer is not used
    (0.79, 6, ("uncertain", True)),
    (0.50, 6, ("uncertain", True)),     # reaches flag and route
    (0.50, 3, ("uncertain", False)),    # too short for the corrector
    (0.49, 6, ("confident", False)),
])
def test_listener_state_at_its_thresholds(p, n_words, expected):
    assert listener_state(p, n_words, **T) == expected


def test_route_below_flag_sends_confident_transcripts_to_the_corrector():
    assert listener_state(0.2, 6, abstain=0.8, flag=0.5, route=0.1) == ("confident", True)
    assert listener_state(0.05, 6, abstain=0.8, flag=0.5, route=0.1) == ("confident", False)


HYPS = ["Turn on the kitchen lights.", "turn off the kitchen lights", "turn on the kitchen light"]
SCORES = [-0.2, -0.3, -0.4]


def test_view_confident_is_the_top_transcript_with_nothing_marked():
    v = layer_view(HYPS, SCORES, 0.1, None, **T)
    assert v["baseline"]["transcript"] == "turn on the kitchen lights"
    s = v["system"]
    assert (s["state"], s["transcript"], s["doubtful_words"], s["corrected"], s["original"]) == ("confident", "turn on the kitchen lights", [], False, None)
    assert [c["text"] for c in s["candidates"]] == ["turn on the kitchen lights", "turn off the kitchen lights", "turn on the kitchen light"]


def test_view_uncertain_marks_words_of_what_is_delivered():
    kept = layer_view(HYPS, SCORES, 0.6, "turn on the kitchen lights", **T)["system"]
    assert (kept["state"], kept["corrected"], kept["doubtful_words"]) == ("uncertain", False, [1, 4])
    changed = layer_view(HYPS, SCORES, 0.6, "turn off the kitchen lights", **T)["system"]
    assert (changed["transcript"], changed["corrected"], changed["original"]) == ("turn off the kitchen lights", True, "turn on the kitchen lights")
    assert changed["doubtful_words"] == [1, 4]   # marked against the other candidates, the top transcript among them
    assert (changed["changed_words"], kept["changed_words"]) == ([1], [])
    assert (kept["gate_decision"], kept["corrector"]["picked"], changed["corrector"]["picked"]) == ("correct", 0, 1)
    own = layer_view(HYPS, SCORES, 0.6, "turn on the kitchen lights now", **T)["system"]["corrector"]
    assert (own["used"], own["picked"], own["answer"]) == (True, None, "turn on the kitchen lights now")


def test_view_says_what_the_gate_decided_and_why_the_corrector_was_not_asked():
    def step(hyps, p):
        s = layer_view(hyps, None, p, None, **T)["system"]
        return s["gate_decision"], s["corrector"]["used"], s["corrector"]["why_not"]

    assert step(HYPS, 0.1) == ("deliver", False, "below_route")
    assert step(["turn it on"], 0.6) == ("deliver", False, "too_short")
    assert step(HYPS, 0.9) == ("hold_back", False, "held_back")
    declined = layer_view(HYPS, SCORES, 0.6, "", **T)["system"]
    assert (declined["gate_decision"], declined["corrector"]["used"], declined["corrector"]["declined"]) == ("correct", True, True)


def test_view_held_back_delivers_nothing_and_an_empty_answer_is_an_abstention():
    assert layer_view(HYPS, SCORES, 0.9, None, **T)["system"]["transcript"] is None
    declined = layer_view(HYPS, SCORES, 0.6, "", **T)["system"]
    assert (declined["state"], declined["transcript"], declined["sent_to_corrector"]) == ("not_sure", None, False)


def test_view_needs_the_corrector_only_where_routed():
    assert needs_corrector(HYPS, 0.6, **T) and not needs_corrector(HYPS, 0.4, **T) and not needs_corrector(HYPS, 0.9, **T)
    assert not needs_corrector(["turn it on"], 0.6, **T)
    with pytest.raises(ValueError):
        layer_view(HYPS, SCORES, 0.6, None, **T)


def test_outcomes():
    assert outcome("not_sure", False, True, True) == "held_back_error"
    assert outcome("not_sure", False, False, False) == "held_back_fine"
    assert outcome("confident", True, True, False) == "fixed"
    assert outcome("uncertain", True, False, True) == "introduced"
    assert outcome("confident", True, True, True) == "changed_other"
    assert outcome("uncertain", False, True, True) == "flagged_error"
    assert outcome("confident", False, True, True) == "missed"
    assert outcome("confident", False, False, False) == "delivered_fine"


def test_tally_counts_what_is_delivered_and_held_back():
    f = pd.DataFrame({
        "p":           [0.1, 0.2, 0.3, 0.4, 0.9],
        "top1_score":  [-0.9, -0.1, -0.2, -0.3, -0.4],      # the recogniser's own score would hold back the first
        "error_top1":  [False, True, True, False, True],
        "error_layer": [False, False, True, True, True],
        "changed":     [False, True, False, True, False],
        "empty":       [False] * 5,
    })
    t = tally(f, 0.8)
    assert (t["delivered"], t["held_back"]) == (4, 1)
    assert t["rate"] == {"recogniser_alone": 0.6, "own_score": 0.75, "gate": 0.5, "layer": 0.5}
    assert t["count"] == {"errors_recogniser_alone": 3, "errors_delivered": 2, "errors_held_back": 1, "changed": 2, "fixed": 1, "introduced": 1}
    assert tally(f, 1.0)["rate"]["gate"] == 0.6


def test_build_list_keeps_the_best_five_beams_and_merges_spellings():
    texts = ["Hello there.", "hello there", "Hello, there!", "yellow there", "hello their", "hollow there", "hello bear"]
    scores = [-0.1, -0.2, -0.3, -0.4, -0.5, -0.6, -0.05]
    hyps, s = build_list(texts, scores)
    assert hyps == ["hello bear", "Hello there.", "yellow there"]     # the five best beams hold three distinct transcripts
    assert s == [-0.05, -0.1, -0.4]
    assert np.all(np.diff(s) <= 0)
