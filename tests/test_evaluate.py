"""Checks on the evaluation module on mock data."""

import json

import numpy as np
import pandas as pd
import pytest

from capstone.evaluate import aggregate, by_group, evaluate, oracle_outputs, per_utterance, read_outputs, speaker_bootstrap, wer_at, wer_stat


@pytest.fixture
def rows():
    return pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "speaker_id": ["s1", "s1", "s2", "s3"],
            "hyps": [
                ["the cat sat", "the cat sat", "a cat sat", "the cat sat", "the cat sat"],  # top-1 right
                ["the dog ran", "the dog rang", "a dog ran", "the dog ran", "the dog ran"],  # top-1 right
                ["see you later", "see you late", "sea you later", "see you later", "see you later"],  # wrong, fixable at rank 1
                ["I'm going home", "im going home", "going home", "I'm going home", "I'm going home"],  # wrong everywhere
            ],
            "ref": ["The cat sat.", "the dog ran", "see you late", "I'm going home now"],
        }
    )


def test_top1_scoring_and_split(rows):
    r = evaluate(rows)
    assert r["normalizer"] == "ours" and r["n"] == 4
    assert r["noerr_n"] == 2 and r["err_n"] == 2
    assert r["exact_top1"] == 0.5 and r["wer_output"] == r["wer_top1"]
    assert r["changed"] == 0 and r["fixed"] == 0 and r["broken"] == 0
    assert r["wer_oracle"] < r["wer_top1"]  # row c is fixable by selection


def test_output_fixed_and_broken(rows):
    outputs = ["the cat sat", "the cat ran", "see you late", "I'm going home now"]  # breaks b, fixes c and d
    r = evaluate(rows, outputs)
    assert r["fixed"] == 0.5 and r["broken"] == 0.25 and r["changed"] == 0.75
    assert r["wer_output"] < r["wer_top1"] and r["oracle_gap_captured"] >= 1  # row d is fixed by rewriting, matching the oracle
    assert r["noerr_wer_output"] > 0  # the broken row shows up as WER on the NoErr rows


def test_flags_are_reported_for_top1_and_output(rows):
    flag = lambda outs, refs: np.array([o.split()[0] != r.split()[0] for o, r in zip(outs, refs)])  # first word differs
    r = evaluate(rows, ["the cat sat", "a dog ran", "see you late", "I'm going home now"], flags={"firstword": flag})
    assert r["firstword_top1"] == 0 and r["firstword_output"] == 0.25
    assert r["firstword_introduced"] == 0.25 and r["firstword_fixed"] == 0


def test_normalizers_agree_here(rows):
    ours, zheng = evaluate(rows, normalizer="ours"), evaluate(rows, normalizer="zheng")
    assert ours["err_n"] == zheng["err_n"]
    assert ours["wer_top1"] == pytest.approx(zheng["wer_top1"])


def test_oracle_outputs_are_raw_hypotheses(rows):
    assert oracle_outputs(rows) == ["the cat sat", "the dog ran", "see you late", "I'm going home"]


def test_by_group_and_bootstrap(rows):
    f = per_utterance(rows)
    g = by_group(f, rows["speaker_id"])
    assert set(g.index) == {"s1", "s2", "s3"} and g.loc["s1", "n"] == 2
    b = speaker_bootstrap(rows["speaker_id"], wer_stat(f), n=50, seed=1)
    assert b["wer_top1"]["lo"] <= b["wer_top1"]["estimate"] <= b["wer_top1"]["hi"]
    assert b["wer_output_minus_top1"]["estimate"] == 0


def test_wer_at_holds_back_least_confident_and_empty():
    err, n_ref, conf = np.array([0, 5, 0, 0]), np.array([3, 5, 3, 3]), np.array([0.9, 0.95, 0.5, 0.6])
    assert wer_at(conf, err, n_ref, 0.5) == 5 / 8  # the bad row is the most confident
    assert wer_at(conf, err, n_ref, 0.5, empty=np.array([False, True, False, False])) == 0  # empty held back first


def test_read_outputs_aligns_by_id(rows, tmp_path):
    p = tmp_path / "model.jsonl"
    p.write_text("\n".join(json.dumps({"id": i, "output": i.upper()}) for i in ["d", "c", "b", "a", "zzz"]))
    assert read_outputs(p, rows) == ["A", "B", "C", "D"]
    p.write_text(json.dumps([{"id": "a", "output": "x"}]))
    with pytest.raises(ValueError, match="3 rows have no output"):
        read_outputs(p, rows)
