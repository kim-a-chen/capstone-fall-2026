"""Checks on the corrector's prompts, candidates and output files. They need no model; one needs SAP-Hypo5 and is
skipped until the setup has downloaded it."""

import json

import pandas as pd
import pytest

from capstone.corrector import (EMPTY_AWARE_PROMPTS, MODES, ROW_SETS, build_examples, candidate_texts, checkpoints, is_hub_id,
                                merged_candidates, noise_examples, oracle_completion, postprocess, render_generative_prompt,
                                row_set, write_outputs)
from capstone.data import SAP_DIR
from capstone.evaluate import read_outputs

needs_sap = pytest.mark.skipif(not (SAP_DIR / "test.json").exists(), reason="data/SAP-Hypo5 not downloaded")


@pytest.fixture
def rows():
    return pd.DataFrame({
        "id": ["a.wav", "b.wav"],
        "hyps": [["Call my doctor now", "call my doctor now", "call my daughter now", "Call my doctor now", "Call my doctor now"],
                 ["I don't know", "I dont know", "I do know", "I don't know", "I don't know"]],
        "scores": [[-0.2, -0.2, -0.4, -0.2, -0.2], None],
        "ref": ["Call my doctor now!", "I don't know"],
    })


def test_candidates_are_merged_and_the_prompt_names_the_score(rows):
    assert merged_candidates(rows.hyps[0], rows.scores[0]) == [("call my doctor now", -0.2), ("call my daughter now", -0.4)]
    p = render_generative_prompt(rows.hyps[0], rows.scores[0])
    assert "Candidate 1 (recogniser score -0.20): call my doctor now" in p and "Candidate 3" not in p and p.endswith("Corrected transcript:\n")
    p = render_generative_prompt(rows.hyps[1], None)   # a corpus without scores gets no score text
    assert "score" not in p.lower().replace("recogniser candidates", "") and "Candidate 1: i don't know" in p and "Candidate 2: i do know" in p


def test_examples_keep_apostrophes_and_ids(rows):
    ex = build_examples(rows)
    assert list(ex.columns) == ["id", "prompt", "completion"] and ex.id.tolist() == ["a.wav", "b.wav"]
    assert ex.completion.tolist() == ["call my doctor now", "i don't know"]  # Zheng's policy: punctuation off, apostrophes kept
    je = build_examples(rows, "judge-editor")
    assert je.prompt[0].startswith("You are a Judge-Editor") and "Hypotheses:\n1. call my doctor now\n2. call my daughter now" in je.prompt[0]
    assert je.prompt[0].endswith("Corrected transcript:\n") and "score" not in je.prompt[0]


def test_role_prompts_and_the_judge_target(rows):
    jo, eo = build_examples(rows, "judge-only"), build_examples(rows, "editor-only")
    assert jo.prompt[0].startswith("You are a Judge for") and eo.prompt[0].startswith("You are an Editor for") and "empty line" in eo.prompt[0]
    assert jo.completion.tolist() == ["call my doctor now", "i don't know"]   # a candidate is exactly right: that one
    assert eo.completion.tolist() == ["call my doctor now", "i don't know"]   # the Editor's target is the reference
    assert oracle_completion(rows.hyps[0], "Call my daughter now please") == "call my daughter now"   # the closest candidate
    assert oracle_completion(rows.hyps[1], "I do not know") == "i do know"      # one word short beats one wrong and one short
    assert oracle_completion(rows.hyps[1], "I know") == "i don't know"          # a tie: the earlier candidate
    assert candidate_texts(rows) == [["call my doctor now", "call my daughter now"], ["i don't know", "i do know"]]
    assert set(EMPTY_AWARE_PROMPTS) == {"judge-editor", "editor-only"} and MODES == ("generate", "rerank", "rerank_all")


def test_noise_rows_have_empty_targets_and_the_prompt_being_trained(rows):
    refs = rows.ref.tolist() * 50
    noise = noise_examples(refs, 0.1, "judge-editor", seed=1)
    assert len(noise) == 10 and list(noise.columns) == ["id", "prompt", "completion"]
    assert (noise.completion == "").all() and noise.prompt.str.startswith("You are a Judge-Editor").all() and noise.id.str.startswith("noise-").all()
    assert len(noise_examples(refs, 0.0, "judge-editor")) == 0
    assert noise_examples(refs, 0.1, "generative").prompt.str.startswith("Determine what the speaker said").all()


def test_postprocess_cuts_a_loop_and_keeps_a_sentence():
    assert postprocess("call my doctor now\nCandidate 1: more text") == "call my doctor now"
    assert postprocess("i want to go to go to go to the shop") == "i want to go"  # cut where 'to go to' repeats
    assert postprocess("  no no no i said no  ") == "no no no i said no"
    assert postprocess("") == ""


def test_outputs_file_round_trips_and_carries_the_mode(rows, tmp_path):
    p = write_outputs(tmp_path / "run.jsonl", rows.id, ["call my doctor now", ""], [[-0.1, -0.2], []], mode="rerank")
    assert read_outputs(p, rows) == ["call my doctor now", ""]
    first = json.loads(p.read_text().splitlines()[0])
    assert first["token_logprobs"] == [-0.1, -0.2] and first["mode"] == "rerank"


def test_hub_ids_are_told_from_checkpoint_folders(tmp_path):
    assert is_hub_id("Qwen/Qwen2.5-3B-Instruct") and not is_hub_id(tmp_path) and not is_hub_id("data/corrector/base/final")


@needs_sap
def test_row_sets_have_the_documented_sizes():
    from capstone.corrector import sap_rows

    rows = sap_rows()
    sizes = {k: len(row_set(rows, k)) for k in ROW_SETS}
    assert sizes == {"train": 31123, "select": 479, "test_published": 2647, "test_speaker_disjoint": 1488, "eval": 3492}
    sel = set(row_set(rows, "select").id)
    assert not sel & set(row_set(rows, "test_published").id) and not sel & set(row_set(rows, "test_speaker_disjoint").id)
