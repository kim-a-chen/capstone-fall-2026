"""Checks on the meaning-error measure, on mock data; needs spaCy's small English model."""

import numpy as np
import pandas as pd
import pytest

from capstone.evaluate import evaluate, per_utterance
from capstone.metrics import normalize, normalize_zheng

spacy = pytest.importorskip("spacy")
try:
    spacy.load("en_core_web_sm")
except OSError:  # pragma: no cover
    pytest.skip("en_core_web_sm is not installed", allow_module_level=True)

from capstone.meaning import MeaningErrors, fluent  # noqa: E402


@pytest.fixture(scope="module")
def me():
    return MeaningErrors()


def table(me, hyp, ref, norm=normalize):
    return me.table([norm(hyp)], [norm(ref)]).iloc[0]


def test_content_word_swap_is_a_meaning_error(me):
    r = table(me, "I saw the doctor on Monday", "I saw the dentist on Monday")
    assert r.n_content_edits == 1 and r.meaning_error and r.meaning_error_fluent and r.silent_meaning_error


def test_function_word_slip_is_not(me):
    r = table(me, "I saw a dentist on Monday", "I saw the dentist on Monday")
    assert r.n_meaning_edits == 0 and not r.meaning_error


def test_inflection_and_spacing_and_apostrophes_are_artifacts(me):
    assert table(me, "she was walking home", "she walked home").n_meaning_edits == 0
    assert table(me, "the wood working class", "the woodworking class").n_meaning_edits == 0
    assert table(me, "dont go", "don't go", norm=normalize_zheng).n_meaning_edits == 0
    assert table(me, "do not go", "don't go", norm=normalize_zheng).n_meaning_edits == 0


def test_negation_pronoun_and_preposition_edits(me):
    assert table(me, "I do want to go", "I don't want to go").n_negation_edits == 1
    assert table(me, "he took his car", "she took her car").n_pronoun_edits >= 1
    assert table(me, "he took his car", "him took his car").n_pronoun_edits == 0  # same referent, case change
    assert table(me, "come back from the shop", "come back to the shop").n_preposition_edits == 1
    assert table(me, "put it on the table", "put it under the table").n_preposition_edits == 0  # not an opposing pair


def test_any_length_vs_fluent(me):
    truncated = table(me, "I need", "I need my medication at nine tonight")
    assert truncated.meaning_error and not truncated.meaning_error_fluent
    empty = table(me, "", "I need my medication at nine tonight")
    assert empty["empty"] and empty.meaning_error and not empty.meaning_error_fluent
    assert fluent(9, 10) and fluent(3, 4) and not fluent(2, 10)


def test_entity_edit(me):
    r = table(me, "call Sarah at four", "call Laura at four")
    assert r.n_content_edits == 1 and (r.entity_edit or r.meaning_error)  # name swap; the entity tag is a rough proxy


def test_plugs_into_evaluate(me):
    rows = pd.DataFrame({
        "hyps": [["I saw the doctor on Monday"] * 5, ["the cat sat"] * 5],
        "ref": ["I saw the dentist on Monday", "the cat sat"],
    })
    r = evaluate(rows, ["I saw the dentist on Monday", "a cat sat"], flags={"meaning": me.flags})
    assert r["meaning_error_top1"] == 0.5 and r["meaning_error_output"] == 0.0
    assert r["meaning_error_fixed"] == 0.5 and r["meaning_error_introduced"] == 0.0
    f = per_utterance(rows, flags={"meaning": me.flags})
    assert {"meaning_error_top1", "silent_meaning_error_output"} <= set(f.columns)
