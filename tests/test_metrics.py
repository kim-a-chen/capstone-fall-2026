"""Checks on the scoring and feature code."""

import math

import pytest

from capstone.features import NBEST_FEATURES, nbest_features
from capstone.metrics import corpus_wer, normalize, normalize_zheng, oracle, unique_hyps, wer, word_errors


def test_normalize_is_symmetric_and_simple():
    assert normalize("Her's, the DOG!") == "hers the dog"
    assert normalize("don’t") == "dont"
    assert normalize(normalize("  A   b ")) == normalize("A b")


def test_normalize_zheng_keeps_apostrophes_and_composes():
    assert normalize_zheng("Don’t, STOP!") == "don't stop"
    for t in ["Her's the dog.", "it’s X-ray time", "plain words"]:
        assert normalize(normalize_zheng(t)) == normalize(t)


def test_word_errors_and_wer():
    assert word_errors("the cat sat", "the cat sat") == (0, 0, 0, 3)
    assert word_errors("the dog sat", "the cat sat") == (1, 0, 0, 3)
    assert word_errors("the sat", "the cat sat") == (0, 1, 0, 3)
    assert word_errors("the big cat sat", "the cat sat") == (0, 0, 1, 3)
    assert wer("", "the cat") == 1.0
    assert wer("the cat", "") == 1.0 and wer("", "") == 0.0


def test_corpus_wer_pools_errors_over_words():
    assert corpus_wer(["a b", "c d e f"], ["a x", "c d e f"]) == 1 / 6
    assert math.isnan(corpus_wer([], []))


def test_unique_hyps_and_oracle():
    hyps = ["the cat", "the cat", "a cat", "the cat sat"]
    assert unique_hyps(hyps) == ["the cat", "a cat", "the cat sat"]
    assert oracle(hyps, "the cat sat") == (0.0, 3)
    assert oracle(hyps, "the cat") == (0.0, 0)  # ties resolve to the lowest rank


def test_nbest_features_collapsed_and_diverse_lists():
    one = nbest_features(["the cat"] * 5, [-0.2] * 5)
    assert one["n_unique"] == 1 and one["mean_pairwise_wer"] == 0 and one["softmax_entropy"] == 0
    many = nbest_features(["the cat", "a cat", "the hat", "the cat", "the cat"], [-0.2, -0.3, -0.5, -0.2, -0.2])
    assert many["n_unique"] == 3 and 0 < many["mean_pairwise_wer"] <= 1 and 0 < many["softmax_entropy"] <= 1
    assert math.isnan(nbest_features(["the cat", "a cat"], None)["top1_score"])
    assert set(NBEST_FEATURES) <= set(many)


def test_list_shape_features_collapsed_and_diverse():
    from capstone.features import LIST_SHAPE_FEATURES, list_shape_features

    one = list_shape_features(["the cat sat"] * 5, ["DET", "NOUN", "VERB"])
    assert all(one[k] == 0 for k in LIST_SHAPE_FEATURES)
    many = list_shape_features(["the cat sat", "the dog sat", "the cat sat down"], ["DET", "NOUN", "VERB"])
    assert many["len_range"] == 1 and 0 < many["mean_pair_cer"] < 1
    assert many["share_dis_words"] == pytest.approx(1 / 3)  # only "cat" is disputed
    assert many["n_dis_content"] == 1 and many["max_dis_content"] == pytest.approx(0.5)  # 1 of 2 others disagrees on "cat"
