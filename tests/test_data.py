"""Checks on the split protocols, on mock SAP-Hypo5 rows; no data files needed."""

import pandas as pd
import pytest

from capstone.data import assign_split, speaker_disjoint_split


@pytest.fixture
def rows():
    # 4 train speakers; 6 dev/test speakers of which 4 appear in both dev and test
    recs = [("t%d" % i, "train") for i in range(4) for _ in range(3)]
    recs += [("s%d" % i, "dev") for i in range(5) for _ in range(2)]
    recs += [("s%d" % i, "test") for i in range(1, 6) for _ in range(2)]
    return pd.DataFrame({"speaker_id": [s for s, _ in recs], "split": [sp for _, sp in recs]})


def test_published_protocol_returns_the_dataset_splits(rows):
    assert assign_split(rows, "published").equals(rows["split"])


def test_speaker_disjoint_keeps_train_and_separates_speakers(rows):
    sp = speaker_disjoint_split(rows, n_test_speakers=3, seed=0)
    assert (sp[rows.split == "train"] == "train").all()
    dev, test = set(rows.speaker_id[sp == "dev"]), set(rows.speaker_id[sp == "test"])
    assert len(test) == 3 and not (dev & test) and dev | test == {"s%d" % i for i in range(6)}
    assert sp.equals(speaker_disjoint_split(rows, n_test_speakers=3, seed=0))  # deterministic
    assert not sp.equals(speaker_disjoint_split(rows, n_test_speakers=3, seed=1))


def test_speaker_disjoint_needs_all_splits(rows):
    with pytest.raises(ValueError):
        speaker_disjoint_split(rows[rows.split != "dev"])
    with pytest.raises(ValueError):
        assign_split(rows, "random")
