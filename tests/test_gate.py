"""Checks on the gate on mock rows; no data files needed."""

import numpy as np
import pandas as pd
import pytest

from capstone.gate import Gate, expected_calibration_error, simple_model, threshold_at_coverage


@pytest.fixture
def rows():
    rng = np.random.default_rng(0)
    recs = []
    for i in range(40):
        collapsed = i % 2 == 0
        top = f"word{i} is here now"
        hyps = [top] * 5 if collapsed else [top, f"word{i} was here now", f"word{i} is there now", top, top]
        scores = [-0.2 - 0.01 * i] * 5 if collapsed else [-0.4 - 0.01 * i, -0.5, -0.6, -0.4 - 0.01 * i, -0.4 - 0.01 * i]
        recs.append({"id": f"u{i}", "speaker_id": f"s{i % 4}", "hyps": hyps, "scores": scores, "ref": top if collapsed else f"word{i} was here now"})
    return pd.DataFrame(recs)


def test_fit_and_score_without_reference(rows):
    y = rows.hyps.str[0] != rows.ref  # collapsed lists are right, diverse ones wrong
    gate = Gate.fit(rows, y, model=simple_model, label="wrong")
    p = gate.score(rows.drop(columns=["ref"]))  # no reference needed to score
    assert p.shape == (40,) and ((0 <= p) & (p <= 1)).all()
    assert p[~y.to_numpy()].mean() < p[y.to_numpy()].mean()  # ranks the wrong ones higher


def test_decide_states(rows):
    y = rows.hyps.str[0] != rows.ref
    gate = Gate.fit(rows, y)
    gate.meta.update(abstain=0.9, route=0.5, min_words=4)
    d = gate.decide(rows)
    assert set(d) <= {"pass", "correct", "abstain"}
    gate.meta["abstain"] = 0.0
    assert (gate.decide(rows) == "abstain").all()
    gate.meta.update(abstain=2.0, route=0.0, min_words=99)
    assert (gate.decide(rows) == "pass").all()  # too short to route, never abstains


def test_save_load_roundtrip(rows, tmp_path):
    y = rows.hyps.str[0] != rows.ref
    gate = Gate.fit(rows, y, label="wrong", protocol="published")
    gate.save(tmp_path / "g.joblib")
    g2 = Gate.load(tmp_path / "g.joblib")
    assert g2.meta == gate.meta and g2.columns == gate.columns
    assert np.allclose(g2.score(rows), gate.score(rows))


def test_threshold_and_calibration():
    s = np.linspace(0, 1, 101)
    t = threshold_at_coverage(s, 0.8)
    assert abs((s < t).mean() - 0.8) < 0.02
    assert expected_calibration_error(np.array([0.1, 0.9, 0.1, 0.9]), np.array([0, 1, 0, 1])) == pytest.approx(0.1)
    assert expected_calibration_error(np.array([0.5, 0.5]), np.array([0, 1])) == pytest.approx(0.0)
