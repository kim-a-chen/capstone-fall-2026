"""Checking the meaning-error measure against human judgements we did not make.

The measure (:mod:`capstone.meaning`) is our own definition. Nothing inside the project can say
whether it tracks what misleads a listener, so it is compared with two released sets of human
labels on typical speech (docs/meaning_errors_evidence.md):

* **HATS-en** (Sharma et al. 2026): 1,000 LibriSpeech references, each with two recogniser
  hypotheses and three human votes for the better transcript. A measure *agrees* with a pair when
  it prefers the hypothesis the readers preferred. Our flag is yes/no, so it is turned into a
  preference ladder: (1) if exactly one side has a fluent meaning error, the other wins; (2) else
  fewer meaning edits win; (3) else character error rate decides. Agreement is reported on the
  pairs each rung decides, and on all pairs with a tie counted as half.
* **PriMock57 clinical labels** ("WER is Unaware", Ufonia, IWSDS 2026): 175 doctor-patient
  utterance pairs, each labelled by two clinicians and resolved to no / minimal / significant
  impact on clinical understanding. Many hypotheses are fragments, so the flag compared with the
  clinicians is the any-length meaning error; the fluent-only flag is read on the fluent subset.

Intervals resample whole triplets (HATS-en) or whole calls (PriMock57), 1,000 times.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score

from .data import DATA_DIR
from .evaluate import speaker_bootstrap
from .meaning import MeaningErrors
from .metrics import cer, normalize_zheng, wer

HATS_CSV = DATA_DIR / "HATS-en" / "hats-en-systems.csv"
PRIMOCK_CSV = DATA_DIR / "wer-is-unaware" / "primock_data_final_outcomes.csv"


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def load_hats(path: Path | str = HATS_CSV) -> pd.DataFrame:
    """HATS-en triplets: normalized texts, the votes, who was preferred (1 or 2; 0 on a tie)."""
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    out = pd.DataFrame({"triplet_id": d["triplet_id"], "h1_votes": d["h1_votes"].astype(int), "h2_votes": d["h2_votes"].astype(int)})
    out["ref"], out["h1"], out["h2"] = (d[c].str.strip().map(normalize_zheng) for c in ("reference", "h1_text", "h2_text"))
    out["n_votes"] = out["h1_votes"] + out["h2_votes"]
    out["unanimous"] = (out["n_votes"] > 0) & ((out["h1_votes"] == 0) | (out["h2_votes"] == 0))
    out["preferred"] = np.select([out["h1_votes"] > out["h2_votes"], out["h2_votes"] > out["h1_votes"]], [1, 2], 0)
    out["either_correct"] = (out["h1"] == out["ref"]) | (out["h2"] == out["ref"])
    return out


def load_primock(path: Path | str = PRIMOCK_CSV) -> pd.DataFrame:
    """PriMock57 pairs: normalized texts, the two clinicians' labels and the resolved outcome (0, 1, 2)."""
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    labels = {"0": 0, "1": 1, "2": 2}
    out = pd.DataFrame({"id": d["composite_key"], "call_id": d["call_id"],
                        "ref": d["norm_ground_truth"].map(normalize_zheng), "hyp": d["norm_hypothesis"].map(normalize_zheng),
                        "clinician_a": d["clinician_a"].map(labels), "clinician_b": d["clinician_b"].map(labels),
                        "final_outcome": d["final_outcome"].map(labels)})
    if out["final_outcome"].isna().any():
        raise ValueError(f"unexpected final_outcome values: {sorted(set(d['final_outcome']) - set(labels))}")
    out["final_outcome"] = out["final_outcome"].astype(int)
    out["impact"] = out["final_outcome"] >= 1
    out["significant"] = out["final_outcome"] == 2
    return out


# --------------------------------------------------------------------------- #
# Scores per pair, and the preference ladder
# --------------------------------------------------------------------------- #
def score_pairs(me: MeaningErrors, refs: Sequence[str], hyps: Sequence[str]) -> pd.DataFrame:
    """Meaning-error table plus WER and CER for normalized pairs."""
    refs, hyps = list(refs), list(hyps)
    t = me.table(hyps, refs)
    t["cer"] = [cer(h, r) for h, r in zip(hyps, refs)]
    return t


def score_pick(sa: np.ndarray, sb: np.ndarray) -> np.ndarray:
    """Which side a 'lower is better' score prefers: 1, 2, or 0 on a tie."""
    sa, sb = np.asarray(sa, float), np.asarray(sb, float)
    return np.select([sa < sb, sb < sa], [1, 2], 0)


def ladder_pick(a: pd.DataFrame, b: pd.DataFrame, fallback: str | None = "cer") -> tuple[np.ndarray, np.ndarray]:
    """The preference ladder between score frames for hypothesis 1 (``a``) and 2 (``b``).

    Returns ``(pick, rung)``: rung 1 when exactly one side has a fluent meaning error (the other
    wins); rung 2 when the meaning-edit counts differ (fewer wins); rung 3 when ``fallback``
    decides; 0 when tied."""
    ha, hb = a["meaning_error_fluent"].to_numpy(bool), b["meaning_error_fluent"].to_numpy(bool)
    na, nb = a["n_meaning_edits"].to_numpy(int), b["n_meaning_edits"].to_numpy(int)
    pick, rung = np.zeros(len(a), int), np.zeros(len(a), int)
    r1 = ha != hb
    pick[r1], rung[r1] = np.where(hb[r1], 1, 2), 1
    r2 = ~r1 & (na != nb)
    pick[r2], rung[r2] = np.where(na[r2] < nb[r2], 1, 2), 2
    if fallback is not None:
        p3 = score_pick(a[fallback].to_numpy(float), b[fallback].to_numpy(float))
        r3 = ~r1 & ~r2 & (p3 != 0)
        pick[r3], rung[r3] = p3[r3], 3
    return pick, rung


def agreement_rate(pick: np.ndarray, preferred: np.ndarray, ties_half: bool = True) -> float:
    """Share of pairs where the pick is the side people preferred; a tie (pick 0) counts half."""
    pick, preferred = np.asarray(pick), np.asarray(preferred)
    if len(pick) == 0:
        return float("nan")
    hit = (pick == preferred).astype(float)
    return float((hit + 0.5 * (pick == 0)).mean() if ties_half else hit.mean())


def flag_agreement(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    """Precision, recall and Cohen's kappa of one yes/no flag against another."""
    p, t = np.asarray(pred, bool), np.asarray(true, bool)
    tp, fp, fn = int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum())
    return {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "kappa": float(cohen_kappa_score(t, p)) if 0 < t.sum() < len(t) else float("nan"), "rate": float(p.mean())}


# --------------------------------------------------------------------------- #
# The two checks
# --------------------------------------------------------------------------- #
def hats_check(df: pd.DataFrame, a: pd.DataFrame, b: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> dict:
    """Agreement with the readers' preference on the unanimous HATS-en pairs, for the ladder and for CER and WER,
    with triplet-resampled intervals; plus the two strata that explain where the fluent flag fails."""
    pref = df["preferred"].to_numpy(int)
    p_r1, _ = ladder_pick(a, b, fallback=None)
    p_full, rung = ladder_pick(a, b, fallback="cer")
    picks = {"fluent_flag": p_r1, "ladder": p_full, "cer": score_pick(a["cer"], b["cer"]), "wer": score_pick(a["wer"], b["wer"])}
    decided1 = rung == 1
    un = df["unanimous"].to_numpy(bool)
    U = np.flatnonzero(un)

    def rate(name, m):
        return agreement_rate(picks[name][m], pref[m])

    def stat(ix):
        ix = np.asarray(ix)
        d1 = ix[decided1[ix]]
        out = {"share_decided_by_fluent_flag": decided1[ix].mean(),
               "fluent_flag:decided": rate("fluent_flag", d1), "cer:same_pairs": rate("cer", d1),
               "fluent_flag_minus_cer:decided": rate("fluent_flag", d1) - rate("cer", d1)}
        for name in picks:
            out[f"{name}:all_ties_half"] = rate(name, ix)
        out["ladder_minus_cer:all"] = out["ladder:all_ties_half"] - out["cer:all_ties_half"]
        return out

    # where the fluent flag excused a wrong hypothesis only for its length (the non-flagged side still has a meaning edit)
    nonflagged_has_edit = np.where(p_r1 == 1, a["meaning_error"].to_numpy(bool), b["meaning_error"].to_numpy(bool))
    loophole, clean = un & decided1 & nonflagged_has_edit, un & decided1 & ~nonflagged_has_edit
    return {"n_triplets": int(len(df)), "n_unanimous": int(un.sum()), "pairs_with_a_correct_hypothesis": int(df["either_correct"].sum()),
            "bootstrap": speaker_bootstrap(np.arange(len(U)), lambda ix: stat(U[ix]), n=n_boot, seed=seed),
            "strata": {"length_loophole": {"n": int(loophole.sum()), "fluent_flag": rate("fluent_flag", loophole), "cer": rate("cer", loophole)},
                       "clean": {"n": int(clean.sum()), "fluent_flag": rate("fluent_flag", clean), "cer": rate("cer", clean)}}}


def primock_check(df: pd.DataFrame, s: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> dict:
    """The any-length flag against the clinicians' impact labels (agreement, recall on significant impact), the
    AUROC of the meaning-edit count against CER and WER, the fluent-only flag on the fluent subset, and the two
    clinicians' agreement with each other; call-resampled intervals."""
    impact, sig = df["impact"].to_numpy(bool), df["significant"].to_numpy(bool)
    any_edit, fl_flag, fluent = s["meaning_error"].to_numpy(bool), s["meaning_error_fluent"].to_numpy(bool), s["fluent"].to_numpy(bool)
    scores = {"n_meaning_edits": s["n_meaning_edits"].to_numpy(float), "cer": s["cer"].to_numpy(float), "wer": s["wer"].to_numpy(float)}

    def stat(ix):
        a = flag_agreement(any_edit[ix], impact[ix])
        out = {"kappa_any_length:impact": a["kappa"], "precision_any_length:impact": a["precision"],
               "recall_any_length:significant": flag_agreement(any_edit[ix], sig[ix])["recall"]}
        for name, sc in scores.items():
            out[f"auroc_{name}:impact"] = roc_auc_score(impact[ix], sc[ix])
        out["auroc_meaning_edits_minus_cer:impact"] = out["auroc_n_meaning_edits:impact"] - out["auroc_cer:impact"]
        return out

    return {"n": int(len(df)), "calls": int(df["call_id"].nunique()),
            "base_rates": {"impact": float(impact.mean()), "significant": float(sig.mean()), "fluent": float(fluent.mean()),
                           "wrong": float((s["wer"] > 0).mean()), "any_length_flag": float(any_edit.mean()), "fluent_flag": float(fl_flag.mean())},
            "clinicians_kappa": flag_agreement(df["clinician_a"] >= 1, df["clinician_b"] >= 1)["kappa"],
            "flags": {"any_length:impact": flag_agreement(any_edit, impact), "any_length:significant": flag_agreement(any_edit, sig),
                      "fluent:impact": flag_agreement(fl_flag, impact), "fluent_on_fluent_subset:impact": flag_agreement(fl_flag[fluent], impact[fluent]), "fluent_subset_n": int(fluent.sum())},
            "auroc": {name: {"impact": float(roc_auc_score(impact, sc)), "significant": float(roc_auc_score(sig, sc))} for name, sc in scores.items()},
            "bootstrap": speaker_bootstrap(df["call_id"].to_numpy(), stat, n=n_boot, seed=seed)}
