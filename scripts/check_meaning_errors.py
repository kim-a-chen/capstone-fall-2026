"""Check the meaning-error measure against released human judgements.

Runs the two checks in ``capstone.meaning_checks`` (HATS-en reader preferences; PriMock57 clinician
labels) and writes results/meaning_errors/human_labels.json. The data files are small public CSVs;
data/README.md has the download lines. Takes about a minute.

    uv run python scripts/check_meaning_errors.py [--bootstrap 1000]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from capstone.data import REPO_ROOT
from capstone.meaning import MeaningErrors
from capstone.meaning_checks import HATS_CSV, PRIMOCK_CSV, hats_check, load_hats, load_primock, primock_check, score_pairs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "meaning_errors" / "human_labels.json")
    a = ap.parse_args()
    for f in (HATS_CSV, PRIMOCK_CSV):
        if not f.exists():
            raise SystemExit(f"missing {f}; see data/README.md for the download lines")

    me = MeaningErrors()
    hats = load_hats()
    h = hats_check(hats, score_pairs(me, hats.ref, hats.h1), score_pairs(me, hats.ref, hats.h2), n_boot=a.bootstrap)
    prim = load_primock()
    p = primock_check(prim, score_pairs(me, prim.ref, prim.hyp), n_boot=a.bootstrap)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"hats_en": h, "primock57": p}, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))

    def iv(b, k):
        v = b[k]; return f"{v['estimate']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]"

    hb, pb = h["bootstrap"], p["bootstrap"]
    print(f"HATS-en: {h['n_unanimous']} unanimous pairs of {h['n_triplets']}")
    print(f"  fluent flag, on the pairs it decides ({hb['share_decided_by_fluent_flag']['estimate']:.0%}): {iv(hb, 'fluent_flag:decided')}  vs CER on the same pairs {iv(hb, 'cer:same_pairs')}")
    print(f"  ladder on all pairs (ties half): {iv(hb, 'ladder:all_ties_half')}  CER {iv(hb, 'cer:all_ties_half')}  WER {iv(hb, 'wer:all_ties_half')}  ladder minus CER {iv(hb, 'ladder_minus_cer:all')}")
    st = h["strata"]
    print(f"  length loophole: {st['length_loophole']['n']} pairs, fluent flag agrees {st['length_loophole']['fluent_flag']:.3f} vs CER {st['length_loophole']['cer']:.3f}; clean: {st['clean']['n']} pairs, {st['clean']['fluent_flag']:.3f} vs {st['clean']['cer']:.3f}")
    print(f"PriMock57: {p['n']} pairs from {p['calls']} calls; impact base rate {p['base_rates']['impact']:.3f}; clinicians agree at kappa {p['clinicians_kappa']:.3f}")
    print(f"  any-length flag vs impact: kappa {iv(pb, 'kappa_any_length:impact')}  precision {iv(pb, 'precision_any_length:impact')}  recall on significant {iv(pb, 'recall_any_length:significant')}")
    print(f"  AUROC vs impact: meaning edits {iv(pb, 'auroc_n_meaning_edits:impact')}  CER {iv(pb, 'auroc_cer:impact')}  WER {iv(pb, 'auroc_wer:impact')}  difference {iv(pb, 'auroc_meaning_edits_minus_cer:impact')}")
    print(f"  fluent flag recall on impact: {p['flags']['fluent:impact']['recall']:.3f} (fluent subset n={p['flags']['fluent_subset_n']})")
    print("saved", a.out)


if __name__ == "__main__":
    main()
