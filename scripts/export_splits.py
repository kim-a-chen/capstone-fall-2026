"""Write the speaker-disjoint split of SAP-Hypo5 as files in the dataset's own format.

Reads data/SAP-Hypo5/{train,dev,test}.json, assigns every utterance a split under the
``speaker-disjoint`` protocol (``capstone.data.assign_split``: train unchanged, 50 held-out test
speakers, the rest dev) and writes data/SAP-Hypo5-speaker-disjoint/{train,dev,test}.json with the
same records (``fname, input, scores, output``). Anything that reads SAP-Hypo5 files, including
``load_sap(split, data_dir=...)`` and Hugging Face ``load_dataset`` with ``data_files``, can read
these instead. The output stays under data/, which is not committed.

    uv run python scripts/export_splits.py [--n-test-speakers 50] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from capstone.data import DATA_DIR, SAP_DIR, SAP_SPLITS, assign_split, load_sap_all


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-test-speakers", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=DATA_DIR / "SAP-Hypo5-speaker-disjoint")
    a = ap.parse_args()

    rows = load_sap_all()
    new_split = dict(zip(rows["fname"], assign_split(rows, "speaker-disjoint", n_test_speakers=a.n_test_speakers, seed=a.seed)))
    records = [r for s in SAP_SPLITS for r in json.loads((Path(SAP_DIR) / f"{s}.json").read_text())]

    a.out_dir.mkdir(parents=True, exist_ok=True)
    for s in SAP_SPLITS:
        part = [r for r in records if new_split[r["fname"]] == s]
        (a.out_dir / f"{s}.json").write_text(json.dumps(part, ensure_ascii=False))
        speakers = rows.loc[rows.fname.isin({r["fname"] for r in part}), "speaker_id"].nunique()
        print(f"{s}: {len(part):6d} utterances, {speakers:4d} speakers -> {a.out_dir / f'{s}.json'}")
    (a.out_dir / "README.txt").write_text(
        f"Speaker-disjoint re-split of SAP-Hypo5 (capstone.data.assign_split, protocol 'speaker-disjoint', "
        f"n_test_speakers={a.n_test_speakers}, seed={a.seed}). Train is the published train; dev and test "
        f"share no speakers. Same record format as the published files. Derived data; do not redistribute.\n")


if __name__ == "__main__":
    main()
