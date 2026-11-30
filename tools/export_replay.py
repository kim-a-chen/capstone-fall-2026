"""Write app/public/replay.json: what the project's app shows for the sentences on the website.

    cd <the demo branch's folder>            # where the app and its prepared data are (README there: setup, --replay)
    uv run python <this folder>/tools/export_replay.py

The file is built with the app's own code (webapp/backend/service.py on the ``demo`` branch), so the website shows
exactly what the app shows:

    config     the gate's thresholds and the four example sentences
    examples   the four example sentences (development sentences of SAP-Hypo5)
    sample     a fixed sample of the test sentences that can be drawn, in the proportions of the outcomes
    outcomes   the outcomes in the sample, with how many of each

These are sentences from SAP-Hypo5 (MIT licence), credited on the site. Only this sample is published; nothing
from TORGO is included.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "app" / "public" / "replay.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo-dir", type=Path, default=Path.cwd(), help="the demo branch's folder (default: the current folder)")
    ap.add_argument("--sample", type=int, default=200, help="how many test sentences can be drawn on the site")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    backend = a.demo_dir / "webapp" / "backend"
    if not (backend / "service.py").exists():
        sys.exit(f"{backend} has no service.py: run this from the demo branch's folder, or pass --demo-dir")
    sys.path.insert(0, str(backend))
    import service
    from capstone.demo import OUTCOMES

    replay = service.Replay()
    if len(replay.rows) == 0:
        sys.exit("No test sentences are prepared in the demo folder: run its setup with --replay first.")
    examples = {ex["id"]: replay.draw(None, None, ex["id"]) for ex in replay.cfg["showcase"]}

    # a sample with each outcome in its share of the test set, at least one of each
    rng = np.random.default_rng(a.seed)
    outcome = replay.rows["outcome"].to_numpy()
    picked: list[int] = []
    for name in OUTCOMES:
        pool = np.flatnonzero(outcome == name)
        if len(pool):
            n = min(len(pool), max(1, round(a.sample * len(pool) / len(outcome))))
            picked += [int(i) for i in rng.choice(pool, n, replace=False)]
    sample = [replay.utterance(i) for i in sorted(picked)]
    counts = {name: sum(u["outcome"] == name for u in sample) for name in OUTCOMES}

    cfg = {k: replay.cfg[k] for k in ("gate", "route", "showcase")}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "config": {**cfg, "lead_clip": None, "precomputed": True},
        "examples": examples,
        "sample": sample,
        "outcomes": [{"outcome": k, "label": v, "n": counts[k]} for k, v in OUTCOMES.items() if counts[k]],
    }, ensure_ascii=False, indent=1))
    print(f"wrote {OUT}: {len(examples)} examples, {len(sample)} of {len(outcome)} test sentences")
    for k, v in OUTCOMES.items():
        if counts[k]:
            print(f"  {counts[k]:4d}  {v}")


if __name__ == "__main__":
    main()
