"""Set up everything the demo needs on a new machine (README.md).

    uv run python scripts/setup_demo.py              # quick: what the presentation shows
    uv run python scripts/setup_demo.py --replay     # and every test utterance, for the replay
    uv run python scripts/setup_demo.py --torgo      # and every TORGO clip in scope, for the audio part
    uv run python scripts/setup_demo.py --full       # both

Nothing the demo shows is stored in the repository: no transcript, no recording, no trained model. This script
fetches or rebuilds each piece, and can be run again: a step whose result is already on disk is skipped, and the
long steps continue where they stopped.

    1. SAP-Hypo5 (the benchmark's candidate lists, 30 MB)        from Hugging Face
    2. the gate                                                  trained here from SAP-Hypo5, a minute or two
    3. the corrector's adapter (120 MB)                          from Hugging Face (``--adapter`` for another source)
    4. TORGO recordings                                          from the University of Toronto
    5. candidate lists for the TORGO clips                       decoded here with both recognisers
    6. the corrector's answers                                   generated here
    7. the files the page reads (data/demo/)                     written from all of the above
    8. the page's packages                                       npm install

The recognisers (Whisper large-v2 as released and the one tuned on SAP speech, 3 GB each) and the corrector's base
model (Qwen2.5-3B-Instruct, 6 GB) are downloaded from Hugging Face by steps 5 and 6 the first time.

The four setups differ in how much is prepared, not in what the system is:

                test-set replay                               from audio
    quick       the four chosen utterances                    four chosen clips; one TORGO archive (1.1 GB)
    --replay    all 2,647 test utterances: any can be drawn   as quick
    --torgo     as quick                                      every sentence of the four speakers in scope (458),
                                                              clips drawn per outcome; both archives (3.6 GB)
    --full      as --replay                                   as --torgo

In every setup the audio part also takes a recording you upload. The setups add up: what an earlier run prepared
stays, so ``--replay`` now and ``--torgo`` later leaves the machine as ``--full`` would. ``--replay`` takes about an
hour on a laptop (about 2 s per utterance for the corrector) and ``--torgo`` about two (about 6 s per clip and
recogniser to decode, then the corrector).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import jiwer
import pandas as pd

from capstone import torgo
from capstone.corrector import RUNS_DIR, row_set, sap_rows
from capstone.data import DATA_DIR, REPO_ROOT, SAP_DIR
from capstone.demo import layer_view, needs_corrector, outcome, tally
from capstone.evaluate import per_utterance
from capstone.metrics import normalize
from capstone.pipeline import FINAL_GATE, MODELS_DIR, delivered, load_gate

# ---- What is fetched -------------------------------------------------------------------------------------------
SAP_REPO = "xiuwenz2/SAP-Hypo5"
ADAPTER_REPO = "kim-a-chen/judge-editor-qwen2.5-3b-sap"   # the Hugging Face model repository that holds the Judge-Editor adapter
ADAPTER_DIR = RUNS_DIR / "judge_editor_3b" / "final"
CORRECTOR_MODE = "rerank_all"

# ---- What is shown ---------------------------------------------------------------------------------------------
# The utterances the test-set replay is presented with, in order: one per decision of the gate, and for the
# corrector both a confident result and one still delivered as uncertain. Ids are SAP-Hypo5 file names. Spoken
# commands, so they read as one setting.
SHOWCASE = {
    "pass": "79dc1110-bef7-414c-24af-08dcbcb70931_636_8607.wav",
    "correct": "e28286b0-a156-459a-b2f2-08db6e8bdba4_576_1866.wav",
    "correct_unsure": "93bbf306-cb27-4be5-e7ff-08dbe60d97fb_574_3250.wav",
    "hold_back": "fb9c683c-41a5-486c-ae6a-08dc945c48db_648_6549.wav",
}
SHOWCASE_LABELS = {"pass": "The gate passes it", "correct": "The gate sends it to the corrector",
                   "correct_unsure": "Sent to the corrector, still unsure", "hold_back": "The gate holds it back"}
# The TORGO clips the audio part is presented with, in order: delivered as it is; a fluent wrong sentence the
# corrector repairs (the lead clip: a mild speaker, and the same happens on both recognisers); a wrong sentence
# delivered as uncertain with the doubtful words marked; a fluent wrong sentence held back. All from the two women
# in scope, so the quick setup needs one archive.
TORGO_CLIPS = ("F03_Session1_0150", "F04_Session2_0120", "F03_Session3_0122", "F03_Session3_0105")
TORGO_LEAD = "F04_Session2_0120"
SAP_ROUTE = 0.1      # the route threshold chosen for SAP-Hypo5 lists
TORGO_ROUTE = 0.5    # the gate's own: the setting the transfer result was read at
RECOGNISERS = ("plain", "sap_tuned")
CLIP_ORDER = ("delivered_fine", "fixed", "flagged_error", "missed", "held_back_error")   # with --torgo: drawn per outcome

DEMO_DIR = DATA_DIR / "demo"
WORK_DIR = DEMO_DIR / "work"      # candidate lists and answers produced here, kept so a rerun continues


def step(n: int, text: str) -> None:
    print(f"\n[{n}/8] {text}", flush=True)


# ---- 1 to 4: downloads and the gate ----------------------------------------------------------------------------
def fetch_sap() -> None:
    if (SAP_DIR / "test.json").exists():
        return print("already here")
    from huggingface_hub import snapshot_download

    snapshot_download(SAP_REPO, repo_type="dataset", local_dir=SAP_DIR)


def train_gate() -> None:
    if (MODELS_DIR / f"{FINAL_GATE}_published.joblib").exists():
        return print("already here")
    subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "train_gate.py"), "--protocol", "published", "--model", "boosted",
                    "--features", "nbest+shape", "--label", "meaning_error", "--bootstrap", "100",
                    "--out-dir", str(WORK_DIR / "gate")], check=True)


def fetch_adapter(source: str) -> None:
    if (ADAPTER_DIR / "adapter_model.safetensors").exists() and (ADAPTER_DIR / "run.json").exists():
        return print("already here")
    if not source:
        sys.exit("No source for the corrector's adapter: set ADAPTER_REPO in scripts/setup_demo.py or pass --adapter "
                 "<Hugging Face repository or local folder>.")
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    if Path(source).is_dir():
        for f in Path(source).iterdir():
            if f.is_file():
                shutil.copy2(f, ADAPTER_DIR / f.name)
    else:
        from huggingface_hub import snapshot_download

        snapshot_download(source, local_dir=ADAPTER_DIR)
    if not (ADAPTER_DIR / "run.json").exists():
        sys.exit(f"{source} has no run.json: the record of the training run that names the base model and the prompt.")


def fetch_torgo(archives: list[str], archive_dir: Path | None) -> None:
    """Download each archive and unpack the prompts and recordings of the speakers in scope (not the video,
    articulatory or alignment files, which the demo does not use)."""
    torgo.TORGO_DIR.mkdir(parents=True, exist_ok=True)
    for key in archives:
        speakers = [s for s in torgo.SEVERITY if torgo.archive_of(s) == key]
        if all((torgo.TORGO_DIR / s / ".unpacked").exists() for s in speakers):
            print(f"{torgo.ARCHIVES[key]}: already unpacked")
            continue
        path = (archive_dir or torgo.TORGO_DIR) / torgo.ARCHIVES[key]
        if not path.exists():
            download(f"{torgo.BASE_URL}/{torgo.ARCHIVES[key]}", path)
        print(f"unpacking {', '.join(speakers)} from {path.name} (a few minutes)", flush=True)
        with tarfile.open(path, "r|bz2") as tar:
            for m in tar:
                parts = Path(m.name).parts
                if m.isfile() and len(parts) == 4 and parts[0] in speakers and parts[2] in ("prompts", "wav_headMic", "wav_arrayMic"):
                    target = torgo.TORGO_DIR.joinpath(*parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(m) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
        for s in speakers:
            (torgo.TORGO_DIR / s / ".unpacked").touch()


def download(url: str, path: Path) -> None:
    """Download to ``path``, continuing a partial file, with a progress line."""
    part = path.with_suffix(path.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req) as r, open(part, "ab" if have and r.status == 206 else "wb") as f:
        if r.status != 206:
            have = 0
        total = have + int(r.headers.get("Content-Length", 0))
        t0 = last = time.time()
        while chunk := r.read(1 << 20):
            f.write(chunk)
            have += len(chunk)
            if time.time() - last > 5:
                last = time.time()
                print(f"  {path.name}: {have / 1e6:,.0f} of {total / 1e6:,.0f} MB ({(time.time() - t0) / 60:.0f} min)", flush=True)
    part.rename(path)


# ---- 5 and 6: candidate lists and the corrector's answers ------------------------------------------------------
def read_lines(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def decode(utts: pd.DataFrame, name: str) -> pd.DataFrame:
    """The candidate list of each utterance under one recogniser, by the recipe of ``capstone.asr``. Rows already
    in the work file are not decoded again."""
    from capstone.asr import Recognizer, load_audio

    path = WORK_DIR / f"torgo_rows_{name}.jsonl"
    done = {r["id"] for r in read_lines(path)}
    todo = utts[~utts["id"].isin(done)]
    if len(todo):
        print(f"{name}: decoding {len(todo)} clips", flush=True)
        rec = Recognizer(name)
        with open(path, "a") as f:
            for i, r in enumerate(todo.itertuples(), 1):
                row = rec.nbest(load_audio(r.audio))
                f.write(json.dumps({"id": r.id, "speaker_id": r.speaker_id, "severity": r.severity, "ref": r.ref, "audio": r.audio,
                                    "hyps": row["hyps"], "scores": row["scores"]}) + "\n")
                f.flush()
                if i % 25 == 0:
                    print(f"  {i} of {len(todo)}", flush=True)
        del rec
    rows = pd.DataFrame(read_lines(path))
    return rows[rows["id"].isin(set(utts["id"]))].sort_values("id").reset_index(drop=True)


class Corrector:
    """The Judge-Editor, loaded on first use (half precision with the adapter merged, as the backend runs it)."""

    def __init__(self):
        self.loaded = None

    def answer(self, rows: pd.DataFrame, batch: int = 8) -> list[str]:
        from capstone.corrector import load_model, resolve_run, run_rows

        if self.loaded is None:
            info = resolve_run(ADAPTER_DIR)
            tok, model = load_model(info["model"], adapter=info["adapter"], load_in_4bit=info["load_in_4bit"], half=True)
            self.loaded = (tok, model.merge_and_unload(), info)
        tok, model, info = self.loaded
        out, _ = run_rows(model, tok, rows, info["prompt"], info["chat_template"], CORRECTOR_MODE, info["max_new_tokens"] or 64, batch)
        return out


def answers(rows: pd.DataFrame, gate, route: float, name: str, corrector: Corrector) -> list[str]:
    """The corrector's answer for every row the gate's score and the length rule send to it (an empty string for
    the rest, where no answer is read). Answers already in the work file are not generated again."""
    t = gate.meta
    path = WORK_DIR / f"answers_{name}.jsonl"
    have = {r["id"]: r["output"] for r in read_lines(path)}
    p = gate.score(rows[["hyps", "scores"]])
    sent = [bool(pi >= route and len(normalize(h[0]).split()) >= t["min_words"]) for pi, h in zip(p, rows["hyps"])]
    todo = rows[[s and i not in have for s, i in zip(sent, rows["id"])]]
    if len(todo):
        print(f"{name}: the corrector answers {len(todo)} utterances", flush=True)
        with open(path, "a") as f:
            for start in range(0, len(todo), 64):
                chunk = todo.iloc[start : start + 64]
                for i, o in zip(chunk["id"], corrector.answer(chunk)):
                    have[i] = o
                    f.write(json.dumps({"id": i, "output": o}) + "\n")
                f.flush()
                print(f"  {min(start + 64, len(todo))} of {len(todo)}", flush=True)
    return [have[i] if s else "" for s, i in zip(sent, rows["id"])]


# ---- 7: the files the page reads -------------------------------------------------------------------------------
def scored(rows: pd.DataFrame, outputs: list[str], gate, route: float, flags: dict) -> pd.DataFrame:
    """``rows`` with the gate's score, the layer's view and the meaning-error flags of the top transcript and of
    what the layer delivers."""
    t = gate.meta
    d = rows.reset_index(drop=True).copy()
    d["output"] = outputs
    d["p"] = gate.score(d[["hyps", "scores"]])
    routed = delivered(d, outputs, d["p"].to_numpy(), route, t["min_words"])["out_routed"].tolist()
    f = per_utterance(d, routed, "zheng", flags)
    views = [layer_view(h, s, p, o, abstain=t["abstain"], flag=t["route"], route=route, min_words=t["min_words"])
             for h, s, p, o in zip(d["hyps"], d["scores"], d["p"], d["output"])]
    for col, key in (("state", "state"), ("corrected", "corrected"), ("doubtful", "doubtful_words"), ("delivered", "transcript")):
        d[col] = [v["system"][key] for v in views]
    d["sent"] = [v["system"]["corrector"]["used"] for v in views]
    d["top1"] = [v["baseline"]["transcript"] for v in views]
    d["top1_score"] = [float(s[0]) for s in d["scores"]]
    d["error_top1"], d["error_layer"] = f["meaning_error_top1"].to_numpy(), f["meaning_error_output"].to_numpy()
    d["fluent_error_top1"] = f["meaning_error_fluent_top1"].to_numpy()
    d["changed"], d["empty"] = f["changed"].to_numpy(), f["empty"].to_numpy()
    d["top1_right"], d["ref_z"] = f["top1_correct"].to_numpy(), f["ref_n"].to_numpy()
    d["outcome"] = [outcome(s, c, a, b) for s, c, a, b in zip(d["state"], d["corrected"], d["error_top1"], d["error_layer"])]
    return d


def unmarked_uncertain(d: pd.DataFrame) -> pd.Series:
    """Utterances delivered as uncertain with no word marked: the other candidates only add words, or there is one
    candidate, so no delivered word is disputed. The state is right, but there is nothing on screen to point at,
    so the demo leaves them out."""
    return (d["state"] == "uncertain") & (d["doubtful"].str.len() == 0)


def wrong_word_marked(text: str | None, ref: str, doubtful: list[int]) -> bool:
    """Whether a word of the delivered ``text`` that is wrong against ``ref`` is among the marked ones."""
    if not text or not doubtful:
        return False
    wrong: set[int] = set()
    for ch in jiwer.process_words(ref, text).alignments[0]:
        if ch.type != "equal":
            wrong.update(range(ch.hyp_start_idx, ch.hyp_end_idx))
    return bool(wrong & set(doubtful))


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1))
    print(f"wrote {path.relative_to(REPO_ROOT)}")


def build_replay(d: pd.DataFrame, full: bool, seed: int) -> None:
    """``sap_replay.jsonl``; with ``full`` (every test utterance) also the check against the reported result and the candidates for the
    presented utterances."""
    if full:
        r = tally(d, 0.8)["rate"]
        print("meaning errors among the 80% delivered: " + ", ".join(f"{k} {v:.3f}" for k, v in r.items())
              + "\n  (the reported result: recogniser_alone 0.442, own_score 0.351, gate 0.316, layer 0.273)")
    is_role = {"pass": (d["state"] == "confident") & ~d["sent"], "correct": d["sent"] & (d["state"] == "confident"),
               "correct_unsure": d["sent"] & (d["state"] == "uncertain"), "hold_back": d["state"] == "not_sure"}
    by_id = dict(zip(d["id"], d.index))
    for role, utt_id in SHOWCASE.items():   # the buttons must say what the gate does
        r = d.loc[by_id[utt_id]]
        print(f"  {SHOWCASE_LABELS[role]}: gate {r['p']:.2f}, {r['state']}, {r['outcome']}")
        if not is_role[role][by_id[utt_id]]:
            sys.exit(f"The gate does not make the decision '{role}' for {utt_id}: the presented utterances need choosing again.")
    if full:
        d = d[~unmarked_uncertain(d) | d["id"].isin(SHOWCASE.values())]
        words = d["top1"].str.split().str.len()
        exact = d["top1_right"] | (d["delivered"].fillna("").map(normalize) == d["ref"].map(normalize))
        kinds = {
            "pass": is_role["pass"] & d["top1_right"] & words.between(6, 12),
            "correct": is_role["correct"] & (d["outcome"] == "fixed") & d["fluent_error_top1"] & exact & words.between(6, 12),
            "correct_unsure": is_role["correct_unsure"] & d["corrected"] & d["fluent_error_top1"] & words.between(5, 12),
            "hold_back": (d["outcome"] == "held_back_error") & d["fluent_error_top1"] & words.between(5, 14),
        }
        write_json(DEMO_DIR / "sap_showcase_candidates.json", {
            kind: [{"id": r.id, "gate_estimate": round(float(r.p), 3), "recogniser_alone": r.top1, "what_was_said": r.ref, "delivered": r.delivered}
                   for r in d[mask.reindex(d.index)].sample(min(20, int(mask.reindex(d.index).sum())), random_state=seed).itertuples()]
            for kind, mask in kinds.items()})
    keep = ["id", "hyps", "scores", "ref", "output", "p", "top1_score", "state", "outcome",
            "error_top1", "error_layer", "fluent_error_top1", "changed", "empty", "top1_right"]
    d[keep].to_json(DEMO_DIR / "sap_replay.jsonl", orient="records", lines=True)
    print(f"wrote {(DEMO_DIR / 'sap_replay.jsonl').relative_to(REPO_ROOT)}: {len(d)} utterances")


def build_clips(d: dict[str, pd.DataFrame], full: bool, per_outcome: int, seed: int) -> None:
    """``torgo_clips.json``: the chosen clips first; with ``full`` (every clip in scope), more drawn per outcome on the unmodified
    recogniser's lists, and the shortlist of other possible lead clips."""
    for f in d.values():
        f.index = pd.Index(f["id"].to_numpy())
    plain = d["plain"]

    def stored(i: str) -> dict:
        return {name: {"hyps": list(f.at[i, "hyps"]), "scores": [float(s) for s in f.at[i, "scores"]], "output": f.at[i, "output"]}
                for name, f in d.items() if i in f.index}

    def clip(i: str, why: str) -> dict:
        r = plain.loc[i]
        return {"id": i, "outcome": why, "speaker": r["speaker_id"], "severity": r["severity"], "audio": r["audio"],
                "what_was_said": r["ref"], "stored": stored(i)}

    picks = [clip(i, "lead" if i == TORGO_LEAD else "chosen") for i in TORGO_CLIPS]
    for i in TORGO_CLIPS:
        print(f"  {i}: " + "; ".join(f"{name} gate {f.at[i, 'p']:.2f}, {f.at[i, 'state']}" for name, f in d.items()))
    if full:
        rest = plain[~unmarked_uncertain(plain) & ~plain["id"].isin(TORGO_CLIPS)]
        for why in CLIP_ORDER:
            g = rest[rest["outcome"] == why]
            if why == "flagged_error":   # keep the ones where the marking points at a wrong word
                g = g[[wrong_word_marked(t, r, m) for t, r, m in zip(g["delivered"], g["ref_z"], g["doubtful"])]]
            picks += [clip(i, why) for i in g.sample(min(per_outcome, len(g)), random_state=seed)["id"]]
        pool = rest[rest["fluent_error_top1"] & (rest["state"] != "confident")]
        pool = pool.assign(_order=(pool["severity"] != "mild").astype(int)).sort_values(["_order", "id"])
        tuned = d.get("sap_tuned")
        write_json(DEMO_DIR / "lead_clip_shortlist.json", [
            {"id": r.id, "speaker": r.speaker_id, "severity": r.severity, "audio": r.audio, "recogniser_alone": r.top1,
             "what_was_said": r.ref, "state": r.state, "delivered": r.delivered,
             "sap_tuned": None if tuned is None or r.id not in tuned.index else
             {"recogniser_alone": tuned.at[r.id, "top1"], "state": tuned.at[r.id, "state"]}}
            for r in pool.itertuples()])
    write_json(DEMO_DIR / "torgo_clips.json", picks)


# ---- All of it -------------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replay", action="store_true", help="prepare every test utterance, so the replay can draw any of them (about an hour)")
    ap.add_argument("--torgo", action="store_true", help="prepare every TORGO clip in scope, with more clips drawn per outcome (about two hours)")
    ap.add_argument("--full", action="store_true", help="both --replay and --torgo")
    ap.add_argument("--adapter", default=ADAPTER_REPO, help="Hugging Face repository or local folder holding the corrector's adapter")
    ap.add_argument("--torgo-archives", type=Path, help="a folder that already holds F.tar.bz2 (and M.tar.bz2), to skip the download")
    ap.add_argument("--no-audio", action="store_true", help="skip TORGO: the test-set replay only, and uploads in the audio part")
    ap.add_argument("--per-outcome", type=int, default=2, help="with --torgo: clips drawn per outcome")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    # The setups add up: what an earlier run prepared stays prepared.
    before = json.loads((DEMO_DIR / "config.json").read_text()) if (DEMO_DIR / "config.json").exists() else {}
    all_replay = a.replay or a.full or bool(before.get("replay_complete"))
    all_torgo = (a.torgo or a.full or bool(before.get("torgo_complete"))) and not a.no_audio
    print(f"test-set replay: {'every test utterance' if all_replay else 'the four chosen utterances'}; "
          f"from audio: {'skipped' if a.no_audio else 'every clip in scope' if all_torgo else 'the four chosen clips'}")

    step(1, "SAP-Hypo5")
    fetch_sap()
    step(2, "the gate")
    train_gate()
    gate = load_gate("published")
    step(3, "the corrector's adapter")
    fetch_adapter(a.adapter)

    step(4, "TORGO recordings")
    lists: dict[str, pd.DataFrame] = {}
    if a.no_audio:
        print("skipped (--no-audio)")
    else:
        fetch_torgo(["F", "M"] if all_torgo else ["F"], a.torgo_archives)
        step(5, "candidate lists for the TORGO clips")
        utts = pd.DataFrame([torgo.utterance(i) for i in TORGO_CLIPS])
        if all_torgo:
            utts = pd.concat([utts, torgo.utterances()]).drop_duplicates("id").reset_index(drop=True)
        for name in RECOGNISERS:
            lists[name] = decode(utts, name)

    step(6, "the corrector's answers")
    from capstone.meaning import MeaningErrors

    flags = {"meaning": MeaningErrors().flags}
    corrector = Corrector()
    sap = row_set(sap_rows(), "test_published")
    if not all_replay:
        sap = sap[sap["id"].isin(SHOWCASE.values())].reset_index(drop=True)
    replay = scored(sap, answers(sap, gate, SAP_ROUTE, "sap", corrector), gate, SAP_ROUTE, flags)
    clips = {name: scored(rows, answers(rows, gate, TORGO_ROUTE, f"torgo_{name}", corrector), gate, TORGO_ROUTE, flags)
             for name, rows in lists.items()}

    step(7, "the files the page reads")
    build_replay(replay, all_replay, a.seed)
    if clips:
        build_clips(clips, all_torgo, a.per_outcome, a.seed)
    t = gate.meta
    write_json(DEMO_DIR / "config.json", {
        "gate": {"abstain": t["abstain"], "flag": t["route"], "min_words": t["min_words"]},
        "route": {"sap": SAP_ROUTE, "torgo": TORGO_ROUTE},
        "showcase": [{"role": role, "label": SHOWCASE_LABELS[role], "id": SHOWCASE[role]} for role in SHOWCASE],
        "replay_complete": all_replay, "torgo_complete": all_torgo if clips else bool(before.get("torgo_complete")),
        "lead_clip": TORGO_LEAD if clips else None})

    step(8, "the page's packages")
    frontend = REPO_ROOT / "webapp" / "frontend"
    if shutil.which("npm") is None:
        print("npm was not found: install Node.js (https://nodejs.org), then run `npm install` in webapp/frontend")
    elif (frontend / "node_modules").exists():
        print("already here")
    else:
        subprocess.run(["npm", "install"], cwd=frontend, check=True)
    print("\nReady. Start it:\n  uv run python webapp/backend/main.py\n  cd webapp/frontend && npm run dev      # then open http://localhost:5173")


if __name__ == "__main__":
    main()
