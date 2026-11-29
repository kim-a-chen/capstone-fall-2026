"""Set up everything the demo needs on a new machine (README.md).

    uv run python scripts/setup_demo.py              # quick: what the presentation shows
    uv run python scripts/setup_demo.py --replay     # and every test sentence, for the replay
    uv run python scripts/setup_demo.py --torgo      # and every TORGO clip in scope, for the audio tabs
    uv run python scripts/setup_demo.py --full       # both

No transcript and no recording is stored in the repository. This script fetches or rebuilds each piece, and can be
run again: a step whose result is already on disk is skipped, and the long steps continue where they stopped.

    1. SAP-Hypo5 (the benchmark's lists of guesses, 30 MB)       from Hugging Face
    2. the gate                                                  built from the 20 numbers in gate/simple_semscore.json
    3. the corrector's adapter (120 MB)                          from Hugging Face (``--adapter`` for another source)
    4. SemScore, the measure shown under each replay example     its code from GitHub, its two models from Hugging Face
    5. TORGO recordings (3.6 GB)                                 from the University of Toronto
    6. lists of guesses for the TORGO clips                      decoded here with both recognisers
    7. the corrector's answers                                   generated here
    8. the files the page reads (data/demo/)                     written from all of the above
    9. the page's packages                                       npm install

The recognisers (Whisper large-v2 as released and the one tuned on Speech Accessibility Project speech, 3 GB each),
the corrector's base model (Qwen2.5-3B-Instruct, 6 GB) and SemScore's two models (2.8 GB) are downloaded from
Hugging Face the first time they are used.

The four setups differ in how much is prepared, not in what the system is:

                test set replay                                audio tabs
    quick       the four example sentences                     the three demo clips and the three side-by-side clips
    --replay    and all 2,647 test sentences: any can be drawn  as quick
    --torgo     as quick                                       and every sentence of the four speakers in scope, for
                                                               "Try other TORGO audio clips"
    --full      as --replay                                    as --torgo

In every setup the "New speech tests" tab also takes a recording you upload (with the backend started --live). The setups add up: what an earlier run prepared
stays, so ``--replay`` now and ``--torgo`` later leaves the machine as ``--full`` would. On an Apple M1 Max the
corrector takes about 2 s per sentence and decoding about 6 s per clip and recogniser, so ``--replay`` takes about an
hour and a half and ``--torgo`` about two hours.

``--no-semscore`` leaves SemScore out: the line under each replay example is then absent. ``--retrain-gate`` fits
the gate again from SAP-Hypo5 instead of using the file (about half an hour of SemScore scoring first).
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

import numpy as np
import pandas as pd

from capstone import torgo
from capstone.corrector import RUNS_DIR, row_set, sap_rows
from capstone.data import DATA_DIR, REPO_ROOT, SAP_DIR
from capstone.demo import about_as_long, layer_view, outcome, tally
from capstone.evaluate import per_utterance
from capstone.metrics import normalize
from capstone.pipeline import FINAL_GATE, MODELS_DIR, delivered, load_gate

# ---- What is fetched -------------------------------------------------------------------------------------------
SAP_REPO = "xiuwenz2/SAP-Hypo5"
ADAPTER_REPO = "kim-a-chen/judge-editor-qwen2.5-3b-sap"   # the Hugging Face model repository that holds the Judge-Editor adapter
ADAPTER_DIR = RUNS_DIR / "judge_editor_3b" / "final"
SEMSCORE_REPO = "https://github.com/BornaliP/SemScore"
GATE_FILE = REPO_ROOT / "gate" / "simple_semscore.json"
CORRECTOR_MODE = "rerank_all"

# ---- What is shown ---------------------------------------------------------------------------------------------
# The sentences the test set replay opens with, in the order they are shown: one per state, and one more where the
# corrector writes wording of its own. They are development sentences of SAP-Hypo5 (ids are its file names), the
# ones the project's slides use, so they are not among the test sentences that can be drawn.
SHOWCASE = {
    "confident": "17412e2b-d84f-48b1-cf3d-08dc89b72177_571_8590.wav",   # one distinct guess, exactly right: confident, and the corrector keeps it
    "uncertain": "df1bdab4-979a-451b-c2d9-08db6e0d6c39_615_1510.wav",   # a name misheard: the corrector returns the third guess, shown as uncertain with words marked
    "written": "3e9ab29f-daf0-4a3c-a181-08dc11dcc589_1099_2742.wav",    # two guesses, both with an extra word: confident, and the corrector returns wording of its own
    "not_sure": "6532d81c-e8be-4910-1c46-08db344ca254_10568_389.wav",   # five guesses that differ in most words: withheld
}
SHOWCASE_LABELS = {"confident": "Example 1", "uncertain": "Example 2", "written": "Example 3", "not_sure": "Example 4"}
SHOWCASE_STATE = {"written": "confident"}   # a role whose name is not the state it must be in
# The TORGO clips of the "Demo" tab, in the order they are shown: one per state, each in the same state under both
# recognisers.
TORGO_SHOWCASE = (
    "F04_Session1_0150",   # a mild speaker; both recognisers have it right; confident, and the corrector keeps it
    "F03_Session3_0050",   # one word misheard by both recognisers; uncertain, the corrector puts it right, and that word is marked
    "F03_Session3_0105",   # a short sentence neither recogniser gets; withheld under both
)
# The TORGO clips the "New speech tests" tab opens with: the two recognisers side by side.
TORGO_TESTS_SHOWCASE = (
    "F03_Session1_0037",   # one word misheard by both recognisers; confident, and the corrector puts it right
    "F03_Session3_0041",   # the tuned recogniser has it right; the released one does not, and the layer withholds it
    "M05_Session2_0385",   # neither recogniser is close; withheld under both
)
RECOGNISERS = ("plain", "sap_tuned")

DEMO_DIR = DATA_DIR / "demo"
WORK_DIR = DEMO_DIR / "work"      # lists of guesses and answers produced here, kept so a rerun continues


def step(n: int, text: str) -> None:
    print(f"\n[{n}/9] {text}", flush=True)


# ---- 1 to 4: downloads and the gate ----------------------------------------------------------------------------
def fetch_sap() -> None:
    if (SAP_DIR / "test.json").exists():
        return print("already here")
    from huggingface_hub import snapshot_download

    snapshot_download(SAP_REPO, repo_type="dataset", local_dir=SAP_DIR)


def build_gate(retrain: bool) -> None:
    """The gate where ``capstone.pipeline.load_gate`` looks for it: built from the numbers in gate/simple_semscore.json
    (six weights, the scaling of the six descriptors, the thresholds), or with ``retrain`` fitted again from
    SAP-Hypo5, which scores about 32,000 sentences with SemScore first."""
    path = MODELS_DIR / f"{FINAL_GATE}_published.joblib"
    if path.exists() and not retrain:
        return print("already here")
    if retrain:
        subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "train_gate.py"), "--protocol", "published", "--label", "semscore",
                        "--bootstrap", "100", "--out-dir", str(WORK_DIR / "gate")], check=True)
        return
    import numpy as np
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from capstone.gate import Gate

    g = json.loads(GATE_FILE.read_text())
    n = len(g["columns"])
    scaler, reg = StandardScaler(), LinearRegression()
    scaler.mean_, scaler.scale_ = np.array(g["scaler"]["mean"]), np.array(g["scaler"]["scale"])
    scaler.var_, scaler.n_features_in_, scaler.feature_names_in_ = scaler.scale_ ** 2, n, np.array(g["columns"], dtype=object)
    reg.coef_, reg.intercept_, reg.n_features_in_ = np.array(g["regression"]["coef"]), float(g["regression"]["intercept"]), n
    Gate(make_pipeline(scaler, reg), list(g["columns"]), dict(g["meta"])).save(path)
    print(f"built from {GATE_FILE.relative_to(REPO_ROOT)}")


def fetch_semscore() -> None:
    """The SemScore code, at the commit the project's results were produced with. It has no packaging, so it is
    cloned beside the code (third_party/, git-ignored) and ``capstone.semscore`` imports it from there."""
    from capstone import semscore

    if semscore.available():
        return print("already here")
    if shutil.which("git") is None:
        sys.exit("git was not found: it is needed to fetch SemScore (or pass --no-semscore).")
    subprocess.run(["git", "clone", "--quiet", SEMSCORE_REPO, str(semscore.SEMSCORE_DIR)], check=True)
    subprocess.run(["git", "-C", str(semscore.SEMSCORE_DIR), "checkout", "--quiet", semscore.PINNED_COMMIT], check=True)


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
                audio = load_audio(r.audio)
                row = rec.nbest(audio)
                f.write(json.dumps({"id": r.id, "speaker_id": r.speaker_id, "severity": r.severity, "ref": r.ref, "audio": r.audio,
                                    "audio_s": len(audio) / 16000, "hyps": row["hyps"], "scores": row["scores"]}) + "\n")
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


def answers(rows: pd.DataFrame, gate, name: str, corrector: Corrector) -> list[str]:
    """The corrector's answer for every row the gate's score and the length rule send to it (an empty string for
    the rest, where no answer is read). Answers already in the work file are not generated again."""
    t = gate.meta
    route = t["route"]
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


# ---- 8: the files the page reads -------------------------------------------------------------------------------
def scored(rows: pd.DataFrame, outputs: list[str], gate, scores: dict | None) -> pd.DataFrame:
    """``rows`` with the gate's score, the layer's view, exact match for the first guess and for what the layer
    delivers, and their SemScore when ``scores`` is given. The thresholds are the gate's own, on SAP-Hypo5 and on
    TORGO alike."""
    t = gate.meta
    d = rows.reset_index(drop=True).copy()
    d["output"] = outputs
    d["p"] = gate.score(d[["hyps", "scores"]])
    routed = delivered(d, outputs, d["p"].to_numpy(), t["route"], t["min_words"])["out_routed"].tolist()
    f = per_utterance(d, routed, "zheng", scores=scores)
    views = [layer_view(h, s, p, o, abstain=t["abstain"], flag=t["flag"], route=t["route"], min_words=t["min_words"])
             for h, s, p, o in zip(d["hyps"], d["scores"], d["p"], d["output"])]
    for col, key in (("state", "state"), ("corrected", "corrected"), ("doubtful", "doubtful_words"), ("delivered", "transcript")):
        d[col] = [v["system"][key] for v in views]
    d["top1"] = [v["baseline"]["transcript"] for v in views]
    d["top1_score"] = [float(s[0]) for s in d["scores"]]
    d["error_top1"], d["error_layer"] = ~f["top1_correct"].to_numpy(bool), ~f["output_correct"].to_numpy(bool)   # not exactly what was said
    d["semscore_top1"] = f["semscore_top1"].to_numpy() if scores else None
    d["semscore_layer"] = f["semscore_output"].to_numpy() if scores else None
    d["fluent_error_top1"] = d["error_top1"] & np.array([about_as_long(len(a.split()), len(b.split())) for a, b in zip(f["top1_n"], f["ref_n"])], dtype=bool)
    d["changed"], d["empty"] = f["changed"].to_numpy(), f["empty"].to_numpy()
    d["top1_right"], d["ref_z"] = f["top1_correct"].to_numpy(), f["ref_n"].to_numpy()
    d["outcome"] = [outcome(s, c, a, b) for s, c, a, b in zip(d["state"], d["corrected"], d["error_top1"], d["error_layer"])]
    return d


REPLAY_COLUMNS = ["id", "hyps", "scores", "ref", "output", "p", "top1_score", "state", "outcome", "semscore_top1", "semscore_layer",
                  "error_top1", "error_layer", "fluent_error_top1", "changed", "empty", "top1_right"]


def unmarked_uncertain(d: pd.DataFrame) -> pd.Series:
    """Sentences delivered as uncertain with no word marked: the other guesses only add words, or there is one
    guess, so no delivered word is disputed. The state is right, but there is nothing on screen to point at, so
    the demo leaves them out."""
    return (d["state"] == "uncertain") & (d["doubtful"].str.len() == 0)


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1))
    print(f"wrote {path.relative_to(REPO_ROOT)}")


def build_showcase(s: pd.DataFrame) -> None:
    """``sap_showcase.jsonl``: the four example sentences. Each must be in the state its place in the page says."""
    s = s.set_index("id", drop=False)
    for role, utt_id in SHOWCASE.items():
        r = s.loc[utt_id]
        sem = "" if r["semscore_top1"] is None else f", SemScore {r['semscore_top1']:.2f} to {r['semscore_layer']:.2f}"
        print(f"  {SHOWCASE_LABELS[role]}: predicted SemScore {1 - r['p']:.2f}, {r['state']}, {r['outcome']}{sem}")
        if r["state"] != SHOWCASE_STATE.get(role, role):
            sys.exit(f"The layer's state for the example '{role}' ({utt_id}) is {r['state']}: the examples need choosing again.")
    s.loc[list(SHOWCASE.values()), REPLAY_COLUMNS].to_json(DEMO_DIR / "sap_showcase.jsonl", orient="records", lines=True)
    print(f"wrote {(DEMO_DIR / 'sap_showcase.jsonl').relative_to(REPO_ROOT)}")


def build_replay(d: pd.DataFrame, seed: int) -> None:
    """``sap_replay.jsonl``: every test sentence that can be drawn, and other sentences of several kinds to choose
    a replacement example from."""
    if d["semscore_top1"].notna().all():
        r = tally(d, 0.8)["semscore"]
        print("mean SemScore of the 80% delivered: " + ", ".join(f"{k} {v:.3f}" for k, v in r.items()))
    left_out = unmarked_uncertain(d)
    d = d[~left_out]
    print(f"left out of the replay: {int(left_out.sum())} uncertain sentences with no word marked; {len(d)} can be drawn")
    d[REPLAY_COLUMNS].to_json(DEMO_DIR / "sap_replay.jsonl", orient="records", lines=True)
    print(f"wrote {(DEMO_DIR / 'sap_replay.jsonl').relative_to(REPO_ROOT)}")
    words = d["top1"].str.split().str.len()
    exact = d["top1_right"] | (d["delivered"].fillna("").map(normalize) == d["ref"].map(normalize))
    kinds = {
        "pass": (d["state"] == "confident") & ~d["corrected"] & d["top1_right"] & words.between(6, 12),
        "correct": (d["state"] == "confident") & (d["outcome"] == "fixed") & d["fluent_error_top1"] & exact & words.between(6, 12),
        "correct_unsure": (d["state"] == "uncertain") & d["corrected"] & d["fluent_error_top1"] & words.between(5, 12),
        "hold_back": (d["outcome"] == "held_back_error") & d["fluent_error_top1"] & words.between(5, 14),
    }
    write_json(DEMO_DIR / "sap_showcase_candidates.json", {
        kind: [{"id": r.id, "predicted_semscore": round(1 - float(r.p), 3), "recogniser_alone": r.top1, "what_was_said": r.ref, "delivered": r.delivered}
               for r in d[mask].sample(min(20, int(mask.sum())), random_state=seed).itertuples()]
        for kind, mask in kinds.items()})


def build_clips(d: dict[str, pd.DataFrame], pool: bool) -> None:
    """``torgo_clips.json`` (the "Demo" tab) and ``torgo_test_clips.json`` (the "New speech tests" tab), each clip
    with its stored list and answer under both recognisers; with ``pool``, ``torgo_pool.json``: every other clip in
    scope, for "Try other TORGO audio clips"."""
    for f in d.values():
        f.index = pd.Index(f["id"].to_numpy())
    plain, tuned = d["plain"], d.get("sap_tuned")

    def stored(i: str) -> dict:
        return {name: {"hyps": list(f.at[i, "hyps"]), "scores": [float(s) for s in f.at[i, "scores"]], "output": f.at[i, "output"]}
                for name, f in d.items() if i in f.index}

    def clip(i: str) -> dict:
        r = plain.loc[i]
        return {"id": i, "outcome": r["outcome"], "speaker": r["speaker_id"], "severity": r["severity"], "audio": r["audio"],
                "what_was_said": r["ref"], "stored": stored(i)}

    for name, ids, path in (("demo", TORGO_SHOWCASE, "torgo_clips.json"), ("tests", TORGO_TESTS_SHOWCASE, "torgo_test_clips.json")):
        for i in ids:
            other = "" if tuned is None else f"; SAP-tuned: {tuned.at[i, 'state']}, {tuned.at[i, 'outcome']}"
            print(f"  {name} clip {i}: released recogniser: {plain.at[i, 'state']}, {plain.at[i, 'outcome']}{other}")
        write_json(DEMO_DIR / path, [clip(i) for i in ids])
    if pool:
        shown = set(TORGO_SHOWCASE) | set(TORGO_TESTS_SHOWCASE)
        rest = plain[~plain["id"].isin(shown) & ~unmarked_uncertain(plain) & ~(plain["audio_s"] < 0.5)]   # empty recordings are left out
        write_json(DEMO_DIR / "torgo_pool.json", [clip(i) for i in rest["id"]])


# ---- All of it -------------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replay", action="store_true", help="prepare every test sentence, so the replay can draw any of them (about an hour and a half)")
    ap.add_argument("--torgo", action="store_true", help="prepare every TORGO clip in scope, for 'Try other TORGO audio clips' (about two hours)")
    ap.add_argument("--full", action="store_true", help="both --replay and --torgo")
    ap.add_argument("--adapter", default=ADAPTER_REPO, help="Hugging Face repository or local folder holding the corrector's adapter")
    ap.add_argument("--torgo-archives", type=Path, help="a folder that already holds F.tar.bz2 and M.tar.bz2, to skip the download")
    ap.add_argument("--no-audio", action="store_true", help="skip TORGO: the test set replay only, and uploads in the New speech tests tab")
    ap.add_argument("--no-semscore", action="store_true", help="skip SemScore: the line under each replay example is then absent")
    ap.add_argument("--retrain-gate", action="store_true", help="fit the gate again from SAP-Hypo5 instead of building it from gate/simple_semscore.json")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.retrain_gate and a.no_semscore:
        ap.error("--retrain-gate needs SemScore")
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    # The setups add up: what an earlier run prepared stays prepared.
    before = json.loads((DEMO_DIR / "config.json").read_text()) if (DEMO_DIR / "config.json").exists() else {}
    all_replay = a.replay or a.full or bool(before.get("replay_complete"))
    all_torgo = (a.torgo or a.full or bool(before.get("torgo_complete"))) and not a.no_audio
    print(f"test set replay: {'every test sentence' if all_replay else 'the four example sentences'}; "
          f"audio tabs: {'skipped' if a.no_audio else 'every clip in scope' if all_torgo else 'the six chosen clips'}")

    step(1, "SAP-Hypo5")
    fetch_sap()
    step(2, "the gate")
    if a.retrain_gate:      # fitting it needs SemScore, so that is fetched first
        fetch_semscore()
    build_gate(a.retrain_gate)
    gate = load_gate("published")
    step(3, "the corrector's adapter")
    fetch_adapter(a.adapter)
    step(4, "SemScore")
    scores = None
    if a.no_semscore:
        print("skipped (--no-semscore)")
    else:
        fetch_semscore()
        from capstone.semscore import SemScore

        scores = {"semscore": SemScore().score}

    step(5, "TORGO recordings")
    lists: dict[str, pd.DataFrame] = {}
    if a.no_audio:
        print("skipped (--no-audio)")
    else:
        chosen = [*TORGO_SHOWCASE, *TORGO_TESTS_SHOWCASE]
        fetch_torgo(["F", "M"] if all_torgo else sorted({torgo.archive_of(i.split("_")[0]) for i in chosen}), a.torgo_archives)
        step(6, "lists of guesses for the TORGO clips")
        utts = pd.DataFrame([torgo.utterance(i) for i in chosen])
        if all_torgo:
            utts = pd.concat([utts, torgo.utterances()]).drop_duplicates("id").reset_index(drop=True)
        for name in RECOGNISERS:
            lists[name] = decode(utts, name)

    step(7, "the corrector's answers")
    corrector = Corrector()
    rows = sap_rows()
    examples = row_set(rows, "eval")
    examples = examples[examples["id"].isin(SHOWCASE.values())].reset_index(drop=True)
    missing = set(SHOWCASE.values()) - set(examples["id"])
    if missing:
        sys.exit(f"The example sentences {sorted(missing)} are not in SAP-Hypo5's development or test split.")
    showcase = scored(examples, answers(examples, gate, "sap", corrector), gate, scores)
    replay = None
    if all_replay:
        test = row_set(rows, "test_published")
        replay = scored(test, answers(test, gate, "sap", corrector), gate, scores)
    clips = {name: scored(r, answers(r, gate, f"torgo_{name}", corrector), gate, None).assign(audio_s=r["audio_s"].to_numpy() if "audio_s" in r else np.nan)
             for name, r in lists.items()}

    step(8, "the files the page reads")
    build_showcase(showcase)
    if replay is not None:
        build_replay(replay, a.seed)
    if clips:
        build_clips(clips, all_torgo)
    t = gate.meta
    write_json(DEMO_DIR / "config.json", {
        "gate": {"abstain": t["abstain"], "flag": t["flag"], "min_words": t["min_words"]},
        "route": {"sap": t["route"], "torgo": t["route"]},
        "showcase": [{"role": role, "label": SHOWCASE_LABELS[role], "id": SHOWCASE[role]} for role in SHOWCASE],
        "replay_complete": all_replay, "torgo_complete": all_torgo if clips else bool(before.get("torgo_complete")),
        "lead_clip": None})

    step(9, "the page's packages")
    frontend = REPO_ROOT / "webapp" / "frontend"
    if shutil.which("npm") is None:
        print("npm was not found: install Node.js (https://nodejs.org), then run `npm install` in webapp/frontend")
    elif (frontend / "node_modules").exists():
        print("already here")
    else:
        subprocess.run(["npm", "install"], cwd=frontend, check=True)
    print("\nReady. Start it:\n  uv run python webapp/backend/main.py             # add --live to decode audio and to upload recordings"
          "\n  cd webapp/frontend && npm run dev               # then open http://localhost:5173")


if __name__ == "__main__":
    main()
