"""The corrector: a language model with a LoRA adapter that reads the recogniser's candidate list and
answers with one transcript (docs/corrector.md).

Four prompts (``PROMPTS``), one per kind of corrector:

* ``generative``   the candidates with the recogniser's score, then a free rewrite: the baseline of the
                   HyPoradise paper and the one Zheng et al. measure the Judge-Editor against;
* ``judge-editor`` the Judge-Editor instruction of Zheng et al.: keep the spans the candidates agree on,
                   return a candidate unchanged when one is right, rewrite only the uncertain spans, and
                   return an empty line for unintelligible speech (the main system);
* ``judge-only``   the Judge alone: choose the candidate closest to what was said, never write new text;
                   its training target is the candidate closest to the reference (``oracle_completion``);
* ``editor-only``  the Editor alone: always rewrite.

Three ways to use a trained model at inference (``MODES``): ``generate`` (free text), ``rerank`` (the
model as a judge: the candidate with the highest log-probability under it, ``rerank``) and ``rerank_all``
(its own generation added to the candidates first). The first fine-tuned Qwen run of the project found
the reranker about two WER points better than free generation on the published test.

Training (``train``): any causal language model on the Hub, LoRA on its attention projections (or every
linear layer), the loss on the completion only, prompts wrapped in the tokenizer's chat template for an
instruct model, optional 4-bit base weights on CUDA for a 7B model on a 24 GB card. Targets are the
reference under Zheng's normalization (apostrophes kept), the policy the results are scored under, so a
model that reproduces its targets is not charged for ``dont`` against ``don't``. For the prompts whose
instruction allows an empty answer, a small share of *noise-to-empty* rows (word salad mapped to an empty
line, after La Quatra et al. 2025) is added by the training script.

Protocols: training takes none, because SAP-Hypo5 train is the same set under both (``data.assign_split``),
so one model serves both. A checkpoint is chosen on the rows that are dev under both protocols
(``row_set(rows, "select")``, 479 rows, in neither test set), and outputs are written for every dev and
test row so that the two test sets are scored separately (``scripts/score_pipeline.py``).

Nothing here reads the reference at inference time; nothing prints or stores a transcript outside
``data/`` (git-ignored). Heavy libraries (torch, transformers, peft, trl, datasets) are imported inside the
functions that need them, so the rest of the package imports without them.
"""

from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path
from typing import Callable, Sequence

import pandas as pd

from .data import DATA_DIR, REPO_ROOT, assign_split, load_hyporadise_all, load_sap_all
from .metrics import normalize, normalize_zheng, unique_hyps, wer

RUNS_DIR = DATA_DIR / "corrector"              # one folder per training run: checkpoints, run.json, selection.json
OUTPUTS_DIR = DATA_DIR / "corrector" / "outputs"  # one id/output file per (run, checkpoint, mode, row set)
RESULTS_DIR = REPO_ROOT / "results" / "corrector"  # aggregates only
DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"

# The HyPoradise sub-corpora of the pretraining pool (the EDA's recommended pool, report/eda.md) plus a fixed
# sample of other_500, which is nearly error-free and teaches pass-through.
POOL = ("wsj_score", "td3", "swbd", "cv", "lrs2", "chime4")
POOL_EXTRA = "other_500"


# --------------------------------------------------------------------------- #
# Rows
# --------------------------------------------------------------------------- #
def sap_rows() -> pd.DataFrame:
    """Every SAP-Hypo5 row (train, dev, test) with both protocols' splits: ``split`` is the published one and
    ``spk_split`` the speaker-disjoint one. Ids are SAP filenames, the key every output file is joined on."""
    rows = load_sap_all()
    rows["spk_split"] = assign_split(rows, "speaker-disjoint")
    return rows


ROW_SETS: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "train": lambda d: d["split"] == "train",                                   # the same under both protocols
    "select": lambda d: (d["split"] == "dev") & (d["spk_split"] == "dev"),      # dev under both: in neither test set
    "test_published": lambda d: d["split"] == "test",
    "test_speaker_disjoint": lambda d: d["spk_split"] == "test",
    "eval": lambda d: d["split"] != "train",                                    # every dev and test row of both protocols
}


def row_set(rows: pd.DataFrame, name: str) -> pd.DataFrame:
    """The rows of one set of :data:`ROW_SETS`, re-indexed."""
    return rows[ROW_SETS[name](rows)].reset_index(drop=True)


def hyporadise_rows(n: int | None = None, seed: int = 0, other_500_n: int = 10_000) -> pd.DataFrame:
    """The pretraining pool: the train splits of :data:`POOL` plus ``other_500_n`` rows of ``other_500``, shuffled
    with ``seed``; ``n`` keeps a fixed-seed subsample when the budget needs it. Scores are present only where the
    corpus has them."""
    pool = load_hyporadise_all(split="train", corpora=POOL)
    extra = load_hyporadise_all(split="train", corpora=[POOL_EXTRA]).sample(other_500_n, random_state=seed)
    rows = pd.concat([pool, extra], ignore_index=True).sample(frac=1, random_state=seed)
    if n is not None:
        rows = rows.head(n)
    return rows.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Prompts and examples
# --------------------------------------------------------------------------- #
JUDGE_EDITOR_SYSTEM = (
    "You are a Judge-Editor for speech recognition output from a speaker with dysarthria. "
    "You are given the top hypotheses from the recogniser, best first. "
    "Keep every span the hypotheses agree on. If one hypothesis is fully correct, return it unchanged. "
    "Otherwise rewrite only the uncertain spans to recover what the speaker meant, without adding content. "
    "If the hypotheses are not intelligible speech, return an empty line."
)
JUDGE_SYSTEM = (
    "You are a Judge for speech recognition output from a speaker with dysarthria. "
    "You are given the top hypotheses from the recogniser, best first. "
    "Return, unchanged, the one hypothesis closest to what the speaker said."
)
EDITOR_SYSTEM = (
    "You are an Editor for speech recognition output from a speaker with dysarthria. "
    "You are given the top hypotheses from the recogniser, best first. "
    "Keep every span the hypotheses agree on and rewrite the uncertain spans to recover what the speaker meant, "
    "without adding content. If the hypotheses are not intelligible speech, return an empty line."
)


def merged_candidates(hyps: Sequence[str], scores: Sequence[float] | None) -> list[tuple[str, float | None]]:
    """Distinct candidates in rank order (distinct under our normalization, written under Zheng's), each with the
    score of its first occurrence, or None when the corpus has no scores. Padding duplicates carry no information."""
    first: dict[str, tuple[str, float | None]] = {}
    for i, h in enumerate(hyps):
        key = normalize(h)
        if key not in first:
            first[key] = (normalize_zheng(h), None if scores is None else float(scores[i]))
    return list(first.values())


def render_generative_prompt(hyps: Sequence[str], scores: Sequence[float] | None = None) -> str:
    """The baseline prompt: the candidates, best first, with the recogniser's score where the corpus has one."""
    lines = ["Determine what the speaker said from these speech recogniser candidates, best first."]
    for i, (text, score) in enumerate(merged_candidates(hyps, scores), 1):
        head = f"Candidate {i}" if score is None else f"Candidate {i} (recogniser score {score:.2f})"
        lines.append(f"{head}: {text}")
    lines.append("Corrected transcript:")
    return "\n".join(lines) + "\n"


def render_role_prompt(hyps: Sequence[str], system: str) -> str:
    """An instruction (one of the three roles above), the distinct candidates best first, and the cue for the
    answer. Scores are not shown: the Judge-Editor reads the candidates' agreement, not the recogniser's scores."""
    lines = [system, "", "Hypotheses:"]
    lines += [f"{i}. {text}" for i, (text, _) in enumerate(merged_candidates(hyps, None), 1)]
    lines += ["", "Corrected transcript:"]
    return "\n".join(lines) + "\n"


PROMPTS: dict[str, Callable[[Sequence[str], Sequence[float] | None], str]] = {
    "generative": render_generative_prompt,
    "judge-editor": lambda hyps, scores=None: render_role_prompt(hyps, JUDGE_EDITOR_SYSTEM),
    "judge-only": lambda hyps, scores=None: render_role_prompt(hyps, JUDGE_SYSTEM),
    "editor-only": lambda hyps, scores=None: render_role_prompt(hyps, EDITOR_SYSTEM),
}
EMPTY_AWARE_PROMPTS = ("judge-editor", "editor-only")   # the instruction allows an empty answer: these get noise rows
MODES = ("generate", "rerank", "rerank_all")


def oracle_completion(hyps: Sequence[str], ref: str) -> str:
    """The candidate closest to the reference (lowest WER under our normalization, earliest rank on a tie), in
    Zheng's normalization: the Judge-only target, because the Judge never writes new text."""
    cands = merged_candidates(hyps, None)
    ref_n = normalize(ref)
    best = min(range(len(cands)), key=lambda i: (wer(normalize(cands[i][0]), ref_n), i))
    return cands[best][0]


def build_examples(rows: pd.DataFrame, prompt: str = "generative") -> pd.DataFrame:
    """``id, prompt, completion`` per row. The completion is the reference under Zheng's normalization, or for the
    Judge-only prompt the candidate closest to it."""
    render = PROMPTS[prompt]
    scores = rows["scores"] if "scores" in rows else [None] * len(rows)
    if prompt == "judge-only":
        completions = [oracle_completion(h, r) for h, r in zip(rows["hyps"], rows["ref"])]
    else:
        completions = [normalize_zheng(r) for r in rows["ref"]]
    return pd.DataFrame({"id": rows["id"].to_numpy(), "prompt": [render(h, s) for h, s in zip(rows["hyps"], scores)],
                         "completion": completions})


def noise_examples(refs: Sequence[str], rate: float, prompt: str, seed: int = 0, n_hyps: int = 5) -> pd.DataFrame:
    """Noise-to-empty training examples after La Quatra et al. (2025): ``rate`` times ``len(refs)`` rows of word salad
    drawn from ``refs`` (three to twelve words, ``n_hyps`` candidates, duplicates merged) that must map to an empty
    completion, rendered with the prompt being trained. Empty for a rate of 0."""
    rng = random.Random(seed)
    words = [w for r in refs for w in normalize_zheng(r).split()]
    n = int(rate * len(refs))
    render = PROMPTS[prompt]
    recs = []
    for i in range(n):
        length = rng.randint(3, 12)
        hyps = unique_hyps([" ".join(rng.choice(words) for _ in range(length)) for _ in range(n_hyps)])
        recs.append({"id": f"noise-{i}", "prompt": render(hyps, None), "completion": ""})
    return pd.DataFrame(recs, columns=["id", "prompt", "completion"])


def candidate_texts(rows: pd.DataFrame) -> list[list[str]]:
    """The distinct candidates of each row in Zheng's normalization, as the prompt lists them."""
    scores = rows["scores"] if "scores" in rows else [None] * len(rows)
    return [[t for t, _ in merged_candidates(h, s)] for h, s in zip(rows["hyps"], scores)]


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def load_model(model_id: str, adapter: Path | str | None = None, dev: str | None = None, trainable: bool = False,
               load_in_4bit: bool = False, half: bool = False):
    """Tokenizer and model on the available device, with a saved LoRA adapter grafted on when given. Half precision
    on CUDA (bfloat16 where the card has it natively, else float16), full precision elsewhere. ``load_in_4bit`` quantizes the base weights with
    bitsandbytes (CUDA only; ``uv sync --extra gpu``), which is how a 7B model fits a 24 GB card with LoRA.
    ``half`` asks for float16 on Apple's GPU too (inference only): half the memory of the default there."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = dev or device()
    # Native bf16 only (compute capability 8 and up): with its default, torch reports emulated bf16 on a T4, which
    # runs but is slow. Cards without it get fp16.
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16) if dev == "cuda" else torch.float32
    if half and dev == "mps":
        dtype = torch.float16
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    if load_in_4bit:
        if dev != "cuda":
            raise RuntimeError("4-bit loading needs a CUDA device")
        from transformers import BitsAndBytesConfig

        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=q, device_map={"": 0})
        if trainable:
            from peft import prepare_model_for_kbit_training

            model = prepare_model_for_kbit_training(model)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(dev)
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=trainable)
    return tok, model


# Names the model families give their attention projections; LoRA goes on these by default. A family not listed
# falls back to every linear layer (PEFT's "all-linear").
ATTENTION_MODULES = {
    "q_proj", "k_proj", "v_proj", "o_proj",      # Llama, Mistral, Qwen, Gemma, Phi-3, SmolLM, OLMo
    "qkv_proj",                                   # Phi-3 fused
    "c_attn", "c_proj",                           # GPT-2
    "query_key_value", "dense",                   # Falcon, BLOOM, GPT-NeoX
    "Wqkv", "out_proj",                           # Phi-1/2, MPT
}


def attention_targets(model) -> list[str] | str:
    """The attention projection names present in ``model``, or ``"all-linear"`` when none is recognised."""
    import torch

    def projection(m) -> bool:  # a 2-D weight that is not an embedding
        w = getattr(m, "weight", None)
        return w is not None and getattr(w, "ndim", 0) == 2 and not isinstance(m, torch.nn.Embedding)

    names = {n.rsplit(".", 1)[-1] for n, m in model.named_modules() if projection(m)}
    return sorted(names & ATTENTION_MODULES) or "all-linear"


def lora_config(r: int = 16, alpha: int = 32, dropout: float = 0.05, targets: Sequence[str] | str = "auto", model=None):
    """LoRA configuration. ``targets="auto"`` resolves to the model's attention projections (needs ``model``);
    ``"all-linear"`` is PEFT's every-linear-layer option, which also covers the MLP projections; a list names modules."""
    from peft import LoraConfig

    if targets == "auto":
        if model is None:
            raise ValueError("targets='auto' needs the model")
        targets = attention_targets(model)
    return LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=targets if isinstance(targets, str) else list(targets),
                      bias="none", task_type="CAUSAL_LM")


def format_prompts(tok, prompts: Sequence[str], chat_template: bool = False) -> list[str]:
    """The prompts as the model sees them: with ``chat_template`` and a tokenizer that has one, each prompt becomes
    one user turn with the assistant turn opened; otherwise the plain text."""
    if not chat_template or getattr(tok, "chat_template", None) is None:
        return list(prompts)
    return [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts]


def train(examples: pd.DataFrame, eval_examples: pd.DataFrame | None, model_id: str, out_dir: Path | str, *,
          init_adapter: Path | str | None = None, epochs: float = 1, lr: float = 2e-4, batch: int = 8, grad_accum: int = 2,
          max_steps: int = -1, save_steps: int = 200, max_length: int = 512, lora: dict | None = None,
          gradient_checkpointing: bool = False, chat_template: bool = False, load_in_4bit: bool = False, seed: int = 0) -> dict:
    """Fit a LoRA adapter on ``examples`` (``prompt``, ``completion``), the loss on the completion only. Starts from
    the base model, or continues ``init_adapter`` (the second stage of a pretrained run). Checkpoints go to
    ``out_dir/checkpoint-<step>`` every ``save_steps``, the last state to ``out_dir/final``; eval loss on
    ``eval_examples`` at the same steps. Returns the trainer's numeric log history and the LoRA targets."""
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    out_dir = Path(out_dir)
    tok, model = load_model(model_id, adapter=init_adapter, trainable=True, load_in_4bit=load_in_4bit)
    peft_config = None if init_adapter is not None else lora_config(model=model, **(lora or {}))
    targets = None if peft_config is None else peft_config.target_modules

    def to_ds(df):
        d = df[["prompt", "completion"]].reset_index(drop=True).copy()
        d["prompt"] = format_prompts(tok, d["prompt"], chat_template)
        return Dataset.from_pandas(d, preserve_index=False)

    on_cuda = model.device.type == "cuda"
    cfg = SFTConfig(
        output_dir=str(out_dir), seed=seed,
        per_device_train_batch_size=batch, per_device_eval_batch_size=batch, gradient_accumulation_steps=grad_accum,
        num_train_epochs=epochs, max_steps=max_steps, learning_rate=lr, logging_steps=10, report_to="none",
        eval_strategy="steps" if eval_examples is not None else "no", eval_steps=save_steps,
        save_strategy="steps", save_steps=save_steps,
        bf16=on_cuda and torch.cuda.is_bf16_supported(including_emulation=False), fp16=on_cuda and not torch.cuda.is_bf16_supported(including_emulation=False),
        max_length=max_length, completion_only_loss=True, packing=False,
        gradient_checkpointing=gradient_checkpointing, use_cpu=model.device.type == "cpu",
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=to_ds(examples),
                         eval_dataset=to_ds(eval_examples) if eval_examples is not None else None,
                         processing_class=tok, peft_config=peft_config)
    if load_in_4bit and cfg.fp16:
        # On a quantized base, trl casts the adapter weights to bfloat16 (the QLoRA paper's choice) whatever the
        # card. The fp16 gradient scaler cannot unscale bfloat16 gradients, so on a card without native bf16 the
        # adapter weights go back to float32: the usual mixed-precision master weights, computed in fp16 under autocast.
        for p in trainer.model.parameters():
            if p.requires_grad and p.dtype == torch.bfloat16:
                p.data = p.data.float()
    trainer.train()
    trainer.save_model(str(out_dir / "final"))
    history = [{k: v for k, v in rec.items() if isinstance(v, (int, float))} for rec in trainer.state.log_history]
    return {"history": history, "lora_targets": sorted(targets) if isinstance(targets, (set, list)) else targets}


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
def max_new_tokens_for(tok, completions: Sequence[str], factor: float = 1.5, floor: int = 32) -> int:
    """A generation budget from the training targets: ``factor`` times the longest completion in tokens."""
    longest = max(len(tok(c)["input_ids"]) for c in completions)
    return max(floor, int(factor * longest) + 1)


def postprocess(text: str) -> str:
    """The first line, stripped; cut where a three-word phrase repeats (a model that loops)."""
    words = text.strip().split("\n")[0].strip().split()
    seen: set[tuple[str, ...]] = set()
    for i in range(len(words) - 2):
        g = tuple(words[i : i + 3])
        if g in seen:
            return " ".join(words[:i])
        seen.add(g)
    return " ".join(words)


def generate(model, tok, prompts: Sequence[str], max_new_tokens: int, batch_size: int = 16) -> tuple[list[str], list[list[float]]]:
    """Greedy generation for each prompt: the post-processed texts and, per prompt, the log-probability of each
    generated token up to and excluding the end token."""
    import torch

    tok.padding_side = "left"
    model.eval()
    texts, logprobs = [], []
    stop = {tok.eos_token_id, tok.pad_token_id}
    for start in range(0, len(prompts), batch_size):
        batch = list(prompts[start : start + batch_size])
        enc = tok(batch, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                                 pad_token_id=tok.pad_token_id, return_dict_in_generate=True, output_scores=True)
        gen = out.sequences[:, enc["input_ids"].shape[1]:]
        step_lp = torch.stack([torch.log_softmax(s.float(), dim=-1).gather(1, gen[:, i : i + 1]).squeeze(1)
                               for i, s in enumerate(out.scores)], dim=1) if out.scores else torch.zeros(gen.shape)
        for row, lp in zip(gen.tolist(), step_lp.tolist()):
            n = next((i for i, t in enumerate(row) if t in stop), len(row))
            texts.append(postprocess(tok.decode(row[:n], skip_special_tokens=True)))
            logprobs.append([round(x, 4) for x in lp[:n]])
    tok.padding_side = "right"
    return texts, logprobs


def score_completions(model, tok, prompts: Sequence[str], completions: Sequence[str], batch_size: int = 16) -> list[list[float]]:
    """Teacher-forced log-probability of each ``completion`` given its ``prompt``: per pair, every completion token
    and the end token after it, so an empty completion is scored by the end token alone. Completion tokens are the
    suffix of ``prompt + completion`` after the prompt's own tokens, the way the trainer split them."""
    import torch

    stop, pad = tok.eos_token_id, tok.pad_token_id
    model.eval()
    out: list[list[float]] = []
    for start in range(0, len(prompts), batch_size):
        seqs, spans = [], []
        for p, c in zip(prompts[start : start + batch_size], completions[start : start + batch_size]):
            p_ids = tok(p)["input_ids"]
            full = tok(p + c)["input_ids"] if c else list(p_ids)
            if full[: len(p_ids)] != p_ids:  # a tokenizer that merges across the boundary: fall back to separate pieces
                full = p_ids + tok(c, add_special_tokens=False)["input_ids"]
            full = full + [stop]
            seqs.append(full)
            spans.append((len(p_ids), len(full)))
        width = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), width), pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        ids, mask = ids.to(model.device), mask.to(model.device)
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=mask).logits
        # The log-softmax over the vocabulary is taken for the completion's positions only, one pair at a time: over
        # the whole padded batch in float32 it is batch x width x vocabulary, several GB for Qwen's 152k entries.
        for i, (a, b) in enumerate(spans):
            lp = torch.log_softmax(logits[i, a - 1 : b - 1].float(), dim=-1).gather(1, ids[i, a:b].unsqueeze(-1)).squeeze(-1)
            out.append([round(x, 4) for x in lp.tolist()])
        del logits
    return out


def rerank(model, tok, prompts: Sequence[str], candidates: Sequence[Sequence[str]], batch_size: int = 16) -> tuple[list[str], list[list[float]]]:
    """For each prompt, the candidate with the highest mean token log-probability under the model, and that
    candidate's token log-probabilities. Ties go to the earlier candidate."""
    flat_p, flat_c, owner = [], [], []
    for i, (p, cs) in enumerate(zip(prompts, candidates)):
        for c in cs:
            flat_p.append(p)
            flat_c.append(c)
            owner.append(i)
    scored = score_completions(model, tok, flat_p, flat_c, batch_size)
    best: list[tuple[float, str, list[float]] | None] = [None] * len(prompts)
    for i, c, lp in zip(owner, flat_c, scored):
        mean = sum(lp) / len(lp) if lp else float("-inf")
        if best[i] is None or mean > best[i][0]:
            best[i] = (mean, c, lp)
    return [b[1] if b else "" for b in best], [b[2] if b else [] for b in best]


# --------------------------------------------------------------------------- #
# Runs and files
# --------------------------------------------------------------------------- #
def write_outputs(path: Path | str, ids: Sequence[str], outputs: Sequence[str], logprobs: Sequence[Sequence[float]] | None = None,
                  mode: str | None = None) -> Path:
    """One ``{"id", "output", "token_logprobs", "mode"}`` JSON line per row (the corrector contract, docs/interfaces.md)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for i, (rid, out) in enumerate(zip(ids, outputs)):
            rec: dict = {"id": str(rid), "output": out}
            if logprobs is not None:
                rec["token_logprobs"] = list(logprobs[i])
            if mode is not None:
                rec["mode"] = mode
            f.write(json.dumps(rec) + "\n")
    return path


def run_info(run_dir: Path | str) -> dict:
    """``run.json`` of a training run, found in ``run_dir`` or its parent (a checkpoint folder)."""
    for d in (Path(run_dir), Path(run_dir).parent):
        if (d / "run.json").exists():
            return json.loads((d / "run.json").read_text())
    raise FileNotFoundError(f"no run.json in {run_dir} or its parent")


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def checkpoints(run_dir: Path | str) -> list[Path]:
    """Adapter folders of a run in training order: ``checkpoint-<step>`` ascending, then ``final``."""
    run_dir = Path(run_dir)
    steps = sorted((p for p in run_dir.glob("checkpoint-*") if p.is_dir()), key=lambda p: int(p.name.split("-")[1]))
    return steps + ([run_dir / "final"] if (run_dir / "final").exists() else [])


def is_hub_id(checkpoint: Path | str) -> bool:
    """A Hub model id (``org/name``: exactly one slash, nothing on disk) rather than a checkpoint folder: the
    zero-shot run."""
    s = str(checkpoint)
    return not Path(checkpoint).exists() and s.count("/") == 1 and all(s.split("/")) and not s.startswith(".")


def resolve_run(checkpoint: Path | str, model_id: str | None = None, prompt: str | None = None,
                chat_template: bool | None = None) -> dict:
    """What a run needs to generate: base model, prompt, chat-template and 4-bit flags, generation budget, adapter.
    From the checkpoint's ``run.json``, each overridable; for a Hub id (the zero-shot run, no adapter) from the
    arguments, with the prompt required."""
    if is_hub_id(checkpoint):
        if prompt is None:
            raise ValueError("a zero-shot run needs the prompt")
        return {"model": model_id or str(checkpoint), "prompt": prompt, "chat_template": bool(chat_template),
                "load_in_4bit": False, "max_new_tokens": None, "adapter": None}
    try:
        info = run_info(checkpoint)
    except FileNotFoundError:  # a checkpoint copied without its run.json: the caller must say what it is
        if model_id is None or prompt is None:
            raise
        info = {"model": model_id, "prompt": prompt}
    return {"model": model_id or info["model"], "prompt": prompt or info["prompt"],
            "chat_template": info.get("chat_template", False) if chat_template is None else chat_template,
            "load_in_4bit": info.get("load_in_4bit", False), "max_new_tokens": info.get("max_new_tokens"), "adapter": checkpoint}


def run_rows(model, tok, rows: pd.DataFrame, prompt: str, chat_template: bool, mode: str, max_new_tokens: int,
             batch_size: int = 16) -> tuple[list[str], list[list[float]]]:
    """One output per row from a model that is already loaded, in ``mode``. Reads ``hyps`` (and ``scores`` where
    the prompt shows them), never ``ref``, so a service can keep the model in memory and call this per request."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    render = PROMPTS[prompt]
    scores = rows["scores"] if "scores" in rows else [None] * len(rows)
    prompts = format_prompts(tok, [render(h, s) for h, s in zip(rows["hyps"], scores)], chat_template)
    if mode == "generate":
        return generate(model, tok, prompts, max_new_tokens, batch_size)
    cands = candidate_texts(rows)
    if mode == "rerank_all":
        gen, _ = generate(model, tok, prompts, max_new_tokens, batch_size)
        cands = [cs + [g] if g not in cs else cs for cs, g in zip(cands, gen)]
    return rerank(model, tok, prompts, cands, batch_size)


def generate_for_rows(checkpoint: Path | str, rows: pd.DataFrame, max_new_tokens: int | None = None, batch_size: int = 16,
                      model_id: str | None = None, prompt: str | None = None, mode: str = "generate",
                      chat_template: bool | None = None) -> tuple[list[str], list[list[float]]]:
    """One output per row from a checkpoint (or a Hub model, zero-shot) in ``mode``: ``generate``, ``rerank`` or
    ``rerank_all``. Returns the outputs and, per row, the token log-probabilities of the output text."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    info = resolve_run(checkpoint, model_id, prompt, chat_template)
    tok, model = load_model(info["model"], adapter=info["adapter"], load_in_4bit=info["load_in_4bit"])
    try:
        if max_new_tokens is None:
            max_new_tokens = info["max_new_tokens"] or max_new_tokens_for(tok, build_examples(rows, info["prompt"])["completion"])
        return run_rows(model, tok, rows, info["prompt"], info["chat_template"], mode, max_new_tokens, batch_size)
    finally:
        # Selection calls this once per checkpoint in one process: the model must leave the GPU before the next one
        # loads, or two copies share the card (two 3B in fp16 happened to fit 16 GB; one 7B in 4-bit plus another did not).
        release_model(model)


def release_model(model) -> None:
    """Drop a model's GPU memory: delete it, collect, and return the cached blocks to the device."""
    import gc

    import torch

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
