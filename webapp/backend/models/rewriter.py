"""
Rewrite engine: loads the LoRA-fine-tuned Llama-3.2-1B-Instruct model
and corrects dysarthric ASR hypotheses.

Prompt format mirrors Cell 22 / Cell 23 of the EDA notebook exactly:
  "Determine the intended speech from these ASR candidates:\\n"
  "Candidate 1 (Conf: 0.87): <top-1 hypothesis>\\n"
  ...
  "Correct output: "

The model then generates the corrected transcript as the completion.
"""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

import config

# ---------------------------------------------------------------------------
# Singleton model + tokenizer — loaded once at startup (see main.py lifespan)
# ---------------------------------------------------------------------------
_tokenizer: AutoTokenizer | None = None
_model: PeftModel | None = None


def load_model() -> None:
    """Call this once during app startup."""
    global _tokenizer, _model

    print(f"[Rewriter] Loading base model '{config.BASE_MODEL_ID}' ...")
    _tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL_ID)
    if _tokenizer.pad_token is None:
        _tokenizer.pad_token = _tokenizer.eos_token
    _tokenizer.padding_side = "right"

    base = AutoModelForCausalLM.from_pretrained(
        config.BASE_MODEL_ID,
        device_map="auto",
        torch_dtype=torch.float16,
    )

    print(f"[Rewriter] Grafting LoRA adapter from '{config.ADAPTER_PATH}' ...")
    _model = PeftModel.from_pretrained(base, config.ADAPTER_PATH)
    _model.eval()
    print("[Rewriter] Rewrite engine ready.")


def _format_prompt(hypotheses: list[str], confidence_scores: list[float]) -> str:
    """
    Build the inference prompt exactly as trained in the notebook (Cell 22).

    "Determine the intended speech from these ASR candidates:\\n"
    "Candidate 1 (Conf: 0.87): <hyp>\\n"
    ...
    "Correct output: "
    """
    prompt = "Determine the intended speech from these ASR candidates:\n"
    for i, (hyp, conf) in enumerate(zip(hypotheses, confidence_scores), start=1):
        prompt += f"Candidate {i} (Conf: {conf:.2f}): {hyp}\n"
    prompt += "Correct output: "
    return prompt


def rewrite(candidates: list[dict]) -> str:
    """
    Run the rewrite engine on the N-best candidates.

    Parameters
    ----------
    candidates : list[dict]
        N-best from asr.transcribe(), each with 'text', 'score', 'word_confidences'.

    Returns
    -------
    str
        The corrected transcript string.
    """
    if _model is None or _tokenizer is None:
        raise RuntimeError("Rewrite model not loaded. Call load_model() first.")

    hypotheses = [c["text"] for c in candidates]
    # Use per-word confidence mean as the per-candidate confidence score for the prompt
    confidence_scores = [
        float(sum(c["word_confidences"]) / len(c["word_confidences"]))
        if c["word_confidences"]
        else 0.5
        for c in candidates
    ]

    prompt = _format_prompt(hypotheses, confidence_scores)
    inputs = _tokenizer(prompt, return_tensors="pt").to(_model.device)

    with torch.no_grad():
        outputs = _model.generate(
            **inputs,
            max_new_tokens=config.REWRITER_MAX_NEW_TOKENS,
            temperature=config.REWRITER_TEMPERATURE,
            do_sample=config.REWRITER_DO_SAMPLE,
            pad_token_id=_tokenizer.eos_token_id,
        )

    # Decode only the newly generated tokens (strip the prompt)
    input_length = inputs.input_ids.shape[1]
    generated_tokens = outputs[0][input_length:]
    corrected = _tokenizer.decode(generated_tokens, skip_special_tokens=True)
    return corrected.strip()
