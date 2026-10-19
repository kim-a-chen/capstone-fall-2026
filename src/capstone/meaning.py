"""Meaning errors: did a transcript change what was said, not just how many words differ?

WER counts every wrong word the same. A listener does not: a dropped "the" is harmless, a swapped
name or a lost "not" changes the message, and a fluent transcript with one such swap gets believed.
This module flags, per utterance, whether a transcript carries at least one *meaning edit*. The
evidence for and against the definition, and its limits, are in docs/meaning_errors.md.

Method. The transcript is aligned to the reference word by word (jiwer). Every run of differing
words is a *region*. Within a region, words on the two sides that are the same word family
(``run`` / ``running``, by lemma or a crude stem) are paired off, and so are spacing artifacts
(``wood working`` / ``woodworking``), apostrophe-only differences and contractions written out
(``don't`` / ``do not``). What remains unpaired is examined for four kinds of edit:

* **content**: an unpaired word tagged NOUN, PROPN, VERB, ADJ, ADV or NUM by spaCy, that is not a
  negation word and not on the closed-class list (prepositions, articles, conjunctions,
  auxiliaries, fillers), whatever the tagger says of it;
* **negation**: the two sides of a region differ in polarity (one has ``not``, ``never``, ``no``,
  an ``n't`` form or ``without``; the other has none);
* **pronoun**: a personal or possessive pronoun on each side with a different referent
  (``she`` / ``he``, ``mine`` / ``yours``); a case change within a referent is not an edit;
* **preposition**: an opposing pair across the region (``to`` / ``from``, ``before`` / ``after``).

Flags per utterance:

* ``meaning_error``: at least one meaning edit, at any length. The headline measure. An empty
  output loses every content word of the reference, so it counts.
* ``meaning_error_fluent``: a meaning edit in an output of fluent length (0.8 to 1.25 times the
  reference, or within one word). The case a listener cannot detect; kept as a diagnostic.
* ``silent_meaning_error``: fluent and WER below 0.2, so it looks nearly right by WER.
* ``entity_edit``: a content edit whose reference side is a proper noun or number (a rough proxy).

Inputs are normalized text (``capstone.metrics.normalize`` or ``normalize_zheng``); the word lists
cover both spellings of contractions. The tagger is spaCy's ``en_core_web_sm``, loaded on first use.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import jiwer
import numpy as np
import pandas as pd

from .metrics import wer

CONTENT_POS = {"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"}
ENTITY_POS = {"PROPN", "NUM"}
_SUFFIXES = ("ing", "ies", "ied", "est", "ers", "er", "ed", "es", "ly", "s", "d")

NEGATION = {"not", "no", "never", "nothing", "nobody", "none", "nowhere", "neither", "nor", "cannot", "without"}
NEGATION_CONTRACTIONS = {"dont", "doesnt", "didnt", "cant", "couldnt", "wont", "wouldnt", "shouldnt", "isnt", "arent", "wasnt",
                         "werent", "hasnt", "havent", "hadnt", "mustnt", "neednt", "aint", "shant", "mightnt"}
PRONOUN_GROUPS = {
    "1s": {"i", "me", "my", "mine", "myself"},
    "2": {"you", "your", "yours", "yourself", "yourselves"},
    "3m": {"he", "him", "his", "himself"},
    "3f": {"she", "her", "hers", "herself"},
    "3n": {"it", "its", "itself"},
    "1p": {"we", "us", "our", "ours", "ourselves"},
    "3p": {"they", "them", "their", "theirs", "themselves"},
}
_PRONOUN_OF = {w: g for g, ws in PRONOUN_GROUPS.items() for w in ws}
OPPOSITE_PREPOSITIONS = {frozenset(p) for p in (
    ("to", "from"), ("before", "after"), ("above", "below"), ("over", "under"), ("in", "out"), ("inside", "outside"),
    ("on", "off"), ("up", "down"), ("with", "without"), ("into", "onto"), ("until", "since"), ("near", "far"),
    ("behind", "ahead"), ("toward", "away"), ("towards", "away"), ("for", "against"), ("left", "right"))}
_PREPOSITION_WORDS = {w for pair in OPPOSITE_PREPOSITIONS for w in pair}
# Never content words, whatever the tagger says of them on lowercased, pre-split text.
CLOSED_CLASS = _PREPOSITION_WORDS | {
    "a", "an", "the", "of", "at", "by", "as", "than", "and", "or", "but", "if", "so", "nor", "yet",
    "is", "are", "was", "were", "be", "been", "being", "am", "do", "does", "did", "have", "has", "had",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must",
    "uh", "um", "hmm", "mm", "er", "ah", "oh"}

_NEG_STEMS = {"cant": "can", "wont": "will", "shant": "shall", "aint": "is", "cannot": "can"}
_POS_CONTRACTIONS = {"im": "iam", "ive": "ihave", "ill": "iwill", "id": "iwould", "youre": "youare", "youll": "youwill", "youve": "youhave", "youd": "youwould",
                     "hes": "heis", "shes": "sheis", "theyre": "theyare", "theyll": "theywill", "theyve": "theyhave", "theyd": "theywould",
                     "weve": "wehave", "thats": "thatis", "whats": "whatis", "lets": "letus", "heres": "hereis", "theres": "thereis", "wheres": "whereis"}
_SUFFIX_EXPANSIONS = (("n't", "not"), ("'ll", "will"), ("'re", "are"), ("'ve", "have"), ("'m", "am"), ("'d", "would"), ("'s", "is"))


# --------------------------------------------------------------------------- #
# Word-level helpers
# --------------------------------------------------------------------------- #
def _stem(w: str) -> str:
    for s in _SUFFIXES:
        if w.endswith(s) and len(w) - len(s) >= 3:
            w = w[: -len(s)]
            break
    return w[:-1] if w.endswith("e") and len(w) > 3 else w


def same_word_family(a: str, b: str, lemma_a: str, lemma_b: str) -> bool:
    """True if two words differ only by inflection (same lemma or crude stem)."""
    if a == b or lemma_a == lemma_b:
        return True
    return _stem(a) == _stem(b) or _stem(lemma_a) == _stem(lemma_b)


def is_negation(w: str) -> bool:
    return w in NEGATION or w.replace("'", "") in NEGATION_CONTRACTIONS


def contraction_stem(w: str) -> str | None:
    """``don't`` / ``dont`` -> ``do``, ``can't`` -> ``can``, ``won't`` -> ``will``; None otherwise."""
    bare = w.replace("'", "")
    if bare in _NEG_STEMS:
        return _NEG_STEMS[bare]
    if bare in NEGATION_CONTRACTIONS and bare.endswith("nt"):
        return bare[:-2]
    return None


def _expand(tokens: list[str]) -> str:
    """The region's text with contractions written out and spaces removed, for the artifact check."""
    out = []
    for w in tokens:
        st = contraction_stem(w)
        if st:
            out.append(st + "not")
            continue
        bare = w.replace("'", "")
        if "'" in w:
            for suf, exp in _SUFFIX_EXPANSIONS:
                if w.endswith(suf) and len(w) > len(suf):
                    bare = w[: -len(suf)] + exp
                    break
        out.append(_POS_CONTRACTIONS.get(bare, bare))
    return "".join(out)


def _compound_cover(a: list[str], b: list[str]) -> list[bool]:
    """Mark words of ``a`` that are a 2-3 word run of ``b`` joined, or one piece of such a run (spacing artifacts)."""
    cov = [False] * len(a)
    for i, t in enumerate(a):
        for j in range(len(b)):
            for k in (2, 3):
                if j + k <= len(b) and "".join(b[j : j + k]) == t:
                    cov[i] = True
    for j, t in enumerate(b):
        for i in range(len(a)):
            for k in (2, 3):
                if i + k <= len(a) and "".join(a[i : i + k]) == t:
                    for m in range(i, i + k):
                        cov[m] = True
    return cov


def _function_edits(r_all: list[str], h_all: list[str], r_rest: list[str], h_rest: list[str]) -> tuple[int, int, int]:
    """(negation, pronoun, preposition) edits in one region. Polarity is judged on the whole region;
    pronouns and prepositions on the unpaired words."""
    neg = int(any(map(is_negation, r_all)) != any(map(is_negation, h_all)))
    rp = {_PRONOUN_OF[w] for w in r_rest if w in _PRONOUN_OF}
    hp = {_PRONOUN_OF[w] for w in h_rest if w in _PRONOUN_OF}
    pron = min(len(rp - hp), len(hp - rp))
    rprep = [w for w in r_rest if w in _PREPOSITION_WORDS]
    hprep = [w for w in h_rest if w in _PREPOSITION_WORDS]
    prep = 0
    for r in rprep:
        for i, h in enumerate(hprep):
            if frozenset((r, h)) in OPPOSITE_PREPOSITIONS:
                prep += 1
                hprep.pop(i)
                break
    return neg, pron, prep


def _is_content(word: str, pos: str) -> bool:
    return pos in CONTENT_POS and not is_negation(word) and word not in CLOSED_CLASS


# --------------------------------------------------------------------------- #
# The measure
# --------------------------------------------------------------------------- #
def edits(hyp: str, ref: str, htags: list[tuple[str, str]], rtags: list[tuple[str, str]]) -> dict[str, int]:
    """Edit counts for one normalized pair: ``content``, ``entity``, ``negation``, ``pronoun``,
    ``preposition``. ``htags`` / ``rtags`` are (lemma, POS) per word, from :meth:`MeaningErrors.tag`."""
    out = {"content": 0, "entity": 0, "negation": 0, "pronoun": 0, "preposition": 0}
    if not hyp or not ref:
        # nothing to align: every content word of the non-empty side is deleted or inserted
        tags = rtags if ref else htags
        words = (ref or hyp).split()
        out["content"] = sum(_is_content(w, p) for w, (_, p) in zip(words, tags))
        out["entity"] = sum(p in ENTITY_POS for _, p in tags) if ref else 0
        out["negation"] = int(any(map(is_negation, words)))
        return out
    hw, rw = hyp.split(), ref.split()
    regions, cur = [], []
    for ch in jiwer.process_words(ref, hyp).alignments[0]:
        if ch.type == "equal":
            if cur:
                regions.append(cur)
                cur = []
        else:
            cur.append(ch)
    if cur:
        regions.append(cur)

    for reg in regions:
        r_idx = [i for c in reg for i in range(c.ref_start_idx, c.ref_end_idx)]
        h_idx = [i for c in reg for i in range(c.hyp_start_idx, c.hyp_end_idx)]
        r_tok, h_tok = [rw[i] for i in r_idx], [hw[i] for i in h_idx]
        if "".join(r_tok) == "".join(h_tok):
            continue  # spacing / compounding artifact
        if "".join(r_tok).replace("'", "") == "".join(h_tok).replace("'", "") or _expand(r_tok) == _expand(h_tok):
            continue  # an apostrophe, or a contraction written out
        r_cov, h_cov = _compound_cover(r_tok, h_tok), _compound_cover(h_tok, r_tok)
        for a, ri in enumerate(r_idx):  # pair the rest by word family across the region
            if r_cov[a]:
                continue
            for b, hi in enumerate(h_idx):
                if not h_cov[b] and (same_word_family(rw[ri], hw[hi], rtags[ri][0], htags[hi][0])
                                     or contraction_stem(rw[ri]) == hw[hi] or contraction_stem(hw[hi]) == rw[ri]):
                    r_cov[a] = h_cov[b] = True
                    break
        r_rest = [ri for a, ri in enumerate(r_idx) if not r_cov[a]]
        h_rest = [hi for b, hi in enumerate(h_idx) if not h_cov[b]]
        r_content = [ri for ri in r_rest if _is_content(rw[ri], rtags[ri][1])]
        h_content = [hi for hi in h_rest if _is_content(hw[hi], htags[hi][1])]
        out["content"] += max(len(r_content), len(h_content))
        out["entity"] += sum(rtags[ri][1] in ENTITY_POS for ri in r_content)
        neg, pron, prep = _function_edits(r_tok, h_tok, [rw[i] for i in r_rest], [hw[i] for i in h_rest])
        out["negation"] += neg
        out["pronoun"] += pron
        out["preposition"] += prep
    return out


def fluent(n_hyp: int, n_ref: int) -> bool:
    """Output length within 0.8 to 1.25 times the reference, or within one word of it."""
    return 0.8 <= n_hyp / max(n_ref, 1) <= 1.25 or abs(n_hyp - n_ref) <= 1


class MeaningErrors:
    """Flags meaning errors for pairs of normalized transcripts (see module docstring)."""

    FLAGS = ("meaning_error", "meaning_error_fluent", "silent_meaning_error", "entity_edit")

    def __init__(self, model: str = "en_core_web_sm"):
        import spacy

        self.nlp = spacy.load(model, disable=["parser", "ner"])

    def tag(self, texts: Iterable[str]) -> list[list[tuple[str, str]]]:
        """(lemma, POS) per whitespace word, tagging the words as given (no re-tokenization)."""
        from spacy.tokens import Doc

        docs = self.nlp.pipe((Doc(self.nlp.vocab, words=t.split() or ["_"]) for t in texts), batch_size=512)
        return [[(t.lemma_.lower(), t.pos_) for t in d] for d in docs]

    def table(self, hyps: Sequence[str], refs: Sequence[str]) -> pd.DataFrame:
        """Per-utterance edit counts and flags for normalized ``hyps`` against normalized ``refs``."""
        ht, rt = self.tag(hyps), self.tag(refs)
        rows = []
        for h, r, a, b in zip(hyps, refs, ht, rt):
            e = edits(h, r, a, b)
            n = e["content"] + e["negation"] + e["pronoun"] + e["preposition"]
            w = wer(h, r)
            fl = fluent(len(h.split()), len(r.split()))
            rows.append({"n_meaning_edits": n, "n_content_edits": e["content"], "n_entity_edits": e["entity"],
                         "n_negation_edits": e["negation"], "n_pronoun_edits": e["pronoun"], "n_preposition_edits": e["preposition"],
                         "wer": w, "fluent": fl, "empty": not h,
                         "meaning_error": n >= 1, "meaning_error_fluent": n >= 1 and fl,
                         "silent_meaning_error": n >= 1 and fl and w < 0.2, "entity_edit": e["entity"] >= 1})
        return pd.DataFrame(rows)

    def flags(self, hyps: Sequence[str], refs: Sequence[str]) -> pd.DataFrame:
        """Just the boolean flags, in the shape :func:`capstone.evaluate.per_utterance` accepts."""
        return self.table(hyps, refs)[list(self.FLAGS)].astype(bool)
