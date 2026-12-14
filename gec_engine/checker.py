"""
Main grammar checking pipeline used by the Flask app and by evaluate.py

    text -> clean/validate -> sentence split -> correction -> classification

Three configurations (used for the comparison in Task 4):
    "rule"   : only the spaCy rule based checker
    "t5"     : pretrained T5 output used directly (basic model correction)
    "hybrid" : T5 + over-correction gate + rule based checker   (default)

Over-correction gate (hybrid mode)
    The T5 output is split into individual edits with ERRANT. Every edit is
    scored separately:
        delta = log P(original with only this edit | original)
              - log P(original                     | original)
    i.e. how much more likely the model finds the sentence after this one edit
    than the unchanged sentence. An edit is kept only if delta >= MARGIN.
    Additionally, if the T5 output is very different from the input
    (word similarity < MIN_SIMILARITY) all model edits are rejected, because a
    large rewrite usually changes the meaning.
    Finally the rule based checker is run on the result to catch errors the
    model missed (e.g. "an university", "have seen ... yesterday").
"""

import re
import time
from difflib import SequenceMatcher

import spacy
import errant

from .preprocess import clean_text, validate_text, split_sentences, same_sentence
from .rules import RuleChecker
from .classifier import ErrorClassifier

MODES = ("hybrid", "t5", "rule")
MARGIN = 1.0            # chosen with the sweep on the CoNLL dev split (evaluate.py)
MIN_SIMILARITY = 0.5


def word_similarity(a, b):
    return SequenceMatcher(None, a.lower().split(), b.lower().split()).ratio()


def apply_edits(tokens, edits):
    """
    tokens : list of (text, trailing_whitespace) of the original sentence
    edits  : list of (o_start, o_end, correction_string)
    Returns the corrected sentence as a string.
    """
    toks = [list(t) for t in tokens]
    for start, end, cor in sorted(edits, key=lambda e: (e[0], e[1]), reverse=True):
        if start == end:                                   # insertion
            ws = " "
            new = [[cor, ws]] if cor else []
        else:
            ws = toks[end - 1][1]
            new = [[cor, ws]] if cor else []
        toks[start:end] = new
    text = "".join(t + w for t, w in toks)
    text = re.sub(r"\s+([.,!?;:%])", r"\1", text)          # no space before punctuation
    text = re.sub(r"\s+", " ", text).strip()
    return text[:1].upper() + text[1:]


def decide(src, gated, rule_out, rule_on_gated):
    """Final hybrid output for one sentence -> (sentence, source)."""
    if not same_sentence(src, gated):
        if not same_sentence(gated, rule_on_gated):
            return rule_on_gated, "model+rule"
        return gated, "model"
    if not same_sentence(src, rule_out):
        return rule_out, "rule"
    return src, "none"


class GrammarChecker:

    def __init__(self, use_model=True, device=None):
        print("[GEC] loading spaCy + ERRANT ...")
        self.nlp = spacy.load("en_core_web_sm")
        self.annotator = errant.load("en", self.nlp)
        self.rules = RuleChecker(self.nlp)
        self.classifier = ErrorClassifier(self.annotator)
        self.t5 = None
        if use_model:
            from .t5_model import T5Corrector      # imported here so rule mode works without torch
            self.t5 = T5Corrector(device=device)

    def device_info(self):
        return self.t5.gpu_name() if self.t5 else "CPU (rules only)"

    # ------------------------------------------------------------------
    def score_model_edits(self, sentences, t5_outputs):
        """
        For every sentence: split the T5 output into ERRANT edits and score
        each edit on its own. Returns a list of dicts:
            {"tokens": [(text, ws)], "edits": [(start, end, cor, delta)], "similarity": x}
        """
        info, pairs_src, pairs_tgt = [], [], []
        for src, out in zip(sentences, t5_outputs):
            orig = self.annotator.parse(src)
            tokens = [(t.text, t.whitespace_) for t in orig]
            edits = []
            if not same_sentence(src, out):
                cor = self.annotator.parse(out)
                edits = [(e.o_start, e.o_end, e.c_str) for e in self.annotator.annotate(orig, cor)]
            info.append({"tokens": tokens, "edits": edits,
                         "similarity": word_similarity(src, out)})
            if edits:
                pairs_src.append(src)                     # reference: copy the sentence
                pairs_tgt.append(src)
                for e in edits:
                    pairs_src.append(src)
                    pairs_tgt.append(apply_edits(tokens, [e]))

        scores = self.t5.log_prob(pairs_src, pairs_tgt) if pairs_src else []
        k = 0
        for item in info:
            if not item["edits"]:
                continue
            base = scores[k]
            k += 1
            scored = []
            for e in item["edits"]:
                scored.append((*e, round(scores[k] - base, 4)))
                k += 1
            item["edits"] = scored
        return info

    @staticmethod
    def gated_sentence(src, item, margin=MARGIN, min_sim=MIN_SIMILARITY):
        """Apply only the model edits that pass the gate."""
        if item["similarity"] < min_sim:
            return src
        keep = [(s, e, c) for s, e, c, d in item["edits"] if d >= margin]
        return apply_edits(item["tokens"], keep) if keep else src

    def correct_sentences(self, sentences, mode="hybrid"):
        """Returns list of (corrected, source, edit_scores)."""
        rule_out = [self.rules.correct(s)[0] for s in sentences]
        if mode == "rule" or self.t5 is None:
            return [(r, "rule" if not same_sentence(s, r) else "none", None)
                    for s, r in zip(sentences, rule_out)]

        t5_out = self.t5.correct(sentences)
        if mode == "t5":
            return [(t, "model" if not same_sentence(s, t) else "none", None)
                    for s, t in zip(sentences, t5_out)]

        results = []
        for s, r, item in zip(sentences, rule_out, self.score_model_edits(sentences, t5_out)):
            gated = self.gated_sentence(s, item)
            rule_on_gated = self.rules.correct(gated)[0] if gated != s else gated
            final, source = decide(s, gated, r, rule_on_gated)
            results.append((final, source, [list(e) for e in item["edits"]]))
        return results

    # ------------------------------------------------------------------
    def check_text(self, text, mode="hybrid"):
        """Full pipeline -> dictionary that Flask returns as JSON."""
        start = time.time()
        error = validate_text(text)
        if error:
            raise ValueError(error)
        if mode not in MODES:
            raise ValueError(f"Unknown mode '{mode}'. Use one of {MODES}.")

        text = clean_text(text)
        sentences = split_sentences(text, self.nlp)
        corrected = self.correct_sentences(sentences, mode)

        results = []
        for src, (cor, source, edit_scores) in zip(sentences, corrected):
            errors = self.classifier.classify(src, cor) if source != "none" else []
            if not errors:
                cor, source = src, "none"
            categories = list(dict.fromkeys(e["category"] for e in errors))
            results.append({
                "original": src,
                "corrected": cor,
                "has_error": bool(errors),
                "error_category": ", ".join(categories) if categories else "No error",
                "errors": errors,
                "source": source,
                "model_edit_scores": edit_scores,    # [start, end, correction, delta] per T5 edit
            })

        n_err = sum(r["has_error"] for r in results)
        return {
            "results": results,
            "summary": {
                "sentences": len(results),
                "sentences_with_errors": n_err,
                "total_errors": sum(len(r["errors"]) for r in results),
                "mode": mode,
                "device": self.device_info(),
                "time_ms": int((time.time() - start) * 1000),
            },
        }
