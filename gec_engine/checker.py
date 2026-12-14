"""
Main grammar checking pipeline used by the Flask app and by evaluate.py

    text -> clean/validate -> sentence split -> correction -> classification

Three configurations (used for the comparison in Task 4):
    "rule"   : only the spaCy rule based checker
    "t5"     : pretrained T5 output used directly (basic model correction)
    "hybrid" : T5 + over-correction gate + rule based fallback   (default)

Over-correction gate (hybrid mode) - a T5 edit is accepted only if
    (a) the model is clearly more confident in the corrected sentence than in
        the original one:  logP(corrected) - logP(original) >= MARGIN
    (b) the correction is not too different from the input
        (word level similarity >= MIN_SIMILARITY) so the meaning is preserved
If the model edit is rejected, the rule based correction is used instead
(which is the original sentence when no rule fires).
"""

import time
from difflib import SequenceMatcher

import spacy
import errant

from .preprocess import clean_text, validate_text, split_sentences, same_sentence
from .rules import RuleChecker
from .classifier import ErrorClassifier

MODES = ("hybrid", "t5", "rule")
MARGIN = 0.10           # chosen with the sweep in evaluate.py
MIN_SIMILARITY = 0.60


def word_similarity(a, b):
    return SequenceMatcher(None, a.lower().split(), b.lower().split()).ratio()


def decide(src, t5_out, delta, rule_out, rule_on_t5, margin=MARGIN, min_sim=MIN_SIMILARITY):
    """
    Final decision of the hybrid system for one sentence.
    Returns (final_sentence, source_of_correction)
    """
    model_changed = not same_sentence(src, t5_out)
    if model_changed and delta >= margin and word_similarity(src, t5_out) >= min_sim:
        # rules can still fix something the model missed
        if not same_sentence(t5_out, rule_on_t5):
            return rule_on_t5, "model+rule"
        return t5_out, "model"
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
    def correct_sentences(self, sentences, mode="hybrid"):
        """Returns list of (corrected, source, confidence_delta)."""
        rule_out = [self.rules.correct(s)[0] for s in sentences]
        if mode == "rule" or self.t5 is None:
            return [(r, "rule" if not same_sentence(s, r) else "none", None)
                    for s, r in zip(sentences, rule_out)]

        t5_out = self.t5.correct(sentences)
        if mode == "t5":
            return [(t, "model" if not same_sentence(s, t) else "none", None)
                    for s, t in zip(sentences, t5_out)]

        # hybrid: score original vs corrected with the same model
        lp_corr = self.t5.avg_log_prob(sentences, t5_out)
        lp_orig = self.t5.avg_log_prob(sentences, sentences)
        results = []
        for s, t, r, a, b in zip(sentences, t5_out, rule_out, lp_corr, lp_orig):
            delta = a - b
            rule_on_t5 = self.rules.correct(t)[0] if not same_sentence(s, t) else t
            final, source = decide(s, t, delta, r, rule_on_t5)
            results.append((final, source, round(delta, 4)))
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
        for src, (cor, source, delta) in zip(sentences, corrected):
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
                "confidence_delta": delta,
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
