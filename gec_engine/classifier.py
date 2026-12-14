"""
Error detection + classification.

We align the original and corrected sentence with ERRANT
(Bryant et al., 2017). ERRANT gives every edit a type such as
R:VERB:SVA (replace, verb, subject-verb agreement) or M:DET (missing determiner).
We map these types to the categories required in the assignment and
write a short explanation for each edit.
"""

import re

PAST_WORDS = re.compile(r"\b(yesterday|ago|last \w+|in (19|20)\d\d)\b", re.I)
FUTURE_WORDS = re.compile(r"\b(tomorrow|next \w+|will)\b", re.I)
SINCE_FOR = re.compile(r"\b(since|for) \w+", re.I)

CATEGORY_MAP = {
    "VERB:SVA": "Subject-verb agreement",
    "VERB:TENSE": "Verb tense and aspect",
    "VERB:FORM": "Verb form",
    "DET": "Article / determiner",
    "PREP": "Preposition",
    "PRON": "Pronoun",
    "WO": "Word order",
    "NOUN:NUM": "Singular / plural noun",
    "NOUN:INFL": "Singular / plural noun",
    "SPELL": "Spelling",
    "PUNCT": "Punctuation",
    "ORTH": "Capitalisation / spacing",
    "MORPH": "Word form",
    "NOUN:POSS": "Possessive",
    "CONTR": "Contraction",
    "VERB:INFL": "Verb form",
}

# the seven categories asked for in the assignment
MAIN_CATEGORIES = ["Subject-verb agreement", "Verb tense and aspect", "Article / determiner",
                   "Preposition", "Pronoun", "Word order", "Singular / plural noun"]


def map_errant_type(etype):
    """'R:VERB:SVA' -> 'Subject-verb agreement'."""
    rest = etype.split(":", 1)[1] if ":" in etype else etype
    if rest in CATEGORY_MAP:
        return CATEGORY_MAP[rest]
    if rest in ("NOUN", "VERB", "ADJ", "ADV", "CONJ", "PART"):
        return "Word choice"
    return "Other"


def find_subject(doc, tok_index):
    """Return the grammatical subject of the verb at tok_index (if any)."""
    if tok_index >= len(doc):
        return None
    tok = doc[tok_index]
    for cand in (tok, tok.head):
        for c in cand.children:
            if c.dep_ in ("nsubj", "nsubjpass"):
                # use the full noun phrase head, e.g. "results" in "The results of ..."
                return c
    return None


def explain(edit, category, orig_doc):
    o, c = edit.o_str, edit.c_str
    op = edit.type[0]          # M = missing, U = unnecessary, R = replace

    if category == "Subject-verb agreement":
        subj = find_subject(orig_doc, edit.o_start)
        if subj is not None:
            number = "plural" if subj.tag_ in ("NNS", "NNPS") or subj.lower_ in \
                ("we", "they", "you") else "singular"
            return (f"The subject '{subj.text}' is {number}, so the verb must be "
                    f"'{c}' instead of '{o}'.")
        return f"The verb '{o}' does not agree with its subject; use '{c}'."

    if category == "Verb tense and aspect":
        text = orig_doc.text
        m = PAST_WORDS.search(text)
        if m:
            return (f"The time expression '{m.group(0)}' refers to a finished past time, "
                    f"so '{o}' should be '{c}'.")
        m = SINCE_FOR.search(text)
        if m:
            return (f"'{m.group(0)}' describes an action continuing up to now, so the "
                    f"perfect form '{c}' is needed.")
        m = FUTURE_WORDS.search(text)
        if m:
            return f"The context ('{m.group(0)}') requires the form '{c}'."
        return f"The tense '{o}' does not fit the context; '{c}' is suggested."

    if category == "Article / determiner":
        if op == "M":
            return f"A determiner is missing here: add '{c}'."
        if op == "U":
            return f"The determiner '{o}' is not needed here."
        if o.lower() in ("a", "an") and c.lower() in ("a", "an"):
            return (f"Use '{c}' because the next word starts with a "
                    f"{'vowel' if c.lower() == 'an' else 'consonant'} sound.")
        return f"The determiner '{o}' should be '{c}'."

    if category == "Preposition":
        if op == "U":
            return f"The verb/adjective here does not take the preposition '{o}'; remove it."
        if op == "M":
            return f"The preposition '{c}' is required here."
        return f"The correct preposition in this phrase is '{c}', not '{o}'."

    if category == "Pronoun":
        return f"The pronoun '{o}' is in the wrong form/case here; use '{c}'."

    if category == "Word order":
        return f"The words are in the wrong order: '{o}' should be '{c}'."

    if category == "Singular / plural noun":
        return f"The noun number does not fit the context: '{o}' should be '{c}'."

    if category == "Verb form":
        return f"Wrong verb form: '{o}' should be '{c}'."

    if op == "M":
        return f"Insert '{c}'."
    if op == "U":
        return f"Remove '{o}'."
    return f"Replace '{o}' with '{c}'."


class ErrorClassifier:

    def __init__(self, annotator):
        self.annotator = annotator          # errant.Annotator

    def classify(self, original, corrected):
        """
        Returns a list of dicts, one per edit, with character offsets so the
        frontend can highlight the wrong and the corrected parts.
        """
        orig = self.annotator.parse(original)
        cor = self.annotator.parse(corrected)
        edits = self.annotator.annotate(orig, cor)

        results = []
        for e in edits:
            if e.type == "UNK":
                continue
            category = map_errant_type(e.type)
            o_span = self._char_span(orig, e.o_start, e.o_end)
            c_span = self._char_span(cor, e.c_start, e.c_end)
            results.append({
                "incorrect": e.o_str,
                "correction": e.c_str,
                "errant_type": e.type,
                "category": category,
                "explanation": explain(e, category, orig),
                "orig_span": o_span,        # [start, end] in original sentence
                "corr_span": c_span,        # [start, end] in corrected sentence
            })
        return results

    @staticmethod
    def _char_span(doc, start, end):
        if start == end:                   # insertion point
            pos = doc[start].idx if start < len(doc) else len(doc.text)
            return [pos, pos]
        return [doc[start].idx, doc[end - 1].idx + len(doc[end - 1].text)]
