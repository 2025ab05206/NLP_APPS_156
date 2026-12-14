"""
Rule based grammar checker built on spaCy POS tags + dependency parse.

Rules implemented
  1. Subject-verb agreement  (uses the nsubj dependency, so it works even
                              when the subject is far from the verb)
  2. Article a / an          (based on the sound of the next word)
  3. Tense: present perfect used with a finished past time expression
            ("I have seen him yesterday" -> "I saw him yesterday")
  4. Preposition collocations (interested on -> interested in, discuss about -> discuss)
  5. Singular / plural with determiners and quantifiers
            (this books, many friend, one of my friend)
  6. Pronoun case            (me and my sister went..., to we -> to us)

Rules are precise but cover only the patterns we wrote, so recall is low.
"""

import re

# ---------------------------------------------------------------- word lists
SG_PRONOUNS = {"he", "she", "it", "this", "that", "everyone", "everybody", "someone",
               "somebody", "anyone", "anybody", "nobody", "no one", "each", "everything",
               "nothing", "something", "anything", "one"}
PL_PRONOUNS = {"we", "they", "you", "these", "those", "both", "many", "several", "few"}

PAST_MARKERS = re.compile(
    r"\b(yesterday|ago|last (night|week|month|year|monday|tuesday|wednesday|thursday|"
    r"friday|saturday|sunday|semester|time)|in (19|20)\d\d)\b", re.I)

# past participle -> simple past (only irregular ones, regular -ed stays the same)
PARTICIPLE_TO_PAST = {
    "seen": "saw", "gone": "went", "done": "did", "eaten": "ate", "written": "wrote",
    "taken": "took", "given": "gave", "been": "was", "begun": "began", "broken": "broke",
    "chosen": "chose", "driven": "drove", "drunk": "drank", "fallen": "fell",
    "forgotten": "forgot", "gotten": "got", "known": "knew", "ridden": "rode",
    "risen": "rose", "run": "ran", "spoken": "spoke", "stolen": "stole", "sung": "sang",
    "swum": "swam", "thrown": "threw", "woken": "woke", "worn": "wore", "come": "came",
    "become": "became", "flown": "flew", "grown": "grew", "shown": "showed",
    "drawn": "drew", "hidden": "hid", "bitten": "bit", "shaken": "shook",
}

# (head word lemma, wrong preposition) -> right preposition ("" means delete it)
PREP_FIXES = {
    ("interested", "on"): "in", ("interested", "at"): "in", ("interested", "about"): "in",
    ("discuss", "about"): "", ("reach", "to"): "", ("emphasize", "on"): "",
    ("emphasise", "on"): "", ("explain", "about"): "", ("comprise", "of"): "",
    ("depend", "of"): "on", ("depend", "from"): "on", ("married", "with"): "to",
    ("good", "in"): "at", ("bad", "in"): "at", ("afraid", "from"): "of",
    ("aware", "about"): "of", ("consist", "from"): "of", ("responsible", "of"): "for",
    ("angry", "on"): "with", ("congratulate", "for"): "on", ("superior", "than"): "to",
    ("similar", "with"): "to", ("capable", "to"): "of", ("listen", "at"): "to",
    ("participate", "on"): "in", ("insist", "for"): "on",
}

QUANTIFIERS = {"many", "several", "few", "various", "numerous", "both", "two", "three",
               "four", "five", "six", "seven", "eight", "nine", "ten", "these", "those"}
UNCOUNTABLE = {"information", "equipment", "advice", "research", "furniture", "homework",
               "knowledge", "luggage", "baggage", "news", "progress", "evidence", "money",
               "work", "traffic", "feedback", "software", "data", "water", "rice"}
IRREGULAR_PLURAL = {"child": "children", "man": "men", "woman": "women", "person": "people",
                    "foot": "feet", "tooth": "teeth", "mouse": "mice", "analysis": "analyses"}

SUBJ_TO_OBJ = {"i": "me", "he": "him", "she": "her", "we": "us", "they": "them"}
OBJ_TO_SUBJ = {v: k for k, v in SUBJ_TO_OBJ.items()}


# ---------------------------------------------------------------- helpers
def match_case(new, old):
    if old.isupper() and len(old) > 1:
        return new.upper()
    if old[:1].isupper():
        return new[:1].upper() + new[1:]
    return new


def needs_an(word):
    w = word.lower()
    if word.isupper() and len(word) > 1:                  # acronyms: an MBA, a NASA
        return w[0] in "aefhilmnorsx"
    if w.startswith(("hour", "honest", "honor", "honour", "heir")):
        return True
    if w.startswith(("uni", "use", "usu", "uti", "ura", "eu", "ewe", "one", "once", "ubiq")):
        return False
    return w[:1] in "aeiou"


def third_person(lemma):
    special = {"be": "is", "have": "has", "do": "does", "go": "goes"}
    if lemma in special:
        return special[lemma]
    if re.search(r"(s|sh|ch|x|z|o)$", lemma):
        return lemma + "es"
    if re.search(r"[^aeiou]y$", lemma):
        return lemma[:-1] + "ies"
    return lemma + "s"


def pluralise(noun):
    n = noun.lower()
    if n in IRREGULAR_PLURAL:
        return IRREGULAR_PLURAL[n]
    if re.search(r"(s|sh|ch|x|z)$", n):
        return noun + "es"
    if re.search(r"[^aeiou]y$", n):
        return noun[:-1] + "ies"
    return noun + "s"


# nouns that are used with both singular and plural verbs -> rule does not touch them
EITHER_NUMBER = {"data", "media", "staff", "team", "family", "committee", "government",
                 "audience", "crew", "jury", "public", "class", "majority", "series", "species"}


def subject_number(subj):
    """'sg', 'pl', 'I' or None for the nsubj token."""
    w = subj.lower_
    if w in EITHER_NUMBER:
        return None
    if w == "i":
        return "I"
    if any(c.dep_ == "conj" for c in subj.children):      # "Ram and Sita"
        return "pl"
    if w in SG_PRONOUNS:
        return "sg"
    if w in PL_PRONOUNS:
        return "pl"
    if subj.tag_ in ("NNS", "NNPS"):
        return "pl"
    if subj.tag_ in ("NN", "NNP"):
        return "sg"
    return None


# ---------------------------------------------------------------- rule checker
class RuleChecker:

    def __init__(self, nlp):
        self.nlp = nlp

    def correct(self, sentence):
        """Returns (corrected_sentence, list_of_rule_names_fired)."""
        doc = self.nlp(sentence)
        edits = {}          # token index -> replacement text ("" = delete)
        fired = []

        for rule in (self._sva, self._articles, self._tense, self._prepositions,
                     self._noun_number, self._pronoun_case):
            for i, new in rule(doc):
                if i not in edits:
                    edits[i] = new
                    fired.append(rule.__name__.strip("_"))

        if not edits:
            return sentence, []
        return self._rebuild(doc, edits), fired

    @staticmethod
    def _rebuild(doc, edits):
        out = ""
        for tok in doc:
            if tok.i in edits:
                new = edits[tok.i]
                if new == "":
                    continue
                out += new + tok.whitespace_
            else:
                out += tok.text_with_ws
        out = re.sub(r"\s+", " ", out).strip()
        return out[:1].upper() + out[1:]

    # 1. subject verb agreement
    def _sva(self, doc):
        for tok in doc:
            if tok.dep_ not in ("nsubj", "nsubjpass"):
                continue
            num = subject_number(tok)
            if num is None:
                continue
            verb = tok.head
            # the finite verb is the first auxiliary if there is one
            auxes = [c for c in verb.children if c.dep_ in ("aux", "auxpass") and c.i > tok.i]
            finite = auxes[0] if auxes else verb
            if finite.tag_ == "MD" or finite.i < tok.i:
                continue
            word = finite.lower_
            new = None
            # subjunctive "If I were you", "I wish he were here" is correct
            if word == "were" and any(t.lower_ in ("if", "wish", "though") for t in doc[:tok.i]):
                continue

            if finite.lemma_ == "be":
                if word in ("is", "are", "am", "'s", "'re", "'m"):
                    new = {"sg": "is", "pl": "are", "I": "am"}[num]
                elif word in ("was", "were"):
                    new = "were" if num == "pl" else "was"
            elif word in ("doesn't", "don't"):
                new = "doesn't" if num == "sg" else "don't"
            elif finite.lemma_ == "do" and finite.tag_ in ("VBZ", "VBP") and \
                    any(c.dep_ == "neg" for c in verb.children):
                new = "does" if num == "sg" else "do"
            elif finite.tag_ in ("VBZ", "VBP") or (finite.tag_ == "VB" and finite.dep_ == "ROOT"):
                lemma = finite.lemma_.lower()
                new = third_person(lemma) if num == "sg" else lemma

            if new and new != word:
                yield finite.i, match_case(new, finite.text)

    # 2. a / an
    def _articles(self, doc):
        for tok in doc[:-1]:
            if tok.lower_ not in ("a", "an"):
                continue
            nxt = doc[tok.i + 1]
            if not nxt.is_alpha:
                continue
            right = "an" if needs_an(nxt.text) else "a"
            if tok.lower_ != right:
                yield tok.i, match_case(right, tok.text)

    # 3. present perfect + finished past time  -> simple past
    def _tense(self, doc):
        if not PAST_MARKERS.search(doc.text) or re.search(r"\bsince\b", doc.text, re.I):
            return
        for tok in doc:
            if tok.tag_ != "VBN":
                continue
            haves = [c for c in tok.children if c.dep_ == "aux" and c.lemma_ == "have"]
            if not haves or any(c.lemma_ in ("will", "would", "must") for c in tok.children):
                continue
            part = tok.lower_
            if part in PARTICIPLE_TO_PAST:
                past = PARTICIPLE_TO_PAST[part]
            elif part.endswith("ed"):
                past = part
            else:
                continue
            if part == "been":
                subj = [c for c in tok.children if c.dep_ == "nsubj"]
                past = "were" if subj and subject_number(subj[0]) == "pl" else "was"
            yield haves[0].i, ""
            yield tok.i, match_case(past, tok.text)

    # 4. prepositions
    def _prepositions(self, doc):
        for tok in doc:
            if tok.dep_ not in ("prep", "dative", "agent") and tok.pos_ != "ADP":
                continue
            head = tok.head
            for key in (head.lemma_.lower(), head.lower_):
                if (key, tok.lower_) in PREP_FIXES:
                    yield tok.i, match_case(PREP_FIXES[(key, tok.lower_)], tok.text)
                    break

    # 5. singular / plural noun with determiners
    def _noun_number(self, doc):
        for tok in doc:
            low = tok.lower_
            head = tok.head
            # this books -> these books
            if low in ("this", "that") and tok.dep_ == "det" and head.tag_ == "NNS":
                yield tok.i, match_case("these" if low == "this" else "those", tok.text)
            # many friend -> many friends
            elif low in QUANTIFIERS and tok.dep_ in ("amod", "nummod", "det") and \
                    head.tag_ == "NN" and head.i > tok.i and head.lower_ not in UNCOUNTABLE:
                yield head.i, pluralise(head.text)
            # one of my friend -> one of my friends
            elif tok.tag_ == "NN" and tok.dep_ == "pobj" and head.lower_ == "of" and \
                    head.head.lower_ == "one" and tok.lower_ not in UNCOUNTABLE:
                yield tok.i, pluralise(tok.text)
            # informations -> information
            elif low.endswith("s") and low[:-1] in UNCOUNTABLE and tok.pos_ == "NOUN":
                yield tok.i, tok.text[:-1]

    # 6. pronoun case
    def _pronoun_case(self, doc):
        for tok in doc:
            low = tok.lower_
            if tok.dep_ == "pobj" and low in SUBJ_TO_OBJ and low != "i":
                yield tok.i, SUBJ_TO_OBJ[low]
            elif tok.dep_ == "pobj" and low == "i" and tok.i > 0 and \
                    doc[tok.i - 1].lower_ == "and":
                yield tok.i, "me"
            elif tok.dep_ in ("nsubj", "conj") and low in OBJ_TO_SUBJ:
                # "Him and me went" -> "He and I went"
                # (the rule only fixes the case; it does not reorder to "My sister and I")
                if tok.dep_ == "nsubj" or tok.head.dep_ == "nsubj":
                    new = "I" if low == "me" else match_case(OBJ_TO_SUBJ[low], tok.text)
                    yield tok.i, new
