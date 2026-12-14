"""
Task 1 - Dataset preparation and preprocessing (CoNLL-2014 shared task test set)

The doc-gec repository (github.com/chrisjbryant/doc-gec) points to the official
CoNLL-2014 test data:  https://www.comp.nus.edu.sg/~nlp/conll14st/conll14st-test-data.tar.gz
We use  noalt/official-2014.combined.m2  (1,312 sentences, 2 annotators, M2 format).

M2 format:
    S <tokenised sentence>
    A <start> <end>|||<error type>|||<correction>|||REQUIRED|||-NONE-|||<annotator id>

Steps:
  1. download + extract the archive (skipped if already present)
  2. parse the M2 file -> sentences + gold edits for each annotator
  3. detokenise the sentences (model input should look like normal text)
  4. build the reference (corrected) sentence for each annotator
  5. map the NUCLE error tags to the categories of the assignment and print statistics
  6. save data/conll14_test.jsonl, data/category_examples.csv, data/dataset_stats.csv

Run:  python data/prepare_dataset.py
"""

import os
import json
import tarfile
import urllib.request
from collections import Counter, defaultdict

import pandas as pd
from nltk.tokenize.treebank import TreebankWordDetokenizer

URL = "https://www.comp.nus.edu.sg/~nlp/conll14st/conll14st-test-data.tar.gz"
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
ARCHIVE = os.path.join(DATA_DIR, "conll14st-test-data.tar.gz")
M2_FILE = os.path.join(DATA_DIR, "conll14st-test-data", "noalt", "official-2014.combined.m2")

# NUCLE tag -> assignment category
NUCLE_TO_CATEGORY = {
    "SVA": "Subject-verb agreement",
    "Vt": "Verb tense and aspect",
    "ArtOrDet": "Article / determiner",
    "Prep": "Preposition",
    "Pref": "Pronoun", "Pform": "Pronoun",
    "WOinc": "Word order", "WOadv": "Word order",
    "Nn": "Singular / plural noun",
    "Vform": "Verb form", "Vm": "Verb form",
}

detok = TreebankWordDetokenizer()


def download():
    if os.path.exists(M2_FILE):
        return
    if not os.path.exists(ARCHIVE):
        print("downloading CoNLL-2014 test data ...")
        urllib.request.urlretrieve(URL, ARCHIVE)
    with tarfile.open(ARCHIVE) as tar:
        tar.extractall(DATA_DIR)


def detokenize(tokens):
    text = detok.detokenize(tokens)
    return text.replace(" n't", "n't")


def apply_edits(tokens, edits):
    """Apply gold edits of one annotator to get the corrected token list."""
    out = list(tokens)
    # go from right to left so earlier offsets stay valid
    for start, end, _, cor in sorted(edits, key=lambda e: (e[0], e[1]), reverse=True):
        if start < 0:                # noop edit
            continue
        out[start:end] = cor.split() if cor else []
    return out


def parse_m2(path):
    with open(path, encoding="utf-8") as f:
        blocks = f.read().strip().split("\n\n")
    data = []
    for i, block in enumerate(blocks):
        lines = block.strip().split("\n")
        tokens = lines[0][2:].split()
        edits = defaultdict(list)          # annotator -> edits
        annotators = set()
        for line in lines[1:]:
            span, etype, cor, _, _, ann = line[2:].split("|||")
            start, end = map(int, span.split())
            ann = int(ann)
            annotators.add(ann)
            if etype == "noop":
                continue
            cor = "" if cor == "-NONE-" else cor
            edits[ann].append((start, end, etype, cor))
        if not annotators:
            annotators = {0, 1}
        data.append({
            "id": i,
            "tokens": tokens,
            "source": detokenize(tokens),
            "edits": {a: edits.get(a, []) for a in sorted(annotators)},
        })
    return data


def main():
    download()
    data = parse_m2(M2_FILE)

    type_counter = Counter()
    examples = defaultdict(list)
    for d in data:
        d["references"] = {}
        for ann, edits in d["edits"].items():
            d["references"][ann] = detokenize(apply_edits(d["tokens"], edits))
            for s, e, t, c in edits:
                type_counter[t] += 1
                cat = NUCLE_TO_CATEGORY.get(t)
                if cat and len(examples[cat]) < 5 and len(d["tokens"]) < 30:
                    examples[cat].append({
                        "category": cat, "nucle_tag": t,
                        "error": " ".join(d["tokens"][s:e]) or "(missing)",
                        "correction": c or "(delete)",
                        "sentence": d["source"]})

    # save the processed sentences
    out_path = os.path.join(DATA_DIR, "conll14_test.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for d in data:
            f.write(json.dumps(d) + "\n")

    # statistics
    n = len(data)
    n_correct = sum(all(len(e) == 0 for e in d["edits"].values()) for d in data)
    lens = [len(d["tokens"]) for d in data]
    print(f"sentences             : {n}")
    print(f"tokens                : {sum(lens)}  (avg {sum(lens) / n:.1f} per sentence)")
    print(f"sentences w/o errors  : {n_correct}  (both annotators)")
    print(f"total edits (2 annot.): {sum(type_counter.values())}")

    cat_counts = Counter()
    for t, c in type_counter.items():
        cat_counts[NUCLE_TO_CATEGORY.get(t, "Other")] += c
    stats = pd.DataFrame(sorted(cat_counts.items(), key=lambda x: -x[1]),
                         columns=["category", "edits"])
    stats["percent"] = (100 * stats["edits"] / stats["edits"].sum()).round(1)
    print("\nedits per category:\n", stats.to_string(index=False))
    stats.to_csv(os.path.join(DATA_DIR, "dataset_stats.csv"), index=False)

    rows = [x for cat in NUCLE_TO_CATEGORY.values() for x in examples.get(cat, [])]
    pd.DataFrame(rows).drop_duplicates().to_csv(
        os.path.join(DATA_DIR, "category_examples.csv"), index=False)
    print(f"\nsaved {out_path}")


if __name__ == "__main__":
    main()
