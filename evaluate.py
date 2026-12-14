"""
Task 4 - Experimental evaluation and error analysis.

Evaluates four configurations:
    1. Rule-based only
    2. T5 basic            (pretrained model output used as it is)
    3. T5 + gate           (model edits filtered by the over-correction gate)
    4. Hybrid              (T5 + gate + rule based fallback)  <- the deployed system

on two datasets:
    A. data/test_sentences.csv : 45 hand written, unseen sentences
                                 (35 incorrect + 10 correct control sentences)
    B. CoNLL-2014 test set     : data/conll14_test.jsonl (run prepare_dataset.py first)
                                 split into dev (first 400 sent.) used only to choose the
                                 gate margin, and test (remaining 912 sent.) for reporting

Metrics
    - edit level Precision, Recall, F0.5 (ERRANT style: gold and system edits are
      both extracted with ERRANT; an edit is correct when start, end and
      correction string all match a gold edit)
    - GLEU (Napoles et al. 2015, single reference version)
    - exact match accuracy (sentence equals the reference)
    - over-correction rate (correct sentences that the system changed)

Usage:
    python evaluate.py                 # everything
    python evaluate.py --conll_n 200   # quick run on fewer CoNLL sentences
"""

import os
import json
import math
import time
import argparse
from collections import Counter

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gec_engine import GrammarChecker
from gec_engine.checker import decide, MARGIN, MIN_SIMILARITY
from gec_engine.preprocess import same_sentence
from gec_engine.classifier import map_errant_type, MAIN_CATEGORIES

BASE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(BASE, "results")
CONFIGS = ["Rule-based", "T5 basic", "T5 + gate", "Hybrid"]
DEV_SIZE = 400



# ====================================================================== metrics
def f_beta(tp, fp, fn, beta=0.5):
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = (1 + beta ** 2) * p * r / (beta ** 2 * p + r) if p + r else 0.0
    return p, r, f


def ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def gleu(sources, hyps, refs, max_n=4):
    """Corpus GLEU (Napoles et al., 2015): rewards n-grams shared with the reference
    and penalises n-grams that were in the source but should have been changed."""
    num = [0] * max_n
    den = [0] * max_n
    hyp_len = ref_len = 0
    for s, h, r in zip(sources, hyps, refs):
        s, h, r = s.lower().split(), h.lower().split(), r.lower().split()
        hyp_len += len(h)
        ref_len += len(r)
        for n in range(1, max_n + 1):
            hn, rn, sn = ngrams(h, n), ngrams(r, n), ngrams(s, n)
            s_not_r = sn - rn
            match = sum((hn & rn).values())
            penalty = sum((hn & s_not_r).values())
            num[n - 1] += max(match - penalty, 0)
            den[n - 1] += max(sum(hn.values()), 1)
    if min(num) == 0:
        return 0.0
    log_p = sum(math.log(a / b) for a, b in zip(num, den)) / max_n
    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / max(hyp_len, 1))
    return bp * math.exp(log_p)


class EditScorer:
    """
    Extracts edits with ERRANT and compares them with gold edits.
    Gold edits are also extracted with ERRANT (source -> reference), so gold and
    system edits use exactly the same tokenisation. (Comparing system edits with the
    original M2 token offsets gives false positives in every sentence, because spaCy
    and the CoNLL tokeniser split words like "e-mail" or "can't" differently.)
    """

    def __init__(self, annotator):
        self.ann = annotator
        self.memo = {}

    def edits(self, src, cor):
        if same_sentence(src, cor):
            return {}
        key = (src, cor)
        if key not in self.memo:
            orig = self.ann.parse(src)
            hyp = self.ann.parse(cor)
            self.memo[key] = {(e.o_start, e.o_end, e.c_str): e.type
                              for e in self.ann.annotate(orig, hyp) if e.type != "UNK"}
        return self.memo[key]


# ====================================================================== running systems
SWEEP_MARGINS = [-1000, 0, 0.5, 1, 2, 3, 4, 6]      # -1000 = gate switched off


def fmt_edits(item):
    """'a->b (1.23); ...' for the prediction csv files."""
    out = []
    for s, e, c, d in item["edits"]:
        o = " ".join(t for t, _ in item["tokens"][s:e])
        out.append(f"{o or '_'}->{c or '_'} ({d})")
    return "; ".join(out)


GEN_CACHE = os.path.join(RESULTS, "t5_generation_cache.json")


def t5_generate_cached(checker, sentences):
    """Beam search is the slowest step, so generated outputs are stored on disk
    and re-used when evaluate.py is run again (e.g. after changing the gate)."""
    cache = {}
    if os.path.exists(GEN_CACHE):
        with open(GEN_CACHE, encoding="utf-8") as f:
            cache = json.load(f)
    todo = [s for s in dict.fromkeys(sentences) if s not in cache]
    if todo:
        print(f"  generating {len(todo)} sentences with T5 ...")
        for s, o in zip(todo, checker.t5.correct(todo)):
            cache[s] = o
        with open(GEN_CACHE, "w", encoding="utf-8") as f:
            json.dump(cache, f)
    return [cache[s] for s in sentences]


def run_all_configs(checker, sentences, margin=MARGIN):
    """Run model + rules once and derive the 4 configurations from the cached outputs."""
    rule_out = [checker.rules.correct(s)[0] for s in sentences]
    t5_out = t5_generate_cached(checker, sentences)
    scored = checker.score_model_edits(sentences, t5_out)
    cache = dict(src=sentences, rule=rule_out, t5=t5_out, scored=scored, rule_memo={})
    return cache, outputs_for_margin(checker, cache, margin)


def outputs_for_margin(checker, cache, margin):
    out = {"Rule-based": cache["rule"], "T5 basic": cache["t5"], "T5 + gate": [], "Hybrid": []}
    memo = cache["rule_memo"]
    for s, r, item in zip(cache["src"], cache["rule"], cache["scored"]):
        gated = checker.gated_sentence(s, item, margin=margin)
        if gated not in memo:
            memo[gated] = checker.rules.correct(gated)[0]
        out["T5 + gate"].append(gated)
        out["Hybrid"].append(decide(s, gated, r, memo[gated] if gated != s else gated)[0])
    return out


# ====================================================================== test set
def evaluate_test_set(checker, scorer):
    df = pd.read_csv(os.path.join(BASE, "data", "test_sentences.csv"))
    src, ref = df["sentence"].tolist(), df["reference"].tolist()
    start = time.time()
    cache, outputs = run_all_configs(checker, src)
    elapsed = time.time() - start

    gold = [scorer.edits(s, r) for s, r in zip(src, ref)]
    rows, per_cat = [], []
    for cfg in CONFIGS:
        hyps = outputs[cfg]
        tp = fp = fn = 0
        cat_hits = Counter()
        for g, s, h, cat in zip(gold, src, hyps, df["category"]):
            he = scorer.edits(s, h)
            t = len(set(he) & set(g))
            tp, fp, fn = tp + t, fp + len(he) - t, fn + len(g) - t
            if cat != "Control":
                cat_hits[cat] += int(same_sentence(h, df.loc[df.sentence == s, "reference"].iloc[0]))
        p, r, f = f_beta(tp, fp, fn)
        exact = sum(same_sentence(h, x) for h, x in zip(hyps, ref)) / len(ref)
        ctrl = df.is_control == 1
        over = sum(not same_sentence(h, s) for h, s, c in zip(hyps, src, ctrl) if c) / ctrl.sum()
        rows.append({"config": cfg, "TP": tp, "FP": fp, "FN": fn,
                     "precision": p, "recall": r, "F0.5": f,
                     "GLEU": gleu(src, hyps, ref), "exact_match": exact,
                     "overcorrection_rate": over})
        cat_total = df[df.category != "Control"].category.value_counts()
        for cat, n in cat_total.items():
            per_cat.append({"config": cfg, "category": cat, "sentences": n,
                            "fully_corrected": cat_hits[cat],
                            "accuracy": cat_hits[cat] / n})

    pred = df.copy()
    for cfg in CONFIGS:
        pred[cfg] = outputs[cfg]
    pred["t5_raw"] = cache["t5"]
    pred["model_edits(delta)"] = [fmt_edits(x) for x in cache["scored"]]
    pred["hybrid_correct"] = [same_sentence(h, r) for h, r in zip(outputs["Hybrid"], ref)]
    return pd.DataFrame(rows), pd.DataFrame(per_cat), pred, elapsed


# ====================================================================== CoNLL-2014
def load_conll(n=None):
    path = os.path.join(BASE, "data", "conll14_test.jsonl")
    if not os.path.exists(path):
        raise SystemExit("run  python data/prepare_dataset.py  first")
    with open(path, encoding="utf-8") as f:
        data = [json.loads(line) for line in f]
    return data[:n] if n else data


def score_conll(scorer, data, hyps):
    """Edit level P/R/F0.5. With two annotators, for every sentence the annotator that
    gives the best F0.5 is used (same idea as the official M2 / ERRANT scorer)."""
    TP = FP = FN = 0
    cat_tp, cat_total = Counter(), Counter()
    for d, h in zip(data, hyps):
        src = d["source"]
        hyp_edits = scorer.edits(src, h)
        best = None
        for ann, ref in d["references"].items():
            gold = scorer.edits(src, ref)
            tp = len(set(hyp_edits) & set(gold))
            fp, fn = len(hyp_edits) - tp, len(gold) - tp
            key = (f_beta(TP + tp, FP + fp, FN + fn)[2], tp, -fp, -fn)
            if best is None or key > best[0]:
                best = (key, tp, fp, fn, gold)
        _, tp, fp, fn, gold = best
        TP, FP, FN = TP + tp, FP + fp, FN + fn
        for edit, t in gold.items():
            cat = map_errant_type(t)
            if cat in MAIN_CATEGORIES:
                cat_total[cat] += 1
                cat_tp[cat] += int(edit in hyp_edits)
    return TP, FP, FN, cat_tp, cat_total


def conll_metrics(scorer, data, outputs):
    src = [d["source"] for d in data]
    ref0 = [d["references"]["0"] for d in data]
    ref1 = [d["references"].get("1", d["references"]["0"]) for d in data]
    clean = [all(len(e) == 0 for e in d["edits"].values()) for d in data]
    rows, cats = [], []
    for cfg in CONFIGS:
        hyps = outputs[cfg]
        tp, fp, fn, cat_tp, cat_total = score_conll(scorer, data, hyps)
        p, r, f = f_beta(tp, fp, fn)
        exact = sum(same_sentence(h, a) or same_sentence(h, b)
                    for h, a, b in zip(hyps, ref0, ref1)) / len(data)
        over = sum(not same_sentence(h, s) for h, s, c in zip(hyps, src, clean) if c) / max(sum(clean), 1)
        changed = sum(not same_sentence(h, s) for h, s in zip(hyps, src)) / len(data)
        rows.append({"config": cfg, "TP": tp, "FP": fp, "FN": fn, "precision": p, "recall": r,
                     "F0.5": f, "GLEU": (gleu(src, hyps, ref0) + gleu(src, hyps, ref1)) / 2,
                     "exact_match": exact, "overcorrection_rate": over,
                     "sentences_changed": changed})
        for cat in sorted(cat_total):
            cats.append({"config": cfg, "category": cat, "gold_edits": cat_total[cat],
                         "corrected": cat_tp[cat], "recall": cat_tp[cat] / cat_total[cat]})
    return pd.DataFrame(rows), pd.DataFrame(cats)


def margin_sweep(checker, scorer, data, cache, margins):
    rows = []
    src = [d["source"] for d in data]
    clean = [all(len(e) == 0 for e in d["edits"].values()) for d in data]
    for m in margins:
        out = outputs_for_margin(checker, cache, m)
        for cfg in ("T5 + gate", "Hybrid"):
            tp, fp, fn, _, _ = score_conll(scorer, data, out[cfg])
            p, r, f = f_beta(tp, fp, fn)
            over = sum(not same_sentence(h, s) for h, s, c in zip(out[cfg], src, clean) if c) / max(sum(clean), 1)
            rows.append({"margin": m, "config": cfg, "precision": p, "recall": r, "F0.5": f,
                         "overcorrection_rate": over})
    return pd.DataFrame(rows)


# ====================================================================== plots
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]     # one fixed colour per configuration


def plot_comparison(test_df, conll_df, path):
    metrics = ["precision", "recall", "F0.5", "GLEU", "overcorrection_rate"]
    labels = ["Precision", "Recall", "F0.5", "GLEU", "Over-correction\nrate (lower = better)"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, df, title in zip(axes, (test_df, conll_df),
                             ("Test set (45 unseen sentences)", "CoNLL-2014 test split")):
        width = 0.19
        for i, cfg in enumerate(CONFIGS):
            vals = df.set_index("config").loc[cfg, metrics].values
            xs = [x + (i - 1.5) * width for x in range(len(metrics))]
            bars = ax.bar(xs, vals, width - 0.02, color=COLORS[i], label=cfg, zorder=3)
            if cfg == "Hybrid":
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}",
                            ha="center", va="bottom", fontsize=8, color="#333")
        ax.set_xticks(range(len(metrics)))
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", color="#e5e5e5", zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("score")
    axes[1].legend(frameon=False, fontsize=9, loc="upper right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_sweep(sweep, path):
    d = sweep[(sweep.config == "Hybrid") & (sweep.margin > -1000)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(d.margin, d["F0.5"], marker="o", color=COLORS[0], lw=2)
    axes[0].set_title("Hybrid F0.5 vs gate margin (dev)", fontsize=10)
    axes[1].plot(d.margin, d.overcorrection_rate, marker="o", color=COLORS[1], lw=2)
    axes[1].set_title("Over-correction rate vs gate margin (dev)", fontsize=10)
    for ax in axes:
        ax.set_xlabel("margin  (logP with edit - logP original)")
        ax.grid(color="#e5e5e5")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conll_n", type=int, default=None, help="use only the first N CoNLL sentences")
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)

    checker = GrammarChecker(use_model=True)
    scorer = EditScorer(checker.annotator)
    print("device:", checker.device_info())

    # ---------------- CoNLL-2014: dev split for choosing the margin
    data = load_conll(args.conll_n)
    # with a small --conll_n keep 40% for dev so the test split is never empty
    dev_size = min(DEV_SIZE, int(len(data) * 0.4))
    dev, test = data[:dev_size], data[dev_size:]
    print(f"CoNLL dev = {len(dev)}  test = {len(test)} sentences")

    t0 = time.time()
    dev_cache, _ = run_all_configs(checker, [d["source"] for d in dev])
    sweep = margin_sweep(checker, scorer, dev, dev_cache, SWEEP_MARGINS)
    sweep.round(4).to_csv(os.path.join(RESULTS, "margin_sweep_dev.csv"), index=False)
    print("\nmargin sweep (dev):\n", sweep.round(3).to_string(index=False))
    plot_sweep(sweep, os.path.join(RESULTS, "margin_sweep.png"))

    # ---------------- CoNLL-2014 test split
    test_cache, test_out = run_all_configs(checker, [d["source"] for d in test])
    conll_time = time.time() - t0
    conll_df, conll_cat = conll_metrics(scorer, test, test_out)
    conll_df.round(4).to_csv(os.path.join(RESULTS, "conll_metrics.csv"), index=False)
    conll_cat.round(4).to_csv(os.path.join(RESULTS, "conll_category_recall.csv"), index=False)
    pd.DataFrame({"id": [d["id"] for d in test], "source": test_cache["src"],
                  "reference_0": [d["references"]["0"] for d in test],
                  **{c: test_out[c] for c in CONFIGS},
                  "model_edits(delta)": [fmt_edits(x) for x in test_cache["scored"]]}
                 ).to_csv(os.path.join(RESULTS, "conll_predictions.csv"), index=False)

    # ---------------- hand written test sentences
    test_df, test_cat, pred, test_time = evaluate_test_set(checker, scorer)
    test_df.round(4).to_csv(os.path.join(RESULTS, "test_set_metrics.csv"), index=False)
    test_cat.round(4).to_csv(os.path.join(RESULTS, "test_set_category_accuracy.csv"), index=False)
    pred.to_csv(os.path.join(RESULTS, "test_set_predictions.csv"), index=False)

    # ---------------- failure cases of the final (hybrid) system
    fails = []
    for _, r in pred.iterrows():
        h = r["Hybrid"]
        if same_sentence(h, r["reference"]):
            continue
        if r["is_control"] == 1:
            kind = "Unnecessary correction of a correct sentence"
        elif same_sentence(h, r["sentence"]):
            kind = "Error not detected"
        else:
            kind = "Wrong / incomplete correction"
        fails.append({"id": r["id"], "type": kind, "input": r["sentence"],
                      "expected": r["reference"], "system_output": h,
                      "t5_raw": r["t5_raw"], "model_edits(delta)": r["model_edits(delta)"]})
    pd.DataFrame(fails).to_csv(os.path.join(RESULTS, "failure_cases.csv"), index=False)

    plot_comparison(test_df, conll_df, os.path.join(RESULTS, "comparison.png"))

    summary = {
        "device": checker.device_info(), "gate_margin": MARGIN, "min_similarity": MIN_SIMILARITY,
        "conll_dev_sentences": len(dev), "conll_test_sentences": len(test),
        "conll_time_sec": round(conll_time, 1), "test_set_time_sec": round(test_time, 1),
        "test_set": test_df.round(4).to_dict("records"),
        "conll_test": conll_df.round(4).to_dict("records"),
    }
    with open(os.path.join(RESULTS, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    pd.set_option("display.width", 200)
    print("\n=== Test set (45 sentences) ===\n", test_df.round(3).to_string(index=False))
    print("\n=== CoNLL-2014 test split ===\n", conll_df.round(3).to_string(index=False))
    print("\n=== Hybrid failure cases on test set ===")
    for f in fails:
        print(f"[{f['type']}] {f['input']}  ->  {f['system_output']}   (expected: {f['expected']})")
    print(f"\nresults saved in {RESULTS}")


if __name__ == "__main__":
    main()
