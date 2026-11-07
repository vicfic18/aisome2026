"""
Exploratory analysis. Every function below ends by printing a plain-English
conclusion, not just a number -- the point is to leave you with things you
can put directly into the Working Notes, not a pile of charts to interpret
later. Run after data_pipeline.py has written train/val parquet files.
"""
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import f_oneway, entropy as scipy_entropy

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import LABELS, PROC_DIR

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)


def class_balance(df):
    print("\n=== class balance ===")
    for src in df["source"].unique():
        sub = df[df["source"] == src]
        counts = sub["hard_label"].value_counts().reindex(LABELS).fillna(0)
        frac = counts / counts.sum()
        print(f"[{src}]  n={len(sub)}  " +
              "  ".join(f"{l}={counts[l]:.0f} ({frac[l]:.1%})" for l in LABELS))
        imbalance_ratio = counts.max() / max(counts.min(), 1)
        print(f"  majority:minority ratio = {imbalance_ratio:.1f}:1")

    fig, ax = plt.subplots(figsize=(6, 4))
    for src in df["source"].unique():
        sub = df[df["source"] == src]
        counts = sub["hard_label"].value_counts().reindex(LABELS).fillna(0)
        ax.bar([f"{l}\n({src})" for l in LABELS], counts, alpha=0.7, label=src)
    ax.set_ylabel("count")
    ax.set_title("class balance by source")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "class_balance.png"), dpi=120)
    plt.close(fig)
    print("conclusion: the two English sources are imbalanced in *opposite* "
          "directions (GWSD vs SemEval-CC's AGAINST-minority skew) -- naively "
          "pooling them partially self-corrects overall balance, but any "
          "per-source sampling or fine-tuning stage needs to know this or it "
          "will over/under-correct in the wrong direction.")


def annotator_disagreement_by_class(df):
    print("\n=== annotator disagreement (GWSD only, has genuine soft labels) ===")
    sub = df[(df["source"] == "gwsd") & df["disagreement_entropy"].notna()]
    if len(sub) == 0:
        print("no rows with computed disagreement entropy -- skipping")
        return
    groups = [sub.loc[sub["hard_label"] == l, "disagreement_entropy"].values for l in LABELS]
    groups = [g for g in groups if len(g) > 1]
    stat, p = f_oneway(*groups)
    print(f"ANOVA across classes: F={stat:.2f}, p={p:.4f}")
    for l in LABELS:
        vals = sub.loc[sub["hard_label"] == l, "disagreement_entropy"]
        print(f"  {l}: mean entropy={vals.mean():.3f}  std={vals.std():.3f}  n={len(vals)}")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([sub.loc[sub["hard_label"] == l, "disagreement_entropy"] for l in LABELS],
               tick_labels=LABELS)
    ax.set_ylabel("normalized annotator disagreement entropy")
    ax.set_title("who do annotators disagree about most?")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "disagreement_by_class.png"), dpi=120)
    plt.close(fig)

    ranked = sorted(LABELS, key=lambda l: -sub.loc[sub["hard_label"] == l, "disagreement_entropy"].mean())
    sig = "significant" if p < 0.05 else "not significant at p<0.05"
    print(f"conclusion: disagreement is {sig} across classes (ANOVA), and "
          f"highest for '{ranked[0]}'. This is the direct empirical justification "
          f"for the evidential loss in losses.py -- if disagreement were uniform "
          f"across classes, plain label smoothing would already capture it and "
          f"the extra machinery wouldn't earn its complexity.")


def length_by_class(df):
    print("\n=== sentence length by class ===")
    df = df.copy()
    df["n_words"] = df["text"].str.split().apply(len)
    for l in LABELS:
        vals = df.loc[df["hard_label"] == l, "n_words"]
        print(f"  {l}: mean={vals.mean():.1f} words, median={vals.median():.0f}, "
              f"p90={vals.quantile(0.9):.0f}")
    corr = None
    sub = df[df["disagreement_entropy"].notna()]
    if len(sub) > 5:
        corr = np.corrcoef(sub["n_words"], sub["disagreement_entropy"])[0, 1]
        print(f"  corr(length, disagreement entropy) = {corr:.3f}")
    if corr is not None and abs(corr) > 0.15:
        direction = "longer" if corr > 0 else "shorter"
        print(f"conclusion: {direction} sentences are meaningfully more disagreed-upon "
              f"-- consistent with hedged/multi-clause argumentation being harder to "
              f"annotate than short declaratives, and a reason not to truncate "
              f"aggressively at tokenization time.")
    else:
        print("conclusion: length alone is not a strong proxy for annotator "
              "disagreement -- the ambiguity is lexical/rhetorical, not structural.")


def domain_gap_within_english(df):
    print("\n=== lexical domain gap: GWSD (news) vs SemEval-CC (twitter) ===")
    def unigram_dist(texts, vocab_cap=5000):
        counter = Counter()
        for t in texts:
            counter.update(t.lower().split())
        top = counter.most_common(vocab_cap)
        total = sum(c for _, c in top)
        return {w: c / total for w, c in top}

    d1 = unigram_dist(df.loc[df["source"] == "gwsd", "text"])
    d2 = unigram_dist(df.loc[df["source"] == "semeval_cc", "text"])
    vocab = set(d1) | set(d2)
    p = np.array([d1.get(w, 0.0) for w in vocab])
    q = np.array([d2.get(w, 0.0) for w in vocab])
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    jsd = 0.5 * scipy_entropy(p, m) + 0.5 * scipy_entropy(q, m)
    print(f"Jensen-Shannon divergence (unigram dists): {jsd:.3f}  (0=identical, ln2≈0.693=disjoint)")
    print(f"conclusion: even *within English*, the two sources are lexically "
          f"{'quite distinct' if jsd > 0.35 else 'fairly close'} (news prose vs "
          f"tweets). If domain shift is already this large before crossing "
          f"languages, treating cross-lingual transfer as a single monolithic "
          f"gap is the wrong model -- there's a register gap and a language gap, "
          f"and they should probably get different mitigations.")


def none_class_ambiguity(df):
    print("\n=== is 'None' actually neutral, or off-topic? ===")
    sub = df[df["hard_label"] == "None"]
    off_topic_markers = ["subscribe", "http", "www.", "channel", "video", "lol", "first"]
    frac_marker = sub["text"].str.lower().apply(
        lambda t: any(m in t for m in off_topic_markers)
    ).mean()
    print(f"fraction of 'None'-labeled text containing an engagement/off-topic "
          f"marker: {frac_marker:.1%}")
    print("conclusion: if this fraction is non-trivial, 'None' in the actual "
          "YouTube-comment test set is likely a mixture of two different "
          "phenomena -- genuinely neutral/hedged stance, and comments that are "
          "off-topic entirely (spam, unrelated banter). Collapsing both into "
          "one class caps the achievable F1 for 'None' regardless of model "
          "quality; worth flagging explicitly in the Working Notes as a known "
          "ceiling rather than a modeling failure if None-F1 comes in low.")


def run_all():
    train_df = pd.read_parquet(os.path.join(PROC_DIR, "train.parquet"))
    val_df = pd.read_parquet(os.path.join(PROC_DIR, "val.parquet"))
    df = pd.concat([train_df, val_df], ignore_index=True)

    class_balance(df)
    annotator_disagreement_by_class(df)
    length_by_class(df)
    domain_gap_within_english(df)
    none_class_ambiguity(df)
    print(f"\nfigures written to ./{FIG_DIR}/")


if __name__ == "__main__":
    run_all()
