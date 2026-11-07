"""
Loads GWSD.tsv and the SemEval-2016 Task 6 "Climate Change is a Real
Concern" subset, and harmonizes them into one schema:

    text, source, lang, favor_p, against_p, none_p, hard_label,
    disagreement_entropy, class_weight

GWSD already ships genuine soft labels (a Bayesian aggregate of 8 workers)
-- we keep them as-is. SemEval only has a majority-vote hard label, so we
convert it to a soft one-hot with a small smoothing epsilon; this is *not*
the same epistemic object as GWSD's probabilities and downstream code
should not pretend otherwise (see `is_genuine_soft` column).

Column names for GWSD (worker_0..worker_7, disagree/agree/neutral, guid,
in_held_out_test) and for SemEval (ID, Target, Tweet, Stance, tab
separated, cp1252-ish encoding) are documented in the repos this was built
against. Both loaders inspect the columns they actually got at runtime and
fail loudly with the observed values rather than silently mis-mapping --
crowdsourced TSVs drift between mirrors more often than people expect.
"""
import os
import sys
import csv
import math
from collections import Counter

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import (
    LABELS, LABEL2IDX, RAW_DIR, PROC_DIR,
    GWSD_URL, GWSD_URL_FALLBACK, GWSD_PATH,
    SEMEVAL_URL, SEMEVAL_PATH, SEMEVAL_TARGET_STRING,
)
from dataset import harmonize_sources

SMOOTH_EPS = 0.05


def _download(url, path, fallback_url=None):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    if os.path.exists(path):
        return path
    for u in (url, fallback_url):
        if u is None:
            continue
        try:
            r = requests.get(u, timeout=30)
            r.raise_for_status()
            with open(path, "wb") as f:
                f.write(r.content)
            return path
        except requests.RequestException as e:
            print(f"download from {u} failed: {e}")
    raise RuntimeError(
        f"could not download {path}. If GitHub/QCRI is blocking automated "
        f"fetches, download the file manually and place it at {path}."
    )


# ---------------------------------------------------------------- GWSD ----

WORKER_VOTE_MAP = {
    "agree": "Favour", "1": "Favour", "1.0": "Favour", "favor": "Favour",
    "disagree": "Against", "-1": "Against", "-1.0": "Against",
    "neutral": "None", "0": "None", "0.0": "None", "none": "None",
}


def _parse_worker_vote(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return WORKER_VOTE_MAP.get(str(v).strip().lower())


def _worker_entropy(row, worker_cols):
    votes = [_parse_worker_vote(row[c]) for c in worker_cols]
    votes = [v for v in votes if v is not None]
    if len(votes) < 2:
        return np.nan
    counts = Counter(votes)
    n = sum(counts.values())
    probs = [c / n for c in counts.values()]
    ent = -sum(p * math.log(p + 1e-12) for p in probs)
    return ent / math.log(3)  # normalized to [0, 1]


def load_gwsd(path=GWSD_PATH):
    _download(GWSD_URL, path, GWSD_URL_FALLBACK)
    df = pd.read_csv(path, sep="\t")

    print("GWSD columns found:", list(df.columns))
    required = {"sentence", "agree", "disagree", "neutral"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"GWSD.tsv is missing expected columns {missing}. "
            f"Got: {list(df.columns)}. The README says the soft-label "
            f"columns are 'agree'/'disagree'/'neutral' -- check whether "
            f"this mirror renamed them before editing the mapping below."
        )

    # the README notes the first 5 rows are annotator screening sentences
    # with no probability estimates -- drop rows with NaN in all 3 probs.
    df = df.dropna(subset=["agree", "disagree", "neutral"], how="all").reset_index(drop=True)

    worker_cols = [c for c in df.columns if c.startswith("worker_")]
    if worker_cols:
        sample_vals = pd.unique(df[worker_cols[0]].dropna())[:8]
        print(f"sample values in {worker_cols[0]}: {list(sample_vals)}  "
              f"(edit WORKER_VOTE_MAP above if these don't look like agree/"
              f"disagree/neutral, -1/0/1, or similar)")
        entropy = df.apply(lambda r: _worker_entropy(r, worker_cols), axis=1)
    else:
        entropy = pd.Series(np.nan, index=df.index)

    # target claim in both GWSD and this task is literally the same
    # sentence ("climate change/global warming is a serious concern"), so
    # the mapping is direct: agree -> Favour, disagree -> Against.
    out = pd.DataFrame({
        "text": df["sentence"].astype(str),
        "source": "gwsd",
        "lang": "en",
        "favor_p": df["agree"].astype(float),
        "against_p": df["disagree"].astype(float),
        "none_p": df["neutral"].astype(float),
        "guid": df.get("guid", pd.Series(range(len(df)))),
        "in_held_out_test": df.get("in_held_out_test", False),
    })
    # rows without soft probs (screening rows, if any slipped through) get
    # dropped rather than silently zero-filled
    out = out.dropna(subset=["favor_p", "against_p", "none_p"]).reset_index(drop=True)
    entropy = entropy.reindex(out.index)

    probs = out[["favor_p", "against_p", "none_p"]].to_numpy()
    # fall back to entropy of the probability vector itself when raw worker
    # votes weren't parseable -- both are disagreement proxies, just one is
    # empirical (from votes) and the other is the fitted posterior's spread
    prob_entropy = -(probs * np.log(probs + 1e-12)).sum(axis=1) / math.log(3)
    out["disagreement_entropy"] = entropy.fillna(pd.Series(prob_entropy, index=out.index))
    out["hard_label"] = probs.argmax(axis=1)
    out["hard_label"] = out["hard_label"].map(dict(enumerate(LABELS)))
    out["is_genuine_soft"] = True
    return out


# ------------------------------------------------------------ SemEval -----

def load_semeval_cc(path=SEMEVAL_PATH):
    _download(SEMEVAL_URL, path)
    df = None
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            df = pd.read_csv(path, sep="\t", encoding=enc, quoting=csv.QUOTE_NONE)
            break
        except UnicodeDecodeError:
            continue
    if df is None:
        raise RuntimeError(f"could not decode {path} with utf-8/cp1252/latin-1")

    print("SemEval columns found:", list(df.columns))
    cols_lower = {c.lower(): c for c in df.columns}
    tweet_col = cols_lower.get("tweet")
    target_col = cols_lower.get("target")
    stance_col = cols_lower.get("stance")
    if not (tweet_col and target_col and stance_col):
        raise ValueError(
            f"expected Tweet/Target/Stance columns, got {list(df.columns)}"
        )

    cc = df[df[target_col].str.strip().str.lower() == SEMEVAL_TARGET_STRING.lower()].copy()
    print(f"filtered {len(cc)} rows for target '{SEMEVAL_TARGET_STRING}' "
          f"(expect ~564 across train+test if this is the full file)")
    if len(cc) == 0:
        raise ValueError(
            f"found 0 rows for target string '{SEMEVAL_TARGET_STRING}' -- "
            f"unique targets in file were: {df[target_col].unique()}"
        )

    stance_map = {"FAVOR": "Favour", "AGAINST": "Against", "NONE": "None"}
    cc["hard_label"] = cc[stance_col].str.strip().str.upper().map(stance_map)
    bad = cc["hard_label"].isna()
    if bad.any():
        print(f"warning: {bad.sum()} rows had an unrecognized Stance value "
              f"and are being dropped: {cc.loc[bad, stance_col].unique()}")
        cc = cc[~bad]

    n = len(cc)
    probs = np.full((n, 3), SMOOTH_EPS / 2, dtype=float)
    for i, lab in enumerate(cc["hard_label"]):
        probs[i, LABEL2IDX[lab]] = 1.0 - SMOOTH_EPS

    out = pd.DataFrame({
        "text": cc[tweet_col].astype(str).values,
        "source": "semeval_cc",
        "lang": "en",
        "favor_p": probs[:, LABEL2IDX["Favour"]],
        "against_p": probs[:, LABEL2IDX["Against"]],
        "none_p": probs[:, LABEL2IDX["None"]],
        "hard_label": cc["hard_label"].values,
        "disagreement_entropy": np.nan,   # unknown -- SemEval only gives us the vote outcome
        "is_genuine_soft": False,
    })
    return out.reset_index(drop=True)


def stratified_split(df, val_frac=0.15, seed=13):
    rng = np.random.default_rng(seed)
    val_idx = []
    for lab in df["hard_label"].unique():
        idx = df.index[df["hard_label"] == lab].to_numpy()
        idx = rng.permutation(idx)
        n_val = max(1, int(len(idx) * val_frac))
        val_idx.extend(idx[:n_val].tolist())
    val_mask = df.index.isin(val_idx)
    return df[~val_mask].reset_index(drop=True), df[val_mask].reset_index(drop=True)


if __name__ == "__main__":
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(PROC_DIR, exist_ok=True)
    gwsd = load_gwsd()
    semeval = load_semeval_cc()
    combined = harmonize_sources(gwsd, semeval)
    train_df, val_df = stratified_split(combined)
    train_df.to_parquet(os.path.join(PROC_DIR, "train.parquet"))
    val_df.to_parquet(os.path.join(PROC_DIR, "val.parquet"))
    print(f"wrote {len(train_df)} train / {len(val_df)} val rows to {PROC_DIR}")
