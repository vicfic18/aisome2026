"""
embed_svm.py — frozen-embedding + classical-classifier baseline for AISoMe FIRE 2026.

The opposite bet from train.py: instead of fine-tuning an encoder end-to-end, we
freeze a sentence-embedding model, encode every sentence to one fixed vector,
and fit a classical classifier (LinearSVC / SVC-RBF / LogisticRegression) on top.
Nothing about the encoder is updated.

This exists purely as a comparison point for the fine-tuned runs in
README_AADIT.md. The number to beat is **r5: macro-F1 0.8093, accuracy 0.8241**
(MuRIL-base, En+bn+hi mix, epoch 7 of 8, selected on macro-F1). Note that
README_AADIT.md:66 explicitly flags the widely-quoted "r5 = 0.808" as wrong —
it pairs epoch 6's macro-F1 with epoch 7's accuracy — so 0.8093 is the figure
to compare against.

This script is EVAL-ONLY by design. It never touches train.py and never writes
submission.tsv; a frozen-embedding baseline is not a submission candidate until
it actually beats the fine-tuned runs.

EVAL LEAK — now FIXED upstream in train.py's make_train_eval.
final_bn.tsv / final_hi.tsv translate every row of final.tsv guid-for-guid,
labels included, and make_train_eval used to route all of them into training.
That put the bn and hi copies of all 489 eval sentences in the training set
with the right answer. With a cross-lingual encoder it is devastating: SVC-RBF
scored 0.9967 macro-F1 on the leak alone vs 0.6706 without it. It inflated the
fine-tuned runs too (r5 trained on this mix, scored on these rows).

make_train_eval now excludes eval guids in ALL languages, so this script
inherits the fix and --train-lang all is leak-free by default;
eval_translation_leak() below stays as a live assertion that it remains so.
--drop-eval-translations is consequently a no-op against the fixed train.py and
is kept only to reproduce the old leaky behaviour if train.py is ever reverted.

Quick start
-----------
    # validate data/split wiring without downloading or encoding anything:
    python embed_svm.py --dry-run

    # English-only training (default) — tests whether the cross-lingual
    # embedding space alone buys transfer, with no translated data:
    python embed_svm.py

    # full En+bn+hi mix, matching the r5/r6 training data:
    python embed_svm.py --train-lang all

    # weight rows by label confidence (see WHY HARD LABELS below):
    python embed_svm.py --sample-weight

Requires sentence-transformers (not in the base venv):
    uv pip install sentence-transformers
"""

from __future__ import annotations

import argparse
import hashlib
import os
import time

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reuse train.py's data plumbing VERBATIM.
#
# The whole point of this script is a like-for-like comparison against the
# fine-tuned runs, so the data setup is imported rather than reimplemented:
# same TRAIN_FILES mix, same 80/20 stratified split, same SEED=42, same
# English-only eval rows. If the split drifted the comparison would be
# meaningless, so check_eval_matches_train_py() below re-derives the eval set
# independently and asserts the guids are identical.
#
# train.py is import-safe: it is constants + function defs behind a
# `if __name__ == "__main__"` guard, so importing it trains nothing.
# ---------------------------------------------------------------------------
from train import (  # noqa: E402
    DATA_PATH,
    EVAL_SIZE,
    ID2LABEL,
    LABEL_COLS,
    SEED,
    TRAIN_FILES,
    load_training_frame,
    make_train_eval,
)

# ---------------------------------------------------------------------------
# Configuration.
# ---------------------------------------------------------------------------

# Single switch for the frozen encoder. All three below produce ALIGNED
# cross-lingual embedding spaces — the same sentence in English, Bengali and
# Hindi lands in roughly the same place — which is the entire reason this
# approach is worth testing: the real test set is bn/hi, so a classifier fitted
# on English vectors should transfer without ever seeing bn/hi text.
EMBED_MODEL = "sentence-transformers/LaBSE"
# EMBED_MODEL = "intfloat/multilingual-e5-base"
# EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

# Where the .npy embedding caches live (see encode_cached). Gitignored.
CACHE_DIR = "embeddings"

# C grid, shared by all three classifiers so the comparison between them is
# fair rather than an artefact of one getting tuned and the others not.
C_GRID = [0.01, 0.1, 1, 10]

CV_FOLDS = 5
ENCODE_BATCH_SIZE = 64


# ---------------------------------------------------------------------------
# Labels.
#
# WHY HARD LABELS: SVMs and LogisticRegression fit a single class per row, so
# the [disagree, agree, neutral] distribution has to be collapsed with argmax.
# That DISCARDS the graded soft-label information train.py trains against —
# ~84% of final.tsv rows carry fractional labels, and train.py's soft
# cross-entropy fits the full distribution. This is a structural handicap for
# this baseline and one of the likelier reasons it underperforms r5, quite
# separately from frozen-vs-fine-tuned.
#
# --sample-weight is a partial mitigation, not a fix: it weights each row by
# max(prob), so a unanimous 1.0/0.0/0.0 row counts fully while a marginal
# 0.4/0.35/0.25 row counts less. It recovers the *confidence* dimension of the
# soft labels but still throws away *which* classes the disagreement was
# spread across.
# ---------------------------------------------------------------------------

def hard_labels_and_weights(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (argmax class ids, max-probability confidence weights)."""
    # `label` is already the argmax and `soft_label` the row-normalised
    # distribution — both set by train.py's load_training_frame.
    y = frame["label"].to_numpy().astype(int)
    probs = np.stack(frame["soft_label"].to_numpy())
    weights = probs.max(axis=1)
    return y, weights


# ---------------------------------------------------------------------------
# Data.
# ---------------------------------------------------------------------------

def load_split(train_lang: str):
    """Build train/eval frames for the requested training-language mix.

    "en"  -> train on final.tsv only (English). Tests whether the aligned
             cross-lingual embedding space alone gives bn/hi transfer, with no
             translated training data at all.
    "all" -> train on the full TRAIN_FILES mix (En + bn + hi), matching what
             r5/r6 were trained on.

    The EVAL frame is byte-identical in both cases: make_train_eval always
    carves eval out of the English rows only, via the same seeded stratified
    split, and final.tsv is loaded first in both modes so row order matches.
    """
    paths = [DATA_PATH] if train_lang == "en" else TRAIN_FILES
    df = load_training_frame(paths)
    return make_train_eval(df, eval_size=EVAL_SIZE, seed=SEED)


def eval_translation_leak(train_df: pd.DataFrame, eval_df: pd.DataFrame) -> pd.Index:
    """Rows in train whose guid is also an eval guid — i.e. leaked eval rows.

    THE LEAK: final_bn.tsv / final_hi.tsv are translations of *every* row of
    final.tsv, guid-for-guid, carrying the same labels. train.py's
    make_train_eval sends all translated rows to training with no guid-based
    exclusion (train.py:166), so the bn and hi copies of all 489 eval sentences
    are in the training set with the correct answer attached.

    That is fatal here specifically because LaBSE/e5/paraphrase-mpnet are
    *built* to map translations onto near-identical vectors: the model can
    match an eval sentence to its own memorised translation. Left in, SVC-RBF
    scores ~0.996 macro-F1, which measures nothing but the leak.

    It also affects the fine-tuned runs — r5 was trained on this same mix and
    evaluated on these same 489 rows — so r5's 0.8093 is inflated by an unknown
    amount, and README_AADIT.md's reading of r4->r5 (+0.218) as pure
    translation-augmentation gain is not supported.
    """
    return train_df.index[train_df["guid"].isin(set(eval_df["guid"]))]


def check_eval_matches_train_py(eval_df: pd.DataFrame) -> None:
    """Independently re-derive train.py's eval split and assert it matches.

    Cheap insurance against the single failure mode that would invalidate every
    number this script prints: an eval set that isn't the one r3-r6 were scored
    on. Re-derived from final.tsv alone, which make_train_eval guarantees is
    the source of eval rows regardless of the training mix.
    """
    reference = make_train_eval(
        load_training_frame([DATA_PATH]), eval_size=EVAL_SIZE, seed=SEED
    )[1]
    assert eval_df["guid"].tolist() == reference["guid"].tolist(), (
        "eval split does NOT match train.py's — comparison against r5 would be "
        "invalid. Did TRAIN_FILES/SEED/EVAL_SIZE change?"
    )
    assert (eval_df["source_file"] == DATA_PATH).all(), "non-English rows in eval!"


# ---------------------------------------------------------------------------
# Embeddings — encode once, cache to disk.
# ---------------------------------------------------------------------------

def _prepare_inputs(sentences: list[str], model_name: str) -> list[str]:
    """Apply any model-specific input formatting.

    The e5 family is trained with an instruction prefix and degrades noticeably
    without it; for a symmetric task like this the documented prefix is
    "query: ". LaBSE and paraphrase-mpnet take raw text.
    """
    if "e5" in model_name.lower():
        return [f"query: {s}" for s in sentences]
    return list(sentences)


def _cache_path(sentences: list[str], model_name: str, cache_dir: str) -> str:
    """Cache key = model name + fingerprint of the exact sentences encoded.

    Keying on the model alone would be enough to stop re-encoding when only the
    classifier changes (the requirement), but it would also happily hand back a
    stale --train-lang en cache for an --train-lang all run. The content hash
    makes a wrong hit impossible instead of merely unlikely.
    """
    slug = model_name.replace("/", "__")
    fingerprint = hashlib.sha1("\n".join(sentences).encode("utf-8")).hexdigest()[:12]
    return os.path.join(cache_dir, f"{slug}--{fingerprint}.npy")


def encode_cached(
    sentences: list[str],
    model_name: str,
    cache_dir: str = CACHE_DIR,
    force: bool = False,
) -> np.ndarray:
    """Encode sentences to fixed vectors, caching the result as .npy."""
    prepared = _prepare_inputs(sentences, model_name)
    path = _cache_path(prepared, model_name, cache_dir)

    if os.path.exists(path) and not force:
        embeddings = np.load(path)
        if embeddings.shape[0] == len(prepared):
            print(f"[embed] cache hit: {path} {embeddings.shape}")
            return embeddings
        print(f"[embed] cache at {path} has wrong row count — re-encoding")

    from sentence_transformers import SentenceTransformer

    print(f"[embed] encoding {len(prepared)} sentences with {model_name} ...")
    model = SentenceTransformer(model_name)
    started = time.time()
    embeddings = model.encode(
        prepared,
        batch_size=ENCODE_BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        # Cache RAW vectors. L2 normalisation happens at fit time so the same
        # cache stays valid if we ever want to compare normalised vs not.
        normalize_embeddings=False,
    )
    os.makedirs(cache_dir, exist_ok=True)
    np.save(path, embeddings)
    print(f"[embed] encoded in {time.time() - started:.1f}s -> {path} "
          f"{embeddings.shape}")
    return embeddings


# ---------------------------------------------------------------------------
# Classifiers.
# ---------------------------------------------------------------------------

def build_classifiers():
    """(name, estimator, param_grid) for each classifier we compare.

    All three share the same C grid and the same CV protocol so the table at
    the end reflects real differences between the models rather than one having
    been tuned harder than the others.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC, LinearSVC

    return [
        (
            "LinearSVC",
            LinearSVC(random_state=SEED, max_iter=5000),
            {"C": C_GRID},
        ),
        (
            # gamma="scale" only: on L2-normalised vectors every point sits on
            # the unit sphere, so the useful gamma range is narrow and C is the
            # knob that matters.
            "SVC-RBF",
            SVC(kernel="rbf", gamma="scale", random_state=SEED),
            {"C": C_GRID},
        ),
        (
            "LogisticRegression",
            LogisticRegression(max_iter=2000, random_state=SEED),
            {"C": C_GRID},
        ),
    ]


def fit_and_score(name, estimator, grid, X_train, y_train, X_eval, y_eval,
                  weights, groups=None):
    """Grid-search one classifier on the train split, score it on eval.

    `groups` are guids. In the En+bn+hi mix each guid appears three times (one
    per language), and dropping the eval translations does NOT fix that — it
    only removes eval guids. A plain StratifiedKFold would put the English copy
    of a guid in the fit fold and its Bengali copy in the score fold, so the CV
    score measures translation-matching, not stance: it read 0.959 against a
    0.661 true eval. Grouping by guid keeps all three languages of a row in the
    same fold, which is what makes the CV score usable for picking C.
    """
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import (
        GridSearchCV,
        StratifiedGroupKFold,
        StratifiedKFold,
    )

    grouped = groups is not None and pd.Series(groups).duplicated().any()
    cv = (
        StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
        if grouped
        else StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    )

    search = GridSearchCV(estimator, grid, scoring="f1_macro", cv=cv, n_jobs=-1)
    started = time.time()
    # sklearn slices per-sample fit params along with X/y for each CV fold, so
    # sample_weight stays aligned inside the search.
    fit_params = {"sample_weight": weights} if weights is not None else {}
    if grouped:
        fit_params["groups"] = groups
    search.fit(X_train, y_train, **fit_params)
    elapsed = time.time() - started

    predictions = search.best_estimator_.predict(X_eval)
    result = {
        "name": name,
        "best_params": search.best_params_,
        "cv_f1": search.best_score_,
        "accuracy": accuracy_score(y_eval, predictions),
        "macro_f1": f1_score(y_eval, predictions, average="macro"),
        "seconds": elapsed,
        "predictions": predictions,
    }
    print(f"[fit] {name:<20} best={search.best_params_} "
          f"cv_f1={result['cv_f1']:.4f} "
          f"eval_acc={result['accuracy']:.4f} "
          f"eval_macro_f1={result['macro_f1']:.4f} ({elapsed:.1f}s)")
    return result


# ---------------------------------------------------------------------------
# Reporting.
# ---------------------------------------------------------------------------

# r5 = MuRIL-base fine-tuned on the En+bn+hi mix, epoch 7 of 8, selected on
# macro-F1 (README_AADIT.md). Quoted as "0.808" in places; that number pairs
# epoch 6's F1 with epoch 7's accuracy and is wrong — 0.8093 is correct.
R5_MACRO_F1 = 0.8093
R5_ACCURACY = 0.8241


def report(results, y_eval, train_lang, n_train, n_eval):
    from sklearn.metrics import classification_report, confusion_matrix

    best = max(results, key=lambda r: r["macro_f1"])
    target_names = [ID2LABEL[i] for i in range(3)]

    print(f"\n=== Best: {best['name']} {best['best_params']} ===")
    print("--- classification report ---")
    print(classification_report(y_eval, best["predictions"],
                                target_names=target_names, digits=4))
    print("--- confusion matrix (rows=true, cols=pred) ---")
    print(f"labels order: {target_names}")
    print(confusion_matrix(y_eval, best["predictions"]))

    print(f"\n=== Summary — frozen {EMBED_MODEL} ===")
    print(f"train-lang={train_lang}  train rows={n_train}  "
          f"eval rows={n_eval} ({DATA_PATH} only)")
    header = f"{'classifier':<20} {'best C':>8} {'cv f1':>8} {'accuracy':>10} {'macro-F1':>10}"
    print(header)
    print("-" * len(header))
    for r in sorted(results, key=lambda r: -r["macro_f1"]):
        print(f"{r['name']:<20} {r['best_params']['C']:>8} {r['cv_f1']:>8.4f} "
              f"{r['accuracy']:>10.4f} {r['macro_f1']:>10.4f}")
    print("-" * len(header))
    print(f"{'r5 (fine-tuned)':<20} {'—':>8} {'—':>8} "
          f"{R5_ACCURACY:>10.4f} {R5_MACRO_F1:>10.4f}")

    delta = best["macro_f1"] - R5_MACRO_F1
    verdict = "BEATS" if delta > 0 else "below"
    print(f"\nBest frozen-embedding macro-F1 {best['macro_f1']:.4f} "
          f"{verdict} fine-tuned r5 {R5_MACRO_F1:.4f} (delta {delta:+.4f})")


# ---------------------------------------------------------------------------
# Dry validation — no encoder download, no sentence-transformers needed.
# ---------------------------------------------------------------------------

def dry_run(train_lang: str) -> None:
    print(f"== DRY VALIDATION (no encoding) — train-lang={train_lang} ==\n")

    train_df, eval_df = load_split(train_lang)
    print(f"[split] train rows: {len(train_df)} "
          f"(by file: {train_df['source_file'].value_counts().to_dict()})")
    print(f"[split] eval rows:  {len(eval_df)} ({DATA_PATH} only)")

    check_eval_matches_train_py(eval_df)
    print("[split] eval guids match train.py's split exactly ✓")
    if len(eval_df) != 489:
        print(f"[split] WARNING: expected 489 eval rows, got {len(eval_df)}")

    leaked = eval_translation_leak(train_df, eval_df)
    print(f"[leak] training rows that are bn/hi translations of eval rows: "
          f"{len(leaked)}" + ("  <-- INFLATES SCORES" if len(leaked) else ""))

    y_train, w_train = hard_labels_and_weights(train_df)
    y_eval, _ = hard_labels_and_weights(eval_df)
    counts = pd.Series(y_train).map(ID2LABEL).value_counts().to_dict()
    print(f"\n[labels] train hard-label counts: {counts}")
    print(f"[labels] eval  hard-label counts: "
          f"{pd.Series(y_eval).map(ID2LABEL).value_counts().to_dict()}")
    assert len(set(y_eval)) == 3, "minority class dropped from eval!"

    n_graded = int((w_train < 0.9999).sum())
    print(f"[labels] train rows whose soft label was graded (argmax discarded "
          f"real signal): {n_graded} ({n_graded / len(w_train) * 100:.1f}%)")
    print(f"[labels] sample_weight = max(prob) range "
          f"[{w_train.min():.3f}, {w_train.max():.3f}], mean {w_train.mean():.3f}")

    prepared = _prepare_inputs(train_df["sentence"].tolist(), EMBED_MODEL)
    print(f"\n[embed] model: {EMBED_MODEL}")
    print(f"[embed] would cache to: {_cache_path(prepared, EMBED_MODEL, CACHE_DIR)}")
    print(f"[embed] example input: {prepared[0][:90]!r}")

    print(f"\n[clf] would compare: "
          f"{[n for n, _, _ in build_classifiers()]} over C={C_GRID}")
    print("\n== DRY VALIDATION PASSED ==")


# ---------------------------------------------------------------------------
# Main.
# ---------------------------------------------------------------------------

def run(train_lang: str, use_sample_weight: bool, force_encode: bool,
        drop_eval_translations: bool) -> None:
    from sklearn.preprocessing import normalize

    print(f"Frozen encoder: {EMBED_MODEL} | train-lang: {train_lang} | "
          f"sample_weight: {use_sample_weight}\n")

    train_df, eval_df = load_split(train_lang)
    check_eval_matches_train_py(eval_df)

    leaked = eval_translation_leak(train_df, eval_df)
    if len(leaked):
        if drop_eval_translations:
            train_df = train_df.drop(index=leaked).reset_index(drop=True)
            print(f"[leak] dropped {len(leaked)} translated copies of eval rows "
                  f"— scores below are leak-free")
        else:
            print(f"[leak] *** WARNING: {len(leaked)} training rows are bn/hi "
                  f"translations of eval rows, same guid + same label ***")
            print(f"[leak] *** this reproduces train.py/r5 exactly, but the "
                  f"scores are INFLATED. Use --drop-eval-translations. ***")

    print(f"Train mix: {train_df['source_file'].value_counts().to_dict()} "
          f"| eval: {len(eval_df)} rows ({DATA_PATH} only)\n")

    y_train, w_train = hard_labels_and_weights(train_df)
    y_eval, _ = hard_labels_and_weights(eval_df)

    # One encode call over train+eval so a single cache entry covers the run.
    sentences = train_df["sentence"].tolist() + eval_df["sentence"].tolist()
    embeddings = encode_cached(sentences, EMBED_MODEL, force=force_encode)

    # L2-normalise before fitting: it puts every vector on the unit sphere, so
    # the linear kernel is cosine similarity and C means the same thing across
    # encoders with different vector magnitudes.
    embeddings = normalize(embeddings, norm="l2")
    X_train = embeddings[: len(train_df)]
    X_eval = embeddings[len(train_df):]
    print(f"[embed] train {X_train.shape} | eval {X_eval.shape}\n")

    weights = w_train if use_sample_weight else None
    groups = train_df["guid"].to_numpy()
    results = [
        fit_and_score(name, est, grid, X_train, y_train, X_eval, y_eval,
                      weights, groups)
        for name, est, grid in build_classifiers()
    ]

    report(results, y_eval, train_lang, len(train_df), len(eval_df))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--train-lang",
        choices=["en", "all"],
        default="en",
        help="'en' trains on final.tsv only (tests cross-lingual transfer from "
             "the embedding space alone); 'all' uses the full En+bn+hi mix. "
             "Eval is the same 489 English rows either way. (default: en)",
    )
    parser.add_argument(
        "--sample-weight",
        action="store_true",
        help="Weight each training row by max(prob) so confident rows count "
             "more — partially recovers the soft-label info argmax discards.",
    )
    parser.add_argument(
        "--drop-eval-translations",
        action="store_true",
        help="Remove the bn/hi translations of eval rows from training. "
             "Default OFF so the run reproduces train.py/r5 exactly — but the "
             "default is LEAKY and its scores are not meaningful. See "
             "eval_translation_leak().",
    )
    parser.add_argument(
        "--force-encode",
        action="store_true",
        help="Ignore the .npy cache and re-encode.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate data/split/label wiring without encoding anything.",
    )
    args = parser.parse_args()

    if args.dry_run:
        dry_run(args.train_lang)
    else:
        run(args.train_lang, args.sample_weight, args.force_encode,
            args.drop_eval_translations)


if __name__ == "__main__":
    main()
