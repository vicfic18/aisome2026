"""
train.py — r3 stance-detection trainer for the AISoMe FIRE 2026 task.

This is a cleaned-up successor to r1-finetune.ipynb / r2-finetune.ipynb.
The notebooks worked but threw away information and never produced a real
submission. Each fix below is commented inline with "FIX vs notebooks:".

Quick start
-----------
    # dry validation of the non-training logic (no torch/transformers needed):
    python train.py --dry-run

    # real training (downloads the model, trains on MPS):
    python train.py

Toggle the switches at the top of the file:
    MODEL_ID     -> which encoder to fine-tune (single source of truth)
    SOFT_LABELS  -> True  = r3 graded soft-cross-entropy (the README idea)
                    False = r1/r2 hard argmax behaviour, for comparison
    TRAIN_FILES  -> which TSVs make up the training mix (English + translations)
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration — the only knobs you normally touch.
# ---------------------------------------------------------------------------

# FIX vs notebooks: MODEL_ID is the SINGLE switch between encoders. The
# notebooks hard-coded an English-only model (ModernBERT / DeBERTa-v3) deep in
# the cells. The real deliverable is Bengali + Hindi, so the default here is a
# multilingual encoder that actually covers bn/hi. Swap the line below to run
# the English baselines for comparison — nothing else changes.
# Two multilingual options for the bn/hi deliverable — both are valid choices:
#   "FacebookAI/xlm-roberta-base"  — XLM-R, broad multilingual (default)
#   "google/muril-base-cased"      — MuRIL, pretrained on Indian languages;
#                                    the r4/r5 runs used this one
# NB: XLM-R needs noticeably more memory than MuRIL to train (250k-token
# embedding matrix vs 197k), which matters on a 24 GB Mac.
# Set to MuRIL to re-run r5 under the eval-leak fix (see make_train_eval), so
# the corrected r5 number is directly comparable to the original 0.8093.
# MODEL_ID = "FacebookAI/xlm-roberta-base"
MODEL_ID = "google/muril-base-cased"
# MODEL_ID = "microsoft/deberta-v3-large"       # r2 English baseline
# MODEL_ID = "answerdotai/ModernBERT-base"      # r1 English baseline

# FIX vs notebooks: the r3 idea from the README. When True we train against the
# graded label distribution (disagree/agree/neutral fractions) with a soft
# cross-entropy loss instead of collapsing it to a single argmax class. ~84% of
# final.tsv rows carry fractional labels, so argmax discards real signal.
SOFT_LABELS = True

DATA_PATH = "final.tsv"

# Training-data mix. final.tsv is the English base; translate.py produces
# final_bn.tsv / final_hi.tsv with identical columns and labels. Uncomment them
# to train on the English+translated mix — listed files that don't exist yet
# are skipped with a warning. The eval split ALWAYS comes from the English rows
# only (see make_train_eval), so macro-F1 stays comparable to the r3 baseline.
TRAIN_FILES = [
    "final.tsv",
    "final_bn.tsv",
    "final_hi.tsv",
]

TEST_PATH = "testset.tsv"
SUBMISSION_PATH = "submission.tsv"
# One output dir per run — a shared dir silently overwrites the previous run's
# checkpoints, which makes it impossible to tell afterwards which model
# produced which score. Bump this when you change MODEL_ID.
OUTPUT_DIR = "./results-r5-fixed"

LABEL_COLS = ["disagree", "agree", "neutral"]
ID2LABEL = {0: "disagree", 1: "agree", 2: "neutral"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}

MAX_LENGTH = 128
NUM_EPOCHS = 8
# When set, train for exactly this many optimizer steps and ignore NUM_EPOCHS.
# This exists for the step-matched ablation: the mix has 3x the rows of the
# English-only set, so at equal EPOCHS it receives 3x the gradient updates
# (2936 vs 984) and any measured "translation gain" is partly just a bigger
# training budget. Capping the mix at the English cell's 984 steps removes that
# confound. Evaluation switches to a step schedule with eight evaluations
# across the run, so best-checkpoint selection matches the epoch-based runs.
MAX_STEPS: int | None = None
LEARNING_RATE = 2e-5
TRAIN_BATCH_SIZE = 4
EVAL_BATCH_SIZE = 16
WEIGHT_DECAY = 0.01
EVAL_SIZE = 0.2
SEED = 42


# ---------------------------------------------------------------------------
# Data plumbing — kept free of torch/transformers so it can be dry-validated.
# ---------------------------------------------------------------------------

def load_training_frame(paths: list[str] | None = None) -> pd.DataFrame:
    """Load the TRAIN_FILES mix and attach both hard and soft targets.

    All files share final.tsv's columns/labels and are concatenated into one
    frame; `source_file` records which file each row came from so the eval
    split can be restricted to the English rows. Listed files that don't exist
    yet (translations not generated) are skipped with a warning.

    `label`      : int argmax class (used for stratification + metrics, and as
                   the training target when SOFT_LABELS is False).
    `soft_label` : the raw [disagree, agree, neutral] distribution, row-normalised
                   so it sums to 1.0 (used as the training target when SOFT_LABELS
                   is True).
    """
    if paths is None:
        paths = TRAIN_FILES
    frames = []
    for path in paths:
        if not os.path.exists(path):
            print(f"[load] WARNING: {path} not found — skipping")
            continue
        frame = pd.read_csv(path, sep="\t")
        frame["source_file"] = path
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"none of TRAIN_FILES exist: {paths}")
    df = pd.concat(frames, ignore_index=True)

    probs = df[LABEL_COLS].astype(float).values
    # Row-normalise so soft targets are a proper distribution. The SemEval rows
    # are already one-hot; the GWSD rows are graded fractions that mostly sum to
    # ~1 already, but normalising guards against rounding drift.
    row_sums = probs.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0.0] = 1.0
    probs = probs / row_sums

    # FIX vs notebooks: we keep the argmax label *and* the full distribution,
    # instead of overwriting the columns with argmax and losing the graded info.
    df["label"] = probs.argmax(axis=1).astype(int)
    df["soft_label"] = list(probs)
    return df


def stratified_split(df: pd.DataFrame, eval_size: float = EVAL_SIZE, seed: int = SEED):
    """Stratified train/eval split on the hard label.

    FIX vs notebooks: the notebooks used a plain random train_test_split, so the
    disagree minority (~17% of rows) could be under-represented in eval and make
    the scored macro-F1 noisy. Stratifying keeps each class's proportion in both
    splits.
    """
    from sklearn.model_selection import train_test_split

    train_df, eval_df = train_test_split(
        df,
        test_size=eval_size,
        random_state=seed,
        stratify=df["label"],
    )
    return train_df.reset_index(drop=True), eval_df.reset_index(drop=True)


def make_train_eval(df: pd.DataFrame, eval_size: float = EVAL_SIZE, seed: int = SEED):
    """Build the train/eval frames from the (possibly mixed-language) frame.

    Eval rows come ONLY from the English file (DATA_PATH), via the existing
    stratified split, so the eval macro-F1 stays comparable to the r3 English
    baseline. Remaining translated rows go into training, and the combined
    training frame is shuffled so translations aren't one contiguous block.

    FIX (eval leak): translated rows used to ALL go into training, including
    the bn/hi translations of the eval sentences — same guid, same label. That
    put a translated copy of every eval row in the training set with the right
    answer attached, which inflated every run trained on the mix (r5, r6). It
    is especially severe for cross-lingual models, which are built to map a
    sentence and its translation to nearly the same representation: a frozen
    LaBSE + SVC-RBF baseline scored 0.9967 macro-F1 on the leak and 0.6706
    without it. Exclusion is now by GUID across ALL languages, so a row held
    out for eval is absent from training in English, Bengali and Hindi alike.
    """
    english = df[df["source_file"] == DATA_PATH].reset_index(drop=True)
    translated = df[df["source_file"] != DATA_PATH]
    train_en, eval_df = stratified_split(english, eval_size=eval_size, seed=seed)

    eval_guids = set(eval_df["guid"])
    n_before = len(translated)
    translated = translated[~translated["guid"].isin(eval_guids)]
    n_dropped = n_before - len(translated)
    print(f"[split] dropped {n_dropped} translated rows sharing a guid with the "
          f"eval set (leak fix)")

    train_df = (
        pd.concat([train_en, translated], ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    print(f"[split] train rows: {len(train_df)} | eval rows: {len(eval_df)}")
    # Belt-and-braces: no guid may appear in both train and eval, in any language.
    assert not set(train_df["guid"]) & eval_guids, "eval guid still leaking into train!"
    return train_df, eval_df


def load_test_frame(path: str = TEST_PATH) -> pd.DataFrame:
    """Load the real held-out test set (label columns are blank)."""
    df = pd.read_csv(path, sep="\t")
    return df[["guid", "sentence"]].copy()


def build_submission_frame(test_df: pd.DataFrame, predicted_ids) -> pd.DataFrame:
    """Assemble the submission table.

    FIX vs notebooks: the notebooks never ran on testset.tsv and never produced
    a submission. The task is scored on this file, so we emit exactly
    (guid, sentence, predicted_label).
    """
    predicted_labels = [ID2LABEL[int(i)] for i in predicted_ids]
    return pd.DataFrame(
        {
            "guid": test_df["guid"].values,
            "sentence": test_df["sentence"].values,
            "predicted_label": predicted_labels,
        }
    )


# ---------------------------------------------------------------------------
# Metrics — shared by training and final reporting.
# ---------------------------------------------------------------------------

def _to_hard_labels(label_ids: np.ndarray) -> np.ndarray:
    """Eval labels arrive as ints (hard mode) or [N,3] distributions (soft mode).
    Collapse to hard class indices either way so metrics are comparable."""
    label_ids = np.asarray(label_ids)
    if label_ids.ndim == 2:
        return label_ids.argmax(axis=-1)
    return label_ids.astype(int)


def compute_metrics(eval_pred):
    # FIX vs notebooks: best-checkpoint selection is driven by macro-F1 (the
    # metric the task actually scores), not eval_loss. We surface accuracy too.
    from sklearn.metrics import accuracy_score, f1_score

    logits, label_ids = eval_pred
    predictions = np.asarray(logits).argmax(axis=-1)
    references = _to_hard_labels(label_ids)
    return {
        "accuracy": accuracy_score(references, predictions),
        "f1": f1_score(references, predictions, average="macro"),
    }


# ---------------------------------------------------------------------------
# Dry validation — exercises everything above without any ML dependency.
# ---------------------------------------------------------------------------

def dry_run() -> None:
    print("== DRY VALIDATION (no training) ==\n")

    df = load_training_frame()
    print(f"[load] training rows: {len(df)} "
          f"(by file: {df['source_file'].value_counts().to_dict()})")
    n_soft = int((np.stack(df["soft_label"].values).max(axis=1) < 0.9999).sum())
    print(f"[soft] rows with graded (non one-hot) labels: "
          f"{n_soft} ({n_soft / len(df) * 100:.1f}%)")

    soft_matrix = np.stack(df["soft_label"].values)
    sums = soft_matrix.sum(axis=1)
    print(f"[soft] target matrix shape: {soft_matrix.shape}, "
          f"row sums in [{sums.min():.4f}, {sums.max():.4f}] (should be ~1.0)")
    print(f"[soft] hard-label class counts: "
          f"{df['label'].map(ID2LABEL).value_counts().to_dict()}")

    train_df, eval_df = make_train_eval(df)
    print(f"\n[split] train rows: {len(train_df)} "
          f"(by file: {train_df['source_file'].value_counts().to_dict()}), "
          f"eval rows: {len(eval_df)} ({DATA_PATH} only)")
    assert (eval_df["source_file"] == DATA_PATH).all(), "non-English rows in eval!"
    # class-proportion check against the ENGLISH rows, since eval is English-only
    full = (df[df["source_file"] == DATA_PATH]["label"]
            .value_counts(normalize=True).sort_index())
    ev = eval_df["label"].value_counts(normalize=True).sort_index()
    for cls in sorted(ID2LABEL):
        print(f"        {ID2LABEL[cls]:>8}: full={full.get(cls, 0):.3f} "
              f"eval={ev.get(cls, 0):.3f}")
    assert eval_df["label"].nunique() == 3, "minority class dropped from eval!"

    test_df = load_test_frame()
    fake_preds = np.zeros(len(test_df), dtype=int)  # stand-in for model output
    sub = build_submission_frame(test_df, fake_preds)
    print(f"\n[submission] testset rows: {len(test_df)}")
    print(f"[submission] dataframe shape: {sub.shape}, columns: {list(sub.columns)}")
    assert list(sub.columns) == ["guid", "sentence", "predicted_label"]
    assert len(sub) == len(test_df)

    print("\n== DRY VALIDATION PASSED ==")


# ---------------------------------------------------------------------------
# Training — heavy imports are local so --dry-run never needs them.
# ---------------------------------------------------------------------------

def train() -> None:
    import torch
    import torch.nn.functional as F
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )
    from sklearn.metrics import classification_report, confusion_matrix

    # FIX vs notebooks: explicit Apple-Silicon device. Keep everything fp32 —
    # MPS is unstable with fp16/bf16, so we do NOT enable mixed precision.
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device: {device} | MODEL_ID: {MODEL_ID} | SOFT_LABELS: {SOFT_LABELS}\n")

    df = load_training_frame()
    train_df, eval_df = make_train_eval(df)
    print(f"Train mix by file: {train_df['source_file'].value_counts().to_dict()} "
          f"| eval: {len(eval_df)} rows ({DATA_PATH} only)\n")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    def to_dataset(frame: pd.DataFrame) -> "Dataset":
        # Pick the training target column per the SOFT_LABELS toggle. We rename
        # it to "labels" so the Trainer/collator pick it up automatically.
        target = "soft_label" if SOFT_LABELS else "label"
        ds = Dataset.from_pandas(
            frame[["sentence", target]].rename(columns={target: "labels"}),
            preserve_index=False,
        )
        return ds.map(
            lambda b: tokenizer(b["sentence"], truncation=True, max_length=MAX_LENGTH),
            batched=True,
        )

    train_ds = to_dataset(train_df)
    eval_ds = to_dataset(eval_df)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    # FIX (MPS OOM): pad every batch up to a multiple of 8 rather than to the
    # longest sequence in the batch. This is a memory fix, not a modelling
    # change — the attention mask already makes padding a no-op for the loss.
    #
    # Why it matters: the training mix has 70 distinct token lengths, so with
    # plain dynamic padding almost every batch is a new tensor shape. The MPS
    # caching allocator pools freed blocks by shape and never returns them to
    # the driver, so unique shapes make the pool ratchet upward forever. Probed
    # on this exact config: in-use memory sits flat at 2.76 GiB the whole time
    # while driver allocation climbs 6 -> 30 GiB and dies at step 56 against the
    # 30.19 GiB watermark (1.7x the 17.76 GiB recommended max). It is not memory
    # pressure — freeing 9 GB of system RAM changed nothing and the crash was
    # byte-identical. Rounding to a multiple of 8 collapses 70 lengths into ~11
    # bucket shapes; driver allocation then plateaus at ~10.7 GiB and stays flat
    # (verified to step 450), leaving ~19 GiB of headroom.
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)

    # FIX vs notebooks: a custom Trainer that swaps in soft cross-entropy when
    # SOFT_LABELS is on. Standard Trainer only knows hard-label CE; here the
    # loss is -sum(target_dist * log_softmax(logits)), i.e. we fit the full
    # graded distribution. With SOFT_LABELS off it falls back to plain CE so r3
    # and r1/r2 behaviour are directly comparable.
    class StanceTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            if SOFT_LABELS:
                log_probs = F.log_softmax(logits, dim=-1)
                loss = -(labels.float() * log_probs).sum(dim=-1).mean()
            else:
                loss = F.cross_entropy(logits, labels.long())
            return (loss, outputs) if return_outputs else loss

    # Step-matched mode evaluates on a step schedule instead of per epoch, with
    # eight evaluations across the run so load_best_model_at_end has the same
    # number of candidates as the 8-epoch runs it is being compared against.
    if MAX_STEPS is not None:
        eval_kwargs = dict(
            max_steps=MAX_STEPS,
            eval_strategy="steps",
            save_strategy="steps",
            eval_steps=max(1, MAX_STEPS // 8),
            save_steps=max(1, MAX_STEPS // 8),
        )
        print(f"Step-matched mode: {MAX_STEPS} optimizer steps, evaluating every "
              f"{max(1, MAX_STEPS // 8)} steps (NUM_EPOCHS ignored)\n")
    else:
        eval_kwargs = dict(
            num_train_epochs=NUM_EPOCHS,
            eval_strategy="epoch",
            save_strategy="epoch",
        )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        **eval_kwargs,
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=4,
        weight_decay=WEIGHT_DECAY,
        # FIX vs notebooks: keep the best checkpoint by macro-F1, not eval_loss.
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        # FIX vs notebooks: fp32 only on MPS — no fp16/bf16.
        fp16=False,
        bf16=False,
        dataloader_pin_memory=False,
        logging_strategy="epoch",
        report_to="none",
    )

    trainer = StanceTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    # --- Full eval report -------------------------------------------------
    pred = trainer.predict(eval_ds)
    eval_logits = pred.predictions
    eval_pred_ids = np.asarray(eval_logits).argmax(axis=-1)
    eval_true_ids = _to_hard_labels(pred.label_ids)

    target_names = [ID2LABEL[i] for i in range(3)]
    print("\n=== Eval classification report ===")
    print(classification_report(eval_true_ids, eval_pred_ids,
                                target_names=target_names, digits=4))
    print("=== Eval confusion matrix (rows=true, cols=pred) ===")
    print(confusion_matrix(eval_true_ids, eval_pred_ids))

    # --- Real test inference + submission --------------------------------
    test_df = load_test_frame()
    test_ds = Dataset.from_pandas(test_df[["sentence"]], preserve_index=False).map(
        lambda b: tokenizer(b["sentence"], truncation=True, max_length=MAX_LENGTH),
        batched=True,
    )
    test_logits = trainer.predict(test_ds).predictions
    test_pred_ids = np.asarray(test_logits).argmax(axis=-1)

    submission = build_submission_frame(test_df, test_pred_ids)
    submission.to_csv(SUBMISSION_PATH, sep="\t", index=False)
    print(f"\nWrote {len(submission)} predictions to {SUBMISSION_PATH}")


def main() -> None:
    global MODEL_ID, TRAIN_FILES, OUTPUT_DIR, NUM_EPOCHS, SUBMISSION_PATH, MAX_STEPS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate data/split/submission logic without training (no torch).",
    )
    # These four override the constants at the top of the file. They exist so a
    # queue of runs can be expressed on the command line instead of by editing
    # the file between runs — hand-editing MODEL_ID/OUTPUT_DIR is exactly how
    # the r5/r6 mixup happened (every run wrote to ./results-r3 and nobody
    # could tell afterwards which model produced which score).
    parser.add_argument("--model-id", default=None, help=f"default: {MODEL_ID}")
    parser.add_argument(
        "--train-files",
        nargs="+",
        default=None,
        help=f"training-mix TSVs; default: {' '.join(TRAIN_FILES)}",
    )
    parser.add_argument("--output-dir", default=None, help=f"default: {OUTPUT_DIR}")
    parser.add_argument("--epochs", type=int, default=None,
                        help=f"default: {NUM_EPOCHS}")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Train for exactly N optimizer steps, ignoring --epochs, and "
             "evaluate 8 times across the run. Used for the step-matched "
             "ablation (cap the mix at the English cells' 984 steps).",
    )
    parser.add_argument("--submission-path", default=None,
                        help=f"default: {SUBMISSION_PATH}")
    args = parser.parse_args()

    if args.model_id is not None:
        MODEL_ID = args.model_id
    if args.train_files is not None:
        TRAIN_FILES = args.train_files
    if args.output_dir is not None:
        OUTPUT_DIR = args.output_dir
    if args.epochs is not None:
        NUM_EPOCHS = args.epochs
    if args.max_steps is not None:
        MAX_STEPS = args.max_steps
    if args.submission_path is not None:
        SUBMISSION_PATH = args.submission_path

    if args.dry_run:
        dry_run()
    else:
        train()


if __name__ == "__main__":
    main()
