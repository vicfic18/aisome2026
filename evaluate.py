"""
Evaluation beyond the leaderboard metric. Three things this file gives you
that a plain macro-F1 script wouldn't:

  1. Calibration (ECE) -- because the model outputs genuine uncertainty
     (Dirichlet vacuity), you can check whether "uncertain" predictions are
     the ones that are wrong.
  2. Proxy A-distance -- the standard domain-adaptation diagnostic (Ben-David
     et al., 2007): train a linear probe to tell source-language and
     target-language embeddings apart.
  3. write_submission -- formats predictions exactly as AISoMe expects
     (id, model1_label).
"""
import os
import csv
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from config import LABELS, CKPT_DIR, PROC_DIR, ENCODER_NAME


def macro_f1(golds, preds):
    return f1_score(golds, preds, average="macro", labels=list(range(len(LABELS))), zero_division=0)


def per_class_report(golds, preds):
    scores = f1_score(golds, preds, average=None, labels=list(range(len(LABELS))), zero_division=0)
    return {LABELS[i]: round(float(s), 4) for i, s in enumerate(scores)}


def confusion(golds, preds):
    cm = confusion_matrix(golds, preds, labels=list(range(len(LABELS))))
    print("rows=true, cols=predicted:  " + "  ".join(LABELS))
    for i, row in enumerate(cm):
        print(f"{LABELS[i]:>8}: {row}")
    return cm


def expected_calibration_error(uncertainty, correct, n_bins=10):
    """uncertainty: array in [0,1] (higher = model claims to know less).
    correct: boolean array, whether the prediction was right.
    Bins by (1 - uncertainty) as a confidence proxy and compares mean
    confidence to observed accuracy per bin -- standard ECE."""
    confidence = 1.0 - np.asarray(uncertainty)
    correct = np.asarray(correct, dtype=float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bin_report = []
    n = len(confidence)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidence >= lo) & (confidence < hi)
        if mask.sum() == 0:
            continue
        bin_conf = confidence[mask].mean()
        bin_acc = correct[mask].mean()
        weight = mask.sum() / n
        ece += weight * abs(bin_conf - bin_acc)
        bin_report.append({
            "range": (round(lo, 2), round(hi, 2)),
            "n": int(mask.sum()),
            "mean_confidence": round(float(bin_conf), 3),
            "accuracy": round(float(bin_acc), 3),
        })
    return ece, bin_report


def proxy_a_distance(source_emb, target_emb, seed=13):
    """Ben-David et al. (2007) proxy A-distance via a linear domain
    classifier. Returns (a_distance, domain_clf_accuracy). a_distance in
    [0, 2]; 0 = indistinguishable domains (good alignment), 2 = a linear
    probe separates them perfectly (no alignment)."""
    X = np.vstack([source_emb, target_emb])
    y = np.concatenate([np.zeros(len(source_emb)), np.ones(len(target_emb))])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_tr, y_tr)
    err = 1.0 - clf.score(X_te, y_te)
    a_dist = max(0.0, 2 * (1 - 2 * err))
    return float(a_dist), float(clf.score(X_te, y_te))


def write_submission(ids, pred_indices, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter=",")
        w.writerow(["id", "model1_label"])
        for _id, p in zip(ids, pred_indices):
            w.writerow([_id, LABELS[int(p)]])
    print(f"wrote {len(ids)} predictions to {path}")


def run_validation_evaluation(val_path: str, ckpt_path: str):
    """Evaluates the saved BSOTModel checkpoint on the held-out validation set."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer
    from dataset import StanceDataset
    from model import BSOTModel

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint not found at '{ckpt_path}'. Run `python train.py` first."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    val_df = pd.read_parquet(val_path)
    tokenizer = AutoTokenizer.from_pretrained(ENCODER_NAME)
    val_ds = StanceDataset(val_df, tokenizer)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    model = BSOTModel().to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    preds, golds, uncertainties = [], [], []
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            out = model(input_ids, attention_mask)
            belief = model.belief_mean(out["alpha"])
            vacuity = model.uncertainty(out["alpha"])

            preds.extend(belief.argmax(dim=-1).cpu().tolist())
            golds.extend(batch["hard_label"].tolist())
            uncertainties.extend(vacuity.cpu().tolist())

    preds_arr = np.array(preds)
    golds_arr = np.array(golds)
    unc_arr = np.array(uncertainties)

    print(f"Validation Set Evaluation (N={len(val_df)}):")
    print("macro F1:", round(macro_f1(golds_arr, preds_arr), 4))
    print("per-class:", per_class_report(golds_arr, preds_arr))
    confusion(golds_arr, preds_arr)

    ece, report = expected_calibration_error(unc_arr, preds_arr == golds_arr)
    print("\nECE:", round(ece, 4))
    for b in report:
        print(" ", b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained BSOT checkpoint on validation data.")
    parser.add_argument("--val-input", type=str, default=os.path.join(PROC_DIR, "val.parquet"), help="Path to val.parquet")
    parser.add_argument("--checkpoint", type=str, default=os.path.join(CKPT_DIR, "best_model.pt"), help="Path to best_model.pt")
    args = parser.parse_args()

    run_validation_evaluation(args.val_input, args.checkpoint)
