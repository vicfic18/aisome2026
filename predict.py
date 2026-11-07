"""
Zero-shot cross-lingual test inference and diagnostic evaluation on Hindi and
Bengali YouTube comments.
"""
import os
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from config import (
    ENCODER_NAME,
    LABELS,
    CKPT_DIR,
    PROC_DIR,
    HINDI_TEST_PATH,
    BENGALI_TEST_PATH,
)
from dataset import TestDataset, StanceDataset
from model import BSOTModel
from evaluate import proxy_a_distance, write_submission


def load_trained_model(ckpt_path: str, device: str) -> BSOTModel:
    """Loads the fine-tuned BSOT model checkpoint."""
    model = BSOTModel().to(device)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint not found at '{ckpt_path}'. "
            f"Please train the model first using train.py."
        )

    state_dict = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Loaded checkpoint from {ckpt_path}")
    return model


@torch.no_grad()
def extract_source_embeddings(model: BSOTModel, val_path: str, tokenizer, device: str):
    """Extracts pooled validation source embeddings for Proxy A-Distance computation."""
    if not os.path.exists(val_path):
        return None
    val_df = pd.read_parquet(val_path)
    val_ds = StanceDataset(val_df, tokenizer)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    embs = []
    for batch in val_loader:
        out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        embs.append(out["pooled"].cpu().numpy())
    return np.vstack(embs)


@torch.no_grad()
def run_inference(model: BSOTModel, dataloader: DataLoader, device: str):
    all_ids = []
    pred_indices = []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        out = model(input_ids, attention_mask)
        belief = model.belief_mean(out["alpha"])
        preds = belief.argmax(dim=-1).cpu().tolist()

        batch_ids = [idx.item() if hasattr(idx, "item") else idx for idx in batch["id"]]
        all_ids.extend(batch_ids)
        pred_indices.extend(preds)

    return all_ids, pred_indices


@torch.no_grad()
def calculate_unsupervised_test_metrics(model: BSOTModel, test_loader: DataLoader, source_embeddings, device: str):
    """
    Computes available diagnostic metrics for the test set without ground-truth labels.
    """
    model.eval()
    test_embeddings = []
    test_uncertainties = []
    predictions = []

    for batch in test_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        out = model(input_ids, attention_mask)
        test_embeddings.append(out["pooled"].cpu().numpy())

        batch_uncertainty = model.uncertainty(out["alpha"])
        test_uncertainties.extend(batch_uncertainty.cpu().tolist())

        belief = model.belief_mean(out["alpha"])
        predictions.extend(belief.argmax(dim=-1).cpu().tolist())

    test_embeddings = np.vstack(test_embeddings)
    mean_uncertainty = np.mean(test_uncertainties)

    print("\n--- Unsupervised Test Diagnostics ---")
    print(f"Mean Model Uncertainty (Vacuity): {mean_uncertainty:.4f}")

    unique, counts = np.unique(predictions, return_counts=True)
    print("Predicted Class Distribution:")
    for u, c in zip(unique, counts):
        print(f"  {LABELS[u]}: {c} ({(c / len(predictions)) * 100:.1f}%)")

    if source_embeddings is not None:
        a_dist, domain_acc = proxy_a_distance(source_embeddings, test_embeddings)
        print(f"Proxy A-Distance (Source vs Test): {a_dist:.4f} (Domain Clf Acc: {domain_acc:.4f})")
    else:
        print("Proxy A-Distance: Skipped (source_embeddings not provided).")


def generate_submission(
    input_xlsx: str,
    output_csv: str,
    model: BSOTModel,
    tokenizer,
    device: str,
    text_col: str = "COMMENT",
    id_col: str = "ID",
    source_embeddings=None,
):
    """Reads Excel file, runs model, and writes formatted CSV output."""
    if not os.path.exists(input_xlsx):
        print(f"Skipping: Test file '{input_xlsx}' not found.")
        return

    print(f"\nProcessing: {input_xlsx}")
    df = pd.read_excel(input_xlsx)

    if id_col not in df.columns or text_col not in df.columns:
        raise ValueError(
            f"Excel file must contain '{id_col}' and '{text_col}' columns. "
            f"Found columns: {df.columns.tolist()}"
        )

    test_ds = TestDataset(df, tokenizer, text_col=text_col, id_col=id_col)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    calculate_unsupervised_test_metrics(model, test_loader, source_embeddings, device)

    ids, pred_indices = run_inference(model, test_loader, device)

    os.makedirs(os.path.dirname(output_csv) if os.path.dirname(output_csv) else ".", exist_ok=True)
    write_submission(ids, pred_indices, path=output_csv)


def main():
    parser = argparse.ArgumentParser(description="Run inference on Hindi and Bengali test sets.")
    parser.add_argument("--hindi-input", type=str, default=HINDI_TEST_PATH, help="Path to Hindi test .xlsx file")
    parser.add_argument("--bengali-input", type=str, default=BENGALI_TEST_PATH, help="Path to Bengali test .xlsx file")
    parser.add_argument("--hindi-output", type=str, default="submission_hindi.csv", help="Path for Hindi output .csv")
    parser.add_argument("--bengali-output", type=str, default="submission_bengali.csv", help="Path for Bengali output .csv")
    parser.add_argument("--text-col", type=str, default="COMMENT", help="Column name containing text comments")
    parser.add_argument("--id-col", type=str, default="ID", help="Column name containing comment IDs")
    parser.add_argument("--checkpoint", type=str, default=os.path.join(CKPT_DIR, "best_model.pt"), help="Path to best_model.pt")
    parser.add_argument("--val-input", type=str, default=os.path.join(PROC_DIR, "val.parquet"), help="Path to val.parquet for Proxy A-Distance")

    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(ENCODER_NAME)
    model = load_trained_model(args.checkpoint, device)
    source_embs = extract_source_embeddings(model, args.val_input, tokenizer, device)

    generate_submission(
        input_xlsx=args.hindi_input,
        output_csv=args.hindi_output,
        model=model,
        tokenizer=tokenizer,
        device=device,
        text_col=args.text_col,
        id_col=args.id_col,
        source_embeddings=source_embs,
    )

    generate_submission(
        input_xlsx=args.bengali_input,
        output_csv=args.bengali_output,
        model=model,
        tokenizer=tokenizer,
        device=device,
        text_col=args.text_col,
        id_col=args.id_col,
        source_embeddings=source_embs,
    )


if __name__ == "__main__":
    main()
