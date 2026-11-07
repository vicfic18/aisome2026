"""
PyTorch Dataset classes and dataset-level utilities for the BSOT pipeline.
Consolidates StanceDataset, TextOnlyDataset, TestDataset, class-weight
harmonization, and paraphrase cluster construction into a single module.
"""
import os
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import LABELS, LABEL2IDX, MAX_SEQ_LEN, PROC_DIR


class StanceDataset(Dataset):
    """Dataset for labeled stance examples with soft probability targets and class weights."""

    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int = MAX_SEQ_LEN):
        self.texts = df["text"].astype(str).tolist()
        enc = tokenizer(
            self.texts,
            truncation=True,
            max_length=max_len,
            padding="max_length",
            return_tensors="pt",
        )
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.probs = torch.tensor(df[["favor_p", "against_p", "none_p"]].to_numpy(dtype=np.float32))
        weights_np = (
            df["class_weight"].to_numpy(dtype=np.float32)
            if "class_weight" in df.columns
            else np.ones(len(df), dtype=np.float32)
        )
        self.weights = torch.tensor(weights_np)
        self.hard = torch.tensor(df["hard_label"].map(LABEL2IDX).to_numpy(dtype=np.int64))

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "target_probs": self.probs[idx],
            "class_weight": self.weights[idx],
            "hard_label": self.hard[idx],
        }


class TextOnlyDataset(Dataset):
    """For the unlabeled target-language pool -- no labels available."""

    def __init__(self, texts, tokenizer, max_len: int = MAX_SEQ_LEN):
        self.texts = [str(t) for t in texts]
        enc = tokenizer(
            self.texts,
            truncation=True,
            max_length=max_len,
            padding="max_length",
            return_tensors="pt",
        )
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
        }


class TestDataset(Dataset):
    """Dataset for handling unannotated test data (reads text & ID)."""

    def __init__(self, df: pd.DataFrame, tokenizer, text_col: str = "text", id_col: str = "id", max_len: int = MAX_SEQ_LEN):
        self.ids = df[id_col].tolist()
        self.texts = df[text_col].astype(str).tolist()
        enc = tokenizer(
            self.texts,
            truncation=True,
            max_length=max_len,
            padding="max_length",
            return_tensors="pt",
        )
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return {
            "id": self.ids[idx],
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
        }


def harmonize_sources(df_a: pd.DataFrame, df_b: pd.DataFrame) -> pd.DataFrame:
    """Concatenate two stance DataFrames and recompute inverse-sqrt class weights."""
    combined = pd.concat([df_a, df_b], ignore_index=True, sort=False)
    counts = combined["hard_label"].value_counts()
    print("combined hard-label distribution:\n", counts)

    # inverse-sqrt frequency weighting -- the "small standard component"
    # plugged into the larger evidential loss (see losses.py)
    freq = counts / counts.sum()
    inv_sqrt = 1.0 / np.sqrt(freq)
    weights = (inv_sqrt / inv_sqrt.sum() * len(LABELS)).to_dict()
    combined["class_weight"] = combined["hard_label"].map(weights)
    return combined


def build_paraphrase_clusters(
    df: pd.DataFrame,
    n_seed_sentences: int = 100,
    random_seed: int = 42,
):
    """
    Build paraphrase clusters for the consistency loss.

    Each cluster contains:
      - original seed sentence
      - all synthetic paraphrases generated from it

    Returns
    -------
    [
        {"texts": [...]},
        ...
    ]
    """
    random.seed(random_seed)

    if "seed_id" not in df.columns:
        print("No seed_id column found. Returning empty clusters.")
        return []

    clusters = []
    for _, group in df.groupby("seed_id"):
        texts = (
            group["text"]
            .dropna()
            .astype(str)
            .drop_duplicates()
            .tolist()
        )

        # Include original sentence if available
        if "seed_text" in group.columns:
            seed = group["seed_text"].iloc[0]
            if pd.notna(seed) and seed not in texts:
                texts.insert(0, str(seed))

        if len(texts) >= 2:
            clusters.append({"texts": texts})

    random.shuffle(clusters)

    if len(clusters) > n_seed_sentences:
        clusters = clusters[:n_seed_sentences]

    print(f"Built {len(clusters)} paraphrase clusters.")
    return clusters


def load_processed_splits(proc_dir: str = PROC_DIR, use_augmented: bool = True):
    """Loads train.parquet, val.parquet, and merges train_augmented.parquet if enabled."""
    train_path = os.path.join(proc_dir, "train.parquet")
    val_path = os.path.join(proc_dir, "val.parquet")
    aug_path = os.path.join(proc_dir, "train_augmented.parquet")

    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)

    if use_augmented and os.path.exists(aug_path):
        aug_df = pd.read_parquet(aug_path)
        train_df = harmonize_sources(train_df, aug_df)

    return train_df, val_df
