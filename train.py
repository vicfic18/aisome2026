"""
Ties dataset / model / losses together into a single training loop.
Ablation switches live in config.TrainConfig and are exposed via CLI flags --
flip use_evidential / use_ot_alignment / use_paraphrase_consistency /
use_class_weighting off one at a time to reproduce the ablation table.
"""
import os
import argparse
import itertools

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from config import ENCODER_NAME, MAX_SEQ_LEN, CKPT_DIR, PROC_DIR, TrainConfig
from dataset import (
    StanceDataset,
    TextOnlyDataset,
    load_processed_splits,
    build_paraphrase_clusters,
)
from model import BSOTModel, EMATeacher
from losses import evidential_loss, sinkhorn_ot_loss, paraphrase_consistency_loss
from evaluate import macro_f1, per_class_report


def _to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def evaluate_epoch(model, loader, device, use_amp=True):
    model.eval()
    preds, golds = [], []
    amp_enabled = (device == "cuda") and use_amp and torch.cuda.is_bf16_supported()
    for batch in loader:
        batch = _to_device(batch, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            out = model(batch["input_ids"], batch["attention_mask"])
        belief = model.belief_mean(out["alpha"].float())
        preds.extend(belief.argmax(dim=-1).cpu().tolist())
        golds.extend(batch["hard_label"].cpu().tolist())
    return {"macro_f1": macro_f1(golds, preds), "per_class": per_class_report(golds, preds)}


def train(train_df, val_df, target_texts_unlabeled=None, paraphrase_clusters=None,
          cfg: TrainConfig = TrainConfig(), ckpt_path: str = os.path.join(CKPT_DIR, "best_model.pt")):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = cfg.device if torch.cuda.is_available() else "cpu"
    amp_enabled = (device == "cuda") and cfg.use_amp and torch.cuda.is_bf16_supported()

    if cfg.use_ot_alignment and not target_texts_unlabeled:
        print("use_ot_alignment=True but no target-language pool was provided -- "
              "disabling the OT term for this run (nothing to align against).")
        cfg.use_ot_alignment = False

    tokenizer = AutoTokenizer.from_pretrained(ENCODER_NAME)
    model = BSOTModel().to(device)
    ema = EMATeacher(model, cfg.ot_momentum) if cfg.use_ot_alignment else None

    train_ds = StanceDataset(train_df, tokenizer)
    val_ds = StanceDataset(val_df, tokenizer)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    if cfg.use_ot_alignment and target_texts_unlabeled:
        target_ds = TextOnlyDataset(target_texts_unlabeled, tokenizer)
        target_loader = DataLoader(target_ds, batch_size=cfg.target_batch_size, shuffle=True, drop_last=True)
        target_iter = itertools.cycle(target_loader)

    cluster_tokenized = None
    if cfg.use_paraphrase_consistency and paraphrase_clusters:
        cluster_tokenized = []
        for c in paraphrase_clusters:
            enc = tokenizer(c["texts"], truncation=True, max_length=MAX_SEQ_LEN,
                             padding="max_length", return_tensors="pt")
            cluster_tokenized.append(enc)
    elif cfg.use_paraphrase_consistency:
        print("use_paraphrase_consistency=True but no clusters were provided -- disabling.")
        cfg.use_paraphrase_consistency = False

    encoder_params = [p for n, p in model.encoder.named_parameters()]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    optimizer = torch.optim.AdamW([
        {"params": encoder_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay},
        {"params": head_params, "lr": cfg.head_lr, "weight_decay": cfg.weight_decay},
    ])
    total_steps = len(train_loader) * cfg.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * cfg.warmup_ratio), num_training_steps=total_steps
    )

    os.makedirs(os.path.dirname(ckpt_path) if os.path.dirname(ckpt_path) else ".", exist_ok=True)
    best_f1 = -1.0

    for epoch in range(cfg.epochs):
        model.train()
        anneal = min(1.0, epoch / max(1, cfg.kl_anneal_epochs))
        running = {"total": 0.0, "evidential": 0.0, "ot": 0.0, "consistency": 0.0}

        for step, batch in enumerate(train_loader):
            batch = _to_device(batch, device)
            bsz = batch["input_ids"].size(0)

            if cfg.use_paraphrase_consistency and cluster_tokenized:
                c = _to_device(cluster_tokenized[np.random.randint(len(cluster_tokenized))], device)
                combined_ids = torch.cat([batch["input_ids"], c["input_ids"]], dim=0)
                combined_mask = torch.cat([batch["attention_mask"], c["attention_mask"]], dim=0)
            else:
                combined_ids = batch["input_ids"]
                combined_mask = batch["attention_mask"]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                out_all = model(combined_ids, combined_mask)

            alpha_main = out_all["alpha"][:bsz].float()
            proj_main = out_all["proj"][:bsz].float()

            weight = batch["class_weight"] if cfg.use_class_weighting else None
            if cfg.use_evidential:
                loss_main = evidential_loss(
                    alpha_main,
                    batch["target_probs"],
                    class_weight=weight,
                    anneal_coef=anneal,
                    lambda_kl=cfg.lambda_kl,
                )
            else:
                belief = model.belief_mean(alpha_main)
                logp = torch.log(belief.clamp(min=1e-8))
                per_ex = F.nll_loss(logp, batch["hard_label"], reduction="none")
                loss_main = (per_ex * weight).mean() if weight is not None else per_ex.mean()

            loss = loss_main
            loss_ot = torch.zeros((), device=device)
            if cfg.use_ot_alignment:
                tgt_batch = _to_device(next(target_iter), device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    tgt_out = ema.forward(tgt_batch["input_ids"], tgt_batch["attention_mask"])
                tgt_belief = model.belief_mean(tgt_out["alpha"].float())
                src_belief = model.belief_mean(alpha_main)
                loss_ot = sinkhorn_ot_loss(
                    proj_main,
                    src_belief,
                    tgt_out["proj"].float(),
                    tgt_belief,
                    eps=cfg.ot_epsilon,
                    n_iter=cfg.ot_iters,
                    belief_weight=cfg.ot_belief_weight,
                )
                loss = loss + cfg.lambda_ot * loss_ot

            loss_cons = torch.zeros((), device=device)
            if cfg.use_paraphrase_consistency and cluster_tokenized:
                alpha_cluster = out_all["alpha"][bsz:].float()
                loss_cons = paraphrase_consistency_loss(alpha_cluster)
                loss = loss + cfg.lambda_consistency * loss_cons

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            if ema is not None:
                ema.update(model)

            running["total"] += loss.item()
            running["evidential"] += loss_main.item()
            running["ot"] += float(loss_ot)
            running["consistency"] += float(loss_cons)

            if step % 50 == 0:
                n = step + 1
                print(
                    f"epoch {epoch} step {step}/{len(train_loader)} "
                    f"total={running['total']/n:.4f} "
                    f"evidential={running['evidential']/n:.4f} "
                    f"ot={running['ot']/n:.4f} "
                    f"consistency={running['consistency']/n:.4f}"
                )

        val_metrics = evaluate_epoch(model, val_loader, device, use_amp=cfg.use_amp)
        print(f"[epoch {epoch}] val macro-F1={val_metrics['macro_f1']:.4f}  "
              f"per-class={val_metrics['per_class']}")
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            torch.save(model.state_dict(), ckpt_path)
            print(f"  new best, checkpoint saved (macro-F1={best_f1:.4f})")

    return model, best_f1


def parse_args():
    parser = argparse.ArgumentParser(description="Train the BSOT model on processed English stance data.")
    parser.add_argument("--proc-dir", type=str, default=PROC_DIR, help="Directory containing processed parquet files")
    parser.add_argument("--checkpoint", type=str, default=os.path.join(CKPT_DIR, "best_model.pt"), help="Output checkpoint path")
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size")
    parser.add_argument("--seed", type=int, default=13, help="Random seed")
    parser.add_argument("--no-amp", action="store_true", help="Disable bfloat16 mixed precision")
    parser.add_argument("--no-augmentation", action="store_true", help="Train only on train.parquet without train_augmented.parquet")
    parser.add_argument("--no-evidential", action="store_true", help="Disable Evidential Dirichlet loss (use NLL)")
    parser.add_argument("--no-consistency", action="store_true", help="Disable paraphrase consistency loss")
    parser.add_argument("--no-ot", action="store_true", help="Disable Sinkhorn Optimal Transport alignment")
    parser.add_argument("--no-class-weighting", action="store_true", help="Disable inverse-sqrt class weighting")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        use_amp=not args.no_amp,
        use_evidential=not args.no_evidential,
        use_paraphrase_consistency=not args.no_consistency,
        use_ot_alignment=not args.no_ot,
        use_class_weighting=not args.no_class_weighting,
    )

    train_df, val_df = load_processed_splits(proc_dir=args.proc_dir, use_augmented=not args.no_augmentation)
    clusters = build_paraphrase_clusters(train_df, n_seed_sentences=100) if cfg.use_paraphrase_consistency else None

    model, best_f1 = train(
        train_df,
        val_df,
        target_texts_unlabeled=None,
        paraphrase_clusters=clusters,
        cfg=cfg,
        ckpt_path=args.checkpoint,
    )
    print(f"training done, best val macro-F1={best_f1:.4f}")
