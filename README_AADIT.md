# Branch `aadit` — what I did and what the numbers actually are

Summary of the work on this branch for the AISoMe FIRE 2026 stance task
(climate change: disagree / agree / neutral). Written for my teammate and for
future me. Every number here is either reproduced from a checkpoint in this
repo or attributed to the commit/notebook it came from; anything I could not
verify is marked as such.

## What was broken in r1 / r2

The two original notebooks (`r1-finetune.ipynb`, `r2-finetune.ipynb`) trained
and produced plausible accuracies, but each had a problem that mattered:

- **Soft labels thrown away.** 2050 of 2445 rows in `final.tsv` (83.8%) carry
  graded label distributions, not one-hot classes — the GWSD rows are
  annotator fractions. Both notebooks ran `argmax` over the three label
  columns and trained on the resulting hard class, discarding the annotator
  agreement signal on ~84% of the data.
- **Random split, not stratified.** `train_test_split` with no `stratify`
  argument. `disagree` is 415 of 2445 English rows (17.0%), so the minority
  class landed in eval at whatever proportion chance gave it, which makes
  macro-F1 noisy between runs and not comparable across models.
- **Best checkpoint picked on loss.** `metric_for_best_model` was eval loss.
  The task scores macro-F1. Those don't move together — in the r5 run below,
  the lowest-loss and the highest-macro-F1 epochs are different epochs.
- **No test inference, no submission file.** Neither notebook ever ran on
  `testset.tsv` or wrote a submission. There was no artifact to submit.
- **English-only encoders on a bn/hi task.** r1 used ModernBERT-base, r2 used
  DeBERTa-v3-large. Neither model has Bengali or Hindi in its vocabulary, and
  the task's test set is Bengali and Hindi.

`train.py` replaces both notebooks and fixes each of these (the fixes are
commented inline with `FIX vs notebooks:`).

## Results

| Run | Model             | Params | Data         | Epochs | Selected on | Accuracy | Macro-F1 |
|-----|-------------------|--------|--------------|--------|-------------|----------|----------|
| r1  | ModernBERT-base   | ~150M  | English      | 5      | loss        | 0.7219   | 0.7011   |
| r2  | DeBERTa-v3-large  | ~400M  | English      | 5      | loss        | 0.771 *  | not recorded |
| r3  | XLM-RoBERTa-base  | ~270M  | English      | 5      | macro-F1    | 0.726 †  | 0.708 †  |
| r4  | MuRIL-base        | ~240M  | English      | 5      | macro-F1    | 0.6237   | 0.5912   |
| r5  | MuRIL-base        | ~240M  | En + bn + hi | 8      | macro-F1    | 0.8241   | 0.8093   |
| r6  | XLM-RoBERTa-base  | ~270M  | En + bn + hi | 8      | macro-F1    | pending  | pending  |

Provenance, since it varies by row:

- **r1** — from the notebook's own stored output:
  `{'test_accuracy': 0.721881, 'test_f1': 0.701092}` on 489 rows. Note this
  disagrees with the "0.68 / 0.65" figure that was floating around in my
  notes; the notebook output is the number I trust.
- **r2 \*** — the notebook stored no metrics cell. Its error-analysis frame
  has 112 wrong rows out of 489, which gives accuracy 0.771. Macro-F1 was
  never recorded and cannot be recovered from the saved outputs. The "0.76"
  I had written down is not backed by anything in the repo.
- **r3 †** — the checkpoints were overwritten by later runs (all runs wrote to
  the same `./results-r3` dir). The 0.708 macro-F1 comes from commit
  `ef270f6`'s message. The 0.726 accuracy has no surviving source. Re-run r3
  if we need this row to be solid.
- **r4** — reproduced from `results-r3/checkpoint-615/trainer_state.json`
  (5 epochs, best macro-F1 0.5912 at epoch 5).
- **r5** — reproduced by re-running eval on
  `results-r3/checkpoint-2996` against the same split and seed. This is the
  checkpoint the trainer itself selected (`best_model_checkpoint`), at
  **epoch 7** of 8, and the one that produced the submission. Commit
  `ef270f6` reports r5 as "0.808 at epoch 6", which is wrong twice over: it
  quotes epoch 6's macro-F1 (0.8066) alongside epoch 7's accuracy (0.8241),
  and epoch 6 is not the epoch the trainer selected. 0.8093 / 0.8241 at
  epoch 7 is the correct figure; a follow-up commit corrects the record
  rather than rewriting the pushed commit.

r3–r6 all evaluate on the same 489 English held-out rows (80/20 stratified
split of `final.tsv`, seed 42), so those four are directly comparable. r1/r2
used 489-row eval sets too, but from an unstratified split, so their class
composition differs slightly.

### Per-class breakdown

**r5 — MuRIL, En+bn+hi mix, epoch 7 of 8** (recomputed from checkpoint-2996)

| Class    | Precision | Recall | F1     | Support |
|----------|-----------|--------|--------|---------|
| disagree | 0.8169    | 0.6988 | 0.7532 | 83      |
| agree    | 0.8308    | 0.8434 | 0.8371 | 198     |
| neutral  | 0.8203    | 0.8558 | 0.8376 | 208     |

accuracy 0.8241, macro avg F1 0.8093, weighted avg F1 0.8231

Confusion matrix (rows = true, cols = predicted, order disagree/agree/neutral):

```
[[ 58  10  15]
 [  7 167  24]
 [  6  24 178]]
```

For reference, epoch 6 of the same run (checkpoint-2568, macro-F1 0.8066):

| Class    | Precision | Recall | F1     | Support |
|----------|-----------|--------|--------|---------|
| disagree | 0.7750    | 0.7470 | 0.7607 | 83      |
| agree    | 0.7753    | 0.8889 | 0.8282 | 198     |
| neutral  | 0.8901    | 0.7788 | 0.8308 | 208     |

**r6 — XLM-R, En+bn+hi mix** — pending, run not yet completed. See below.

### Key finding

r4 → r5 is a controlled ablation: same model (MuRIL-base), same eval rows,
same seed, same soft-label objective. The only change is the training data —
English only (1956 rows) versus English plus Gemini-translated Bengali and
Hindi copies of the same rows with the same labels (6846 rows total). Macro-F1
goes from 0.5912 to 0.8093, a +0.218 gain from translation augmentation alone.

That is the one claim on this branch that the artifacts fully support.

The stronger claim I wanted to make — that model architecture is second-order,
because a second multilingual model lands on the same score — is **not yet
supported**. See the next section.

### Correction: there was never a separate XLM-R mix run

I believed I had run r5 (MuRIL) and r6 (XLM-R) on the same mix and gotten
0.808 and 0.809. Checking the artifacts, that is not what happened:

- Every checkpoint in `results-r3/` from the 8-epoch mix run reports
  `model_type: bert`, `vocab_size: 197285`, `BertTokenizer` — that is MuRIL.
  XLM-R would report `xlm-roberta` / 250002 / `XLMRobertaTokenizer`. There is
  no XLM-R checkpoint anywhere in the repo.
- `train.py` was last modified 2026-07-16 21:07, *before* that run started
  (12:26 on 07-17), with `MODEL_ID = "google/muril-base-cased"`. The MODEL_ID
  line was never switched between the two "runs".
- `trainer_state.json` in checkpoint-3424 is one continuous 8-epoch history
  (steps 428…3424, no restart). Epoch 6 = 0.8066, epoch 7 = 0.8093.
- Re-running eval on checkpoint-2996 reproduces the "r6" per-class table
  exactly, to four decimals.

So "r5 = 0.808" and "r6 = 0.809" are epoch 6 and epoch 7 of a single MuRIL
run, not two models converging. `submission_xlmr_mix.tsv` is misnamed for the
same reason — it was written seven seconds after the final MuRIL checkpoint.

Root cause: every run wrote to the same `OUTPUT_DIR = "./results-r3"`, so each
run silently overwrote its predecessor and there was no per-run record of
which model produced which score. `OUTPUT_DIR` is now `./results-r6` and the
comment says to bump it whenever `MODEL_ID` changes.

r6 is being re-run for real with `MODEL_ID = "FacebookAI/xlm-roberta-base"`.
It currently OOMs on MPS at step 15 of 3424: XLM-R's 250002-token embedding
matrix needs a 732 MB gradient allocation that MuRIL's 197285-token one does
not, and this 24 GB machine is at its limit. Until that run finishes, treat
the cross-architecture claim as untested.

## translate.py

The task's test set is Bengali and Hindi. All of our training data
(`final.tsv`, 2445 rows) is English. `translate.py` closes that gap by
translating `final.tsv` through the Gemini API into `final_bn.tsv` and
`final_hi.tsv`, keeping `guid` and the three label columns unchanged so the
translated rows carry the original labels and `train.py` can concatenate all
three files into one training mix.

Details worth knowing:

- Model is `gemini-3.1-flash-lite` with thinking disabled — translation is
  mechanical and the lite model is far less rate-limited than the flagship.
- Batched at 10 sentences per request, with an enforced `responseSchema` and
  JSON validation on the way back.
- **Resumable.** Each batch is appended to the output file the moment it
  returns, and on rerun any `guid` already in the output is skipped. A
  rate-limited or crashed run just gets restarted.
- Retries with capped exponential backoff plus jitter on 429/5xx and network
  errors, up to 8 attempts; fails fast on non-retryable HTTP errors. If a
  batch keeps returning unparseable JSON it falls back to translating that
  batch one sentence at a time.
- API key comes from `GEMINI_API_KEY` or a `.env` file in the repo root.
  `.env` is gitignored. The generated `final_bn.tsv` / `final_hi.tsv` are
  gitignored too — regenerate them rather than committing them.

Both output files verified: 2445/2445 rows in `final_bn.tsv` contain Bengali
script, 2445/2445 in `final_hi.tsv` contain Devanagari.

## Known limitations

These are real and worth stating before anyone reads the 0.809 as a task
score:

- **All evaluation is on English rows.** `make_train_eval` deliberately keeps
  the eval split English-only so macro-F1 stays comparable across runs, and
  we have no Bengali or Hindi validation set at all. The reported numbers are
  a proxy for performance on a test set in languages we have never measured.
- **We do not have the official bn/hi test file.** `testset.tsv` in this repo
  is 250 rows and contains zero Bengali and zero Devanagari characters — it
  is an English placeholder. Any submission generated right now is generated
  against the wrong input.
- **Submission format is unconfirmed.** `train.py` writes `guid`, `sentence`,
  `predicted_label`. Whether the organizers want a single predicted label or
  three probability columns has not been checked with them.
- **Translation quality is unaudited.** Nobody who reads Bengali or Hindi has
  looked at `final_bn.tsv` / `final_hi.tsv`. The entire +0.218 gain rests on
  those translations, and stance detection is exactly the kind of task where
  a translator can flatten sarcasm or hedging into something the label no
  longer fits.
- **r2 and r3 rows in the table are partly unsourced** (see provenance notes).

## Reproducing

Environment — the venv here is Python 3.12 with torch (MPS build),
transformers, datasets, scikit-learn, pandas. Note `pyproject.toml` declares
`requires-python >=3.14` and empty `dependencies`, so it does not describe
this environment; install the packages directly.

```bash
python -m venv .venv
.venv/bin/pip install torch transformers datasets scikit-learn pandas
```

Translation (needs `GEMINI_API_KEY` in env or `.env`). There is no
`--lang both`; run it once per language:

```bash
.venv/bin/python translate.py --lang bn --dry-run   # check the batch plan first
.venv/bin/python translate.py --lang bn
.venv/bin/python translate.py --lang hi
```

Training — check `MODEL_ID` and `OUTPUT_DIR` at the top of `train.py` before
starting, and bump `OUTPUT_DIR` if you change `MODEL_ID`:

```bash
.venv/bin/python train.py --dry-run   # validates data/split/submission logic, no torch
.venv/bin/python train.py
```

The 8-epoch mix run takes several hours on an M-series Mac and writes
`submission.tsv` at the end.
