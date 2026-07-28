# Branch `aadit` — what I did and what the numbers actually are

Summary of the work on this branch for the AISoMe FIRE 2026 stance task
(climate change: disagree / agree / neutral). Written for my teammate and for
future me. Every number here is either reproduced from a checkpoint in this
repo or attributed to the commit/notebook it came from; anything I could not
verify is marked as such.

**Read the eval-leak section first.** An earlier version of this file reported
macro-F1 0.8093 as the headline result and "+0.218 from translation
augmentation" as its one fully-supported claim. Both were artifacts. The
corrected figures are below.

**Current best: r6 — XLM-R on the En+bn+hi mix, leak-free, macro-F1 0.7270.**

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
  The task scores macro-F1. Those don't move together.
- **No test inference, no submission file.** Neither notebook ever ran on
  `testset.tsv` or wrote a submission. There was no artifact to submit.
- **English-only encoders on a bn/hi task.** r1 used ModernBERT-base, r2 used
  DeBERTa-v3-large. Neither model has Bengali or Hindi in its vocabulary, and
  the task's test set is Bengali and Hindi.

`train.py` replaces both notebooks and fixes each of these (the fixes are
commented inline with `FIX vs notebooks:`).

## The eval leak

This is the important section. Every mix-trained number this branch produced
before 2026-07-28 was inflated by a train/eval contamination bug.

**What it was.** `translate.py` produces `final_bn.tsv` and `final_hi.tsv` by
translating `final.tsv` row by row, preserving `guid` and the label columns.
`make_train_eval` held out an eval split from the English rows and then put
*all* translated rows into training — including the Bengali and Hindi
translations of the eval sentences, carrying the same `guid` and the same
label. So for every held-out eval sentence, two paraphrases of it sat in the
training set with the correct answer attached.

**Why it was severe.** Multilingual encoders are trained specifically to map a
sentence and its translation to nearly the same representation. That is the
entire point of XLM-R, MuRIL and LaBSE. So this is close to putting the eval
set in training verbatim. A frozen LaBSE + SVC-RBF probe scored **0.9967**
macro-F1 with the leak present and **0.6706** with it removed — the leak alone
accounted for 0.33 macro-F1 on that setup.

**Scale.** 978 translated rows — the bn and hi copies of all 489 eval rows —
were leaking into a 6846-row training set (14.3% of training data was a
translated copy of the eval set).

**Which runs are affected.** Any run trained on the En+bn+hi mix before the
fix: the original r5 (0.8093) and the `submission_xlmr_mix.tsv` it produced.
English-only runs (r1, r2, r3, r4) are unaffected — there are no translated
rows in those training sets, so there was nothing to leak.

**The fix.** `make_train_eval` now excludes by `guid` across all languages, so
a row held out for eval is absent from training in English, Bengali and Hindi
alike. It prints the drop count and asserts the intersection is empty:

```
[split] dropped 978 translated rows sharing a guid with the eval set (leak fix)
[split] train rows: 5868 | eval rows: 489
```

## Results

| Run | Model | Params | Data | Epochs | Selected on | Accuracy | Macro-F1 |
|-----|-------|--------|------|--------|-------------|----------|----------|
| r1 | ModernBERT-base | ~150M | English | 5 | loss | 0.7219 | 0.7011 |
| r2 | DeBERTa-v3-large | ~400M | English | 5 | loss | 0.771 * | not recorded |
| r3 | XLM-RoBERTa-base | ~270M | English | 5 | macro-F1 | 0.726 † | **0.708** † |
| r4 | MuRIL-base | ~240M | English | 5 | macro-F1 | 0.6237 | 0.5912 |
| r4-rerun | MuRIL-base | ~240M | English | 8 | macro-F1 | 0.6401 | 0.6031 |
| ~~r5~~ | ~~MuRIL-base~~ | ~~~240M~~ | ~~En+bn+hi~~ | ~~8~~ | ~~macro-F1~~ | ~~0.8241~~ | ~~0.8093~~ |
| r5-fixed | MuRIL-base | ~240M | En+bn+hi | 8 | macro-F1 | 0.6728 | 0.6431 |
| **r6** | **XLM-RoBERTa-base** | ~270M | En+bn+hi | 8 | macro-F1 | **0.7485** | **0.7270** |

**r5 is struck through because it is invalid** — it is the leaked number. It
should not appear in any writeup.

### Clean ranking

Every row below is leak-free and evaluated on the same 489 English held-out
rows (80/20 stratified split of `final.tsv`, seed 42):

| Rank | Run | Model | Data | Macro-F1 |
|------|-----|-------|------|----------|
| 1 | **r6** | XLM-R-base | En+bn+hi | **0.7270** |
| 2 | r3 † | XLM-R-base | English | 0.708 |
| 3 | SVM | frozen LaBSE + SVC-RBF | En+bn+hi | 0.6706 |
| 4 | r5-fixed | MuRIL-base | En+bn+hi | 0.6431 |
| 5 | r4-rerun | MuRIL-base | English | 0.6031 |

**r6 is the best result on the branch**, and it is fully reproducible from
`results-r6-xlmr/checkpoint-2202` in this repo. It supersedes r3, which held
the top spot only because no mix-trained run had yet completed without a leak.

This is also the first genuine XLM-R run on the mix. The earlier "r6" in this
file was MuRIL mislabelled — every checkpoint reported `model_type: bert`,
`vocab_size: 197285`. The new run verifies as `model_type: xlm-roberta`,
`vocab_size: 250002`.

Provenance, since it varies by row:

- **r1** — from the notebook's own stored output:
  `{'test_accuracy': 0.721881, 'test_f1': 0.701092}` on 489 rows.
- **r2 \*** — the notebook stored no metrics cell. Its error-analysis frame
  has 112 wrong rows out of 489, which gives accuracy 0.771. Macro-F1 was
  never recorded and cannot be recovered from the saved outputs.
- **r3 †** — the checkpoints were overwritten by later runs (all runs wrote to
  the same `./results-r3` dir). The 0.708 macro-F1 comes from commit
  `ef270f6`'s message; the 0.726 accuracy has no surviving source. It is also
  a **5-epoch** run, so it is not directly comparable to the 8-epoch runs
  around it. **This row is unreproducible**, and because it is the only
  XLM-R English-only data point it is the missing cell in an otherwise
  complete 2x2 — re-running it is the highest-value work left on this branch.
- **r4** — reproduced from `results-r3/checkpoint-615/trainer_state.json`.
  Note it had *not* converged: F1 by epoch was 0.199 / 0.199 / 0.383 / 0.543 /
  0.591, still climbing steeply when training stopped.
- **r4-rerun** — `results-r4-rerun/`, this repo. Best epoch 7 of 8.
- **r5-fixed** — `results-r5-fixed/`, this repo. Best epoch 8 of 8.
- **r6** — `results-r6-xlmr/`, this repo. Best epoch 6 of 8. Verified XLM-R by
  config (`model_type: xlm-roberta`, `vocab_size: 250002`). Earlier attempts
  crashed before completing; see the MPS section for why and what fixed it.

r3–r6 all evaluate on the same 489 English held-out rows (80/20 stratified
split of `final.tsv`, seed 42), so those are directly comparable. r1/r2 used
489-row eval sets too, but from an unstratified split.

### Per-class breakdown

**r6 — XLM-R, En+bn+hi mix, leak-free, epoch 6 of 8** (best run on the branch)

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|-----|---------|
| disagree | 0.7206 | 0.5904 | 0.6490 | 83 |
| agree | 0.7161 | 0.8535 | 0.7788 | 198 |
| neutral | 0.8000 | 0.7115 | 0.7532 | 208 |

accuracy 0.7485, macro avg F1 0.7270

```
[[ 49  17  17]
 [  9 169  20]
 [ 10  50 148]]
```

**r5-fixed — MuRIL, En+bn+hi mix, leak-free, epoch 8 of 8**

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|-----|---------|
| disagree | 0.5970 | 0.4819 | 0.5333 | 83 |
| agree | 0.6697 | 0.7475 | 0.7064 | 198 |
| neutral | 0.7015 | 0.6779 | 0.6895 | 208 |

accuracy 0.6728, macro avg F1 0.6431

```
[[ 40  19  24]
 [ 14 148  36]
 [ 13  54 141]]
```

**r4-rerun — MuRIL, English-only, epoch 7 of 8**

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|-----|---------|
| disagree | 0.5738 | 0.4217 | 0.4861 | 83 |
| agree | 0.6667 | 0.5758 | 0.6179 | 198 |
| neutral | 0.6381 | 0.7885 | 0.7054 | 208 |

accuracy 0.6401, macro avg F1 0.6031

```
[[ 35  24  24]
 [ 15 114  69]
 [ 11  33 164]]
```

Epoch-by-epoch macro-F1, all three clean fine-tuned runs:

| Epoch | r4-rerun (MuRIL, En) | r5-fixed (MuRIL, mix) | r6 (XLM-R, mix) |
|-------|----------------------|-----------------------|-----------------|
| 1 | 0.1989 | 0.1989 | 0.6683 |
| 2 | 0.3468 | 0.5471 | 0.6975 |
| 3 | 0.3885 | 0.6150 | 0.7010 |
| 4 | 0.4918 | 0.6333 | 0.7095 |
| 5 | 0.5343 | 0.6253 | 0.7237 |
| 6 | 0.5866 | 0.6249 | **0.7270** |
| 7 | **0.6031** | 0.6389 | 0.7136 |
| 8 | 0.5781 | **0.6431** | 0.7072 |

Training-budget notes, which matter for whether any of these are under-trained:

- **r6 peaked at epoch 6 and declined over 7 and 8** (0.7270 → 0.7136 →
  0.7072). It is not under-trained; running it longer is unlikely to help.
- **r4-rerun peaked at epoch 7** and declined at 8, so 8 epochs is about the
  right budget for English-only MuRIL.
- **r5-fixed was still improving at epoch 8** and is the one run that may have
  headroom left.

The epoch-1 column is worth noting on its own. Both MuRIL runs spend the first
epoch — and r4-rerun the first three — collapsed onto the majority class
(macro-F1 0.1989 is what predicting a single label scores here). XLM-R never
enters that basin at all; it starts at 0.6683, already above every MuRIL run's
final score.

### Key finding 1 — model choice matters more than the augmentation

**This inverts the original framing on this branch**, which treated the
multilingual training mix as the main contribution and architecture as
second-order. The data says the opposite.

The clean, epoch-matched comparison is in the mix setting — r5-fixed vs r6,
same data, same 8 epochs, same seed, same eval rows, both leak-free:

| Model | Data | Macro-F1 |
|-------|------|----------|
| MuRIL-base | En+bn+hi | 0.6431 |
| XLM-R-base | En+bn+hi | **0.7270** |

**+0.084 from swapping the encoder** — more than double what translation
augmentation buys on MuRIL (+0.040), and an order of magnitude more than the
frozen-encoder estimate of the translation effect (+0.005).

The English setting points the same way (XLM-R r3 at 0.708 vs MuRIL r4-rerun
at 0.6031, +0.105), but that leg is **not** a clean comparison: r3 is a
5-epoch run whose number survives only in a commit message. The +0.084 in the
mix setting stands on its own and does not depend on r3.

The original hypothesis — that a second multilingual model would land on the
same score, making architecture second-order — is now contradicted rather than
merely untested. MuRIL is pretrained on Indian languages and was the intuitive
choice for a Bengali/Hindi task; XLM-R beats it by a wide margin anyway.

### Key finding 2 — translation augmentation is consistently positive but modest

Three estimates of the same effect, none of them large:

| Setting | English-only | + bn/hi mix | Delta | Quality |
|---------|-------------|-------------|-------|---------|
| MuRIL fine-tuned | 0.6031 | 0.6431 | **+0.040** | epoch-matched, leak-free |
| XLM-R fine-tuned | 0.708 † | 0.7270 | **+0.019** | not matched, r3 unreproducible |
| Frozen LaBSE + SVC | 0.6655 | 0.6706 | **+0.005** | fully controlled |

The direction is consistent across two architectures and one frozen probe,
which is worth something. The magnitude is small everywhere, and the better
controlled the comparison, the smaller it gets.

Two caveats on that table:

- **The XLM-R row is corroboration, not measurement.** r3 was 5 epochs against
  r6's 8, and it is unreproducible. Treat +0.019 as indicative only. Re-running
  r3 at 8 epochs would turn this row into a real measurement.
- **The two fine-tuned rows are matched on epochs, not optimizer steps.** The
  mix has 3× the rows, so at 8 epochs it gets 2936 steps against 984 — three
  times the gradient updates. Some unknown fraction of both +0.040 and +0.019
  is training budget rather than translation, so **both are upper bounds.** A
  step-matched run has not been done.

The earlier claim of **+0.218 was wrong twice over.** It compared a leaked
0.8093 against an r4 baseline stopped at 5 epochs while still climbing steeply.
Removing the leak costs 0.166; giving the baseline a fair epoch budget costs
another 0.012. What survives is +0.040.

**Where the MuRIL gain comes from.** Almost entirely `agree` recall, which goes
0.5758 → 0.7475. English-only misclassifies 69 of 198 `agree` rows as
`neutral`; the mix cuts that to 36. Part of this is rebalancing rather than
pure improvement — `neutral` recall moves the other way, 0.7885 → 0.6779, as
the model stops over-predicting `neutral`.

### Key finding 3 — `disagree` is the persistent weak class, and r6 is the first run to move it

`disagree` is the minority class (83 of 489 eval rows, 17%) and the one the
task most cares about. Recall on it across every clean run:

| Run | disagree precision | disagree recall | disagree F1 |
|-----|-------------------|-----------------|-------------|
| r4-rerun (MuRIL, En) | 0.5738 | 0.4217 | 0.4861 |
| r5-fixed (MuRIL, mix) | 0.5970 | 0.4819 | 0.5333 |
| **r6 (XLM-R, mix)** | **0.7206** | **0.5904** | **0.6490** |

Both MuRIL runs miss well over half of it. r6 is the first run to move recall
meaningfully — 0.4819 → 0.5904 — and it does so while *also* raising precision
to 0.7206, so it is not simply trading precision for recall. It nevertheless
remains the weakest of the three classes in every run, and r6 still misses 34
of 83 `disagree` rows. This is where the remaining headroom is.

Note that the leaked r5 appeared to score 0.6988 recall here. That was the
class the leak flattered most, which makes sense: with only 415 English
`disagree` rows, memorising translated copies of the eval minority is the
cheapest way to appear competent on it.

### Supporting evidence — the frozen-encoder probe

This is the only fully-controlled measurement of the translation effect,
because the classifier is fit to convergence by grid search rather than
trained for a fixed number of steps, so the step-count confound does not
apply:

| Frozen LaBSE + SVC-RBF | Train rows | Accuracy | Macro-F1 |
|------------------------|-----------|----------|----------|
| English only | 1956 | 0.7014 | 0.6655 |
| En+bn+hi, leak-free | 5868 | 0.7055 | **0.6706** |
| En+bn+hi, with leak | 6846 | — | 0.9967 |

**+0.0051 from translation** — the only fully-controlled translation
comparison on this branch, and roughly an eighth of the fine-tuned +0.040.
All three estimates are positive; none is large. Reproduce with
`embed_svm.py --train-lang en` and
`embed_svm.py --train-lang all --drop-eval-translations`.

Note also that the frozen probe at 0.6706 outscores *both* fine-tuned MuRIL
runs. A LaBSE encoder with no fine-tuning at all and an RBF SVM on top beats
MuRIL fine-tuned on the same mix (0.6431). That is a further argument that the
encoder, not the training data, was the binding constraint.

## The MPS out-of-memory failures

Both the original r6 attempt and the first r5-fixed attempt died with

```
RuntimeError: MPS backend out of memory
(MPS allocated: 4.5 GiB, other allocations: 25.48 GiB, max allowed: 30.19 GiB)
```

**The earlier explanation in this file was wrong.** It attributed the crash to
XLM-R's 250002-token embedding matrix being too large for a 24 GB machine
alongside a 732 MB gradient allocation. That is not what was happening, and
the giveaway was that MuRIL — with a *smaller* vocabulary, and having already
completed an 8-epoch run on more data — started failing identically.

**Actual cause: the MPS caching allocator ratchets on tensor-shape churn.**
Instrumenting the run separates the two numbers cleanly:

| Step | in-use | driver-allocated | gap |
|------|--------|-----------------|-----|
| 1 | 2.76 GiB | 6.13 GiB | 3.37 GiB |
| 15 | 2.76 GiB | 22.51 GiB | 19.75 GiB |
| 35 | 2.76 GiB | 27.04 GiB | 24.28 GiB |
| 55 | 2.76 GiB | 30.08 GiB | 27.32 GiB → dies |

In-use memory is **flat at 2.76 GiB** throughout. The model was never close to
filling the machine. What grows is the gap: Metal buffers the caching
allocator has taken from the driver and never returns. The training mix has 70
distinct token lengths, and `DataCollatorWithPadding` pads each batch to its
own longest sequence, so nearly every batch is a new tensor shape. The
allocator pools freed blocks by shape, unique shapes are never reusable, and
the pool climbs until it hits the watermark — 1.7 × the 17.76 GiB recommended
max = 30.19 GiB — at step 56, deterministically.

This is why the crash was byte-identical across attempts and why freeing 9 GB
of system RAM changed nothing. It was never memory pressure. XLM-R died
earlier (step 15) only because its larger embedding needs a 732 MB block
rather than MuRIL's 578 MB, so it hits the same ceiling sooner.

**Fix — one argument:**

```python
DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)
```

Rounding sequence lengths up to a multiple of 8 collapses 70 lengths into ~11
bucket shapes. Driver allocation then plateaus at ~10.7 GiB and stays flat
(verified to step 450), leaving ~19 GiB of headroom. This is a memory fix, not
a modelling change: the attention mask already makes padding a no-op for the
loss, so scores stay comparable.

`padding="max_length"` also fixes it but pads everything to 128 when the median
sequence is 26 tokens, costing ~3–4× the compute for no benefit.

**Confirmed by the r6 run.** With `pad_to_multiple_of=8`, XLM-R — the model
the old explanation blamed — trained all 8 epochs to completion and produced
the best result on the branch. Its previous attempts died at step 15. Nothing
about the vocabulary changed; only the padding did.

## translate.py

The task's test set is Bengali and Hindi. All of our training data
(`final.tsv`, 2445 rows) is English. `translate.py` closes that gap by
translating `final.tsv` through the Gemini API into `final_bn.tsv` and
`final_hi.tsv`, keeping `guid` and the three label columns unchanged.

- Model is `gemini-3.1-flash-lite` with thinking disabled — translation is
  mechanical and the lite model is far less rate-limited than the flagship.
- Batched at 10 sentences per request, with an enforced `responseSchema` and
  JSON validation on the way back.
- **Resumable.** Each batch is appended the moment it returns, and on rerun any
  `guid` already in the output is skipped.
- Retries with capped exponential backoff plus jitter on 429/5xx and network
  errors, up to 8 attempts; falls back to one sentence at a time if a batch
  keeps returning unparseable JSON.
- API key from `GEMINI_API_KEY` or a `.env` file. `.env` is gitignored, and so
  are the generated TSVs — regenerate rather than commit them.

Both output files verified: 2445/2445 rows in `final_bn.tsv` contain Bengali
script, 2445/2445 in `final_hi.tsv` contain Devanagari.

## Known limitations

- **All submissions are against the wrong input.**
  `submission_r6_xlmr.tsv`, `submission_r5_fixed.tsv` and
  `submission_r4_rerun.tsv` were all generated from `testset.tsv`, which is
  250 rows containing **zero Bengali and zero Devanagari characters** — an
  English placeholder. We do not have the official bn/hi test file. **None of
  these is a real submission**, including r6's.
- **All evaluation is on English rows.** `make_train_eval` keeps the eval split
  English-only so macro-F1 stays comparable across runs. We have no Bengali or
  Hindi validation set at all, so every number here is a proxy for performance
  in languages we have never measured.
- **The 2x2 has a hole in it.** There is no leak-free XLM-R English-only run at
  8 epochs, so the "translation helps XLM-R too" claim (+0.019) rests on r3's
  unreproducible 5-epoch number. The architecture claim (+0.084) does not
  depend on it and is solid.
- **Neither fine-tuned translation delta is step-controlled.** See key finding
  2; both are upper bounds.
- **`disagree` is still the weak class** even in r6 — 34 of 83 rows missed.
- **Translation quality is unaudited.** Nobody who reads Bengali or Hindi has
  looked at the generated files. Stance detection is exactly the kind of task
  where a translator can flatten sarcasm or hedging into something the label no
  longer fits.
- **Submission format is unconfirmed** with the organizers — we emit `guid`,
  `sentence`, `predicted_label`.
- **`submission_xlmr_mix.tsv` is misnamed and invalid.** It was produced by the
  leaked MuRIL run, not by XLM-R. Delete it rather than submit it.

## Reproducing

Environment — the venv here is Python 3.12 with torch 2.12.1 (MPS build),
transformers 5.12.1, datasets, scikit-learn, pandas. Note `pyproject.toml`
declares `requires-python >=3.14` and empty `dependencies`, so it does not
describe this environment; install the packages directly.

```bash
python -m venv .venv
.venv/bin/pip install torch transformers datasets scikit-learn pandas
```

Translation (needs `GEMINI_API_KEY`). There is no `--lang both`:

```bash
.venv/bin/python translate.py --lang bn --dry-run   # check the batch plan first
.venv/bin/python translate.py --lang bn
.venv/bin/python translate.py --lang hi
```

Training — every run parameter is a CLI flag, so a queue of runs needs no file
edits. **Always pass a distinct `--output-dir` and `--submission-path`**;
hand-editing the constants and sharing `./results-r3` is exactly how the r5/r6
mixup happened.

```bash
.venv/bin/python train.py --dry-run   # validates data/split/submission, no torch

# r4-rerun — English-only baseline
.venv/bin/python train.py --model-id google/muril-base-cased \
  --train-files final.tsv --output-dir ./results-r4-rerun --epochs 8 \
  --submission-path submission_r4_rerun.tsv

# r5-fixed — En+bn+hi mix
.venv/bin/python train.py --model-id google/muril-base-cased \
  --train-files final.tsv final_bn.tsv final_hi.tsv \
  --output-dir ./results-r5-fixed --epochs 8 \
  --submission-path submission_r5_fixed.tsv

# r6 — XLM-R on the mix; best run on the branch (macro-F1 0.7270)
.venv/bin/python train.py --model-id FacebookAI/xlm-roberta-base \
  --train-files final.tsv final_bn.tsv final_hi.tsv \
  --output-dir ./results-r6-xlmr --epochs 8 \
  --submission-path submission_r6_xlmr.tsv
```

The 8-epoch mix run takes roughly an hour on an M-series Mac; English-only is
about 20 minutes. Frozen-encoder baselines (`embed_svm.py`) take under two
minutes once the LaBSE embeddings are cached.

## What to do next, in priority order

1. **Re-run r3** (XLM-R, English-only, 8 epochs, leak-free). This is now the
   only missing cell in the model x data 2x2, and it is cheap — about 20
   minutes. It converts the +0.019 XLM-R translation delta from an indicative
   figure into a real measurement, and replaces an unreproducible number that
   is currently load-bearing in the writeup.

   ```bash
   .venv/bin/python train.py --model-id FacebookAI/xlm-roberta-base \
     --train-files final.tsv --output-dir ./results-r3-rerun --epochs 8 \
     --submission-path submission_r3_rerun.tsv
   ```

2. **Get the real bn/hi test set.** Nothing we submit counts until then, and
   every reported number is a proxy measured in a language the test set is not
   written in.
3. **Step-matched ablation** to separate translation from training budget.
4. **Push on `disagree`** — class weighting, thresholding, or targeted data.
   It is the weakest class in every run and the minority class the task cares
   about.
5. **Get the translations spot-checked** by someone who reads the languages.
6. Optional: a larger XLM-R (`xlm-roberta-large`) is the obvious next lever
   given that architecture turned out to dominate, though it will need the
   memory behaviour re-checked.
