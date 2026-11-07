# Evidential Optimization for Cross-Lingual Climate Stance Detection

**AISoMe 2026 · FIRE 2026 · ISI Kolkata**  
**Swathi B · Varghese K James · Aadit P**

This repository contains our implementation for the AISoMe 2026 climate-stance task: classify Hindi and Bengali YouTube comments as **Favour**, **Against**, or **None** toward the claim that climate change and global warming are a serious concern.

The experiment in the accompanying paper is deliberately narrower than the task itself. We build and evaluate an **English-source baseline** using GWSD and SemEval-2016 data, then run inference on the supplied Hindi and Bengali comments. The model is built around MuRIL and predicts Dirichlet evidence rather than only a softmax distribution. That gives the system a way to represent both its stance belief and its uncertainty.

[Read the research paper](Evidential%20Optimization%20for%20Cross-Lingual%20Climate%20Stance%20Detection%20for%20AISoMe%202026%20Shared%20Task.pdf) · [AISoMe 2026 task](https://aisome2026.my.canva.site/) · [Swathi’s project notes](SWATHI-README.md)

![Dirichlet belief simplex](figures/fig2_dirichlet_simplex.png)

## The problem we worked on

Stance is not the same as sentiment. A comment can be negative in tone without opposing the target claim, or positive in tone without supporting it. The label depends on the relationship between the comment and a specific proposition.

The shared task asks for this distinction in Hindi and Bengali social-media text. At the time of the study, we did not have a labelled Hindi/Bengali corpus for this exact claim. We therefore started with English data whose target proposition matched the task, and treated the result as a source-language baseline rather than as a completed cross-lingual evaluation.

## Method at a glance

```text
GWSD + SemEval-2016 (English)
              │
              ▼
     Label harmonization
   hard labels + soft targets
              │
              ▼
   Exploratory data analysis
              │
              ▼
    Gemini paraphrase generation
              │
              ▼
   SBERT similarity + NLI filtering
              │
              ▼
       MuRIL encoder
              │
      ┌───────┼───────────────────┐
      ▼       ▼                   ▼
 Dirichlet  Paraphrase       Sinkhorn OT
 evidence   consistency      alignment
      └───────┴───────────────────┘
              │
              ▼
     Favour / Against / None
       + uncertainty estimate
```

The three training components have different roles:

- **Evidential objective:** fits the model to soft stance targets and regularizes evidence assigned to unsupported classes.
- **Paraphrase consistency:** uses a symmetric KL divergence between Dirichlet predictions for a seed sentence and its paraphrases.
- **Optimal transport:** provides an optional source-to-target alignment path. It is implemented in the code, but it was **not active in the reported English-only experiment**; see [Cross-lingual scope](#cross-lingual-scope-and-what-was-actually-run).

## Data and analysis

We combine two English resources that address the same climate-change proposition:

| Source | Examples | Favour | Against | None |
|---|---:|---:|---:|---:|
| Global Warming Stance Dataset (GWSD) | 2,050 | 777 | 400 | 873 |
| SemEval-2016 Task 6, climate-change target | 395 | 212 | 15 | 168 |
| **Combined** | **2,445** | **989** | **415** | **1,041** |

The initial corpus is split into **2,079 training examples** and **366 validation examples**. The split is stratified by stance label.

The two sources do not have the same class distribution. GWSD is comparatively balanced, while the SemEval climate-change subset has very few Against examples. Pooling them reduces, but does not remove, the imbalance.

The EDA also surfaced two details that shaped the objective:

- GWSD provides annotator probability distributions derived from multiple votes. Disagreement varies by stance class (one-way ANOVA: *F* = 71.67, *p* < .0001), with the highest mean disagreement for Against. SemEval provides a majority label rather than an equivalent human soft-label distribution, so its labels are smoothed and marked as non-genuine soft targets in the data pipeline.
- The unigram Jensen–Shannon divergence between the GWSD news text and SemEval social-media text is 0.311. There is already a register shift inside English, before language transfer is considered.

The analysis also found that the None label is not perfectly clean: a small portion of GWSD examples contain off-topic or engagement-style markers. This matters when interpreting errors because genuine neutrality and irrelevant comments are grouped under the same class.

## Model and objectives

### MuRIL encoder

The main encoder is [`google/muril-base-cased`](https://huggingface.co/google/muril-base-cased). MuRIL was selected because its pretraining includes Indian languages and transliterated text, which is relevant to Hindi/Bengali comments that may mix native scripts, Romanized words, and English. In this experiment, however, the model is fine-tuned on English source data.

The encoder output is mean-pooled over non-padding tokens. Two heads are attached to the pooled representation:

1. An **evidence head** produces non-negative evidence with Softplus. Adding one gives the Dirichlet concentration vector \(\alpha\), with each concentration at least one.
2. A **projection head** maps the representation to a normalized 128-dimensional vector for the optional OT cost.

The mean of the Dirichlet distribution is used for the three-class belief:

\[
\mathbb{E}[p_k] = \frac{\alpha_k}{\sum_j \alpha_j}
\]

The implementation also reports vacuity, \(K / \sum_j \alpha_j\), as an uncertainty measure. Higher vacuity indicates that the model has accumulated less total evidence.

### Evidential loss

The evidential objective combines expected soft cross-entropy under the predicted Dirichlet distribution with a KL regularizer against a uniform Dirichlet prior. The regularizer is generalized to soft targets: evidence is penalized in proportion to how little support the target distribution gives a class. Its weight is annealed during training.

This lets the loss use GWSD's annotator distributions directly instead of collapsing every example to a hard label. SemEval examples use a smoothed target because the underlying annotator distribution is unavailable.

### Paraphrase consistency

For each seed and its generated variants, the model predicts a Dirichlet distribution for every sentence. The consistency term minimizes the average pairwise **symmetrized Dirichlet KL divergence** within the cluster. It therefore asks paraphrases to preserve both the predicted stance and the model's evidence level.

### Optimal-transport alignment

The OT implementation constructs a cost from two terms: distance between projected representations and Jensen–Shannon divergence between the corresponding stance beliefs. A log-domain Sinkhorn routine estimates the transport plan. An EMA teacher supplies the target-side predictions so that the target belief used in the cost is detached from the live training graph.

This is an implemented extension point, not a result demonstrated by the paper's main experiment. The current `train.py` entry point passes no target-language pool to `train()`, so the training function disables OT for that run.

## Results reported in the paper

| Evaluation | Macro-F1 | Notes |
|---|---:|---|
| English validation | **0.6817** | Best checkpoint, epoch 11 |
| Separate English final evaluation | **0.7806** | 300 examples; independently sampled hold-out set |

Final evaluation per-class F1:

| Class | F1 |
|---|---:|
| Favour | 0.7174 |
| Against | 0.8020 |
| None | 0.8224 |
| **Macro** | **0.7806** |

The paper reports an ECE of **0.2115**, using `1 - vacuity` as the confidence proxy. The reliability analysis is notably threshold-like: predictions below roughly 0.6 confidence were incorrect in that evaluation, while the higher-confidence region was substantially more reliable. This is useful as a diagnostic, but it should not be described as uniformly well-calibrated confidence.

**Evaluation boundary:** the 0.7806 result is from an English hold-out set. It is not a Hindi or Bengali Macro-F1 score. The repository's `evaluate.py` evaluates the 366-row English validation split; the separate 300-row final-evaluation data are not included here, so that paper result cannot be regenerated from the supplied files alone.

## Cross-lingual scope and what was actually run

The repository includes Hindi and Bengali test spreadsheets, each containing 500 comments, and `predict.py` can generate their submissions using the English-trained MuRIL checkpoint. It also prints unsupervised diagnostics:

- mean Dirichlet vacuity;
- predicted class distribution; and
- Proxy A-distance between English validation embeddings and target-language test embeddings, using a linear domain classifier.

These diagnostics describe model behaviour and representation shift. They are **not substitutes for labelled target-language evaluation** and do not establish target-language accuracy.

The OT loss, EMA teacher, target-language dataset class, and target-side diagnostics are present in the implementation. The reported training run does not exercise OT because no target pool is passed to the training function. The accurate description of the experiment is therefore: **English-source fine-tuning followed by zero-shot Hindi/Bengali inference**, with an OT alignment mechanism available for a subsequent run.

## Repository layout

```text
.
├── config.py
├── dataset.py
├── model.py
├── losses.py
├── train.py
├── evaluate.py
├── predict.py
├── visualize.py
├── data/
│   ├── processed/
│   │   ├── train.parquet
│   │   ├── train_augmented.parquet
│   │   └── val.parquet
│   └── test/
│       ├── Hindi_500_test data.xlsx
│       └── Bangla_500_test data.xlsx
├── figures/
│   ├── fig1_dataset_splits_stacked.png
│   ├── fig2_dirichlet_simplex.png
│   ├── fig3_loss_and_embeddings.png
│   └── fig4_augmentation_and_entropy.png
├── scripts/
│   ├── data_pipeline.py
│   ├── eda.py
│   └── llm_augmentation.py
├── submission_hindi.csv
├── submission_bengali.csv
├── requirements.txt
├── pyproject.toml
└── uv.lock
```

The raw GWSD and SemEval source files are not included under `data/raw/`; the processed Parquet files are included. Model checkpoints are written to `checkpoints/`, which is excluded by `.gitignore` and is not included in this archive.

## Run it

### 1. Environment

Python **3.11 or newer** is required.

Using `uv`:

```bash
uv sync
```

Or using `pip`:

```bash
pip install -r requirements.txt
```

The first run downloads the MuRIL tokenizer and encoder weights from Hugging Face.

### 2. Train on the English processed data

The pre-generated files are already present at:

- `data/processed/train.parquet`
- `data/processed/train_augmented.parquet`
- `data/processed/val.parquet`

Run:

```bash
uv run python train.py
```

The best validation checkpoint is saved to `checkpoints/best_model.pt`. With the current entry point, OT is disabled automatically because no target-language text pool is passed. To make that choice explicit:

```bash
uv run python train.py --no-ot
```

Available ablation switches:

```bash
uv run python train.py --no-consistency
uv run python train.py --no-evidential
uv run python train.py --no-ot
uv run python train.py --no-augmentation
uv run python train.py --no-class-weighting
uv run python train.py --no-amp
```

### 3. Evaluate the English validation split

```powershell
uv run python evaluate.py --val-input "data/processed/val.parquet" --checkpoint "checkpoints/best_model.pt"
```

This reports Macro-F1, per-class F1, a confusion matrix, and ECE on the validation split. It does not recreate the separate 300-example final evaluation reported in the paper.

### 4. Run Hindi and Bengali inference

```powershell
uv run python predict.py --hindi-input "data/test/Hindi_500_test data.xlsx" --bengali-input "data/test/Bangla_500_test data.xlsx" --hindi-output "submission_hindi.csv" --bengali-output "submission_bengali.csv" --text-col "COMMENT" --id-col "ID" --checkpoint "checkpoints/best_model.pt"
```

The outputs use the columns `id` and `model1_label`, with labels `Favour`, `Against`, and `None`. The input spreadsheets are expected to contain `COMMENT` and `ID` columns; change `--text-col` or `--id-col` when using different column names.

### 5. Generate the repository figures

```bash
uv run python visualize.py
```

This script requires a trained checkpoint, the processed Parquet files, and both test spreadsheets. It generates the **four** figures listed below in `figures/`:

| File | Contents |
|---|---|
| `figures/fig1_dataset_splits_stacked.png` | Original, augmented, validation, and target-test class counts |
| `figures/fig2_dirichlet_simplex.png` | Dirichlet belief-simplex outputs |
| `figures/fig3_loss_and_embeddings.png` | Evidential-loss geometry, paraphrase predictions, and embedding projections |
| `figures/fig4_augmentation_and_entropy.png` | Augmentation-filter scores and GWSD annotator disagreement |

### 6. Optional: rebuild data and run EDA

To download the raw GWSD and SemEval sources and rebuild the processed training and validation files:

```bash
uv run python scripts/data_pipeline.py
```

To regenerate the EDA outputs:

```bash
uv run python scripts/eda.py
```

### 7. Optional: rerun Gemini augmentation

Set the API key first. In PowerShell:

```powershell
$env:GEMINI_API_KEY = "your_api_key"
```

In bash:

```bash
export GEMINI_API_KEY="your_api_key"
```

Then run:

```powershell
uv run python scripts/llm_augmentation.py --input "data/processed/train.parquet" --text-column text --label-column hard_label --raw-response-dir "raw_gemini" --output "data/processed/train_augmented.parquet"
```

The augmenter uses `gemini-3.5-flash-lite` to request five stance-preserving English paraphrases per seed by default, together with candidate soft-label distributions. The default filters keep SBERT cosine similarity between 0.70 and 0.97 and require DeBERTa NLI entailment of at least 0.90. Accepted candidates are ranked with `0.45 × similarity + 0.35 × entailment + 0.20 × Gemini confidence`. The optional `--max-soft-label-jsd` flag adds a divergence limit against the seed's human soft-label distribution; it is not enabled by default.

**Reproduction note:** `scripts/llm_augmentation.py` writes a table containing both the original rows and synthetic rows. `load_processed_splits()` currently concatenates that table with `train.parquet` without first filtering `is_synthetic`, so rerunning augmentation to the default output path can duplicate the original training examples. Before using a newly generated file for training, filter the augmentation table to `is_synthetic == True` in `dataset.py`, or change the augmentation export to contain synthetic rows only. The visualisation code expects the combined augmentation file and filters its synthetic rows itself.

There is also a count discrepancy to resolve before treating the paper's augmentation total as an exact reproduction figure: the paper reports 2,643 generated examples, while comments in `visualize.py` refer to 564 accepted paraphrases. The files and experiment log should be reconciled before either number is reused as a definitive count.

## Implementation notes and limitations

- The paper's final training configuration does not preserve every hyperparameter in its experiment log. The defaults currently visible in `config.py` are the code's settings, but should not be presented as a complete historical record of every run unless they are checked against the original run configuration.
- The final 300-example English evaluation set and trained checkpoint are not included in this repository archive.
- Hindi and Bengali predictions are available, but target-language ground-truth labels are not supplied for calculating test Macro-F1.
- The `None` class can contain both genuinely neutral and off-topic comments. A three-class label scheme cannot fully separate those cases.
- OT alignment is an available implementation path, not an active component of the reported baseline result.

## References

- Luo, Y., Card, D., and Jurafsky, D. (2020). *Detecting Stance in Media on Global Warming*. Findings of EMNLP 2020. [GWSD project](https://github.com/yiweiluo/GWStance).
- Mohammad, S. et al. (2016). *SemEval-2016 Task 6: Detecting Stance in Tweets*. [SemEval-2016 Task 6](https://alt.qcri.org/semeval2016/task6/).
- Khanuja, S. et al. (2021). *MuRIL: Multilingual Representations for Indian Languages*. [Model card](https://huggingface.co/google/muril-base-cased).
- Sensoy, M., Kaplan, L., and Kandemir, M. (2018). *Evidential Deep Learning to Quantify Classification Uncertainty*. NeurIPS.
- Courty, N. et al. (2017). *Optimal Transport for Domain Adaptation*. IEEE TPAMI.

## Paper

**Swathi B, Varghese K James, and Aadit P.** *Evidential Optimization for Cross-Lingual Climate Stance Detection for AISoMe 2026 Shared Task.*

The PDF is included in this repository: `Evidential Optimization for Cross-Lingual Climate Stance Detection for AISoMe 2026 Shared Task.pdf`.
