# Evidential Optimization for Cross-Lingual Climate Stance Detection
**Swathi B · Varghese K James · Aadit P**

*As part of the Aritifical Intellgence in Social Media Track in FIRE 2026, ISI Kolkata*  

This is our approach to for the [AISoMe](https://aisome2026.my.canva.site/) evaluation benchmark task for FIRE 2026, ISI, Kolkata. The task was to classify Hindi and Bengali YouTube comments as *Favour*, *Against*, or *None* toward the claim that climate change and global warming are a serious concern.

Our solution has
1. an optimal transport based technique (so no need to finetune in target language)
2. that uses an evidence based loss function (for better ambiguity predition)
3. and an LLM based data augmentation pipeline (paraphrasing and then filtering the good ones)

Through this, we only train our model in English and then use optimal transport for the Hindi/Bengali classification task. The model is built around MuRIL and predicts Dirichlet evidence rather than only a softmax distribution. This gives a better way to represent both its stance belief and its uncertainty.

[Read the paper](Evidential%20Optimization%20for%20Cross-Lingual%20Climate%20Stance%20Detection%20for%20AISoMe%202026%20Shared%20Task.pdf) · [AISoMe 2026 task](https://aisome2026.my.canva.site/) · [Project notes](SWATHI-README.md)

![Evidential Learning Results](figures/fig2_dirichlet_simplex.png)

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


## References

- Luo, Y., Card, D., and Jurafsky, D. (2020). *Detecting Stance in Media on Global Warming*. Findings of EMNLP 2020. [GWSD project](https://github.com/yiweiluo/GWStance).
- Mohammad, S. et al. (2016). *SemEval-2016 Task 6: Detecting Stance in Tweets*. [SemEval-2016 Task 6](https://alt.qcri.org/semeval2016/task6/).
- Khanuja, S. et al. (2021). *MuRIL: Multilingual Representations for Indian Languages*. [Model card](https://huggingface.co/google/muril-base-cased).
- Sensoy, M., Kaplan, L., and Kandemir, M. (2018). *Evidential Deep Learning to Quantify Classification Uncertainty*. NeurIPS.
- Courty, N. et al. (2017). *Optimal Transport for Domain Adaptation*. IEEE TPAMI.

## Paper

**Swathi B, Varghese K James, and Aadit P.** *Evidential Optimization for Cross-Lingual Climate Stance Detection for AISoMe 2026 Shared Task.*