"""
Shared constants and hyperparameters for the BSOT (Belief-Simplex Optimal
Transport) pipeline. Everything else in this repo imports from here so
label order and paths never drift between scripts.
"""
import os
from dataclasses import dataclass, field

# canonical label order -- fixed everywhere a 3-vector is used. matches the
# exact casing AISoMe expects in submissions ("Favour", British spelling).
LABELS = ["Favour", "Against", "None"]
LABEL2IDX = {l: i for i, l in enumerate(LABELS)}
IDX2LABEL = {i: l for i, l in enumerate(LABELS)}
N_CLASSES = len(LABELS)

TARGET_CLAIM = "Climate change or global warming is a serious concern"

RAW_DIR = "data/raw"
PROC_DIR = "data/processed"
TEST_DIR = "data/test"
CKPT_DIR = "checkpoints"
for d in (PROC_DIR, TEST_DIR, CKPT_DIR):
    os.makedirs(d, exist_ok=True)

GWSD_URL = "https://raw.githubusercontent.com/yiweiluo/GWStance/master/GWSD.tsv"
GWSD_URL_FALLBACK = "https://github.com/yiweiluo/GWStance/raw/refs/heads/master/GWSD.tsv"
GWSD_PATH = os.path.join(RAW_DIR, "GWSD.tsv")

SEMEVAL_URL = "https://alt.qcri.org/semeval2016/task6/data/uploads/semeval2016-task6-trainingdata.txt"
SEMEVAL_PATH = os.path.join(RAW_DIR, "semeval2016-task6-trainingdata.txt")
SEMEVAL_TARGET_STRING = "Climate Change is a Real Concern"

# Default paths to the shared-task Hindi and Bengali test sets
HINDI_TEST_PATH = os.path.join(TEST_DIR, "Hindi_500_test data.xlsx")
BENGALI_TEST_PATH = os.path.join(TEST_DIR, "Bangla_500_test data.xlsx")

ENCODER_NAME = "google/muril-base-cased"
MAX_SEQ_LEN = 96
PROJECTION_DIM = 128

LLM_BACKEND = "gemini"
LLM_MODEL = "gemini-3.5-flash-lite"
PARAPHRASES_PER_SENTENCE = 5
VOTES_PER_PARAPHRASE = 3
AUGMENT_TARGET_COUNT = {  # per class, per source, after augmentation
    "Favour": 500,
    "Against": 500,
    "None": 500,
}


@dataclass
class TrainConfig:
    batch_size: int = 32
    target_batch_size: int = 32  # unlabeled/target-language batch for OT term
    lr: float = 2e-5
    head_lr: float = 1e-3
    epochs: int = 12
    warmup_ratio: float = 0.06
    weight_decay: float = 0.01
    grad_clip: float = 1.0

    # loss weights
    lambda_kl: float = 0.10           # evidential KL regularizer (annealed)
    lambda_ot: float = 0.50           # sinkhorn cross-lingual alignment
    lambda_consistency: float = 0.30  # paraphrase-cluster consistency
    kl_anneal_epochs: int = 10

    # sinkhorn
    ot_epsilon: float = 0.1
    ot_iters: int = 50
    ot_belief_weight: float = 0.5  # mix between embedding cost and belief JSD cost
    ot_momentum: float = 0.99      # momentum-encoder style stop-gradient for target belief

    # ablation switches -- flip these off to reproduce a plain baseline for
    # the working-notes ablation table
    use_evidential: bool = True
    use_ot_alignment: bool = True
    use_paraphrase_consistency: bool = True
    use_class_weighting: bool = True
    use_amp: bool = True           # bfloat16 mixed precision for lower GPU power/heat

    seed: int = 13
    device: str = "cuda"
    fields: dict = field(default_factory=dict)
