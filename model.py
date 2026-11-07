"""
Backbone: MuRIL (google/muril-base-cased) -- not a generic multilingual
choice. It's pretrained specifically on 17 Indian languages plus their
Romanized/transliterated forms, which matters here because YouTube comments
in Hindi/Bengali routinely switch between native script and Romanized text
mid-sentence. XLM-R has seen far less of that transliterated distribution.

Two heads sit on top of the shared pooled representation:
  - evidence head: outputs Dirichlet concentration parameters (belief +
    uncertainty over the 3-way simplex), not a softmax point estimate.
  - projection head: a small MLP into a lower-dim space used only for the
    optimal-transport alignment cost -- kept separate from the 768-dim
    encoder space because Sinkhorn in high dimensions needs much larger
    batches to estimate distances reliably.
"""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from config import ENCODER_NAME, N_CLASSES, PROJECTION_DIM


def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-6)
    return summed / counts


class BSOTModel(nn.Module):
    def __init__(self, encoder_name=ENCODER_NAME, n_classes=N_CLASSES,
                 proj_dim=PROJECTION_DIM, dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_name)
        hidden = self.encoder.config.hidden_size

        self.evidence_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_classes),
        )
        self.projection_head = nn.Sequential(
            nn.Linear(hidden, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.n_classes = n_classes

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = mean_pool(out.last_hidden_state, attention_mask)

        evidence = F.softplus(self.evidence_head(pooled))  # >= 0
        alpha = evidence + 1.0  # Dirichlet concentration, alpha_k >= 1

        proj = self.projection_head(pooled)
        proj = F.normalize(proj, dim=-1)

        return {"alpha": alpha, "pooled": pooled, "proj": proj}

    @staticmethod
    def belief_mean(alpha):
        return alpha / alpha.sum(dim=-1, keepdim=True)

    @staticmethod
    def uncertainty(alpha):
        # vacuity measure from evidential DL: K / sum(alpha). high when the
        # model has accumulated little evidence for any class.
        k = alpha.shape[-1]
        return k / alpha.sum(dim=-1)


class EMATeacher:
    """
    An EMA ("teacher") copy of the model produces the target-language belief
    and projection used inside the OT cost matrix, rather than the live model.
    This is the same motivation as BYOL/MoCo's momentum encoder: without it,
    the OT loss is trying to align the source batch against a target
    representation that is changing under it every single step (the target
    language has no labels to anchor it), which is unstable.
    """
    def __init__(self, model: nn.Module, momentum: float):
        self.momentum = momentum
        self.teacher = copy.deepcopy(model)
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        for p_t, p_s in zip(self.teacher.parameters(), model.parameters()):
            p_t.mul_(self.momentum).add_(p_s.detach(), alpha=1 - self.momentum)

    @torch.no_grad()
    def forward(self, input_ids, attention_mask):
        return self.teacher(input_ids=input_ids, attention_mask=attention_mask)
