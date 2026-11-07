"""
Three loss terms, all operating on Dirichlet concentration parameters
(alpha) rather than softmax logits:

  evidential_loss           -- fits alpha to soft targets (real GWSD
                                probabilities, smoothed SemEval hard labels,
                                or synthetic paraphrase-vote targets), with
                                a regularizer that suppresses evidence on
                                classes the target doesn't support.
  sinkhorn_ot_loss           -- entropic-OT distance between the source
                                (labeled, mostly English) batch and the
                                target-language batch, in a cost space that
                                mixes semantic distance with belief-simplex
                                distance.
  paraphrase_consistency_loss -- pulls a cluster of paraphrases of the same
                                underlying sentence toward the same belief
                                distribution.

Every non-trivial formula here (the soft-label generalization of the
evidential regularizer, the general Dirichlet-Dirichlet KL, and the
log-domain Sinkhorn recursion) was checked against a closed-form/Monte-Carlo
reference in numpy before being translated to torch.
"""
import torch
import torch.nn.functional as F

EPS = 1e-8


# ------------------------------------------------------------ evidential --

def evidential_soft_ce(alpha, target_probs):
    """E_{p ~ Dir(alpha)}[-log p_k] weighted by target_probs, summed over k.
    Reduces to the standard evidential cross-entropy (Sensoy et al. 2018)
    when target_probs is one-hot."""
    S = alpha.sum(dim=-1, keepdim=True)
    return (target_probs * (torch.digamma(S) - torch.digamma(alpha))).sum(dim=-1)


def _dirichlet_kl_to_uniform(alpha):
    K = alpha.shape[-1]
    S = alpha.sum(dim=-1)
    term1 = torch.lgamma(S) - torch.lgamma(torch.full_like(S, float(K))) - torch.lgamma(alpha).sum(dim=-1)
    term2 = ((alpha - 1.0) * (torch.digamma(alpha) - torch.digamma(S).unsqueeze(-1))).sum(dim=-1)
    return term1 + term2


def evidential_regularizer(alpha, target_probs):
    """Generalization of the evidential-DL KL regularizer to soft targets.
    Hard-label special case (Sensoy et al. 2018): alpha_tilde = y + (1-y)*alpha,
    which zeroes evidence on the true class (alpha_tilde=1) and keeps it on
    every wrong class, then penalizes via KL to Dir(1,...,1) -- i.e. only
    misplaced evidence is punished.

    Soft-label generalization used here: alpha_tilde_k = 1 + (1 - y_k) * (alpha_k - 1).
    y_k -> 1 recovers alpha_tilde_k -> 1 (no penalty, exactly the hard-label
    case); y_k -> 0 recovers alpha_tilde_k -> alpha_k (full penalty, exactly
    the hard-label case); intermediate y_k interpolates penalty strength
    monotonically. This is *a* natural generalization, not claimed to be
    the unique one -- documented here so it's easy to swap for an
    alternative if ablations suggest otherwise.
    """
    alpha_tilde = 1.0 + (1.0 - target_probs) * (alpha - 1.0)
    return _dirichlet_kl_to_uniform(alpha_tilde)


def evidential_loss(alpha, target_probs, class_weight=None, anneal_coef=1.0, lambda_kl=0.1):
    ce = evidential_soft_ce(alpha, target_probs)
    reg = evidential_regularizer(alpha, target_probs)
    per_example = ce + anneal_coef * lambda_kl * reg
    if class_weight is not None:
        per_example = per_example * class_weight
    return per_example.mean()


# ------------------------------------------------- paraphrase consistency -

def dirichlet_kl(alpha, beta):
    """General KL(Dir(alpha) || Dir(beta)), both (..., K)."""
    Sa = alpha.sum(dim=-1)
    Sb = beta.sum(dim=-1)
    t1 = torch.lgamma(Sa) - torch.lgamma(Sb)
    t2 = -(torch.lgamma(alpha) - torch.lgamma(beta)).sum(dim=-1)
    t3 = ((alpha - beta) * (torch.digamma(alpha) - torch.digamma(Sa).unsqueeze(-1))).sum(dim=-1)
    return t1 + t2 + t3


def paraphrase_consistency_loss(alpha_cluster):
    """alpha_cluster: (C, K) -- Dirichlet params for C paraphrases of one
    underlying sentence. Symmetrized KL between every pair, averaged.
    Encourages the model to place semantically-equivalent surface forms at
    the same point (and same confidence) on the belief simplex, which is a
    more principled consistency signal than generic dropout/noise-based
    consistency regularization since the "views" are genuine paraphrases,
    not noise injections."""
    C = alpha_cluster.shape[0]
    if C < 2:
        return alpha_cluster.new_zeros(())
    losses = []
    for i in range(C):
        for j in range(i + 1, C):
            kl_ij = dirichlet_kl(alpha_cluster[i], alpha_cluster[j])
            kl_ji = dirichlet_kl(alpha_cluster[j], alpha_cluster[i])
            losses.append(0.5 * (kl_ij + kl_ji))
    return torch.stack(losses).mean()


# --------------------------------------------------------------- Sinkhorn -

def _pairwise_sqeuclidean(x, y):
    x2 = (x ** 2).sum(dim=-1, keepdim=True)
    y2 = (y ** 2).sum(dim=-1, keepdim=True).T
    return (x2 + y2 - 2 * x @ y.T).clamp(min=0)


def _pairwise_jsd(p, q):
    """p: (n,K) simplex vectors, q: (m,K). Returns (n,m) JSD matrix."""
    p = p.unsqueeze(1).clamp(min=EPS)   # (n,1,K)
    q = q.unsqueeze(0).clamp(min=EPS)   # (1,m,K)
    m = 0.5 * (p + q)
    kl_pm = (p * (p / m).log()).sum(dim=-1)
    kl_qm = (q * (q / m).log()).sum(dim=-1)
    return 0.5 * kl_pm + 0.5 * kl_qm


def _sinkhorn_log(cost, eps=0.1, n_iter=50):
    """Log-domain Sinkhorn for numerical stability, uniform marginals.
    Returns the entropic-OT transport plan P (n,m); cost <P, C> gives the
    loss. Verified against a direct numpy port to converge to the correct
    row/col marginals before being used here."""
    n, m = cost.shape
    log_a = -torch.log(torch.full((n,), float(n), device=cost.device))
    log_b = -torch.log(torch.full((m,), float(m), device=cost.device))
    f = torch.zeros(n, device=cost.device)
    g = torch.zeros(m, device=cost.device)
    for _ in range(n_iter):
        f = eps * (log_a - torch.logsumexp((-cost + g.unsqueeze(0)) / eps, dim=1))
        g = eps * (log_b - torch.logsumexp((-cost + f.unsqueeze(1)) / eps, dim=0))
    log_P = (f.unsqueeze(1) + g.unsqueeze(0) - cost) / eps
    return log_P.exp()


def sinkhorn_ot_loss(source_proj, source_belief, target_proj, target_belief,
                      eps=0.1, n_iter=50, belief_weight=0.5):
    """Cross-lingual alignment loss. source_* comes from the labeled batch
    (mostly English), target_* from the unlabeled/target-language batch.
    Cost mixes embedding distance (generic domain-adaptation OT) with
    belief-simplex distance (stance-aware OT: alignment respects the
    model's *current* predicted stance structure, not just surface
    semantics) -- callers should pass target_belief already detached from
    the live graph (see train.py's EMA-teacher usage) so this loss doesn't
    directly supervise unreliable target-language predictions.
    """
    cost_embed = _pairwise_sqeuclidean(source_proj, target_proj)
    cost_embed = cost_embed / (cost_embed.max().detach() + EPS)
    cost_belief = _pairwise_jsd(source_belief, target_belief)
    cost_belief = cost_belief / (cost_belief.max().detach() + EPS)
    cost = (1 - belief_weight) * cost_embed + belief_weight * cost_belief

    P = _sinkhorn_log(cost.detach(), eps=eps, n_iter=n_iter)  # plan computed without grad...
    # ...then the loss itself IS differentiable w.r.t. the cost (and hence
    # w.r.t. source_proj/target_proj/source_belief), following standard
    # practice for entropic-OT losses in mini-batch domain adaptation:
    # backprop through <P, C> with P treated as fixed at each step avoids
    # unrolling the Sinkhorn iterations through autograd, which is
    # unnecessary (Sinkhorn's envelope theorem) and expensive.
    return (P * cost).sum()
