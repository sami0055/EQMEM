"""Conformal risk control for the deferral threshold, and the confidence of a pass.

A deferral rule answers with the perception expert unless a score s(x) in [0, 1] exceeds a threshold lambda, in which case
the memory expert answers. Let H_i(lambda) = h_i * 1[s_i > lambda] with h_i in [0, B] the harm of deferring question i
(1 if the perception expert is right and the memory expert is wrong). H_i is non-increasing and right-continuous in lambda
and vanishes when the reader never defers. With n calibration questions exchangeable with the test question and

    lambda_hat = inf { lambda : n / (n + 1) * mean_i H_i(lambda) + B / (n + 1) <= alpha },

the test question satisfies E[H(lambda_hat)] <= alpha for any score, any memory and any model (Angelopoulos et al.,
"Conformal Risk Control", ICLR 2024; Theorem 1 of the paper).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch

NUM_CONFIDENCE_FEATURES = 4


# ------------------------------------------------------------------------------------------ confidence of a pass
@torch.no_grad()
def answer_distribution(first_logits: torch.Tensor, label_ids: Optional[Dict[str, List[int]]] = None, topk: int = 64) -> torch.Tensor:
    """The distribution the first answer token is drawn from, restricted to what can be an answer.

    first_logits: [V]. With `label_ids` ({label: token ids}, eqmem.bench.logits.candidate_ids) the result is the renormalised
    distribution over the answer labels (multiple choice / yes-no); otherwise the renormalised top-`topk` next-token
    distribution (open-ended questions)."""
    lp = torch.log_softmax(first_logits.detach().float(), dim=-1)
    if label_ids:
        per = [torch.logsumexp(lp[torch.tensor(ids, device=lp.device)], dim=0) for ids in label_ids.values() if ids]
        if len(per) >= 2:
            return torch.softmax(torch.stack(per), dim=0)
    k = min(int(topk), lp.numel())
    return torch.softmax(torch.topk(lp, k).values, dim=0)


@torch.no_grad()
def confidence_features(first_logits: torch.Tensor, label_ids: Optional[Dict[str, List[int]]] = None, topk: int = 64) -> torch.Tensor:
    """[4] float32: top probability, top-1 minus top-2 probability, entropy normalised to [0, 1], 1 if answer labels were used."""
    p = answer_distribution(first_logits, label_ids, topk)
    s = torch.sort(p, descending=True).values
    ent = float(-(p * torch.log(p.clamp_min(1e-12))).sum()) / max(math.log(p.numel()), 1e-12)
    used_labels = 1.0 if (label_ids and sum(1 for v in label_ids.values() if v) >= 2) else 0.0
    return torch.tensor([float(s[0]), float(s[0] - s[1]) if s.numel() > 1 else float(s[0]), ent, used_labels], dtype=torch.float32)


def confidence_score(conf: torch.Tensor) -> torch.Tensor:
    """Training-free deferral score: 1 - top probability of the perception pass. conf: [..., 4] -> [...] in [0, 1]."""
    return (1.0 - conf[..., 0]).clamp(0.0, 1.0)


# ------------------------------------------------------------------------------------------ harm, gain, threshold
def harm_gain_correct(correct_w: torch.Tensor, correct_m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """0/1 correctness of the two experts -> (harm, gain) of deferring, both in {0, 1}:
    harm = perception right and memory wrong; gain = perception wrong and memory right."""
    cw, cm = correct_w.float(), correct_m.float()
    return cw * (1.0 - cm), (1.0 - cw) * cm


def crc_threshold(scores: Sequence[float], harms: Sequence[float], alpha: float, bound: float = 1.0) -> float:
    """lambda_hat = inf { lambda : n/(n+1) * mean_i harm_i 1[score_i > lambda] + bound/(n+1) <= alpha }.

    The rule is: defer iff score > lambda. Returns -inf when deferring always is already safe, and +inf when even never
    deferring cannot be certified (n < bound / alpha - 1); never deferring has zero harm, so the guarantee holds trivially."""
    s = torch.as_tensor(scores, dtype=torch.float64).reshape(-1)
    h = torch.as_tensor(harms, dtype=torch.float64).reshape(-1)
    assert s.numel() == h.numel() and s.numel() > 0, "scores and harms must be non-empty and aligned"
    assert float(h.min()) >= 0.0 and float(h.max()) <= bound + 1e-9, "harms must lie in [0, bound]"
    n = s.numel()
    if bound / (n + 1) > alpha:
        return float("inf")
    order = torch.argsort(s, descending=True)
    s_sorted, h_sorted = s[order], h[order]
    csum = torch.cat([torch.zeros(1, dtype=torch.float64), torch.cumsum(h_sorted, dim=0)])     # csum[k] = harm of the k largest scores
    # candidate thresholds, from the most permissive: -inf (defer all), then every distinct score value ascending
    if (n / (n + 1)) * float(csum[n]) / n + bound / (n + 1) <= alpha:
        return float("-inf")
    for v in torch.unique(s).tolist():                                    # ascending
        k = int((s_sorted > v).sum())                                     # questions deferred at lambda = v
        if (n / (n + 1)) * float(csum[k]) / n + bound / (n + 1) <= alpha:
            return float(v)
    return float("inf")


def defer_mask(scores: torch.Tensor, lam: float) -> torch.Tensor:
    return torch.as_tensor(scores) > lam


def crc_report(scores: Sequence[float], harms: Sequence[float], gains: Sequence[float], lam: float) -> Dict[str, float]:
    s = torch.as_tensor(scores, dtype=torch.float64); h = torch.as_tensor(harms, dtype=torch.float64); g = torch.as_tensor(gains, dtype=torch.float64)
    d = (s > lam).double()
    return {"n": int(s.numel()), "lambda": float(lam), "deferral_rate": float(d.mean()), "harm": float((h * d).mean()),
            "gain": float((g * d).mean()), "net": float(((g - h) * d).mean())}
