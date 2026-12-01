"""Logit-level results of a multiple-choice (or yes/no) answer: what the model believed before it wrote the letter.

Accuracy throws away how confident the model was and how far the gold option was from the top. For every question the
harnesses therefore also store, from the first decoding step (the distribution the first answer token was taken from):
  label_logprobs  log p(label) for every answer label (log-sum-exp over the label's token variants, e.g. "A" and " A")
  gold_logprob    log p(gold label)                       -> paired continuous metric (more power than 0/1 correctness)
  gold_prob       p(gold) renormalised over the labels    -> calibration (ECE), Brier score
  pred_label      argmax over labels, margin = top1 - top2 log-prob among labels, gold_rank (1 = top)
  first_entropy   entropy (nats) of the full next-token distribution
These fields feed scripts/stats_report.py --metric gold_logprob|gold_prob and scripts/analysis_report.py.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Sequence

import torch

_LETTERS = "ABCDEFGHIJ"


def candidate_ids(tokenizer, labels: Sequence[str]) -> Dict[str, List[int]]:
    """First-token ids of each label as the model could emit it at the start of its answer: "A" and " A" (and the label's own
    first token when the tokenizer splits it). Only the FIRST token of each variant is used, so multi-token labels ("Yes") are
    compared by their first token, which is what the model actually decides at step one."""
    out: Dict[str, List[int]] = {}
    for lab in labels:
        ids = set()
        for variant in (lab, " " + lab):
            toks = tokenizer.encode(variant, add_special_tokens=False)
            if toks:
                ids.add(int(toks[0]))
        out[lab] = sorted(ids)
    return out


def mc_labels(n_options: Optional[int]) -> Optional[List[str]]:
    if not n_options or n_options < 2:
        return None
    return list(_LETTERS[: min(int(n_options), len(_LETTERS))])


def labels_from_question(text: str) -> Optional[List[str]]:
    """Answer letters present in a prompt with options written as "A. ..." (one per line or "; "-separated)."""
    found = set(re.findall(r"(?:^|\n|;\s*|\s)([A-J])\.\s", text or ""))
    if len(found) < 2:
        return None
    last = max(_LETTERS.index(c) for c in found)
    return list(_LETTERS[: last + 1])


def first_token_report(logits: torch.Tensor, cands: Dict[str, List[int]], gold: Optional[str]) -> Dict[str, object]:
    """logits: [V] (any device / dtype). Returns the fields listed in the module docstring (floats / str / None)."""
    lp = torch.log_softmax(logits.detach().float(), dim=-1)
    label_lp = {}
    for lab, ids in cands.items():
        if ids:
            label_lp[lab] = float(torch.logsumexp(lp[torch.tensor(ids, device=lp.device)], dim=0))
    if not label_lp:
        return {}
    labels = list(label_lp)
    scores = torch.tensor([label_lp[l] for l in labels])
    restricted = torch.softmax(scores, dim=0)
    order = torch.argsort(scores, descending=True)
    pred = labels[int(order[0])]
    margin = float(scores[order[0]] - scores[order[1]]) if len(labels) > 1 else float("inf")
    entropy = float(-(lp.exp() * lp).sum())
    rep: Dict[str, object] = {"label_logprobs": {l: round(v, 5) for l, v in label_lp.items()}, "pred_label": pred,
                              "margin": round(margin, 5), "first_entropy": round(entropy, 5)}
    if gold is not None and gold in label_lp:
        gi = labels.index(gold)
        rep["gold_logprob"] = round(label_lp[gold], 5)
        rep["gold_prob"] = round(float(restricted[gi]), 6)
        rep["gold_rank"] = int((scores > scores[gi]).sum()) + 1
        rep["label_correct"] = int(pred == gold)
    return rep


def gold_prob_from_row(row: dict) -> Optional[float]:
    v = row.get("gold_prob")
    return float(v) if isinstance(v, (int, float)) and not math.isnan(float(v)) else None
