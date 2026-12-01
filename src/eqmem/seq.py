"""Token-sequence helpers shared by the policies, the drivers and the label extraction."""

from __future__ import annotations

from typing import Dict, List

import torch


def scan_visual_indices(ids: torch.Tensor, start_id: int, end_id: int) -> torch.Tensor:
    """Indices of the tokens strictly between matching <|vision_start|> / <|vision_end|> pairs of one sequence."""
    starts = (ids == start_id).nonzero(as_tuple=True)[0].tolist()
    ends = (ids == end_id).nonzero(as_tuple=True)[0].tolist()
    vis: List[int] = []
    for s, e in zip(starts, ends):
        if e - s > 1:
            vis.extend(range(s + 1, e))
    return torch.tensor(vis, dtype=torch.long, device=ids.device)


def group_seconds(groups: List[int], tokens_per_second: float) -> Dict[int, float]:
    """Temporal position id -> seconds since the first sampled frame.

    The temporal position ids are floor(k * second_per_grid * tokens_per_second) for group k (eqmem.hf.prefill enforces this
    rule in every transformers version), so (id - first) / tokens_per_second is real stream time to within
    1 / tokens_per_second = 0.5 s, also when a long clip is sub-sampled."""
    if not groups:
        return {}
    g0 = groups[0]
    return {g: (g - g0) / float(tokens_per_second) for g in groups}


def prefill_groups(position_ids: torch.Tensor, vis: torch.Tensor, tokens_per_second: float) -> Dict[str, object]:
    """position_ids: [3, L] (or [3, 1, L]); vis: [N]. Localised grid coordinates and the temporal groups of the visual tokens."""
    if position_ids.dim() == 3:
        position_ids = position_ids[:, 0]
    time_ids = position_ids[0, vis]
    h = position_ids[1, vis]; h = h - h.min()
    w = position_ids[2, vis]; w = w - w.min()
    groups = torch.unique(time_ids, sorted=True).tolist()
    return {"time_ids": time_ids, "h": h, "w": w, "H": int(h.max()) + 1, "W": int(w.max()) + 1,
            "groups": groups, "seconds": group_seconds(groups, tokens_per_second)}
