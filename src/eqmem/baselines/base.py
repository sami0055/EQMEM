"""The memory-policy interface: a policy looks at one prefilled sequence and decides which tokens the language model sees.

    select(embeds [L, D], position_ids [3, L], input_ids [L], rotary) -> Selection

* `embeds` are the language-model input embeddings (projector tokens in place), `position_ids` the 3-D M-RoPE positions
  from get_rope_index, `rotary(embeds[None], position_ids[:, None]) -> (cos, sin)` gives the rotary tables when a policy
  needs them (EQ-Mem's layer-1 kernel).
* The returned `kept` indices are sorted; `embeds` may replace the kept rows (FluxMem writes cluster means into its anchors);
  `bias` is the per-kept-token additive attention bias for question / answer rows (None = no bias); `text_start` is the first
  kept position after the last visual token.
Hooks shared by every policy (set by the drivers): the per-sample key for count-matching, a per-key budget table, and a
jsonl path for per-prefill statistics.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import torch


@dataclass
class Selection:
    kept: torch.Tensor
    embeds: Optional[torch.Tensor] = None
    bias: Optional[torch.Tensor] = None
    text_start: Optional[int] = None
    stats: Dict[str, object] = field(default_factory=dict)


def keep_all(L: int, device=None) -> Selection:
    return Selection(kept=torch.arange(L, device=device), stats={"kept": int(L)})


class PolicyHooks:
    def _init_hooks(self) -> None:
        self.current_key: Optional[str] = None
        self.budget_by_key: Optional[Dict[str, int]] = None
        self.stats_path: Optional[str] = None
        self.budget_misses: int = 0
        self.last_stats: Dict[str, object] = {}
        self.last_selection: Optional[Selection] = None

    def _record(self, stats: Dict[str, object]) -> None:
        self.last_stats = stats
        path = getattr(self, "stats_path", None)
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "a") as f:
                f.write(json.dumps(stats) + "\n")


class MemoryPolicy(PolicyHooks):
    """Base class. Subclasses set vs / ve (vision start / end ids) and implement `select`."""

    vs: int
    ve: int

    def select(self, embeds: torch.Tensor, position_ids: torch.Tensor, input_ids: torch.Tensor,
               rotary: Optional[Callable] = None) -> Selection:
        raise NotImplementedError

    @staticmethod
    def text_start_of(kept: torch.Tensor, vis: torch.Tensor) -> int:
        last_vis = int(vis.max())
        after = (kept > last_vis).nonzero(as_tuple=True)[0]
        return int(after[0]) if after.numel() else int(kept.numel())
