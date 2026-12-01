"""EQ-Mem: an acuity-allocated memory read by risk-controlled deferral, on a frozen video-LLM.

Write (causal, question-free)
    Every temporal group that leaves the recent window is stored at LOW resolution in a `GroupStore`. Under a budget of
    B groups the store keeps an even cover of the past with a stride-doubling grid (`uni`), or the latest B groups (`fifo`).

Read (per question)
    perception expert  p_W: the last `window_frames` frames at HIGH resolution, one vision block.
    memory expert      p_M: `memory_groups` stored groups, evenly spread over the stored past, as a first vision block and
                       the same high-resolution window as a second block (two videos in one message).
    deferral           answer with p_W unless 1 - (its top answer probability) exceeds a threshold lambda; then run p_M.
                       lambda comes from conformal risk control (`eqmem.conformal.crc_threshold`), which bounds the rate at
                       which looking back turns a right answer into a wrong one by alpha.

The reader never prunes tokens inside a group and never mixes resolutions inside a block, so each block is positioned
exactly as the frozen model positions a video (`eqmem.stream.compose`). It has no trained parameter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import torch

from .conformal import confidence_features, confidence_score
from .hf.runner import GenerationResult, Runner
from .stream import ClipTokens, compose, uniform_groups, with_cues


# ------------------------------------------------------------------------------------------ configuration
@dataclass
class ReaderConfig:
    window_frames: int = 4               # frames of the present, read at high resolution by both experts
    window_res: str = "h"                # pixels per window frame: h = 401k (256 tokens per frame) | m = 602k | x = 1.6M
    memory_groups: int = 8               # k: stored temporal groups the memory expert reads (>= the store size: all of them)
    layout: str = "2b"                   # 2b: memory and window as two vision blocks | 1b: one block on one clock
    cues: bool = False                   # name the two blocks in text (eqmem.stream.MEMORY_CUE / WINDOW_CUE); 2b only
    store_groups: Optional[int] = None   # store budget B in groups (None: keep every group the protocol samples)
    store_policy: str = "uni"            # uni (stride-doubling time grid) | fifo
    alpha: float = 0.02                  # harm budget of looking back
    lam: float = float("inf")            # deferral threshold; +inf = never defer until calibrated (scripts/calibrate.py)
    max_new_tokens: int = 128

    def validate(self) -> "ReaderConfig":
        assert self.layout in ("1b", "2b"), self.layout
        assert self.window_res in ("h", "m", "x"), self.window_res
        assert self.store_policy in ("uni", "fifo"), self.store_policy
        assert self.window_frames >= 0 and self.memory_groups >= 0 and 0.0 < self.alpha < 1.0
        return self

    @classmethod
    def from_json(cls, path: str) -> "ReaderConfig":
        import json
        cfg = cls()
        for k, v in json.load(open(path)).items():
            if k.startswith("_"):
                continue
            if not hasattr(cfg, k):
                raise KeyError(f"unknown ReaderConfig field {k!r} in {path}")
            setattr(cfg, k, float(v) if k == "lam" else v)
        return cfg.validate()

    def to_dict(self) -> dict:
        from dataclasses import asdict
        return asdict(self)


# ------------------------------------------------------------------------------------------ write side
class GroupStore:
    """Low-resolution temporal groups of one stream, written in arrival order under an optional budget.

    write(tokens [H*W, D], time_first, time_last) appends a group and, when the store exceeds its budget, thins it.
    Nothing about a question is used. `clip()` returns what is stored as ClipTokens."""

    def __init__(self, H: int, W: int, budget_groups: Optional[int] = None, policy: str = "uni"):
        assert policy in ("uni", "fifo"), policy
        self.H, self.W = int(H), int(W)
        self.budget, self.policy = (int(budget_groups) if budget_groups else None), policy
        self.tokens: List[torch.Tensor] = []
        self.t_first: List[float] = []
        self.t_last: List[float] = []
        self.index: List[int] = []          # arrival index of every stored group
        self.seen = 0
        self.stride = 1
        self.evicted = 0

    def __len__(self) -> int:
        return len(self.tokens)

    def write(self, tokens: torch.Tensor, time_first: float, time_last: Optional[float] = None) -> None:
        if tokens.shape[0] != self.H * self.W:
            raise ValueError(f"a group has {tokens.shape[0]} tokens, the store expects {self.H}x{self.W}")
        i = self.seen
        self.seen += 1
        if self.budget is not None and self.policy == "uni" and i % self.stride != 0:
            self.evicted += 1                                    # off the current grid: never stored
            return
        self.tokens.append(tokens); self.t_first.append(float(time_first)); self.t_last.append(float(time_last if time_last is not None else time_first))
        self.index.append(i)
        if self.budget is not None:
            while len(self.tokens) > self.budget:
                self._evict()

    def _drop(self, j: int) -> None:
        for lst in (self.tokens, self.t_first, self.t_last, self.index):
            lst.pop(j)
        self.evicted += 1

    def _evict(self) -> None:
        if self.policy == "fifo":
            self._drop(0)
        else:                                                    # double the stride and leave the coarser grid
            self.stride *= 2
            for j in reversed(range(len(self.index))):
                if self.index[j] % self.stride != 0:
                    self._drop(j)

    def clip(self) -> ClipTokens:
        if not self.tokens:
            raise ValueError("the store is empty")
        feats = torch.cat(self.tokens)
        return ClipTokens(feats=feats, T=len(self.tokens), H=self.H, W=self.W, times=torch.tensor(self.t_first, dtype=torch.float64),
                          last_times=torch.tensor(self.t_last, dtype=torch.float64), name="memory")

    def before(self, t_cut: float) -> List[int]:
        """Stored groups that ended strictly before `t_cut` (what has left the window)."""
        return [j for j, t in enumerate(self.t_last) if t < float(t_cut) - 1e-6]


def fill_store(store: GroupStore, clip: ClipTokens, t_cut: Optional[float] = None) -> GroupStore:
    """Write the groups of an encoded low-resolution clip into `store` in time order (the causal replay the driver uses).
    Only groups that ended before `t_cut` are written: a group still inside the window has not left it yet."""
    last = clip.last_times if clip.last_times is not None else clip.times
    for g in range(clip.T):
        if t_cut is not None and float(last[g]) >= float(t_cut) - 1e-6:
            continue
        store.write(clip.group_tokens(g), float(clip.times[g]), float(last[g]))
    return store


def select_groups(candidates: Sequence[int], k: int) -> List[int]:
    """The `k` stored groups the memory expert reads: evenly spread over the candidates, in time order."""
    cand = list(candidates)
    if not cand or int(k) <= 0:
        return []
    return uniform_groups(cand, int(k))


# ------------------------------------------------------------------------------------------ reader
@dataclass
class ReaderResult:
    tokens: List[int]
    first_logits: Optional[torch.Tensor]
    deferred: bool
    score: float
    lam: float
    perception: GenerationResult
    memory: Optional[GenerationResult] = None
    n_prefilled: int = 0                  # tokens actually prefilled for this answer (the cost)
    conf: Optional[torch.Tensor] = None
    info: Dict[str, object] = field(default_factory=dict)


class EQReader:
    """The deferral reader on a frozen model."""

    def __init__(self, runner: Runner, cfg: ReaderConfig, cue_ids=None):
        """`cue_ids`: (memory cue ids, window cue ids) from eqmem.stream.cue_ids(tokenizer); required when cfg.cues."""
        self.runner, self.h, self.cfg = runner, runner.h, cfg.validate()
        self.cue_ids = cue_ids
        self.observer: Optional[Callable] = None   # observer(name, context) -> context manager around one pass (eqmem.trace)
        if cfg.cues and cue_ids is None:
            raise ValueError("ReaderConfig.cues needs cue_ids=eqmem.stream.cue_ids(tokenizer)")

    # ---- contexts
    def window_groups(self, window: ClipTokens) -> List[int]:
        n = max(1, int(self.cfg.window_frames) // int(self.h.temporal_patch_size)) if self.cfg.window_frames > 0 else 0
        return list(range(max(0, window.T - n), window.T)) if n > 0 else []

    def window_start(self, window: ClipTokens) -> float:
        g = self.window_groups(window)
        if not g:
            last = window.last_times if window.last_times is not None else window.times
            return float(last[-1]) + 1e-3
        return float(window.times[g[0]])

    def perception_context(self, prefix_ids, tail_ids, window: ClipTokens):
        return compose(self.h, prefix_ids, tail_ids, [[(window, self.window_groups(window))]])

    def memory_context(self, prefix_ids, tail_ids, window: ClipTokens, memory: Optional[ClipTokens], groups: Sequence[int]):
        mem = [(memory, list(groups))] if (memory is not None and len(groups) > 0) else []
        win = [(window, self.window_groups(window))] if self.window_groups(window) else []
        blocks = [mem + win] if self.cfg.layout == "1b" else [mem, win]
        between = None
        if self.cfg.cues and self.cfg.layout == "2b" and mem and win:
            prefix_ids, between = with_cues(self.h, prefix_ids, *self.cue_ids)
        return compose(self.h, prefix_ids, tail_ids, blocks, between_ids=between)

    def _generate(self, ctx, name: str = "") -> GenerationResult:
        state = self.runner.state_from_context(ctx)
        if self.observer is None:
            return self.runner.generate_state(state, max_new_tokens=int(self.cfg.max_new_tokens))
        with self.observer(name, ctx):
            return self.runner.generate_state(state, max_new_tokens=int(self.cfg.max_new_tokens))

    # ---- experts
    @torch.no_grad()
    def perceive(self, prefix_ids, tail_ids, window: ClipTokens) -> GenerationResult:
        return self._generate(self.perception_context(prefix_ids, tail_ids, window), "perception")

    def recall(self, store: GroupStore, window: ClipTokens) -> List[int]:
        """Indices into the store of the groups the memory expert reads."""
        return select_groups(store.before(self.window_start(window)), self.cfg.memory_groups)

    @torch.no_grad()
    def remember(self, prefix_ids, tail_ids, window: ClipTokens, store: Optional[GroupStore], groups: Sequence[int]) -> GenerationResult:
        memory = store.clip() if (store is not None and len(store) > 0 and len(groups) > 0) else None
        return self._generate(self.memory_context(prefix_ids, tail_ids, window, memory, groups), "memory")

    # ---- the rule
    def score(self, out_w: GenerationResult, label_ids=None):
        """(deferral score in [0, 1], confidence features [4]) of a perception pass."""
        conf = confidence_features(out_w.first_logits, label_ids)
        return float(confidence_score(conf)), conf

    @torch.no_grad()
    def answer(self, prefix_ids, tail_ids, window: ClipTokens, store: Optional[GroupStore], label_ids=None,
               run_both: bool = False, force: Optional[str] = None) -> ReaderResult:
        """Perception pass -> score -> memory pass only if score > lambda. `run_both` also runs the memory expert when
        the rule does not defer (for logging; the returned answer still follows the rule). `force` in
        {"perception", "memory"} overrides the rule."""
        out_w = self.perceive(prefix_ids, tail_ids, window)
        s, conf = self.score(out_w, label_ids)
        deferred = (s > self.cfg.lam) if force is None else (force == "memory")
        out_m, groups = None, []
        if deferred or run_both:
            groups = self.recall(store, window) if store is not None and len(store) > 0 else []
            out_m = self.remember(prefix_ids, tail_ids, window, store, groups)
        ans = out_m if deferred else out_w
        cost = out_w.n_kept + (out_m.n_kept if (deferred and out_m is not None) else 0)
        return ReaderResult(tokens=ans.tokens, first_logits=ans.first_logits, deferred=bool(deferred), score=float(s), lam=float(self.cfg.lam),
                            perception=out_w, memory=out_m, n_prefilled=int(cost), conf=conf,
                            info={"groups": list(groups), "n_stored": 0 if store is None else len(store),
                                  "n_perception": out_w.n_kept, "n_memory": None if out_m is None else out_m.n_kept})
