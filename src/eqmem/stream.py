"""Token streams and context composition for the readers of v0.5.

A reader of v0.5 does not prune one long prefill; it COMPOSES a context from whole temporal groups taken from up to three
encodings of the same causal stream:

    U_lr   the stream at low resolution  (64 tokens per frame)   -> what the memory stores
    U_hr   the stream at high resolution (256 tokens per frame)  -> baselines (FluxMem, full prefix) and ablations
    R_hr   the last few frames at high resolution                -> the present

`ClipTokens` holds one encoding: the projector tokens group by group, the grid, and the time of every group on the stream
clock. `compose` lays chosen groups out as one or several <|vision_start|> ... <|vision_end|> blocks followed by the
question, with M-RoPE positions that follow the model's own rule (`get_rope_index`): inside a block a token of group g at
grid cell (r, c) gets (s + floor((t_g - t_first) * tokens_per_second), s + r, s + c) with s the running start index, text
tokens get equal ids on the three axes, and the next start index is the largest id so far plus one. A block of consecutive
groups at one resolution is therefore positioned exactly as the model positions a video (tests/test_stream.py checks this
against `get_rope_index`), and two blocks are positioned exactly as two videos in one message.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch


@dataclass
class ClipTokens:
    feats: torch.Tensor              # [T * H * W, D] projector tokens, group-major then row-major
    T: int                           # temporal groups
    H: int                           # token rows per group
    W: int                           # token columns per group
    times: torch.Tensor              # [T] float64: seconds of each group's first frame on the stream clock
    last_times: Optional[torch.Tensor] = None   # [T] float64: seconds of each group's last frame
    name: str = ""

    @property
    def per_group(self) -> int:
        return int(self.H) * int(self.W)

    def group_tokens(self, k: int) -> torch.Tensor:
        p = self.per_group
        return self.feats[int(k) * p: (int(k) + 1) * p]

    def group_means(self) -> torch.Tensor:
        """[T, D] float32 mean token of every group."""
        return self.feats.view(self.T, self.per_group, -1).float().mean(dim=1)

    def slice_groups(self, groups: Sequence[int]) -> "ClipTokens":
        g = torch.as_tensor(list(groups), dtype=torch.long)
        p = self.per_group
        idx = (g.unsqueeze(1) * p + torch.arange(p).unsqueeze(0)).reshape(-1).to(self.feats.device)
        return ClipTokens(feats=self.feats[idx], T=int(g.numel()), H=self.H, W=self.W, times=self.times[g],
                          last_times=None if self.last_times is None else self.last_times[g], name=self.name)


def clip_from_batch(feats: torch.Tensor, video_grid_thw, meta: dict, spatial_merge: int = 2, temporal_patch: int = 2,
                    name: str = "") -> ClipTokens:
    """feats: the video features of one clip ([N, D], as `QwenHandles.video_features` returns them); `video_grid_thw` the
    processor's [[t, h, w]] in patches; `meta` from `eqmem.video.load_video` (frame indices and the file's frame rate).
    Group k is made of frames indices[2k], indices[2k + 1]; its time is the time of its first frame in the file."""
    t, hh, ww = (int(x) for x in torch.as_tensor(video_grid_thw).reshape(-1, 3)[0].tolist())
    H, W = hh // spatial_merge, ww // spatial_merge
    if t * H * W != feats.shape[0]:
        raise ValueError(f"grid {t}x{H}x{W} does not match {feats.shape[0]} video tokens")
    idx = torch.as_tensor(meta["indices"], dtype=torch.float64)
    fps = float(meta["video_fps"])
    if idx.numel() < t * temporal_patch:                      # the processor pads an odd frame count by repeating the last frame
        idx = torch.cat([idx, idx[-1:].expand(t * temporal_patch - idx.numel())])
    first = idx[0::temporal_patch][:t] / fps
    last = idx[temporal_patch - 1::temporal_patch][:t] / fps
    return ClipTokens(feats=feats, T=t, H=H, W=W, times=first, last_times=last, name=name)


@dataclass
class Context:
    input_ids: torch.Tensor          # [L]
    embeds: torch.Tensor             # [L, D]
    position_ids: torch.Tensor       # [3, L]
    vis: torch.Tensor                # [N] indices of the visual tokens
    max_pos: int
    text_start: int                  # first position after the last visual block
    token_block: torch.Tensor        # [N] block index of every visual token
    token_part: torch.Tensor         # [N] index of the (clip, groups) part inside its block
    token_group: torch.Tensor        # [N] group index inside its clip
    token_time: torch.Tensor         # [N] float64 seconds on the stream clock
    info: Dict[str, object] = field(default_factory=dict)

    @property
    def n_visual(self) -> int:
        return int(self.vis.numel())


Part = Tuple[ClipTokens, Sequence[int]]


@torch.no_grad()
def compose(handles, prefix_ids: torch.Tensor, tail_ids: torch.Tensor, blocks: Sequence[Sequence[Part]],
            between_ids: Optional[torch.Tensor] = None) -> Context:
    """Build the language-model input for `blocks`, each a list of (clip, group indices) in the order they are to be read.

    prefix_ids: the token ids up to and including the first <|vision_start|>; tail_ids: from the last <|vision_end|> on
    (the question and the generation prompt); between_ids: the ids between two blocks (default <|vision_end|><|vision_start|>).
    Empty blocks are skipped; with no visual token at all the result is prefix + tail (a text-only prompt)."""
    dev = handles.device
    tps = float(handles.tokens_per_second)
    vid = int(handles.video_token_id)
    if between_ids is None:
        between_ids = torch.tensor([handles.vision_end_token_id, handles.vision_start_token_id], dtype=torch.long)
    blocks = [[(c, list(g)) for c, g in b if len(g) > 0] for b in blocks]
    blocks = [b for b in blocks if b]
    ids: List[torch.Tensor] = []
    embs: List[torch.Tensor] = []
    pos: List[torch.Tensor] = []
    tb: List[torch.Tensor] = []; tp: List[torch.Tensor] = []; tg: List[torch.Tensor] = []; tt: List[torch.Tensor] = []
    embed_tokens = handles.embed_tokens
    dtype = handles.dtype

    def add_text(t_ids: torch.Tensor, st: int) -> int:
        t_ids = t_ids.to(dev).long().reshape(-1)
        n = int(t_ids.numel())
        if n == 0:
            return st
        ids.append(t_ids)
        embs.append(embed_tokens(t_ids).to(dtype))
        p = torch.arange(st, st + n, device=dev, dtype=torch.long)
        pos.append(p.unsqueeze(0).expand(3, n))
        return st + n

    st = add_text(prefix_ids, 0)
    n_text_before_vis = sum(int(x.numel()) for x in ids)
    for bi, block in enumerate(blocks):
        if bi > 0:
            st = add_text(between_ids, st)
        t0 = min(float(c.times[int(g[0])]) for c, g in block)
        block_max = st - 1
        for pi, (clip, groups) in enumerate(block):
            g = torch.as_tensor(groups, dtype=torch.long)
            sub = clip.slice_groups(groups)
            n = int(sub.feats.shape[0])
            ids.append(torch.full((n,), vid, dtype=torch.long, device=dev))
            embs.append(sub.feats.to(dev, dtype))
            t_idx = torch.floor((sub.times - t0).clamp_min(0.0) * tps).long().to(dev)             # [G]
            pg = clip.per_group
            t_ids = st + t_idx.repeat_interleave(pg)
            h_ids = st + torch.arange(clip.H, device=dev).repeat_interleave(clip.W).repeat(sub.T)
            w_ids = st + torch.arange(clip.W, device=dev).repeat(clip.H).repeat(sub.T)
            p = torch.stack([t_ids, h_ids, w_ids])
            pos.append(p)
            block_max = max(block_max, int(p.max()))
            tb.append(torch.full((n,), bi, dtype=torch.long)); tp.append(torch.full((n,), pi, dtype=torch.long))
            tg.append(g.repeat_interleave(pg)); tt.append(sub.times.repeat_interleave(pg).cpu())
        st = block_max + 1
    n_before_tail = sum(int(x.numel()) for x in ids)
    add_text(tail_ids, st)
    input_ids = torch.cat(ids)
    embeds = torch.cat(embs)
    position_ids = torch.cat(pos, dim=1)
    vis = (input_ids == vid).nonzero(as_tuple=True)[0]
    cat = lambda xs, dt: torch.cat(xs) if xs else torch.empty(0, dtype=dt)      # noqa: E731
    return Context(input_ids=input_ids, embeds=embeds, position_ids=position_ids, vis=vis, max_pos=int(position_ids.max()),
                   text_start=n_before_tail if blocks else n_text_before_vis,
                   token_block=cat(tb, torch.long), token_part=cat(tp, torch.long), token_group=cat(tg, torch.long),
                   token_time=cat(tt, torch.float64), info={"n_blocks": len(blocks)})


def split_prompt_ids(input_ids: torch.Tensor, vision_start_id: int, vision_end_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """(prefix up to and including the first <|vision_start|>, tail from the last <|vision_end|> on) of a processor prompt."""
    ids = torch.as_tensor(input_ids).reshape(-1)
    s = (ids == vision_start_id).nonzero(as_tuple=True)[0]
    e = (ids == vision_end_id).nonzero(as_tuple=True)[0]
    if s.numel() == 0 or e.numel() == 0:
        raise ValueError("the prompt has no vision block")
    return ids[: int(s[0]) + 1].clone(), ids[int(e[-1]):].clone()


def uniform_groups(candidates: Sequence[int], k: int) -> List[int]:
    """k of the candidate groups, evenly spread (all of them when there are at most k)."""
    c = list(candidates)
    if k <= 0:
        return []
    if len(c) <= k:
        return c
    pos = torch.linspace(0, len(c) - 1, k).round().long().tolist()
    return [c[i] for i in sorted(set(pos))]


def groups_before(clip: ClipTokens, t_cut: float) -> List[int]:
    """Groups of `clip` that end strictly before `t_cut` seconds (the part of the stream that has left the window)."""
    last = clip.last_times if clip.last_times is not None else clip.times
    return [k for k in range(clip.T) if float(last[k]) < float(t_cut) - 1e-6]


# ------------------------------------------------------------------------------------------ text cues of the two blocks
MEMORY_CUE = "Earlier moments of this video, in order:\n"
WINDOW_CUE = "\nThe most recent moments of this video, up to now:\n"


def cue_ids(tokenizer, memory_cue: str = MEMORY_CUE, window_cue: str = WINDOW_CUE):
    """Token ids of the two cues that name the memory block and the window block in the prompt."""
    enc = lambda t: torch.tensor(tokenizer(t, add_special_tokens=False)["input_ids"], dtype=torch.long)
    return enc(memory_cue), enc(window_cue)


def with_cues(handles, prefix_ids: torch.Tensor, memory_cue_ids: torch.Tensor, window_cue_ids: torch.Tensor):
    """(prefix_ids, between_ids) for `compose` so that a two-block context reads

        ... <memory cue> <|vision_start|> memory <|vision_end|> <window cue> <|vision_start|> window <|vision_end|> question

    The memory cue goes right before the first <|vision_start|> (the last id of `prefix_ids`). Use only when both blocks
    are non-empty: with the window alone the unchanged prefix keeps the context identical to the perception expert's."""
    prefix_ids = prefix_ids.reshape(-1).long().cpu()
    assert int(prefix_ids[-1]) == int(handles.vision_start_token_id), "prefix_ids must end with <|vision_start|>"
    prefix = torch.cat([prefix_ids[:-1], memory_cue_ids.reshape(-1).long().cpu(), prefix_ids[-1:]])
    between = torch.cat([torch.tensor([int(handles.vision_end_token_id)]), window_cue_ids.reshape(-1).long().cpu(),
                         torch.tensor([int(handles.vision_start_token_id)])])
    return prefix, between

