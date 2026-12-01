"""Per-question traces: what each pass attended to and what it believed, saved for later statistics and figures.

A `PassRecorder` is attached to one prefill pass over a composed context (eqmem.stream.compose). It recomputes, in a
forward pre-hook of every decoder layer, the attention of the last `rows` prompt positions from the layer's own query and
key projections and rotary embedding, so it works with every attention implementation (sdpa, flash) and adds no second
pass. It records, for the prefill only (decoding steps are ignored):

    attn_seg_last   [layers, heads, segments]  float16   attention mass of the LAST prompt position on each segment
    attn_seg_mean   [layers, heads, segments]  float16   the same, averaged over the last `rows` prompt positions
    attn_tok_last   [layers, n_visual]         float16   head-mean attention of the last prompt position on every visual token
    hidden_last     [len(hidden_layers)+1, D]  float16   state of the last prompt position entering the chosen layers, and
                                                         leaving the last layer (before the final norm)

Segments are: one per (vision block, temporal group) in reading order, then `prompt` (all text before the question,
including block cues) and `question` (the text after the last vision block). `segments` in the trace names each one with
its block, group index and stream time, so a memory group can be placed on the clock of the video.

`Tracer` bundles the recorders of one question's passes with the answer distributions and writes one file per question:

    <dir>/<uid>.pt = {"meta": {...}, "passes": {"perception": {...}, "memory": {...}}}

`eqmem.trace.load(path)` reads it back.
"""

from __future__ import annotations

import math
import os
import re
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

DEFAULT_HIDDEN_LAYERS = (4, 8, 12, 16, 20, 24)
TOPK_LOGITS = 50


# ------------------------------------------------------------------------------------------ attention of one layer
def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x32 = x.float()
    var = x32.pow(2).mean(-1, keepdim=True)
    return (x32 * torch.rsqrt(var + eps) * weight.float()).to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_mrope(k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mrope_section) -> torch.Tensor:
    """k: [L, H, d]; cos / sin: [3, L, d] (temporal, height, width). Mirrors Qwen2.5-VL's multimodal rotary embedding."""
    sec = list(mrope_section) * 2
    cos_s = torch.cat([m[i % 3] for i, m in enumerate(cos.split(sec, dim=-1))], dim=-1).unsqueeze(1)
    sin_s = torch.cat([m[i % 3] for i, m in enumerate(sin.split(sec, dim=-1))], dim=-1).unsqueeze(1)
    return k * cos_s + _rotate_half(k) * sin_s


def segments_of(ctx) -> (torch.Tensor, List[dict]):
    """(segment index of every position [L], description of every segment) for a composed context."""
    L = int(ctx.input_ids.numel())
    vis = ctx.vis.cpu().long()
    block, group, time = ctx.token_block.cpu().long(), ctx.token_group.cpu().long(), ctx.token_time.cpu().double()
    seg = torch.full((L,), -1, dtype=torch.long)
    segs: List[dict] = []
    if vis.numel():
        key = block * 1_000_000 + group
        change = torch.ones(vis.numel(), dtype=torch.bool)
        change[1:] = key[1:] != key[:-1]
        sid = torch.cumsum(change.long(), 0) - 1
        seg[vis] = sid
        for i in torch.nonzero(change).flatten().tolist():
            segs.append({"kind": "visual", "block": int(block[i]), "group": int(group[i]), "time": float(time[i]), "n_tokens": 0})
        counts = torch.bincount(sid, minlength=len(segs))
        for i, c in enumerate(counts.tolist()):
            segs[i]["n_tokens"] = int(c)
    n_vis_seg = len(segs)
    text = seg < 0
    pos = torch.arange(L)
    seg[text & (pos < int(ctx.text_start))] = n_vis_seg
    seg[text & (pos >= int(ctx.text_start))] = n_vis_seg + 1
    segs.append({"kind": "prompt", "n_tokens": int((seg == n_vis_seg).sum())})
    segs.append({"kind": "question", "n_tokens": int((seg == n_vis_seg + 1).sum())})
    return seg, segs


class PassRecorder:
    """Context manager around ONE generation from a composed context; see the module docstring for what it records."""

    def __init__(self, handles, ctx, rows: int = 8, hidden_layers: Sequence[int] = DEFAULT_HIDDEN_LAYERS, token_maps: bool = True):
        self.h, self.ctx = handles, ctx
        self.L = int(ctx.input_ids.numel())
        self.seg, self.segments = segments_of(ctx)
        n_question = self.segments[-1]["n_tokens"]
        self.rows = torch.arange(self.L - max(1, min(int(rows), max(n_question, 1))), self.L)
        self.hidden_layers = [l for l in hidden_layers if 0 <= l < handles.num_layers]
        self.token_maps = bool(token_maps)
        self._hooks = []
        self._seg_last: Dict[int, torch.Tensor] = {}
        self._seg_mean: Dict[int, torch.Tensor] = {}
        self._tok: Dict[int, torch.Tensor] = {}
        self._hid: Dict[int, torch.Tensor] = {}
        self._final: Optional[torch.Tensor] = None

    def __enter__(self):
        for li, layer in enumerate(self.h.layers):
            self._hooks.append(layer.register_forward_pre_hook(self._make_hook(li, layer), with_kwargs=True))
        self._hooks.append(self.h.layers[-1].register_forward_hook(self._final_hook))
        return self

    def __exit__(self, *exc):
        for hd in self._hooks:
            hd.remove()
        self._hooks = []
        return False

    def _final_hook(self, module, args, output):
        out = output[0] if isinstance(output, (tuple, list)) else output
        if self._final is None and out.shape[1] == self.L:
            self._final = out[0, -1].detach().to(torch.float16).cpu()

    def _make_hook(self, li: int, layer):
        attn = layer.self_attn
        H, Hkv, d = self.h.num_heads, self.h.num_kv_heads, self.h.head_dim
        eps, sec = self.h.rms_norm_eps, self.h.mrope_section

        def hook(module, args, kwargs):
            hidden = args[0] if args else kwargs["hidden_states"]
            if hidden.shape[1] != self.L or li in self._seg_last:        # a decoding step, or already recorded
                return
            cos, sin = kwargs["position_embeddings"]
            dev = layer.input_layernorm.weight.device
            x = hidden[0].to(dev)
            if li in self.hidden_layers:
                self._hid[li] = x[-1].detach().to(torch.float16).cpu()
            cos, sin = cos.to(dev)[:, 0].float(), sin.to(dev)[:, 0].float()
            z = _rms_norm(x, layer.input_layernorm.weight, eps)
            rows = self.rows.to(dev)
            q = (z[rows] @ attn.q_proj.weight.T + attn.q_proj.bias).view(-1, H, d)
            k = (z @ attn.k_proj.weight.T + attn.k_proj.bias).view(-1, Hkv, d)
            q = apply_mrope(q.float(), cos[:, rows], sin[:, rows], sec)                      # [R, H, d]
            k = apply_mrope(k.float(), cos, sin, sec).repeat_interleave(H // Hkv, dim=1)      # [L, H, d]
            scores = torch.einsum("rhd,lhd->rhl", q, k) / math.sqrt(d)
            causal = torch.arange(self.L, device=dev).unsqueeze(0) <= rows.unsqueeze(1)
            p = F.softmax(scores.masked_fill(~causal.unsqueeze(1), float("-inf")), dim=-1)    # [R, H, L]
            seg = self.seg.to(dev)
            mass = torch.zeros(p.shape[0], H, len(self.segments), device=dev, dtype=p.dtype)
            mass.index_add_(2, seg, p)
            self._seg_last[li] = mass[-1].to(torch.float16).cpu()
            self._seg_mean[li] = mass.mean(dim=0).to(torch.float16).cpu()
            if self.token_maps and self.ctx.vis.numel():
                self._tok[li] = p[-1].mean(dim=0)[self.ctx.vis.to(dev)].to(torch.float16).cpu()
        return hook

    def result(self) -> dict:
        layers = sorted(self._seg_last)
        out = {"segments": self.segments, "n_rows": int(self.rows.numel()), "layers": layers,
               "attn_seg_last": torch.stack([self._seg_last[l] for l in layers]) if layers else None,
               "attn_seg_mean": torch.stack([self._seg_mean[l] for l in layers]) if layers else None,
               "hidden_layers": list(self.hidden_layers) + ["final"],
               "hidden_last": torch.stack([self._hid[l] for l in self.hidden_layers if l in self._hid] + ([self._final] if self._final is not None else []))
               if (self._hid or self._final is not None) else None}
        if self._tok:
            out["attn_tok_last"] = torch.stack([self._tok[l] for l in layers])
            out["token_block"] = self.ctx.token_block.cpu().to(torch.int16)
            out["token_group"] = self.ctx.token_group.cpu().to(torch.int32)
            out["token_time"] = self.ctx.token_time.cpu().to(torch.float32)
        return out


# ------------------------------------------------------------------------------------------ one question
def logits_summary(first_logits: Optional[torch.Tensor], label_ids: Optional[Dict[str, List[int]]] = None, topk: int = TOPK_LOGITS) -> dict:
    """The first-step distribution: the top-k token ids with their log-probabilities, and the log-probability of every
    answer label (log-sum over the label's token ids, not renormalised)."""
    if first_logits is None:
        return {}
    lp = torch.log_softmax(first_logits.detach().float(), dim=-1)
    top = torch.topk(lp, min(int(topk), lp.numel()))
    out = {"top_ids": top.indices.cpu().to(torch.int32), "top_logprobs": top.values.cpu().to(torch.float32),
           "entropy": float(-(lp.exp() * lp).sum())}
    if label_ids:
        out["label_logprobs"] = {lab: float(torch.logsumexp(lp[torch.tensor(ids, device=lp.device)], dim=0)) for lab, ids in label_ids.items() if ids}
    return out


class Tracer:
    """Collects the passes of one question. Use `observer` as `EQReader.observer`, or `record(name, ctx)` directly."""

    def __init__(self, handles, rows: int = 8, hidden_layers: Sequence[int] = DEFAULT_HIDDEN_LAYERS, token_maps: bool = True):
        self.h, self.rows, self.hidden_layers, self.token_maps = handles, rows, hidden_layers, token_maps
        self.passes: Dict[str, dict] = {}
        self._open: Dict[str, PassRecorder] = {}

    def observer(self, name: str, ctx):
        tracer = self
        rec = PassRecorder(self.h, ctx, self.rows, self.hidden_layers, self.token_maps)

        class _Ctx:
            def __enter__(self_inner):
                rec.__enter__()
                return rec

            def __exit__(self_inner, *exc):
                rec.__exit__(*exc)
                if exc[0] is None:
                    tracer.passes[name] = rec.result()
                return False
        return _Ctx()

    record = observer

    def add(self, name: str, **fields) -> None:
        self.passes.setdefault(name, {}).update(fields)

    def save(self, path: str, meta: dict) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        torch.save({"meta": meta, "passes": self.passes}, tmp)
        os.replace(tmp, path)


def trace_path(directory: str, uid: str) -> str:
    return os.path.join(directory, re.sub(r"[^A-Za-z0-9_.\-]", "_", uid) + ".pt")


def load(path: str) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)
