"""Version-agnostic accessors for a stock `transformers` Qwen2.5-VL model.

transformers 4.49-4.51: `model.model` is the text decoder, `model.visual` the vision tower, `model.get_rope_index`.
transformers >= 4.52:   `model.model` wraps `.visual` and `.language_model` (the text decoder) and owns `get_rope_index`;
                        text hyper-parameters live in `config.text_config`.
Everything EQ-Mem needs from the model goes through this object, so nothing else in the package depends on the version.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class QwenHandles:
    model: nn.Module
    text_model: nn.Module
    visual: nn.Module
    lm_head: nn.Module
    rope_owner: object
    cfg: object
    tcfg: object
    vcfg: object

    # ---- construction -------------------------------------------------------------
    @classmethod
    def from_model(cls, model: nn.Module) -> "QwenHandles":
        inner = model.model
        if hasattr(inner, "language_model"):
            text_model, visual, rope_owner = inner.language_model, inner.visual, inner
        else:
            text_model = inner
            visual = getattr(model, "visual", None) or getattr(inner, "visual")
            rope_owner = model if hasattr(model, "get_rope_index") else inner
        cfg = model.config
        tcfg = getattr(cfg, "text_config", None) or cfg
        vcfg = cfg.vision_config
        return cls(model=model, text_model=text_model, visual=visual, lm_head=model.lm_head, rope_owner=rope_owner, cfg=cfg, tcfg=tcfg, vcfg=vcfg)

    # ---- modules ------------------------------------------------------------------
    @property
    def embed_tokens(self) -> nn.Module:
        return getattr(self.text_model, "embed_tokens", None) or self.text_model.get_input_embeddings()

    @property
    def rotary_emb(self) -> nn.Module:
        return self.text_model.rotary_emb

    @property
    def layers(self):
        return self.text_model.layers

    @property
    def device(self) -> torch.device:
        return self.embed_tokens.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.embed_tokens.weight.dtype

    @property
    def attn_implementation(self) -> str:
        return str(getattr(self.tcfg, "_attn_implementation", None) or getattr(self.cfg, "_attn_implementation", "sdpa"))

    # ---- ids and constants ----------------------------------------------------------
    def _id(self, name: str) -> int:
        v = getattr(self.cfg, name, None)
        if v is None:
            v = getattr(self.tcfg, name)
        return int(v)

    @property
    def video_token_id(self) -> int: return self._id("video_token_id")
    @property
    def image_token_id(self) -> int: return self._id("image_token_id")
    @property
    def vision_start_token_id(self) -> int: return self._id("vision_start_token_id")
    @property
    def vision_end_token_id(self) -> int: return self._id("vision_end_token_id")

    @property
    def tokens_per_second(self) -> float:
        return float(getattr(self.vcfg, "tokens_per_second", 2))

    @property
    def temporal_patch_size(self) -> int:
        return int(getattr(self.vcfg, "temporal_patch_size", 2))

    @property
    def spatial_merge_size(self) -> int:
        return int(getattr(self.vcfg, "spatial_merge_size", 2))

    @property
    def mrope_section(self):
        rs = getattr(self.tcfg, "rope_scaling", None) or getattr(self.cfg, "rope_scaling", None) or {}
        return list(rs["mrope_section"])

    @property
    def hidden_size(self) -> int: return int(self.tcfg.hidden_size)
    @property
    def num_heads(self) -> int: return int(self.tcfg.num_attention_heads)
    @property
    def num_kv_heads(self) -> int: return int(getattr(self.tcfg, "num_key_value_heads", self.num_heads))
    @property
    def head_dim(self) -> int: return int(getattr(self.tcfg, "head_dim", None) or self.hidden_size // self.num_heads)
    @property
    def rms_norm_eps(self) -> float: return float(self.tcfg.rms_norm_eps)
    @property
    def num_layers(self) -> int: return int(self.tcfg.num_hidden_layers)
    @property
    def vocab_size(self) -> int: return int(self.tcfg.vocab_size)

    # ---- model calls ------------------------------------------------------------------
    @torch.no_grad()
    def video_features(self, pixel_values_videos: torch.Tensor, video_grid_thw: torch.Tensor,
                       chunk_groups: Optional[int] = None) -> torch.Tensor:
        """Vision features of a clip, encoded a few temporal groups at a time.

        The stock sdpa vision tower builds a dense [seq, seq] attention mask over the whole clip (7 GiB at 64 frames, more
        than 100 GiB at 256 frames of 256 tokens), which no single GPU holds. Its attention never crosses a temporal group
        (full-attention layers are per group, window layers per window inside a group; position embeddings and the window
        index depend on (h, w) only), so encoding consecutive groups separately returns the same features.
        `chunk_groups <= 0` restores the single call (pilot fix, 13 Nov 2026; EQMEM_VISION_CHUNK_GROUPS overrides)."""
        pixels = pixel_values_videos.type(self.visual.dtype)
        batch_groups = int(os.environ.get("EQMEM_VISION_BATCH_GROUPS") or 0) if chunk_groups is None else 0   # unset or empty -> off
        if batch_groups > 0:                                     # batched groups, no mask (hf/vision_batched.py)
            from .vision_batched import batched_video_features
            outs, row = [], 0
            for t, h, w in video_grid_thw.tolist():
                n = int(t) * int(h) * int(w)
                outs.append(batched_video_features(self.visual, pixels[row:row + n], int(t), int(h), int(w), batch_groups))
                row += n
            return torch.cat(outs, dim=0)
        chunk = int(chunk_groups if chunk_groups is not None else (os.environ.get("EQMEM_VISION_CHUNK_GROUPS") or 4))
        if chunk <= 0:
            out = self.visual(pixels, grid_thw=video_grid_thw)
            return torch.cat(list(out), dim=0) if isinstance(out, (tuple, list)) else out
        outs, row = [], 0
        for t, h, w in video_grid_thw.tolist():
            per = int(h) * int(w)
            for g0 in range(0, int(t), chunk):
                g1 = min(int(t), g0 + chunk)
                grid = torch.tensor([[g1 - g0, h, w]], device=video_grid_thw.device, dtype=video_grid_thw.dtype)
                out = self.visual(pixels[row + g0 * per: row + g1 * per], grid_thw=grid)
                outs.append(torch.cat(list(out), dim=0) if isinstance(out, (tuple, list)) else out)
            row += int(t) * per
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def image_features(self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor) -> torch.Tensor:
        out = self.visual(pixel_values.type(self.visual.dtype), grid_thw=image_grid_thw)
        if isinstance(out, (tuple, list)):
            out = torch.cat(list(out), dim=0)
        return out

    def get_rope_index(self, input_ids, image_grid_thw=None, video_grid_thw=None, second_per_grid_ts=None, attention_mask=None):
        return self.rope_owner.get_rope_index(input_ids, image_grid_thw, video_grid_thw, second_per_grid_ts, attention_mask)

    def eos_token_ids(self) -> set:
        gc = getattr(self.model, "generation_config", None)
        eos = getattr(gc, "eos_token_id", None)
        if eos is None:
            eos = getattr(self.tcfg, "eos_token_id", None) or getattr(self.cfg, "eos_token_id", None)
        if eos is None:
            return set()
        return set(eos) if isinstance(eos, (list, tuple)) else {int(eos)}

    def repetition_penalty(self) -> float:
        gc = getattr(self.model, "generation_config", None)
        return float(getattr(gc, "repetition_penalty", 1.0) or 1.0)
