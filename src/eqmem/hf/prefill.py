"""The multimodal prefill, done by hand: embeddings with the vision features in place, and the 3-D M-RoPE positions.

This is what `Qwen2_5_VLModel.forward` does before the decoder layers; we do it ourselves so that a memory policy can
select tokens between the vision tower and the language model without touching the modeling code.

Temporal positions. Qwen2.5-VL gives the k-th temporal group of a video the temporal id
`floor(k * second_per_grid_t * tokens_per_second)` (qwen-vl-utils + transformers <= 4.51). transformers >= 4.52 casts
`second_per_grid_t` to an integer first, so a sampling fps that is not an exact divisor (29.97 fps clips at "1 fps" give
second_per_grid_t = 1.999998 -> 1, i.e. a stream clock running at double speed) silently changes the model's positions and
makes them version dependent. `build_prefill` therefore calls `get_rope_index` with second_per_grid_t = 1 and then rescales
the video's temporal ids itself with the exact float rule, shifting the positions of everything after the video
accordingly. The result equals the intended rule in every transformers version; the policies read the stream clock as
`(temporal id - first id) / tokens_per_second`, exact to 1 / tokens_per_second = 0.5 s.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch

from ..seq import scan_visual_indices
from .handles import QwenHandles


@dataclass
class Prefill:
    input_ids: torch.Tensor        # [L]
    embeds: torch.Tensor           # [L, D]   language-model input embeddings, vision features scattered in
    position_ids: torch.Tensor     # [3, L]   temporal / height / width positions from get_rope_index
    vis: torch.Tensor              # [N]      indices of the visual tokens
    max_pos: int                   # largest position id; generated tokens continue at max_pos + 1
    rope_deltas: Optional[torch.Tensor] = None
    second_per_grid: Optional[float] = None   # exact seconds per temporal group of the (single) video, if known


def _as_tensor(x, device, dtype=None):
    if x is None:
        return None
    if not torch.is_tensor(x):
        x = torch.as_tensor(x)
    return x.to(device=device, dtype=dtype) if dtype is not None else x.to(device)


def rescale_video_temporal_ids(position_ids: torch.Tensor, input_ids_1L: torch.Tensor, video_token_id: int, grid_thw: torch.Tensor,
                               second_per_grid: float, tokens_per_second: float, spatial_merge: int) -> torch.Tensor:
    """position_ids [3, 1, L] computed with second_per_grid_t = 1 -> the same positions with temporal ids
    `first + floor(k * second_per_grid * tokens_per_second)` for group k of the ONE video, and every later position shifted
    so that text after the video still starts at (max position of the video block) + 1."""
    pos = (input_ids_1L[0] == video_token_id).nonzero(as_tuple=True)[0]
    if pos.numel() == 0:
        return position_ids
    t, hh, ww = (int(x) for x in grid_thw[0].tolist())
    per_group = (hh // spatial_merge) * (ww // spatial_merge)
    if t * per_group != pos.numel():
        return position_ids                                           # unexpected layout: leave the model's own positions
    out = position_ids.clone()
    k = torch.arange(t, device=out.device, dtype=torch.float64).repeat_interleave(per_group)
    base = out[0, 0, pos[0]]
    new_t = base + torch.floor(k * float(second_per_grid) * float(tokens_per_second)).to(out.dtype)
    old_block_max = int(out[:, 0, pos].max())
    out[0, 0, pos] = new_t
    new_block_max = int(out[:, 0, pos].max())
    delta = new_block_max - old_block_max
    if delta != 0:
        last = int(pos[-1])
        out[:, :, last + 1:] += delta
    return out


@torch.no_grad()
def build_prefill(h: QwenHandles, batch: Dict[str, object]) -> Prefill:
    """batch: the processor output for ONE sample (input_ids [1, L], attention_mask, pixel_values_videos, video_grid_thw,
    second_per_grid_ts = exact seconds per temporal group; optionally pixel_values / image_grid_thw)."""
    device = h.device
    input_ids = _as_tensor(batch["input_ids"], device)
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    assert input_ids.shape[0] == 1, "one sample at a time"
    embeds = h.embed_tokens(input_ids)                                           # [1, L, D]

    video_grid = _as_tensor(batch.get("video_grid_thw"), device)
    image_grid = _as_tensor(batch.get("image_grid_thw"), device)
    pv_videos = batch.get("pixel_values_videos")
    cached_feats = batch.get("video_features")       # the same tensor, computed once and stored by scripts.common.video_batch
    if pv_videos is not None or cached_feats is not None:
        feats = cached_feats.to(device) if cached_feats is not None else h.video_features(_as_tensor(pv_videos, device), video_grid)
        mask = input_ids == h.video_token_id
        if int(mask.sum()) != feats.shape[0]:
            raise ValueError(f"video tokens ({int(mask.sum())}) != video features ({feats.shape[0]})")
        embeds = embeds.masked_scatter(mask.unsqueeze(-1).expand_as(embeds), feats.to(embeds.device, embeds.dtype))
    pv_images = batch.get("pixel_values")
    if pv_images is not None:
        feats = h.image_features(_as_tensor(pv_images, device), image_grid)
        mask = input_ids == h.image_token_id
        if int(mask.sum()) != feats.shape[0]:
            raise ValueError(f"image tokens ({int(mask.sum())}) != image features ({feats.shape[0]})")
        embeds = embeds.masked_scatter(mask.unsqueeze(-1).expand_as(embeds), feats.to(embeds.device, embeds.dtype))

    spg = batch.get("second_per_grid_ts")
    spg_exact: Optional[float] = None
    spg_for_model = None
    if spg is not None and video_grid is not None:
        spg_t = _as_tensor(spg, device, torch.float32).reshape(-1)
        single_video = video_grid.shape[0] == 1 and (image_grid is None or image_grid.numel() == 0)
        if single_video:
            spg_exact = float(spg_t[0])
            spg_for_model = torch.ones_like(spg_t)                        # integer -> identical in every transformers version
        else:
            spg_for_model = spg_t
    attention_mask = batch.get("attention_mask")
    attention_mask = _as_tensor(attention_mask, device) if attention_mask is not None else None
    position_ids, rope_deltas = h.get_rope_index(input_ids, image_grid, video_grid, spg_for_model, attention_mask)   # [3, 1, L]
    if spg_exact is not None:
        position_ids = rescale_video_temporal_ids(position_ids, input_ids, h.video_token_id, video_grid, spg_exact,
                                                  h.tokens_per_second, h.spatial_merge_size)
        rope_deltas = (position_ids.max() + 1 - input_ids.shape[1]).reshape(1, 1).to(position_ids.dtype)
    vis = scan_visual_indices(input_ids[0], h.vision_start_token_id, h.vision_end_token_id)
    return Prefill(input_ids=input_ids[0], embeds=embeds[0], position_ids=position_ids[:, 0], vis=vis,
                   max_pos=int(position_ids.max()), rope_deltas=rope_deltas, second_per_grid=spg_exact)
