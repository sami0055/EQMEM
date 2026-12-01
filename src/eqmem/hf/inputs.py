"""Processor calls: turn (decoded frames, prompt) into the batch that `build_prefill` consumes.

Frames are already resized by `eqmem.video.load_video` to multiples of 28 inside [min_pixels, max_pixels], so the
processor's own resizing is the identity as long as its bounds are at least as wide; `configure_processor_pixels` sets
them. `second_per_grid_ts` (temporal_patch_size / sample_fps, exact) is computed here instead of trusting the processor,
because its handling of the `fps` keyword changed across transformers versions; `eqmem.hf.prefill` turns it into the
temporal positions with the float-then-floor rule in every version.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch


def configure_processor_pixels(processor, min_pixels: int, max_pixels: int) -> None:
    for name in ("image_processor", "video_processor"):
        proc = getattr(processor, name, None)
        if proc is None:
            continue
        for attr, val in (("min_pixels", min_pixels), ("max_pixels", max_pixels)):
            if hasattr(proc, attr):
                try:
                    setattr(proc, attr, int(val))
                except Exception:
                    pass
        if hasattr(proc, "size") and isinstance(getattr(proc, "size"), dict):
            size = dict(proc.size)
            if "shortest_edge" in size or "longest_edge" in size:
                size.update({"shortest_edge": int(min_pixels), "longest_edge": int(max_pixels)})
                proc.size = size


def prepare_batch(processor, frames: torch.Tensor, sample_fps: float, prompt: str, temporal_patch_size: int = 2,
                  system_prompt: Optional[str] = None, assistant_text: Optional[str] = None) -> Dict[str, torch.Tensor]:
    """frames: [T, C, H, W] float (0..255) from load_video. `assistant_text`, when given, is appended after the generation
    prompt (teacher forcing). Returns the processor's BatchFeature plus `second_per_grid_ts`."""
    messages: List[dict] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]})
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if assistant_text:
        text = text + assistant_text
    kwargs = dict(text=[text], videos=[frames], padding=True, return_tensors="pt")
    try:
        batch = processor(fps=[float(sample_fps)], **kwargs)
    except TypeError as e:                       # older processors take no `fps` keyword
        if "fps" not in str(e):
            raise
        batch = processor(**kwargs)
    # exact seconds per temporal group; eqmem.hf.prefill applies it to the positions itself (see its module docstring)
    batch["second_per_grid_ts"] = torch.tensor([float(temporal_patch_size) / float(sample_fps)], dtype=torch.float32)
    return batch


def prepare_text_batch(processor, prompt: str, system_prompt: Optional[str] = None, assistant_text: Optional[str] = None) -> Dict[str, torch.Tensor]:
    messages: List[dict] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": [{"type": "text", "text": prompt}]})
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if assistant_text:
        text = text + assistant_text
    return processor(text=[text], return_tensors="pt")
