"""The encodings of one question's causal clip [0, t_q], decoded once and shared by every reader.

    stream(pixels)   the clip sampled at the protocol's frame rate (at most `max_frames` frames) at `pixels` per frame
    recent(pixels)   the last RECENT_SECONDS of the clip, anchored at the ask time, at `pixels` per frame

EQ-Mem reads `stream(memory_pixels)` as its memory source and `recent(window pixels)` as its window; the baselines read
`stream(base_pixels)`, the resolution the protocol gives every frame. All of them are `ClipTokens` over whole temporal
groups, on the clock of the stream.

Protocols (the settings of FluxMem, Xie et al., CVPR 2026, Sec. 4.1):
    online    1 fps, at most 256 frames, 256 tokens per frame          (OVO-Bench, StreamingBench)
    offline   1 fps, at most 1024 frames, 64 tokens per frame          (Video-MME, MLVU, LongVideoBench)

With a cache directory, an encoding is stored after the vision tower (features, grid, prompt prefix) under a key of the
clip and its sampling arguments, so a second run pays neither decoding nor encoding. The full-resolution stream of the
online protocol is 0.45 GB per question and is not cached unless asked.
"""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

from .hf import configure_processor_pixels, prepare_batch
from .stream import ClipTokens, clip_from_batch, split_prompt_ids
from .video import VIDEO_MAX_PIXELS, load_video, open_reader

LR_PIXELS = 128 * 28 * 28            # 100,352: about 64 tokens per frame
HR_PIXELS = 512 * 28 * 28            # 401,408: about 256 tokens per frame
MR_PIXELS = 768 * 28 * 28            # 602,112: the per-frame ceiling of the stock video pipeline
XR_PIXELS = 2048 * 28 * 28           # 1,605,632
WINDOW_PIXELS = {"h": HR_PIXELS, "m": MR_PIXELS, "x": XR_PIXELS}
RECENT_SECONDS = 8.0
MIN_PIXELS = 16 * 28 * 28


@dataclass(frozen=True)
class Protocol:
    name: str
    max_frames: int
    base_pixels: int                 # per-frame resolution of the protocol (what the baselines read)
    flux_short: int                  # FluxMem short-term length in frames
    flux_medium: int                 # FluxMem mid-term length in frames
    fps: float = 1.0
    memory_pixels: int = LR_PIXELS   # resolution at which EQ-Mem stores the past
    min_pixels: int = MIN_PIXELS


PROTOCOLS = {"online": Protocol("online", max_frames=256, base_pixels=HR_PIXELS, flux_short=8, flux_medium=64),
             "offline": Protocol("offline", max_frames=1024, base_pixels=LR_PIXELS, flux_short=8, flux_medium=512)}


# ------------------------------------------------------------------------------------------ one encoding
def chat_text(processor, prompt: str) -> str:
    """The exact text `eqmem.hf.prepare_batch` hands to the processor for a one-video user turn."""
    messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def cache_path(cache_dir: Optional[str], clip_path: str, lk: dict, temporal_patch_size: int) -> Optional[str]:
    if not cache_dir:
        return None
    f = lambda x: None if x is None else round(float(x), 3)  # noqa: E731
    ident = json.dumps([os.path.realpath(clip_path), f(lk.get("fps", 1.0)), int(lk.get("max_frames", 256)), int(lk.get("min_frames", 4)),
                        f(lk.get("start")), f(lk.get("end")), bool(lk.get("anchor_end", False)), int(lk.get("min_pixels", MIN_PIXELS)),
                        int(lk.get("max_pixels", HR_PIXELS)), int(temporal_patch_size), "v2"])
    return os.path.join(cache_dir, hashlib.sha1(ident.encode()).hexdigest() + ".pt")


def encode(handles, processor, clip_path: str, prompt: str, load_kwargs: dict, reader=None, cache_dir: Optional[str] = None,
           write_cache: bool = True) -> Tuple[dict, dict]:
    """(batch with `video_features`, meta) of one encoding: decode -> processor -> vision tower, or a cache hit.

    The token prefix up to <|vision_end|> is stored with the features; a later call for the same clip with any prompt
    re-tokenises only the text after it. The reconstruction is checked against the processor's own input_ids whenever an
    entry is written, and an entry is stored only if the two are equal."""
    tps = int(handles.temporal_patch_size)
    path = cache_path(cache_dir, clip_path, load_kwargs, tps)
    text = chat_text(processor, prompt)
    head, tail = text.split("<|vision_end|>", 1)
    pre_text = head.split("<|vision_start|>", 1)[0]
    tail_ids = processor.tokenizer(tail, add_special_tokens=False, return_tensors="pt").input_ids[0]
    if path and os.path.exists(path):
        try:
            rec = torch.load(path, map_location="cpu", weights_only=False)
            if rec["pre_text"] == pre_text:
                ids = torch.cat([rec["prefix_ids"], tail_ids]).unsqueeze(0)
                return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "video_grid_thw": rec["video_grid_thw"],
                        "second_per_grid_ts": rec["second_per_grid_ts"], "video_features": rec["video_features"]}, rec["meta"]
        except Exception:
            pass                                                  # unreadable entry: recompute below
    kw = dict(load_kwargs)
    if reader is not None:
        kw["reader"] = lambda _p, r=reader: r
    frames, sample_fps, meta = load_video(clip_path, **kw)
    batch = prepare_batch(processor, frames, sample_fps, prompt, tps)
    dev = handles.device
    feats = handles.video_features(batch["pixel_values_videos"].to(dev), batch["video_grid_thw"].to(dev)).cpu()
    ids = batch["input_ids"][0]
    end_pos = int((ids == handles.vision_end_token_id).nonzero()[-1])
    prefix = ids[: end_pos + 1].clone()
    slim = {k: v for k, v in dict(batch).items() if k != "pixel_values_videos"}
    slim["video_features"] = feats
    if path and write_cache:
        if torch.equal(torch.cat([prefix, tail_ids]), ids):
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                tmp = f"{path}.{os.getpid()}.tmp"
                torch.save({"pre_text": pre_text, "prefix_ids": prefix, "video_grid_thw": batch["video_grid_thw"],
                            "second_per_grid_ts": batch["second_per_grid_ts"], "video_features": feats, "meta": meta}, tmp)
                os.replace(tmp, path)
            except Exception as e:                                # a full disk must not fail the question
                warnings.warn(f"clip cache write failed ({e})")
        else:
            warnings.warn(f"clip cache: token reconstruction differs from the processor for {clip_path}; entry not stored")
    return slim, meta


# ------------------------------------------------------------------------------------------ one question
class _MemoReader:
    """A decoded-frame memo around a video reader: encodings that use the same frame indices decode the clip once."""

    def __init__(self, path: str):
        self.r = open_reader(path)
        self.total_frames, self.video_fps = self.r.total_frames, self.r.video_fps
        self.memo = {}

    def get_batch(self, idx):
        k = tuple(int(i) for i in idx)
        if k not in self.memo:
            self.memo = {k: self.r.get_batch(list(k))}            # keep only the latest (a 256-frame decode is ~1 GB)
        return self.memo[k]


class QuestionClips:
    """Lazy, memoised encodings of one question's clip."""

    def __init__(self, handles, processor, protocol: Protocol, clip_path: str, t_q: Optional[float], prompt: str,
                 cache_dir: Optional[str] = None, cache_base_stream: bool = False):
        self.h, self.processor, self.protocol = handles, processor, protocol
        self.clip_path, self.t_q, self.prompt = clip_path, t_q, prompt
        self.cache_dir, self.cache_base_stream = cache_dir, bool(cache_base_stream)
        self._reader = None
        self._batches: Dict[str, dict] = {}
        self._meta: Dict[str, dict] = {}
        self._clips: Dict[str, ClipTokens] = {}
        self._probe: Optional[dict] = None

    # -- file facts
    def reader(self) -> _MemoReader:
        if self._reader is None:
            self._reader = _MemoReader(self.clip_path)
        return self._reader

    def probe(self) -> dict:
        """Frame count and frame rate of the file, persisted next to the clip cache so that cache hits never open it."""
        if self._probe is None:
            p = None
            if self.cache_dir:
                p = os.path.join(self.cache_dir, "probe", hashlib.sha1(os.path.realpath(self.clip_path).encode()).hexdigest() + ".json")
            if p and os.path.exists(p):
                self._probe = json.load(open(p))
            else:
                r = self.reader()
                self._probe = {"total_frames": int(r.total_frames), "video_fps": float(r.video_fps)}
                if p:
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    json.dump(self._probe, open(p, "w"))
        return self._probe

    def t_end(self) -> float:
        """The ask time on the clock of the file: the end of the file, or `t_q` (clamped to the file: a few benchmark
        timestamps lie some seconds past the last frame)."""
        pr = self.probe()
        duration = pr["total_frames"] / pr["video_fps"]
        return duration if self.t_q is None else min(float(self.t_q), duration)

    # -- encodings
    def load_kwargs(self, kind: str, pixels: int) -> dict:
        p = self.protocol
        base = dict(fps=p.fps, max_frames=p.max_frames, min_frames=4 if self.t_q is None else 2, min_pixels=p.min_pixels)
        if kind == "stream":
            base.update(start=None if self.t_q is None else 0.0, end=None if self.t_q is None else float(self.t_q),
                        anchor_end=False, max_pixels=int(pixels))
        elif kind == "recent":
            base.update(start=max(0.0, self.t_end() - RECENT_SECONDS), end=None if self.t_q is None else float(self.t_q),
                        anchor_end=True, max_pixels=int(pixels))
        else:
            raise KeyError(kind)
        if int(pixels) > VIDEO_MAX_PIXELS:
            base["frame_max_pixels"] = int(pixels)                # above the stock per-frame ceiling
        return base

    def batch(self, kind: str, pixels: int) -> Tuple[dict, dict]:
        name = f"{kind}:{int(pixels)}"
        if name not in self._batches:
            lk = self.load_kwargs(kind, pixels)
            path = cache_path(self.cache_dir, self.clip_path, lk, int(self.h.temporal_patch_size))
            cached = bool(path and os.path.exists(path))
            big = kind == "stream" and int(pixels) >= HR_PIXELS
            raised = int(pixels) > HR_PIXELS and not cached
            if raised:                                            # the processor is configured for HR_PIXELS
                configure_processor_pixels(self.processor, self.protocol.min_pixels, int(pixels))
            try:
                b, meta = encode(self.h, self.processor, self.clip_path, self.prompt, lk, reader=None if cached else self.reader(),
                                 cache_dir=self.cache_dir, write_cache=(not big) or self.cache_base_stream)
            finally:
                if raised:
                    configure_processor_pixels(self.processor, self.protocol.min_pixels, HR_PIXELS)
            self._batches[name], self._meta[name] = b, meta
        return self._batches[name], self._meta[name]

    def clip(self, kind: str, pixels: int) -> ClipTokens:
        name = f"{kind}:{int(pixels)}"
        if name not in self._clips:
            b, meta = self.batch(kind, pixels)
            feats = b["video_features"].to(self.h.device)
            self._clips[name] = clip_from_batch(feats, b["video_grid_thw"], meta, self.h.spatial_merge_size, self.h.temporal_patch_size, name=name)
        return self._clips[name]

    def prompt_parts(self, kind: str, pixels: int):
        """(ids up to the first <|vision_start|>, ids from the last <|vision_end|>): the same for every encoding."""
        b, _ = self.batch(kind, pixels)
        return split_prompt_ids(b["input_ids"], self.h.vision_start_token_id, self.h.vision_end_token_id)

    def release(self) -> None:
        self._batches.clear(); self._clips.clear(); self._reader = None
