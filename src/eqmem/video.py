"""Video frame loading with the sampling rules the Qwen2.5-VL tooling uses (so that token counts and the stream clock are
the ones the benchmarks expect), without depending on qwen-vl-utils.

    frames, sample_fps, meta = load_video(path, fps=1.0, max_frames=256, min_frames=4, start=None, end=None,
                                          anchor_end=False, min_pixels=12544, max_pixels=401408)

* frame range: [start, end] seconds (ceil / floor to frame indices), whole clip when both are None;
* number of frames: round the 1-fps count to the FRAME_FACTOR (2), clamp to [min_frames, max_frames] and to the range length;
* indices: uniform (`linspace`) over the range, or, with `anchor_end`, one frame every 1/fps seconds counted back from the end
  (this is what a "time window anchored at the query" means in the online benchmarks);
* resolution: `smart_resize` to multiples of 28 inside [min_pixels, max_pixels], with the same per-frame cap as qwen-vl-utils
  (`VIDEO_TOTAL_PIXELS / nframes * FRAME_FACTOR`, at most 768 * 28 * 28), bicubic + antialias, rounded like a uint8 resize;
* `sample_fps = nframes / range_frames * video_fps` is what the processor needs for `second_per_grid_ts`.
Backends, in order: decord, PyAV, torchvision. A `reader` callable can be injected (tests).
"""

from __future__ import annotations

import math
import os
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

IMAGE_FACTOR = 28
FRAME_FACTOR = 2
VIDEO_MIN_PIXELS = 128 * 28 * 28
VIDEO_MAX_PIXELS = 768 * 28 * 28
VIDEO_TOTAL_PIXELS = int(float(os.environ.get("VIDEO_MAX_PIXELS", 128000 * 28 * 28 * 0.9)))
MAX_RATIO = 200


def round_by_factor(n: float, f: int) -> int: return round(n / f) * f
def ceil_by_factor(n: float, f: int) -> int: return math.ceil(n / f) * f
def floor_by_factor(n: float, f: int) -> int: return math.floor(n / f) * f


def smart_resize(height: int, width: int, factor: int = IMAGE_FACTOR, min_pixels: int = 4 * 28 * 28, max_pixels: int = 16384 * 28 * 28) -> Tuple[int, int]:
    if max(height, width) / min(height, width) > MAX_RATIO:
        raise ValueError(f"absolute aspect ratio must be smaller than {MAX_RATIO}")
    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = floor_by_factor(height / beta, factor)
        w_bar = floor_by_factor(width / beta, factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = ceil_by_factor(height * beta, factor)
        w_bar = ceil_by_factor(width * beta, factor)
    return h_bar, w_bar


def smart_nframes(total_frames: int, video_fps: float, fps: float, min_frames: int, max_frames: int) -> int:
    min_f = ceil_by_factor(min_frames, FRAME_FACTOR)
    max_f = floor_by_factor(min(max_frames, total_frames) if max_frames else total_frames, FRAME_FACTOR)
    n = total_frames / video_fps * fps
    n = min(min(max(n, min_f), max_f), total_frames)
    n = floor_by_factor(n, FRAME_FACTOR)
    if not (FRAME_FACTOR <= n <= total_frames):
        raise ValueError(f"nframes should be in [{FRAME_FACTOR}, {total_frames}], got {n}")
    return int(n)


def frame_range(total_frames: int, video_fps: float, start: Optional[float], end: Optional[float]) -> Tuple[int, int, int]:
    if start is None and end is None:
        return 0, total_frames - 1, total_frames
    max_duration = total_frames / video_fps
    s = math.ceil(max(0.0, min(float(start), max_duration)) * video_fps) if start is not None else 0
    e = min(math.floor(max(0.0, min(float(end), max_duration)) * video_fps), total_frames - 1) if end is not None else total_frames - 1
    if s > e:
        raise ValueError(f"invalid time range: start frame {s} > end frame {e} (duration {max_duration:.2f}s)")
    return s, e, e - s + 1


def frame_indices(start_frame: int, end_frame: int, nframes: int, video_fps: float, fps: float, anchor_end: bool) -> torch.Tensor:
    if anchor_end:
        step = max(video_fps / max(fps, 1e-6), 1.0)
        idx_desc = torch.round(torch.arange(0, nframes) * step).long()
        idx = (end_frame - idx_desc).clamp(min=start_frame, max=end_frame)
        return torch.flip(idx, dims=[0]).long()
    return torch.linspace(start_frame, end_frame, nframes).round().long()


# ------------------------------------------------------------------------------------------------ backends
class _DecordReader:
    def __init__(self, path: str):
        import decord
        self.vr = decord.VideoReader(path, num_threads=int(os.environ.get("EQMEM_DECODE_THREADS", "4")))
        self.total_frames, self.video_fps = len(self.vr), float(self.vr.get_avg_fps())

    def get_batch(self, idx) -> torch.Tensor:                 # [T, H, W, C] uint8
        return torch.from_numpy(self.vr.get_batch(list(idx)).asnumpy())


class _AVReader:
    def __init__(self, path: str):
        import av
        self.path = path
        with av.open(path) as c:
            s = c.streams.video[0]
            self.video_fps = float(s.average_rate or s.guessed_rate or 25)
            n = s.frames
            if not n:
                n = int(round(float(s.duration * s.time_base) * self.video_fps)) if s.duration else 0
            self.total_frames = int(n)

    def get_batch(self, idx) -> torch.Tensor:
        import av
        want = sorted(set(int(i) for i in idx))
        out = {}
        with av.open(self.path) as c:
            s = c.streams.video[0]
            s.thread_type = "AUTO"
            for i, frame in enumerate(c.decode(s)):
                if i > want[-1]:
                    break
                if i in out or i not in set(want):
                    continue
                out[i] = torch.from_numpy(frame.to_ndarray(format="rgb24"))
        last = out[max(out)] if out else None
        frames = [out.get(int(i), last) for i in idx]
        return torch.stack(frames)


class _TorchvisionReader:
    def __init__(self, path: str):
        from torchvision import io
        video, _, info = io.read_video(path, pts_unit="sec", output_format="THWC")
        self.video, self.video_fps = video, float(info["video_fps"])
        self.total_frames = int(video.shape[0])

    def get_batch(self, idx) -> torch.Tensor:
        return self.video[torch.as_tensor(list(idx))]


def open_reader(path: str, backend: Optional[str] = None):
    order = [backend] if backend else ["decord", "av", "torchvision"]
    errors = []
    for b in order:
        try:
            return {"decord": _DecordReader, "av": _AVReader, "torchvision": _TorchvisionReader}[b](path)
        except Exception as e:  # missing package or decode failure: try the next backend
            errors.append(f"{b}: {e}")
    raise RuntimeError(f"could not open {path}: " + " | ".join(errors))


# ------------------------------------------------------------------------------------------------ main entry
def resize_frames(frames_thwc_uint8: torch.Tensor, height: int, width: int, chunk: int = 32) -> torch.Tensor:
    """[T, H, W, C] uint8 -> [T, C, h, w] float in 0..255 (bicubic, antialias, rounded as a uint8 resize would be).
    Frames are converted and resized `chunk` at a time: a 256-frame 1080p clip is 1.6 GB as uint8 and 6.4 GB as float32,
    and the result is the same frame by frame."""
    out = []
    for i in range(0, int(frames_thwc_uint8.shape[0]), int(chunk)):
        x = frames_thwc_uint8[i: i + int(chunk)].permute(0, 3, 1, 2).float()
        if x.shape[-2:] != (height, width):
            x = F.interpolate(x, size=(height, width), mode="bicubic", antialias=True, align_corners=False)
            x = x.round().clamp(0.0, 255.0)
        out.append(x)
    return out[0] if len(out) == 1 else torch.cat(out)


def load_video(path: str, fps: float = 1.0, max_frames: int = 256, min_frames: int = 4, start: Optional[float] = None,
               end: Optional[float] = None, anchor_end: bool = False, min_pixels: int = 16 * 28 * 28, max_pixels: int = 401408,
               total_pixels: int = VIDEO_TOTAL_PIXELS, backend: Optional[str] = None,
               reader: Optional[Callable[[str], object]] = None,
               frame_max_pixels: Optional[int] = None) -> Tuple[torch.Tensor, float, Dict[str, object]]:
    """`frame_max_pixels` replaces the stock per-frame ceiling VIDEO_MAX_PIXELS (768 * 28 * 28); it is only needed to read
    a few frames above the resolution the stock video pipeline allows (the high-acuity window of the v0.5 reader)."""
    r = reader(path) if reader is not None else open_reader(path, backend)
    s, e, n_range = frame_range(r.total_frames, r.video_fps, start, end)
    nframes = smart_nframes(n_range, r.video_fps, fps, min_frames, max_frames)
    idx = frame_indices(s, e, nframes, r.video_fps, fps, anchor_end)
    raw = r.get_batch(idx.tolist())                                              # [T, H, W, C] uint8
    if raw.dtype != torch.uint8:
        raw = raw.to(torch.uint8)
    T, H, W, _ = raw.shape
    ceiling = VIDEO_MAX_PIXELS if frame_max_pixels is None else int(frame_max_pixels)
    cap = max(min(ceiling, total_pixels / T * FRAME_FACTOR), int(min_pixels * 1.05))
    eff_max = min(int(max_pixels), int(cap))
    h_bar, w_bar = smart_resize(H, W, IMAGE_FACTOR, min_pixels, eff_max)
    frames = resize_frames(raw, h_bar, w_bar)
    sample_fps = nframes / max(n_range, 1e-6) * r.video_fps
    meta = {"total_frames": int(r.total_frames), "video_fps": float(r.video_fps), "start_frame": int(s), "end_frame": int(e),
            "nframes": int(nframes), "indices": idx.tolist(), "size": (int(h_bar), int(w_bar)), "sample_fps": float(sample_fps),
            "duration": float(r.total_frames / r.video_fps)}
    return frames, float(sample_fps), meta


def probe_duration(path: str) -> Optional[float]:
    """Seconds, via ffprobe when available, else by opening the video."""
    import shutil
    import subprocess
    if shutil.which("ffprobe"):
        try:
            out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                                 capture_output=True, text=True, timeout=120)
            return float(out.stdout.strip().splitlines()[0])
        except Exception:
            pass
    try:
        r = open_reader(path)
        return float(r.total_frames / r.video_fps)
    except Exception:
        return None
