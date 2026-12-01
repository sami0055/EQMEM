"""Frame sampling and resizing rules, with an injected reader (no video decoder needed)."""

import torch

from eqmem.video import frame_indices, frame_range, load_video, smart_nframes, smart_resize


class FakeReader:
    def __init__(self, total_frames=300, video_fps=30.0, h=90, w=160):
        self.total_frames, self.video_fps, self.h, self.w = total_frames, video_fps, h, w

    def get_batch(self, idx):
        T = len(idx)
        base = torch.arange(T, dtype=torch.uint8).view(T, 1, 1, 1)
        return (torch.ones(T, self.h, self.w, 3, dtype=torch.uint8) * 3 + base) % 255


def test_smart_resize_bounds_and_factor():
    h, w = smart_resize(720, 1280, 28, 16 * 28 * 28, 401408)
    assert h % 28 == 0 and w % 28 == 0 and h * w <= 401408 and h * w >= 16 * 28 * 28
    h2, w2 = smart_resize(360, 640, 28, 16 * 28 * 28, 100352)
    assert h2 * w2 <= 100352


def test_nframes_and_indices():
    assert smart_nframes(300, 30.0, 1.0, 4, 256) == 10          # 10 s at 1 fps
    assert smart_nframes(3000, 30.0, 1.0, 4, 256) == 100
    assert smart_nframes(30000, 30.0, 1.0, 4, 256) == 256       # capped
    assert smart_nframes(60, 30.0, 1.0, 4, 256) == 4            # min
    s, e, n = frame_range(300, 30.0, 2.5, 7.3)
    assert (s, e, n) == (75, 219, 145)
    idx = frame_indices(0, 299, 10, 30.0, 1.0, anchor_end=False)
    assert idx[0] == 0 and idx[-1] == 299 and idx.numel() == 10
    idx2 = frame_indices(0, 299, 10, 30.0, 1.0, anchor_end=True)
    assert idx2[-1] == 299 and idx2[-2] == 269 and idx2[0] == 299 - 9 * 30


def test_load_video_with_fake_reader():
    frames, sample_fps, meta = load_video("x.mp4", fps=1.0, max_frames=256, min_frames=4, reader=lambda p: FakeReader())
    assert frames.shape[0] == 10 and frames.shape[1] == 3 and frames.dtype == torch.float32
    assert frames.shape[2] % 28 == 0 and frames.shape[3] % 28 == 0
    assert abs(sample_fps - 1.0) < 1e-6 and meta["nframes"] == 10 and meta["duration"] == 10.0
    assert float(frames.max()) <= 255.0 and float(frames.min()) >= 0.0
    # window of the last 4 seconds anchored at the end
    frames2, fps2, meta2 = load_video("x.mp4", fps=1.0, max_frames=256, min_frames=4, start=6.0, end=None, anchor_end=True, reader=lambda p: FakeReader())
    assert meta2["start_frame"] == 180 and frames2.shape[0] == 4 and meta2["indices"][-1] == 299
    # cut at t_q = 5 s
    frames3, _, meta3 = load_video("x.mp4", fps=1.0, max_frames=256, min_frames=4, end=5.0, reader=lambda p: FakeReader())
    assert meta3["end_frame"] == 150 and frames3.shape[0] == 4 or frames3.shape[0] == 6



def test_resize_in_chunks_equals_one_pass():
    import torch.nn.functional as F
    from eqmem.video import resize_frames
    torch.manual_seed(0)
    frames = torch.randint(0, 256, (11, 90, 160, 3), dtype=torch.uint8)
    ref = F.interpolate(frames.permute(0, 3, 1, 2).float(), size=(56, 84), mode="bicubic", antialias=True, align_corners=False).round().clamp(0.0, 255.0)
    for chunk in (1, 4, 32):
        assert torch.equal(resize_frames(frames, 56, 84, chunk=chunk), ref)
    assert torch.equal(resize_frames(frames, 90, 160), frames.permute(0, 3, 1, 2).float())      # same size: no resampling
