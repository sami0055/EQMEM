"""Sampling arguments of a question's encodings (no model needed)."""

from eqmem.clips import HR_PIXELS, LR_PIXELS, PROTOCOLS, XR_PIXELS, QuestionClips, cache_path


def _clips(t_q, total_frames=3000, fps=30.0, protocol="online"):
    c = QuestionClips(None, None, PROTOCOLS[protocol], "/data/video.mp4", t_q, "question?")
    c._probe = {"total_frames": total_frames, "video_fps": fps}                 # a 100 s file
    return c


def test_stream_and_recent_arguments():
    c = _clips(40.0)
    s = c.load_kwargs("stream", LR_PIXELS)
    assert (s["start"], s["end"], s["anchor_end"], s["max_frames"], s["max_pixels"], s["min_frames"]) == (0.0, 40.0, False, 256, LR_PIXELS, 2)
    r = c.load_kwargs("recent", HR_PIXELS)
    assert (r["start"], r["end"], r["anchor_end"]) == (32.0, 40.0, True) and "frame_max_pixels" not in r
    assert c.load_kwargs("recent", XR_PIXELS)["frame_max_pixels"] == XR_PIXELS      # above the stock per-frame ceiling
    end = _clips(None)                                                              # the file ends at the ask time (OVO-Bench clips)
    assert end.load_kwargs("stream", LR_PIXELS)["start"] is None and end.load_kwargs("stream", LR_PIXELS)["min_frames"] == 4
    assert end.load_kwargs("recent", HR_PIXELS)["start"] == 92.0 and end.load_kwargs("recent", HR_PIXELS)["end"] is None
    assert _clips(40.0, protocol="offline").load_kwargs("stream", LR_PIXELS)["max_frames"] == 1024


def test_a_timestamp_past_the_end_of_the_file_is_clamped():
    c = _clips(108.5)                                                               # 8.5 s after the last frame
    assert c.t_end() == 100.0 and c.load_kwargs("recent", HR_PIXELS)["start"] == 92.0
    assert _clips(4.0).load_kwargs("recent", HR_PIXELS)["start"] == 0.0             # a question in the first seconds


def test_cache_key_depends_on_the_sampling_arguments():
    c = _clips(40.0)
    a = cache_path("/cache", c.clip_path, c.load_kwargs("stream", LR_PIXELS), 2)
    b = cache_path("/cache", c.clip_path, c.load_kwargs("stream", HR_PIXELS), 2)
    d = cache_path("/cache", c.clip_path, _clips(41.0).load_kwargs("stream", LR_PIXELS), 2)
    assert len({a, b, d}) == 3 and cache_path(None, c.clip_path, c.load_kwargs("stream", LR_PIXELS), 2) is None
