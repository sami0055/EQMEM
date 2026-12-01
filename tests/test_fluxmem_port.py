"""The FluxMem re-implementation: internal invariants, and an exact comparison with the released code when it is available."""

import os
import sys

import pytest
import torch

from eqmem.baselines import FluxMemPolicy

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CANDIDATES = [os.environ.get("FLUXMEM_ROOT") or "", os.path.join(_ROOT, "..", "FluxMem"), os.path.join(_ROOT, "..", "idea-2", "code", "FluxMem")]


def _structured_prefill(num_groups=14, H=4, W=4, D=32, text_len=5, vs=1000, ve=1001, seed=0):
    """Frames with repeated content (static background + a few changing cells) so that pruning and merging actually happen."""
    g = torch.Generator().manual_seed(seed)
    P = H * W
    L_vis = num_groups * P
    ids = torch.cat([torch.tensor([5, vs]), torch.full((L_vis,), 7), torch.tensor([ve]), torch.arange(10, 10 + text_len)])
    L = ids.numel()
    background = torch.randn(P, D, generator=g)
    frames = []
    for t in range(num_groups):
        f = background.clone() + 0.05 * torch.randn(P, D, generator=g)
        moving = (t * 3) % P
        f[moving] = torch.randn(D, generator=g) * 2
        if t % 5 == 0:
            f += 0.5 * torch.randn(1, D, generator=g)      # a scene change every 5 groups
        frames.append(f)
    embeds = torch.randn(L, D, generator=g)
    embeds[2:2 + L_vis] = torch.cat(frames)
    pos = torch.arange(L).unsqueeze(0).repeat(3, 1)
    t = torch.arange(num_groups).repeat_interleave(P)
    hh = torch.arange(H).repeat_interleave(W).repeat(num_groups)
    ww = torch.arange(W).repeat(H).repeat(num_groups)
    pos[0, 2:2 + L_vis] = 3 + t * 4; pos[1, 2:2 + L_vis] = 3 + hh; pos[2, 2:2 + L_vis] = 3 + ww
    return embeds, pos, ids, L_vis


def _spatially_redundant_prefill(num_groups=14, H=4, W=4, D=32, text_len=5, vs=1000, ve=1001, seed=0):
    """Every group is a new scene (temporal change -> the mid-term stage keeps its tokens) made of two regions whose cells are
    near-identical inside a region and different across (bimodal intra-frame distances -> Otsu separates them and the long-term
    stage merges each region into one mean anchor)."""
    g = torch.Generator().manual_seed(seed)
    P = H * W
    L_vis = num_groups * P
    ids = torch.cat([torch.tensor([5, vs]), torch.full((L_vis,), 7), torch.tensor([ve]), torch.arange(10, 10 + text_len)])
    L = ids.numel()
    left = (torch.arange(P) % W) < W // 2
    frames = []
    for _ in range(num_groups):
        a, b = torch.randn(1, D, generator=g), torch.randn(1, D, generator=g)
        f = torch.where(left.unsqueeze(1), a.repeat(P, 1), b.repeat(P, 1)) + 0.1 * torch.randn(P, D, generator=g)
        frames.append(f)
    embeds = torch.randn(L, D, generator=g)
    embeds[2:2 + L_vis] = torch.cat(frames)
    pos = torch.arange(L).unsqueeze(0).repeat(3, 1)
    t = torch.arange(num_groups).repeat_interleave(P)
    hh = torch.arange(H).repeat_interleave(W).repeat(num_groups)
    ww = torch.arange(W).repeat(H).repeat(num_groups)
    pos[0, 2:2 + L_vis] = 3 + t * 4; pos[1, 2:2 + L_vis] = 3 + hh; pos[2, 2:2 + L_vis] = 3 + ww
    return embeds, pos, ids, L_vis


def test_port_invariants():
    # static background with a moving cell: the temporal stage drops almost everything old
    embeds, pos, ids, L_vis = _structured_prefill()
    policy = FluxMemPolicy(1000, 1001, short_frames=4, medium_frames=4, temporal_patch_size=2)
    sel = policy.select(embeds, pos, ids)
    n_text = ids.numel() - L_vis
    assert sel.stats["n_kept_visual"] + n_text == sel.kept.numel()
    assert 2 * 16 <= sel.stats["n_kept_visual"] < L_vis                 # window kept, something dropped
    assert torch.all(sel.kept[-5:] == torch.arange(ids.numel() - 5, ids.numel()))   # text kept
    assert sel.embeds.shape == (sel.kept.numel(), embeds.shape[1])
    assert sel.text_start == sel.kept.numel() - 6          # <vision_end> + 5 text tokens follow the last kept visual token
    # new scene every group with redundant cells: the spatial stage merges clusters into mean anchors
    embeds, pos, ids, L_vis = _spatially_redundant_prefill()
    sel = policy.select(embeds, pos, ids)
    assert 2 * 16 <= sel.stats["n_kept_visual"] < L_vis
    changed = (sel.embeds - embeds[sel.kept]).abs().sum(1) > 1e-6
    assert bool(changed.any())                                           # some anchors carry cluster means
    merged_groups = pos[0, sel.kept[changed]].unique().numel()
    assert merged_groups >= 1


def _import_original():
    for c in _CANDIDATES:
        src = os.path.join(c, "models", "qwen2-5-vl", "src") if c else ""
        if src and os.path.isdir(src):
            if src not in sys.path:
                sys.path.insert(0, src)
            try:
                from qwen2_5_vl_fluxmem.fluxmem import FluxMem  # noqa: F401
                return FluxMem
            except Exception:
                return None
    return None


def test_port_matches_released_code_exactly():
    FluxMem = _import_original()
    if FluxMem is None:
        pytest.skip("released FluxMem code not available (set FLUXMEM_ROOT to compare)")
    cases = [_structured_prefill(seed=s) for s in range(3)] + [_spatially_redundant_prefill(seed=s) for s in range(3)]
    for seed, (embeds, pos, ids, L_vis) in enumerate(cases):
        ours = FluxMemPolicy(1000, 1001, short_frames=4, medium_frames=4, temporal_patch_size=2).select(embeds, pos, ids)
        orig = FluxMem(vision_start_token_id=1000, vision_end_token_id=1001, short_term_frames=4, mid_term_frames=4)
        orig.temporal_patch_size = 2
        L, E = ids.numel(), 8
        pe = (torch.zeros(3, 1, L, E), torch.zeros(3, 1, L, E))
        hid, _, pid, _, kept_list = orig.process_memory_streaming(embeds.unsqueeze(0).clone(), pos.unsqueeze(1).clone(), pe, ids.unsqueeze(0),
                                                                  video_grid_thw=torch.tensor([[14, 8, 8]]))
        assert kept_list[0].tolist() == ours.kept.tolist(), seed
        assert torch.allclose(hid[0], ours.embeds, atol=1e-6), seed
        assert torch.equal(pid[:, 0], pos[:, ours.kept])
