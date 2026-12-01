"""Batched forward of the stock Qwen2.5-VL vision tower for a video whose temporal groups share one (H, W) grid.

The stock sdpa path runs the whole clip as one sequence under a dense [seq, seq] block-diagonal mask (memory quadratic in the
clip length), and encoding one temporal group per call is exact but spends its time in per-call overhead (about 8 s for 256
frames on one GPU). Attention in this tower never crosses a temporal group: the full-attention layers attend inside a
group, the window layers inside a window of a group, and the rotary embedding and window partition depend on (H, W) only.
So G groups can be run as a batch: full-attention layers on [G, heads, n, n], window layers on the windows of equal length
stacked across groups. Same weights, same operations, no mask (pilot, 13 Nov 2026; `EQMEM_VISION_BATCH_GROUPS` turns it on).

NOT USED BY THE PILOT, AND OFF BY DEFAULT. Measured on the real 7B checkpoint (analysis/vision_batched_check.json):
in float32 it matches the stock tower (mean |diff| 6e-6, min cosine 0.99998), but in bf16, the precision every experiment
runs in, the different attention path rounds differently and the features drift (mean |diff| about 0.018 against a mean
magnitude of 0.54; a few tokens far off), for a speed-up of only about 1.8x at 256 frames. Enabling it changes the visual
tokens every method reads, so treat it as a protocol change, not as an optimisation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _rotary(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """transformers' apply_rotary_pos_emb_vision for [..., n, heads, head_dim] with cos / sin [n, head_dim]."""
    dq, dk = q.dtype, k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()

    def rot(x):
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
        return torch.cat((-x2, x1), dim=-1)
    return ((q * cos) + (rot(q) * sin)).to(dq), ((k * cos) + (rot(k) * sin)).to(dk)


@torch.no_grad()
def batched_video_features(visual, pixels: torch.Tensor, t: int, h: int, w: int, groups_per_call: int = 16) -> torch.Tensor:
    """pixels: [t*h*w, C*tp*p*p] rows of ONE video (already in the tower's dtype). Returns [t*h*w / merge_unit, out_dim]."""
    dev = pixels.device
    per = int(h) * int(w)
    smu = int(visual.spatial_merge_unit)
    g1 = torch.tensor([[1, int(h), int(w)]], device=dev)
    win_idx, cu_win = visual.get_window_index(g1)                       # permutation of the merged units of one group
    win_idx = win_idx.to(dev)
    cu_win = torch.unique_consecutive(torch.tensor(cu_win, device=dev))
    rot = visual.rot_pos_emb(g1)
    rot = rot.reshape(per // smu, smu, -1)[win_idx].reshape(per, -1)
    emb = torch.cat((rot, rot), dim=-1)
    cos, sin = emb.cos(), emb.sin()
    by_len = {}
    for s, e in zip(cu_win[:-1].tolist(), cu_win[1:].tolist()):
        by_len.setdefault(e - s, []).append(torch.arange(s, e, device=dev))
    by_len = {L: torch.stack(v) for L, v in by_len.items()}             # {window length: [n_windows, L] positions inside a group}
    assert sum(v.numel() for v in by_len.values()) == per, "windows must partition the group"
    full_layers = set(int(i) for i in visual.fullatt_block_indexes)
    reverse = torch.argsort(win_idx)
    outs = []
    for g0 in range(0, int(t), int(groups_per_call)):
        G = min(int(t), g0 + int(groups_per_call)) - g0
        x = visual.patch_embed(pixels[g0 * per:(g0 + G) * per])          # [G*per, dim]
        dim = x.shape[-1]
        x = x.reshape(G, per // smu, smu, dim)[:, win_idx].reshape(G, per, dim)
        for li, blk in enumerate(visual.blocks):
            attn = blk.attn
            q, k, v = attn.qkv(blk.norm1(x)).reshape(G, per, 3, attn.num_heads, -1).permute(2, 0, 1, 3, 4).unbind(0)   # [G, per, heads, hd]
            q, k = _rotary(q, k, cos, sin)
            if li in full_layers:
                o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=attn.scaling)
                o = o.transpose(1, 2).reshape(G, per, dim)
            else:
                o = x.new_empty(G, per, dim)
                for L, idx in by_len.items():
                    nW = idx.shape[0]
                    qq, kk, vv = (z[:, idx].reshape(G * nW, L, attn.num_heads, -1).transpose(1, 2) for z in (q, k, v))
                    oo = F.scaled_dot_product_attention(qq, kk, vv, scale=attn.scaling)
                    o[:, idx] = oo.transpose(1, 2).reshape(G, nW, L, dim)
            x = x + attn.proj(o)
            x = x + blk.mlp(blk.norm2(x))
        y = visual.merger(x.reshape(G * per, dim))                       # [G*per/smu, out_dim], still in window order
        outs.append(y.reshape(G, per // smu, -1)[:, reverse].reshape(G * (per // smu), -1))
    return torch.cat(outs, dim=0)
