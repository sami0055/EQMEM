"""FluxMem baseline: a re-implementation of the released streaming memory of
Xie et al., "FluxMem: Adaptive Hierarchical Memory for Streaming Video Understanding", CVPR 2026 (code: Apache-2.0).

Ported function by function from the released `fluxmem.py` so that the baseline row of the paper needs no external code:
  * short-term: the latest `short_frames` frames (short_frames / temporal_patch_size temporal groups) are kept in full;
  * mid-term (temporal): when a group leaves the short-term buffer, each of its tokens is compared with the 3x3 neighbourhood
    of the NEXT group (cosine on the projector tokens); tokens are kept if their distance to the next group exceeds an Otsu
    threshold, or their cached distance to the PREVIOUS group exceeds an Otsu threshold; tokens whose next-group similarity is
    above `direct_drop_sim_threshold` are dropped regardless; tokens without any neighbour are kept;
  * long-term (spatial): when a group leaves the mid-term queue (`medium_frames / temporal_patch_size` groups), the tokens it
    still has are clustered on the intra-group 3x3 graph with an Otsu threshold on 1 - cosine; each cluster keeps one anchor
    (the member closest to the cluster mean), whose embedding is REPLACED by the cluster mean; the other members are dropped.
Kept tokens keep their original positions. Identical outputs to the released code are checked in tests/test_fluxmem_port.py
when the FluxMem repository is available.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from ..seq import scan_visual_indices
from .base import MemoryPolicy, Selection, keep_all

_OFFSETS_3X3 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0), (1, 1))
_OFFSETS_NEIGHBOUR = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def otsu_threshold(values: torch.Tensor, nbins: int = 128, fallback_to_median: bool = False) -> Optional[float]:
    if values.numel() == 0:
        return None
    v = values.detach().float().clamp(0.0, 2.0)
    if fallback_to_median and float(v.var().item()) <= 1e-12:
        return float(torch.median(v).item())
    hist = torch.histc(v, bins=nbins, min=0.0, max=2.0)
    total = float(hist.sum().item())
    if total <= 0:
        return float(torch.median(v).item()) if fallback_to_median else None
    p = hist / total
    step = 2.0 / nbins
    centers = (torch.arange(nbins, dtype=torch.float32, device=v.device) + 0.5) * step
    omega = torch.cumsum(p, 0)
    mu_k = torch.cumsum(p * centers, 0)
    mu_total = mu_k[-1]
    denom = (omega * (1.0 - omega)).clamp_min(1e-12)
    sigma_b2 = (mu_total * omega - mu_k) ** 2 / denom
    sigma_b2[omega < 1e-6] = -1
    sigma_b2[(1.0 - omega) < 1e-6] = -1
    threshold_index = int(torch.argmax(sigma_b2).item())
    if float(sigma_b2[threshold_index].item()) <= 0.0:
        return float(torch.median(v).item()) if fallback_to_median else None
    return float((threshold_index + 0.5) * step)


class FluxMemPolicy(MemoryPolicy):
    def __init__(self, vision_start_token_id: int, vision_end_token_id: int, short_frames: int = 8, medium_frames: int = 64,
                 temporal_patch_size: int = 2, direct_drop_sim_threshold: float = 0.8, pair_distance_threshold: Optional[float] = None):
        self.vs, self.ve = vision_start_token_id, vision_end_token_id
        self.short_frames, self.medium_frames, self.temporal_patch_size = int(short_frames), int(medium_frames), int(temporal_patch_size)
        self.direct_drop_sim_threshold = float(direct_drop_sim_threshold)
        self.pair_distance_threshold = pair_distance_threshold
        self._init_hooks()

    # ------------------------------------------------------------------ helpers (ported)
    @staticmethod
    def _frame_grids(vis, time_ids, height_ids, width_ids, grid_hw):
        frame_ids = torch.unique(time_ids[vis], sorted=True)
        frames = [int(f) for f in frame_ids.tolist()]
        frame_to_indices: Dict[int, torch.Tensor] = {}
        frame_to_grid: Dict[int, torch.Tensor] = {}
        device = vis.device
        for fid in frames:
            fidx = vis[time_ids[vis] == fid]
            frame_to_indices[fid] = fidx
            grid = torch.full(grid_hw, -1, dtype=torch.long, device=device)
            if fidx.numel() > 0:
                grid[height_ids[fidx].long(), width_ids[fidx].long()] = fidx
            padded = torch.full((grid_hw[0] + 2, grid_hw[1] + 2), -1, dtype=torch.long, device=device)
            padded[1:-1, 1:-1] = grid
            frame_to_grid[fid] = padded
        return frames, frame_to_indices, frame_to_grid

    @staticmethod
    def _max_sim_against_frames(query_indices, neighbor_frames, height_ids, width_ids, frame_grids, hidden_norm, offsets_3x3):
        qh = height_ids[query_indices].long() + 1
        qw = width_ids[query_indices].long() + 1
        if qh.numel() == 0:
            raise RuntimeError("No neighbors found for window/pair matching")
        nh = qh.view(-1, 1) + offsets_3x3[:, 0].view(1, -1)
        nw = qw.view(-1, 1) + offsets_3x3[:, 1].view(1, -1)
        mats = [frame_grids[f][nh, nw] for f in neighbor_frames]
        neighbor_mat = mats[0] if len(mats) == 1 else torch.cat(mats, dim=1)
        valid = neighbor_mat >= 0
        has = valid.any(dim=1)
        if not bool(has.any().item()):
            raise RuntimeError("No neighbors found for window/pair matching")
        q_with = query_indices[has]
        neighbor_mat, valid = neighbor_mat[has], valid[has]
        feats = hidden_norm[neighbor_mat.clamp_min(0)]
        sims = (feats * hidden_norm[q_with].unsqueeze(1)).sum(dim=2).masked_fill(~valid, float("-inf"))
        max_sims = sims.max(dim=1).values
        return q_with, max_sims, 1.0 - max_sims, has

    def _apply_adjacent_pruning(self, frame_id, buffer_frames, frame_to_indices, frame_grids, height_ids, width_ids, hidden_norm,
                                pair_distance_cache, keep_mask, offsets_3x3):
        query_indices = frame_to_indices[frame_id]
        adjacent = [buffer_frames[0]] if len(buffer_frames) >= 1 else []
        if not adjacent:
            raise RuntimeError("Empty neighbor frame for adjacent-threshold")
        q_next, max_sim_next, next_dist, has_next = self._max_sim_against_frames(query_indices, adjacent, height_ids, width_ids, frame_grids, hidden_norm, offsets_3x3)
        if has_next.numel() != query_indices.numel():
            raise RuntimeError("Mismatch between query tokens and neighbor mask")
        if not bool(has_next.all().item()):
            missing = query_indices[~has_next]
            if missing.numel() > 0:
                keep_mask[missing] = True
        if self.pair_distance_threshold is not None:
            next_thr = float(max(0.0, min(2.0, float(self.pair_distance_threshold))))
        else:
            next_thr = otsu_threshold(next_dist, fallback_to_median=True)
            if next_thr is None:
                raise RuntimeError("Empty set for Otsu thresholding")
        keep_by_next = next_dist >= next_thr
        prev_dist = pair_distance_cache[query_indices]
        valid_prev = prev_dist >= 0
        prev_thr = None
        if bool(valid_prev.any().item()):
            if self.pair_distance_threshold is not None:
                prev_thr = float(max(0.0, min(2.0, float(self.pair_distance_threshold))))
            else:
                prev_thr = otsu_threshold(prev_dist[valid_prev], fallback_to_median=True)
                if prev_thr is None:
                    raise RuntimeError("Empty set for Otsu thresholding")
        if prev_thr is not None:
            keep_local = keep_by_next | (pair_distance_cache[q_next] >= prev_thr)
        else:
            keep_local = keep_by_next
        if q_next.numel() > 0:
            drop_high = max_sim_next > self.direct_drop_sim_threshold
            if bool(drop_high.any().item()):
                keep_local = keep_local & (~drop_high)
        kept = q_next[keep_local]
        if kept.numel() > 0:
            keep_mask[kept] = True

    def _long_term_merge(self, frame_id, vis, time_ids, height_ids, width_ids, hidden, hidden_norm, keep_mask, grid_hw):
        device = hidden.device
        offsets = torch.tensor(_OFFSETS_NEIGHBOUR, dtype=torch.long, device=device)
        tvis = time_ids[vis]
        fvis = vis[tvis == frame_id]
        if fvis.numel() == 0:
            return
        kept_frame = fvis[keep_mask[fvis]]
        num_nodes = int(kept_frame.numel())
        if num_nodes <= 1:
            return
        fh = height_ids[kept_frame].long() + 1
        fw = width_ids[kept_frame].long() + 1
        padded = torch.full((grid_hw[0] + 2, grid_hw[1] + 2), -1, dtype=torch.long, device=device)
        nodes = torch.arange(num_nodes, dtype=torch.long, device=device)
        padded[fh, fw] = nodes
        nh = fh.view(-1, 1) + offsets[:, 0].view(1, -1)
        nw = fw.view(-1, 1) + offsets[:, 1].view(1, -1)
        neighbor_mat = padded[nh, nw]
        source_mat = nodes.unsqueeze(1).expand_as(neighbor_mat)
        upper = (neighbor_mat >= 0) & (neighbor_mat > source_mat)
        if not bool(upper.any().item()):
            return
        edge_i, edge_j = source_mat[upper], neighbor_mat[upper]
        feats_norm = hidden_norm[kept_frame] if hidden_norm.dtype == torch.float32 else F.normalize(hidden[kept_frame].float(), p=2, dim=1, eps=1e-8)
        edge_d = (1.0 - (feats_norm[edge_i] * feats_norm[edge_j]).sum(dim=1)).clamp(0.0, 2.0)
        thr = otsu_threshold(edge_d)
        if thr is None:
            return
        keep_edges = edge_d <= thr
        if not bool(keep_edges.any().item()):
            return
        edge_i, edge_j = edge_i[keep_edges], edge_j[keep_edges]
        labels = torch.arange(num_nodes, device=device, dtype=torch.long)
        for _ in range(max(1, num_nodes)):
            min_labels = torch.minimum(labels[edge_i], labels[edge_j])
            new_labels = labels.clone()
            new_labels.scatter_reduce_(0, edge_i, min_labels, reduce="amin", include_self=True)
            new_labels.scatter_reduce_(0, edge_j, min_labels, reduce="amin", include_self=True)
            new_labels = new_labels[new_labels]
            if torch.equal(new_labels, labels):
                break
            labels = new_labels
        _, inverse = torch.unique(labels, return_inverse=True)
        num_clusters = int(inverse.max().item()) + 1 if inverse.numel() > 0 else 0
        if num_clusters <= 0:
            return
        features = hidden[kept_frame].float()
        cluster_sum = torch.zeros((num_clusters, features.size(1)), dtype=features.dtype, device=device).index_add_(0, inverse, features)
        counts = torch.zeros(num_clusters, dtype=features.dtype, device=device).index_add_(0, inverse, torch.ones_like(inverse, dtype=features.dtype)).clamp_min(1.0)
        cluster_mean = cluster_sum / counts.unsqueeze(1)
        sq = (features - cluster_mean[inverse]).pow(2).sum(dim=1)
        min_sq = torch.full((num_clusters,), float("inf"), dtype=sq.dtype, device=device).scatter_reduce_(0, inverse, sq, reduce="amin", include_self=True)
        is_min = sq == min_sq[inverse]
        cand = torch.nonzero(is_min, as_tuple=True)[0]
        anchor_local = torch.full((num_clusters,), num_nodes, dtype=torch.long, device=device).scatter_reduce_(0, inverse[cand], cand, reduce="amin", include_self=True)
        merge = counts > 1.0
        if not bool(merge.any().item()):
            return
        anchor_local = anchor_local[merge]
        anchor_global = kept_frame[anchor_local]
        hidden[anchor_global] = cluster_mean[merge].to(hidden.dtype)
        local_keep = torch.ones(num_nodes, dtype=torch.bool, device=device)
        local_keep[merge[inverse]] = False
        local_keep[anchor_local] = True
        keep_mask[kept_frame[~local_keep]] = False

    # ------------------------------------------------------------------ main entry
    @torch.no_grad()
    def select(self, embeds: torch.Tensor, position_ids: torch.Tensor, input_ids: torch.Tensor,
               rotary: Optional[Callable] = None) -> Selection:
        L = input_ids.numel()
        device = embeds.device
        vis = scan_visual_indices(input_ids, self.vs, self.ve)
        if vis.numel() == 0:
            return keep_all(L, device)
        short_grids = int(self.short_frames / self.temporal_patch_size)
        mid_limit = int(self.medium_frames / self.temporal_patch_size)
        if short_grids < 1:
            raise ValueError(f"short_frames ({self.short_frames}) too small for temporal_patch_size ({self.temporal_patch_size})")
        offsets_3x3 = torch.tensor(_OFFSETS_3X3, dtype=torch.long, device=device)
        time_ids = position_ids[0]
        height_ids = position_ids[1].long().clone(); width_ids = position_ids[2].long().clone()
        height_ids = height_ids - height_ids[vis].min(); width_ids = width_ids - width_ids[vis].min()
        grid_hw = (int(height_ids[vis].max()) + 1, int(width_ids[vis].max()) + 1)
        frames, frame_to_indices, frame_grids = self._frame_grids(vis, time_ids, height_ids, width_ids, grid_hw)
        keep_mask = torch.zeros(L, dtype=torch.bool, device=device)
        non_visual = torch.ones(L, dtype=torch.bool, device=device); non_visual[vis] = False
        keep_mask[non_visual] = True
        hidden = embeds.clone()
        hidden_norm = F.normalize(embeds, p=2, dim=1, eps=1e-8)
        pair_distance_cache = torch.full((L,), -1.0, dtype=embeds.dtype, device=device)
        short_buf: List[int] = []
        mid_frames: List[int] = []
        for off, fid in enumerate(frames):
            short_buf.append(fid)
            if off > 0:
                prev = frames[off - 1]
                paired, _, paired_d, _ = self._max_sim_against_frames(frame_to_indices[fid], [prev], height_ids, width_ids, frame_grids, hidden_norm, offsets_3x3)
                if paired.numel() > 0:
                    pair_distance_cache[paired] = paired_d.to(pair_distance_cache.dtype)
            if len(short_buf) > max(1, short_grids):
                evicted = short_buf.pop(0)
                self._apply_adjacent_pruning(evicted, short_buf, frame_to_indices, frame_grids, height_ids, width_ids, hidden_norm,
                                             pair_distance_cache, keep_mask, offsets_3x3)
                mid_frames.append(evicted)
                if len(mid_frames) > max(0, mid_limit):
                    oldest = mid_frames.pop(0)
                    self._long_term_merge(oldest, vis, time_ids, height_ids, width_ids, hidden, hidden_norm, keep_mask, grid_hw)
        for fid in short_buf:
            keep_mask[frame_to_indices[fid]] = True
        kept = keep_mask.nonzero(as_tuple=True)[0]
        n_kept_vis = int(keep_mask[vis].sum())
        stats = {"key": self.current_key, "n_visual": int(vis.numel()), "n_kept_visual": n_kept_vis, "kept": int(kept.numel()),
                 "short_frames": self.short_frames, "medium_frames": self.medium_frames}
        self._record(stats)
        out = Selection(kept=kept, embeds=hidden[kept], bias=None, text_start=self.text_start_of(kept, vis), stats=stats)
        self.last_selection = out
        return out
