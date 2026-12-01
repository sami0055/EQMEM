"""Video-clustered statistics (paper Sec. 4.1 and Suppl. H).

Questions from the same video are not independent: resample videos, not questions.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np


def clustered_bootstrap(correct_a: Sequence[int], correct_b: Sequence[int], video_ids: Sequence[str],
                        n_boot: int = 10000, seed: int = 0, alpha: float = 0.05) -> Dict[str, float]:
    """Paired accuracy difference (A - B) with a video-clustered bootstrap CI."""
    a = np.asarray(correct_a, dtype=float); b = np.asarray(correct_b, dtype=float)
    vids = np.asarray(video_ids)
    uniq, inv = np.unique(vids, return_inverse=True)
    n_v = uniq.size
    diff = a - b
    per_video_sum = np.bincount(inv, weights=diff, minlength=n_v)
    per_video_n = np.bincount(inv, minlength=n_v).astype(float)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, n_v, size=n_v)
        draws[i] = per_video_sum[pick].sum() / per_video_n[pick].sum()
    point = diff.mean()
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return {"diff": 100 * point, "ci_low": 100 * lo, "ci_high": 100 * hi, "n_questions": int(a.size), "n_videos": int(n_v)}


def cluster_robust_mcnemar(correct_a: Sequence[int], correct_b: Sequence[int], video_ids: Sequence[str]) -> Dict[str, float]:
    """McNemar-type test on discordant pairs with a cluster-robust variance (per-video aggregation)."""
    a = np.asarray(correct_a, dtype=int); b = np.asarray(correct_b, dtype=int)
    vids = np.asarray(video_ids)
    d = (a - b).astype(float)                      # +1: A right B wrong; -1: the reverse
    uniq, inv = np.unique(vids, return_inverse=True)
    s = np.bincount(inv, weights=d, minlength=uniq.size)
    n_v = uniq.size
    mean = s.sum() / a.size
    var = n_v / (n_v - 1) * np.sum((s - s.mean()) ** 2) / (a.size ** 2) if n_v > 1 else float("nan")
    z = mean / math.sqrt(var) if var and var > 0 else float("nan")
    p = 2 * (1 - _norm_cdf(abs(z))) if not math.isnan(z) else float("nan")
    return {"z": z, "p": p, "discordant": int(np.sum(d != 0)), "n_videos": int(n_v)}


def paired_randomisation_test(correct_a: Sequence[int], correct_b: Sequence[int], video_ids: Sequence[str],
                              n_perm: int = 10000, seed: int = 0) -> Dict[str, float]:
    """Two-sided p-value for the paired accuracy difference A - B from a randomisation test that flips each VIDEO's
    difference as one block (paper Sec. 4.1: the video is the inferential unit). p = (1 + #{|T*| >= |T|}) / (1 + n_perm)."""
    a = np.asarray(correct_a, dtype=float); b = np.asarray(correct_b, dtype=float)
    vids = np.asarray(video_ids)
    uniq, inv = np.unique(vids, return_inverse=True)
    s = np.bincount(inv, weights=a - b, minlength=uniq.size)          # per-video sum of differences
    t_obs = s.sum()
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, uniq.size))
    t_perm = signs @ s
    p = (1.0 + float(np.sum(np.abs(t_perm) >= abs(t_obs) - 1e-12))) / (1.0 + n_perm)
    return {"diff": 100 * t_obs / a.size, "p": p, "n_videos": int(uniq.size), "n_perm": int(n_perm)}


def single_cluster_bootstrap(values: Sequence[float], video_ids: Sequence[str], n_boot: int = 10000, seed: int = 0,
                             alpha: float = 0.05, scale: float = 100.0) -> Dict[str, float]:
    """Mean of a per-question metric (accuracy as 0/1, or any score) with a video-cluster bootstrap CI for ONE run."""
    v = np.asarray(values, dtype=float)
    vids = np.asarray(video_ids)
    uniq, inv = np.unique(vids, return_inverse=True)
    n_v = uniq.size
    s = np.bincount(inv, weights=v, minlength=n_v); n = np.bincount(inv, minlength=n_v).astype(float)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, n_v, size=n_v)
        draws[i] = s[pick].sum() / n[pick].sum()
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return {"mean": scale * v.mean(), "ci_low": scale * lo, "ci_high": scale * hi, "n_questions": int(v.size), "n_videos": int(n_v)}


def brier_score(probs: Sequence[float], correct: Sequence[int]) -> float:
    """Mean squared error between the (renormalised) probability of the gold label and 1: lower is better."""
    p = np.asarray(probs, dtype=float)
    return float(np.mean((1.0 - p) ** 2)) if p.size else float("nan")


def reliability_table(probs: Sequence[float], correct: Sequence[int], n_bins: int = 10) -> List[Dict[str, float]]:
    """Calibration of the predicted label: bins of max-label confidence vs. empirical accuracy. `probs` is the probability of
    the PREDICTED label (= max over labels); `correct` is 1 when that label is the gold one."""
    p = np.asarray(probs, dtype=float); c = np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for i in range(n_bins):
        m = (p >= edges[i]) & ((p < edges[i + 1]) if i < n_bins - 1 else (p <= edges[i + 1]))
        if m.any():
            out.append({"bin_low": float(edges[i]), "bin_high": float(edges[i + 1]), "n": int(m.sum()),
                        "confidence": float(p[m].mean()), "accuracy": float(c[m].mean())})
    return out


def expected_calibration_error(probs: Sequence[float], correct: Sequence[int], n_bins: int = 10) -> float:
    tab = reliability_table(probs, correct, n_bins)
    n = sum(r["n"] for r in tab)
    return float(sum(r["n"] / n * abs(r["confidence"] - r["accuracy"]) for r in tab)) if n else float("nan")


def binned_means(x: Sequence[float], y: Sequence[float], edges: Sequence[float]) -> List[Dict[str, float]]:
    """Mean of y inside consecutive bins of x (e.g. accuracy by question time, by needle depth)."""
    xa = np.asarray(x, dtype=float); ya = np.asarray(y, dtype=float)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (xa >= lo) & (xa < hi)
        if m.any():
            out.append({"low": float(lo), "high": float(hi), "n": int(m.sum()), "mean": float(ya[m].mean())})
    return out


def _norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def min_detectable_difference(n_questions: int, disagreement_rate: float, design_effect: float = 1.5,
                              alpha: float = 0.05, power: float = 0.8) -> float:
    """MDD in accuracy points for a paired comparison: SE ~ sqrt(d / n) * sqrt(design effect)."""
    se = math.sqrt(disagreement_rate / n_questions) * math.sqrt(design_effect)
    z_a, z_b = 1.959963984540054, 0.8416212335729143 if power == 0.8 else _z(power)
    return 100 * (z_a + z_b) * se


def _z(p: float) -> float:
    # inverse normal via bisection (no scipy dependency)
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def holm(pvals: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Holm-Bonferroni adjusted p-values and rejection flags at 0.05."""
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj, adj < 0.05
