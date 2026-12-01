"""From stored rows to the numbers of the paper: official metrics, the cross-fitted deferral reader, paired statistics.

Rows live in <run>/<bench>/<row name>/{rows.jsonl | shard_*.jsonl} (scripts/run.py). The method's reported row `EQ` is not
the online `eqmem` file: it is recomputed here from the two expert files, so that the conformal threshold applied to a
question was never calibrated on that question's video:

    K folds over the VIDEOS of a benchmark; for each fold, lambda_hat = CRC(scores, harms on the other folds, alpha) and the
    questions of the fold are answered by the memory expert iff their score exceeds it.

With `calib_keys`, the threshold is instead calibrated once on those questions and applied to all others (a held-out split).
"""

from __future__ import annotations

import glob
import json
import os
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from .bench import ovobench
from .conformal import crc_threshold
from .stats import clustered_bootstrap, paired_randomisation_test

SB_ABBR = {"Object Perception": "OP", "Causal Reasoning": "CR", "Clips Summarization": "CS", "Clips Summarize": "CS",   # the dataset's spelling
           "Attribute Perception": "ATP",
           "Event Understanding": "EU", "Text-Rich Understanding": "TR", "Prospective Reasoning": "PR", "Spatial Understanding": "SU",
           "Action Perception": "ACP", "Counting": "CT"}
ROW_FILES = {"P": "{name}_perception", "M": "{name}_memory", "ONLINE": "{name}", "FLUX": "fluxmem", "FULL": "full"}


# ------------------------------------------------------------------------------------------ rows
def load_rows(run: str, bench: str, row_name: str) -> Dict[str, dict]:
    d = os.path.join(run, bench, row_name)
    files = sorted(glob.glob(os.path.join(d, "shard_*.jsonl"))) or sorted(glob.glob(os.path.join(d, "rows.jsonl")))
    rows: Dict[str, dict] = {}
    for f in files:
        for l in open(f):
            if l.strip():
                r = json.loads(l)
                rows[str(r["key"])] = r
    return rows


def available(run: str, bench: str) -> List[str]:
    return sorted(os.path.basename(d) for d in glob.glob(os.path.join(run, bench, "*")) if os.path.isdir(d) and load_rows(run, bench, os.path.basename(d)))


def common_keys(tables: Iterable[Dict[str, dict]], scored_only: bool = True) -> List[str]:
    keys = None
    for t in tables:
        k = {key for key, r in t.items() if (not scored_only or r.get("correct") is not None)}
        keys = k if keys is None else keys & k
    return sorted(keys or [])


def tokens_of(row: dict) -> float:
    return float(row.get("n_prefilled", row.get("n_kept", 0)) or 0)


# ------------------------------------------------------------------------------------------ official metrics
def metrics(bench: str, rows: Sequence[dict], correct: Optional[Sequence[float]] = None) -> Dict[str, float]:
    """Metrics in the benchmark's own convention from rows (task fields) and their correctness (default: row['correct']).
    `correct` may be fractional (an averaged rule)."""
    c = np.asarray([float(r["correct"]) for r in rows] if correct is None else correct, dtype=float)
    out: Dict[str, float] = {"n": float(len(rows))}
    if not len(rows):
        return out

    def acc(mask) -> float:
        mask = np.asarray(mask, bool)
        return float(100 * c[mask].mean()) if mask.any() else float("nan")
    task = np.array([r.get("task", "") for r in rows])
    if bench == "ovobench":
        for t in ovobench.ALL_TASKS:
            if (task == t).any():
                out[t] = acc(task == t)
        for name, ts in (("RT", ovobench.REALTIME_TASKS), ("BT", ovobench.BACKWARD_TASKS), ("FW", ovobench.FORWARD_TASKS)):
            vals = [out[t] for t in ts if t in out]
            if vals:
                out[name] = float(np.mean(vals))                    # category average = mean of its task accuracies
        if all(k in out for k in ("RT", "BT", "FW")):
            out["overall"] = (out["RT"] + out["BT"] + out["FW"]) / 3.0
        if "RT" in out and "BT" in out:
            out["RTBT"] = (out["RT"] + out["BT"]) / 2.0
    elif bench == "streamingbench":
        for full, ab in SB_ABBR.items():
            if (task == full).any():
                out[ab] = acc(task == full)
        out["avg"] = acc(np.ones(len(rows), bool))
        clue = np.array([r.get("clue", "") for r in rows])
        for cl in ("Prior", "Concurrent"):
            if (clue == cl).any():
                out[cl] = acc(clue == cl)
    elif bench == "videomme":
        dur = np.array([r.get("duration", "") for r in rows])
        for d in ("short", "medium", "long"):
            if (dur == d).any():
                out[d] = acc(dur == d)
        out["all"] = acc(np.ones(len(rows), bool))
    elif bench == "mlvu":
        vals = []
        for t in sorted(set(task.tolist())):
            out[t] = acc(task == t); vals.append(out[t])
        out["mavg"] = float(np.mean(vals))
    elif bench == "longvideobench":
        out["val"] = acc(np.ones(len(rows), bool))
        grp = np.array([r.get("duration_group", 0) for r in rows])
        for g in sorted(set(grp.tolist())):
            if g:
                out[f"d{g}"] = acc(grp == g)
    else:
        raise KeyError(bench)
    return out


# ------------------------------------------------------------------------------------------ the deferral reader
def defer_score(row: dict) -> float:
    """1 - top answer probability of the perception pass."""
    if row.get("defer_score") is not None:
        return float(row["defer_score"])
    conf = row.get("conf")
    return 1.0 - float(conf[0]) if conf else 1.0


def video_folds(videos: Sequence[str], k: int = 5, seed: int = 0) -> np.ndarray:
    uniq = np.unique(np.asarray(videos))
    perm = np.random.default_rng(seed).permutation(len(uniq))
    fold_of = {uniq[j]: i % k for i, j in enumerate(perm)}
    return np.array([fold_of[v] for v in videos])


def deferral(rows_p: Sequence[dict], rows_m: Sequence[dict], alpha: float, folds: int = 5, seed: int = 0,
             calib_mask: Optional[Sequence[bool]] = None) -> dict:
    """Route every question between the perception rows and the memory rows (aligned lists).

    Default: cross-fitted over videos (see the module docstring). With `calib_mask`, the threshold is calibrated on the
    marked questions and applied to the others; the marked questions keep the perception answer and should be excluded
    from the evaluation by the caller. Returns per-question `correct`, `deferred`, `tokens`, the thresholds, and the
    measured harm / gain / deferral rate."""
    ok_p = np.array([float(r["correct"]) for r in rows_p]); ok_m = np.array([float(r["correct"]) for r in rows_m])
    score = np.array([defer_score(r) for r in rows_p])
    tok_p = np.array([tokens_of(r) for r in rows_p]); tok_m = np.array([tokens_of(r) for r in rows_m])
    harm, gain = ok_p * (1 - ok_m), (1 - ok_p) * ok_m
    d = np.zeros(len(score), bool)
    if calib_mask is not None:
        cal = np.asarray(calib_mask, bool)
        lams = [crc_threshold(score[cal].tolist(), harm[cal].tolist(), alpha)] if cal.any() else [float("inf")]
        d[~cal] = score[~cal] > lams[0]
        ev = ~cal
    else:
        fold = video_folds([r["video_id"] for r in rows_p], folds, seed)
        lams = []
        for f in range(folds):
            te = fold == f
            if not te.any():
                continue
            lam = crc_threshold(score[~te].tolist(), harm[~te].tolist(), alpha) if (~te).any() else float("inf")
            lams.append(lam)
            d[te] = score[te] > lam
        ev = np.ones(len(score), bool)
    return {"correct": np.where(d, ok_m, ok_p), "deferred": d, "tokens": tok_p + d * tok_m, "lambdas": lams, "eval_mask": ev,
            "harm": float((harm * d)[ev].mean()) if ev.any() else float("nan"), "gain": float((gain * d)[ev].mean()) if ev.any() else float("nan"),
            "defer_rate": float(d[ev].mean()) if ev.any() else float("nan"), "oracle": np.maximum(ok_p, ok_m), "alpha": alpha}


# ------------------------------------------------------------------------------------------ paired statistics
def paired(a: Sequence[float], b: Sequence[float], videos: Sequence[str], n_boot: int = 10000, n_perm: int = 20000) -> dict:
    """Accuracy difference a - b in points with a video-cluster bootstrap interval and a video-block randomisation p-value."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2:
        return {}
    bs = clustered_bootstrap(a, b, list(videos), n_boot=n_boot)
    pr = paired_randomisation_test(a, b, list(videos), n_perm=n_perm)
    return {"diff": bs["diff"], "lo": bs["ci_low"], "hi": bs["ci_high"], "p": pr["p"], "n": int(len(a))}


# ------------------------------------------------------------------------------------------ one benchmark
def summarise(run: str, bench: str, name: str = "eqmem", alpha: float = 0.02, folds: int = 5, extra: Sequence[str] = (),
              keys: Optional[Iterable[str]] = None, calib_keys: Optional[Iterable[str]] = None) -> Optional[dict]:
    """Everything reported for one benchmark of one run directory.

    Main rows, on the questions common to those that exist: P (perception expert = last frames), M (memory expert),
    EQ (the deferral reader), ORA (oracle router, a diagnostic), FLUX, FULL. Each `extra` row file is reported under its
    own name on the questions it shares with the main rows (`extra_n`), with paired differences to M, P and FLUX there.
    `keys` restricts the questions; `calib_keys` switches the deferral to the held-out protocol."""
    tables = {}
    for short, pattern in ROW_FILES.items():
        t = load_rows(run, bench, pattern.format(name=name))
        if t:
            tables[short] = t
    use = [k for k in tables if k != "ONLINE"]
    if not use:
        return None
    ks = common_keys([tables[k] for k in use])
    if keys is not None:
        keep = set(map(str, keys)); ks = [k for k in ks if k in keep]
    calib = set(map(str, calib_keys)) if calib_keys is not None else None
    if not ks:
        return None
    ref = [tables[use[0]][k] for k in ks]
    videos = [r["video_id"] for r in ref]
    out = {"bench": bench, "n": len(ks), "n_videos": len(set(videos)), "rows": {}, "paired": {}, "keys": ks, "extra_n": {}}
    correct, toks = {}, {}
    for short in use:
        rs = [tables[short][k] for k in ks]
        correct[short] = np.array([float(r["correct"]) for r in rs]); toks[short] = np.array([tokens_of(r) for r in rs])
    if "P" in tables and "M" in tables:
        rp, rm = [tables["P"][k] for k in ks], [tables["M"][k] for k in ks]
        mask = np.array([k in calib for k in ks]) if calib is not None else None
        dv = deferral(rp, rm, alpha, folds=folds, calib_mask=mask)
        correct["EQ"], toks["EQ"] = dv["correct"], dv["tokens"]
        correct["ORA"], toks["ORA"] = dv["oracle"], toks["P"] + toks["M"]
        out["deferral"] = {k: dv[k] for k in ("harm", "gain", "defer_rate", "lambdas", "alpha")}
        out["deferral"]["protocol"] = "held-out" if calib is not None else f"{folds}-fold over videos"
        ev = dv["eval_mask"]
    else:
        ev = np.ones(len(ks), bool)
    ref_ev = [r for r, e in zip(ref, ev) if e]
    out["n_eval"] = int(ev.sum())
    for short in correct:
        m = metrics(bench, ref_ev, correct[short][ev])
        m["tok"] = float(toks[short][ev].mean() / 1000.0)
        out["rows"][short] = m
    vid_ev = [v for v, e in zip(videos, ev) if e]
    out["n_videos"] = len(set(vid_ev))                            # videos of the questions that are reported

    def by_group(a, b, recs, vids):
        res = {"ALL": paired(a, b, vids)}
        groups = sorted({r.get("group", "") for r in recs})
        if len(groups) > 1:
            for g in groups:
                gm = np.array([r.get("group", "") == g for r in recs])
                res[g] = paired(a[gm], b[gm], [v for v, x in zip(vids, gm) if x])
        return res
    for a, b in (("EQ", "FLUX"), ("EQ", "P"), ("EQ", "FULL"), ("EQ", "M"), ("M", "FLUX"), ("M", "P"), ("P", "FLUX"), ("FLUX", "FULL")):
        if a in correct and b in correct:
            out["paired"][f"{a}-{b}"] = by_group(correct[a][ev], correct[b][ev], ref_ev, vid_ev)
    # extra rows: each on the questions it shares with the main rows
    pos = {k: i for i, k in enumerate(ks)}
    for e in extra:
        t = load_rows(run, bench, e)
        idx = np.array([pos[k] for k in ks if k in t and t[k].get("correct") is not None and ev[pos[k]]], dtype=int)
        if not len(idx):
            continue
        rs = [t[ks[i]] for i in idx]
        ce = np.array([float(r["correct"]) for r in rs])
        recs = [ref[i] for i in idx]
        m = metrics(bench, recs, ce)
        m["tok"] = float(np.mean([tokens_of(r) for r in rs]) / 1000.0)
        out["rows"][e] = m
        out["extra_n"][e] = int(len(idx))
        vids = [videos[i] for i in idx]
        for b in ("M", "P", "FLUX"):
            if b in correct:
                out["paired"][f"{e}-{b}"] = by_group(ce, correct[b][idx], recs, vids)
    out["correct"] = {k: v[ev] for k, v in correct.items()}
    return out


def compare(run: str, bench: str, a: str, b: str, keys: Optional[Iterable[str]] = None) -> Optional[dict]:
    """Paired difference a - b between two row files on the questions they share, overall and per reporting group."""
    ta, tb = load_rows(run, bench, a), load_rows(run, bench, b)
    ks = common_keys([ta, tb])
    if keys is not None:
        keep = set(map(str, keys)); ks = [k for k in ks if k in keep]
    if len(ks) < 2:
        return None
    ca = np.array([float(ta[k]["correct"]) for k in ks]); cb = np.array([float(tb[k]["correct"]) for k in ks])
    vids = [ta[k]["video_id"] for k in ks]
    grp = np.array([ta[k].get("group", "") for k in ks])
    res = {"ALL": paired(ca, cb, vids)}
    for g in sorted(set(grp.tolist())):
        if g and (grp == g).sum() >= 2 and len(set(grp.tolist())) > 1:
            m = grp == g
            res[g] = paired(ca[m], cb[m], [v for v, x in zip(vids, m) if x])
    return res


def format_summary(s: dict) -> str:
    lines = [f"{s['bench']}: {s['n_eval']} questions, {s['n_videos']} videos"]
    cols = [c for c in next(iter(s["rows"].values())) if c not in ("n",)]
    lines.append(f"{'row':24s}{'n':>6s}" + "".join(f"{c[:8]:>9s}" for c in cols))
    for name, m in s["rows"].items():
        lines.append(f"{name[:24]:24s}{s.get('extra_n', {}).get(name, s['n_eval']):6d}"
                     + "".join(f"{m.get(c, float('nan')):9.1f}" if c != "tok" else f"{m.get(c, float('nan')):8.2f}k" for c in cols))
    if "deferral" in s:
        d = s["deferral"]
        lines.append(f"deferral ({d['protocol']}, alpha={d['alpha']}): harm {100 * d['harm']:.1f}%  gain {100 * d['gain']:.1f}%  "
                     f"deferred {100 * d['defer_rate']:.0f}%  lambda {', '.join(f'{x:.3f}' for x in d['lambdas'])}")
    for k, res in s["paired"].items():
        lines.append(f"  {k:26s} " + "  ".join(f"{g}: {r['diff']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}] p={r['p']:.3f}" for g, r in res.items() if r))
    return "\n".join(lines)
