"""Set the deferral threshold of a reader config by conformal risk control, from stored rows.

    python scripts/calibrate.py --run $EQMEM_RUNS/dev --bench ovobench streamingbench --split splits/dev.json \
        --alpha 0.02 --config configs/eqmem_online.json --out configs/eqmem_online.json

Calibration questions: the rows `<name>_perception` and `<name>_memory` of the given benchmarks (restricted to --split).
The harm of looking back on a question is 1 when the perception expert is right and the memory expert is wrong.
lambda_hat is the smallest threshold whose inflated empirical harm is at most alpha (eqmem.conformal.crc_threshold); the
rule "look back iff 1 - top probability of the perception pass > lambda_hat" then has expected harm <= alpha on a question
exchangeable with the calibration questions. The threshold and a calibration record are written into the config.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))


def main():
    import numpy as np
    from eqmem import report
    from eqmem.conformal import crc_report, crc_threshold
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True); ap.add_argument("--bench", nargs="+", required=True); ap.add_argument("--name", default="eqmem")
    ap.add_argument("--split", default=None); ap.add_argument("--alpha", type=float, default=0.02)
    ap.add_argument("--config", default=None, help="reader config to copy"); ap.add_argument("--out", default=None)
    args = ap.parse_args()
    split = json.load(open(args.split)) if args.split else {}
    score, harm, gain, vids, per_bench = [], [], [], set(), {}
    for b in args.bench:
        tp, tm = report.load_rows(args.run, b, f"{args.name}_perception"), report.load_rows(args.run, b, f"{args.name}_memory")
        keys = report.common_keys([tp, tm])
        if args.split:
            keep = set(map(str, split.get(b, []))); keys = [k for k in keys if k in keep]
        if not keys:
            raise SystemExit(f"no calibration rows for {b} under {args.run}")
        ok_p = np.array([float(tp[k]["correct"]) for k in keys]); ok_m = np.array([float(tm[k]["correct"]) for k in keys])
        score += [report.defer_score(tp[k]) for k in keys]; harm += (ok_p * (1 - ok_m)).tolist(); gain += ((1 - ok_p) * ok_m).tolist()
        vids |= {f"{b}:{tp[k]['video_id']}" for k in keys}
        per_bench[b] = {"n": len(keys), "perception": float(100 * ok_p.mean()), "memory": float(100 * ok_m.mean())}
    lam = crc_threshold(score, harm, args.alpha)
    rep = crc_report(score, harm, gain, lam)
    summary = {"alpha": args.alpha, "lambda": lam, "n_calibration": len(score), "n_videos": len(vids), "calibration_harm": rep["harm"],
               "calibration_gain": rep["gain"], "deferral_rate": rep["deferral_rate"], "benchmarks": per_bench, "run": args.run, "split": args.split}
    print(json.dumps(summary, indent=1))
    if args.out:
        cfg = json.load(open(args.config)) if args.config else {}
        cfg.update({"lam": lam, "alpha": args.alpha, "_calibration": summary})
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(cfg, open(args.out, "w"), indent=1)
        print("written", args.out)


if __name__ == "__main__":
    main()
