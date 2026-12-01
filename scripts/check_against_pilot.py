"""Compare a run with the stored pilot rows on the questions they share: same answers, same answer-label log-probabilities.

    python scripts/check_against_pilot.py --run $EQMEM_RUNS/check --bench ovobench

A new machine or library version reproduces the pilot when the answers agree on (nearly) every question and the
log-probabilities differ only by bf16 noise (a few hundredths of a nat; near-ties can flip an answer).
"""

from __future__ import annotations

import argparse
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))


def main():
    import numpy as np
    from eqmem import report
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True); ap.add_argument("--pilot", default=os.path.join(_ROOT, "pilot_results", "rows"))
    ap.add_argument("--bench", nargs="+", default=["ovobench", "streamingbench"]); ap.add_argument("--tol", type=float, default=0.25)
    args = ap.parse_args()
    bad = 0
    for b in args.bench:
        for name in report.available(args.run, b):
            new, old = report.load_rows(args.run, b, name), report.load_rows(args.pilot, b, name)
            keys = sorted(set(new) & set(old))
            if not keys:
                continue
            same = np.mean([new[k].get("response", "").strip()[:1] == old[k].get("response", "").strip()[:1] for k in keys])
            diffs = []
            for k in keys:
                a, o = new[k].get("label_logprobs"), old[k].get("label_logprobs")
                if a and o:
                    diffs.append(max(abs(a[l] - o[l]) for l in a if l in o))
            tok = np.mean([new[k].get("n_kept") == old[k].get("n_kept") for k in keys])
            mx = max(diffs) if diffs else float("nan")
            flag = "" if (same >= 0.97 and (not diffs or np.median(diffs) <= args.tol)) else "   <-- differs"
            bad += bool(flag)
            print(f"{b:15s} {name:18s} n={len(keys):4d}  same answer {100 * same:5.1f}%  same token count {100 * tok:5.1f}%  "
                  f"|d logprob| median {np.median(diffs) if diffs else float('nan'):.4f} max {mx:.3f}{flag}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
