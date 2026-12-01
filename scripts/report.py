"""Tables and statistics of a run directory.

    python scripts/report.py --run $EQMEM_RUNS/main                     # every benchmark that has rows
    python scripts/report.py --run pilot_results/rows --bench ovobench --extra recent8 full_lr
    python scripts/report.py --run $EQMEM_RUNS/main --bench ovobench --calib splits/dev.json   # held-out protocol

For each benchmark: the official metrics of every row (perception expert P, memory expert M, the deferral reader EQ, the
oracle router ORA, FluxMem-fair FLUX, the full prefix FULL), mean prefilled tokens per answer, the measured harm / gain /
deferral rate of EQ, and paired differences with video-cluster bootstrap intervals and randomisation p-values.
EQ is cross-fitted over videos by default (eqmem.report); with --calib the threshold is calibrated on the questions of
that split and every number is computed on the remaining questions.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))


def main():
    from eqmem import report
    from eqmem.bench import NAMES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True); ap.add_argument("--bench", nargs="+", default=list(NAMES))
    ap.add_argument("--name", default="eqmem"); ap.add_argument("--alpha", type=float, default=0.02); ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--extra", nargs="*", default=[], help="additional row files to tabulate (e.g. recent8, an ablation name)")
    ap.add_argument("--split", default=None, help="JSON {bench: [ids]}: report on these questions only")
    ap.add_argument("--calib", default=None, help="JSON {bench: [ids]}: calibrate the threshold on these, report on the others")
    ap.add_argument("--json", default=None, help="also write the summaries to this file")
    args = ap.parse_args()
    split = json.load(open(args.split)) if args.split else {}
    calib = json.load(open(args.calib)) if args.calib else {}
    out = {}
    for b in args.bench:
        s = report.summarise(args.run, b, name=args.name, alpha=args.alpha, folds=args.folds, extra=args.extra,
                             keys=split.get(b) if args.split else None, calib_keys=calib.get(b) if args.calib else None)
        if s is None:
            continue
        print(report.format_summary(s)); print()
        out[b] = {k: v for k, v in s.items() if k not in ("correct", "keys")}
    if not out:
        print(f"no rows under {args.run} for {args.bench}")
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
