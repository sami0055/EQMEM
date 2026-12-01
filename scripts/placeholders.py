"""Which placeholders of the paper are still empty, and which experiment fills them.

    python scripts/placeholders.py                 # summary per experiment block
    python scripts/placeholders.py --list          # every missing key

The paper reads each number with \\N{<key>} from paper/results/numbers.tex (written by scripts/make_paper_assets.py);
a key that is not there prints as a red "--". This script expands the row macros of paper/main.tex, collects every key
the paper uses, and reports the ones that have no value yet.
"""

from __future__ import annotations

import argparse
import os
import re
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BLOCKS = [  # (key prefix, what fills it)
    ("main.ovo.FULL", "E3c  full-prefix baseline on OVO-Bench"),
    ("main.sb.FULL", "E3c  full-prefix baseline on StreamingBench"),
    ("main.ovo", "E3a  OVO-Bench (eqmem, fluxmem, recent8)"),
    ("main.sb", "E3b  StreamingBench (eqmem, fluxmem, recent8)"),
    ("main.vmme", "E7   Video-MME"),
    ("main.mlvu", "E7   MLVU"),
    ("main.lvb", "E7   LongVideoBench"),
    ("held.", "E4   with --calib splits/dev.json, after E3a and E3b"),
    ("dev.attn", "E5   ablations with traces (only if asked)"),
    ("dev.", "development split: pilot_results/rows + E4"),
    ("setup.", "design constants in paper/main.tex"),
]


def keys_used(tex: str) -> list:
    tex = "\n".join(l for l in tex.split("\n") if not l.lstrip().startswith("%"))
    macros = {}
    for m in re.finditer(r"\\newcommand\{\\([A-Za-z]+)\}\[1\]\{", tex):
        i, depth = m.end(), 1
        while depth and i < len(tex):
            depth += tex[i] == "{"; depth -= tex[i] == "}"; i += 1
        body = tex[m.end(): i - 1]
        if "\\N{" in body:
            macros[m.group(1)] = body
    expanded = tex
    for name, body in macros.items():
        expanded = re.sub(r"\\" + name + r"\{([^{}#]*)\}", lambda mm, b=body: b.replace("#1", mm.group(1)), expanded)
    return sorted({k for k in re.findall(r"\\N\{([^{}]*)\}", expanded) if "#" not in k and "\\" not in k})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tex", default=os.path.join(_ROOT, "paper", "main.tex"))
    ap.add_argument("--numbers", default=os.path.join(_ROOT, "paper", "results", "numbers.tex"))
    ap.add_argument("--list", action="store_true", help="print every missing key")
    args = ap.parse_args()
    tex = open(args.tex).read()
    have = set(re.findall(r"\\setnum\{([^{}]*)\}", tex))
    if os.path.exists(args.numbers):
        have |= set(re.findall(r"\\setnum\{([^{}]*)\}", open(args.numbers).read()))
    used = keys_used(tex)
    missing = [k for k in used if k not in have]
    print(f"{os.path.relpath(args.tex, _ROOT)}: {len(used)} numbers, {len(used) - len(missing)} filled, {len(missing)} placeholders")
    left = list(missing)
    for prefix, what in BLOCKS:
        mine = [k for k in left if k.startswith(prefix)]
        left = [k for k in left if not k.startswith(prefix)]
        total = len([k for k in used if k.startswith(prefix)]) if prefix not in ("main.ovo", "main.sb") else \
            len([k for k in used if k.startswith(prefix) and not k.startswith(prefix + ".FULL")])
        if total:
            print(f"  {'DONE   ' if not mine else 'missing'} {len(mine):4d} of {total:4d}   {what}")
        if args.list:
            for k in mine:
                print("            " + k)
    if left:
        print(f"  missing {len(left):4d}            other keys: {left[:8]}{' ...' if len(left) > 8 else ''}")
    sys.exit(0 if not missing else 1)


if __name__ == "__main__":
    main()
