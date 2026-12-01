"""LongVideoBench validation, video only (Wu et al., 2024).

Data (HF `longvideobench/LongVideoBench`, gated): `lvb_val.json`, a list of {id, video_id, video_path, question, candidates,
correct_choice, question_category, duration_group, duration, ...}; videos at `videos/<video_path>`. Prompt: question,
lettered candidates, "Answer with the option's letter from the given choices directly." Score: accuracy over all
validation questions; the per-duration-group accuracies are reported next to it.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Iterable, List, Optional

from .base import Question, extract_letter

NAME = "longvideobench"
POST = "Answer with the option's letter from the given choices directly."


def build_prompt(question: str, candidates: Iterable[str]) -> str:
    return question + "\n" + "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(candidates)) + "\n" + POST + "\n"


def _candidates(r: dict) -> List[str]:
    if "candidates" in r and r["candidates"] is not None:
        return [str(c) for c in r["candidates"]]
    out = []
    for i in range(5):                                           # the parquet form: option0 .. option4, "N/A" when absent
        c = r.get(f"option{i}")
        if c is None or c == "N/A":
            break
        out.append(str(c))
    return out


def load(data_dir: str, ids: Optional[Iterable[str]] = None, **_) -> List[Question]:
    root = os.path.join(data_dir, "LongVideoBench")
    keep = set(map(str, ids)) if ids is not None else None
    out: List[Question] = []
    for r in json.load(open(os.path.join(root, "lvb_val.json"))):
        uid = str(r["id"])
        if keep is not None and uid not in keep:
            continue
        cands = _candidates(r)
        out.append(Question(bench=NAME, uid=uid, video_id=str(r["video_id"]), clip_path=os.path.join(root, "videos", r["video_path"]),
                            t_q=None, prompt=build_prompt(str(r["question"]), cands), gold=chr(65 + int(r["correct_choice"])),
                            labels=[chr(65 + j) for j in range(len(cands))], task=str(r.get("question_category", "")), group="LVB",
                            meta={"duration_group": int(r.get("duration_group", 0) or 0)}))
    return out


def finish_row(q: Question, response: str, row: dict) -> dict:
    pred = extract_letter(response, len(q.labels or "ABCDE"))
    row.update({"pred": pred, "correct": int(pred == q.gold)})
    return row


def aggregate(rows: List[dict]) -> Dict[str, object]:
    out: Dict[str, object] = {"val": 100.0 * sum(r["correct"] for r in rows) / max(len(rows), 1), "n": len(rows)}
    for g in sorted({r.get("duration_group") for r in rows if r.get("duration_group")}):
        rs = [r for r in rows if r.get("duration_group") == g]
        out[f"duration_{g}"] = 100.0 * sum(r["correct"] for r in rs) / len(rs)
    return out
