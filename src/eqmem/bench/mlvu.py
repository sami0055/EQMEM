"""MLVU dev, multiple-choice tasks (Zhou et al., 2025). The reported number is M-Avg: the mean of the seven task accuracies.

Data (HF `MLVU/MVLU`): `MLVU/json/<n>_<task>.json`, each a list of {video, duration, question, candidates, answer,
question_type}; videos at `MLVU/video/<n>_<task>/<video>`. Prompt and answer extraction follow the benchmark's own
evaluation script (options as "(A) ...", the answer prompt "Best option: (").
"""

from __future__ import annotations

import json
import os
from typing import Dict, Iterable, List, Optional

from .base import Question, extract_letter

NAME = "mlvu"
TASK_FILES = ["1_plotQA", "2_needle", "3_ego", "4_count", "5_order", "6_anomaly_reco", "7_topic_reasoning"]
SYSTEM = ("Carefully watch this video and pay attention to every detail. "
          "Based on your observations, select the best option that accurately addresses the following question:\n")


def build_prompt(question: str, candidates: Iterable[str]) -> str:
    body = f"Question: {question}\nOptions:\n" + "\n".join(f"({chr(65 + i)}) {c}" for i, c in enumerate(candidates))
    return SYSTEM + body + "\nOnly give the best option.\nBest option: ("


def load(data_dir: str, ids: Optional[Iterable[str]] = None, tasks: Optional[Iterable[str]] = None, **_) -> List[Question]:
    root = os.path.join(data_dir, "MLVU", "MLVU")
    keep = set(map(str, ids)) if ids is not None else None
    want = set(tasks) if tasks else None
    out: List[Question] = []
    for tf in TASK_FILES:
        task = tf.split("_", 1)[1]
        if want is not None and task not in want and tf not in want:
            continue
        for i, r in enumerate(json.load(open(os.path.join(root, "json", f"{tf}.json")))):
            uid = f"{task}:{i}"
            if keep is not None and uid not in keep:
                continue
            cands = list(r["candidates"])
            if r["answer"] not in cands:
                raise ValueError(f"MLVU {uid}: the answer is not among the candidates")
            out.append(Question(bench=NAME, uid=uid, video_id=f"{tf}/{r['video']}", clip_path=os.path.join(root, "video", tf, r["video"]),
                                t_q=None, prompt=build_prompt(str(r["question"]), cands), gold=chr(65 + cands.index(r["answer"])),
                                labels=[chr(65 + j) for j in range(len(cands))], task=task, group="MLVU",
                                meta={"duration": float(r.get("duration", 0) or 0)}))
    return out


def finish_row(q: Question, response: str, row: dict) -> dict:
    pred = extract_letter(response, len(q.labels or "ABCD"))
    row.update({"pred": pred, "correct": int(pred == q.gold)})
    return row


def aggregate(rows: List[dict]) -> Dict[str, object]:
    per: Dict[str, List[int]] = {}
    for r in rows:
        per.setdefault(r["task"], []).append(int(r["correct"]))
    acc = {t: 100.0 * sum(v) / len(v) for t, v in per.items()}
    return {"tasks": acc, "M-Avg": sum(acc.values()) / max(len(acc), 1), "n": len(rows)}
