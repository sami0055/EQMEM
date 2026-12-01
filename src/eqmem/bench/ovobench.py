"""OVO-Bench (Li et al., 2025): loading, clips, prompts and the official scoring.

Annotation: data/ovo_bench_new.json (GitHub), a list of records {id, video, task, question, options, realtime, gt, ...};
forward tasks (REC / SSR / CRR) carry test_info = [{realtime, ...}, ...]. Clips: <video_dir>/chunked_videos/<id>.mp4 for
backward / real-time tasks and <id>_<j>.mp4 for the j-th forward sub-sample (the HF repo ships them pre-chunked).
Scoring mirrors the official score.py: per-task accuracy, per-category average (real-time, backward, forward), overall =
mean of the three category averages.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

from .prompts import ovo_build_prompt, ovo_score_mc, ovo_score_rec, ovo_score_yes_no

BACKWARD_TASKS = ["EPM", "ASI", "HLD"]
REALTIME_TASKS = ["STU", "OJR", "ATR", "ACR", "OCR", "FPD"]
FORWARD_TASKS = ["REC", "SSR", "CRR"]
ALL_TASKS = BACKWARD_TASKS + REALTIME_TASKS + FORWARD_TASKS
MC_TASKS = BACKWARD_TASKS + REALTIME_TASKS


@dataclass
class OVOSample:
    id: int
    video: str
    task: str
    prompt: str
    clip_path: str
    gold: str                      # letter (MC), str(count) (REC), "Yes"/"No" (SSR/CRR)
    kind: str                      # "mc" | "rec" | "yesno"
    sub_index: Optional[int] = None
    type_flag: Optional[int] = None
    realtime: Optional[float] = None
    n_options: Optional[int] = None  # MC tasks: number of options (answer labels A.. for the logit-level fields)

    @property
    def key(self) -> str:
        return f"{self.id}" if self.sub_index is None else f"{self.id}_{self.sub_index}"

    def answer_labels(self) -> Optional[List[str]]:
        """Labels whose first-token log-probs are recorded (None for counting)."""
        if self.kind == "mc":
            return [chr(65 + i) for i in range(int(self.n_options or 0))] or None
        if self.kind == "yesno":
            return ["Yes", "No"]
        return None


def load_items(task_json: str, tasks: Iterable[str] = ALL_TASKS) -> List[dict]:
    tasks = set(tasks)
    return [it for it in json.load(open(task_json)) if it["task"] in tasks]


def load_samples(task_json: str, video_dir: str, tasks: Iterable[str] = ALL_TASKS, sample_ids: Optional[Iterable] = None) -> List[OVOSample]:
    ids = {int(s) for s in sample_ids} if sample_ids else None
    out: List[OVOSample] = []
    for it in load_items(task_json, tasks):
        if ids is not None and int(it["id"]) not in ids:
            continue
        task = it["task"]
        if task in MC_TASKS:
            out.append(OVOSample(id=int(it["id"]), video=it["video"], task=task,
                                 prompt=ovo_build_prompt(task, it["question"], it["options"], None, None),
                                 clip_path=os.path.join(video_dir, "chunked_videos", f"{it['id']}.mp4"),
                                 gold=chr(65 + int(it["gt"])), kind="mc", realtime=float(it.get("realtime", 0) or 0),
                                 n_options=len(it["options"])))
        else:
            for j, ti in enumerate(it.get("test_info", [])):
                if task == "REC":
                    gold, kind, tflag = str(ti["count"]), "rec", None
                else:
                    tflag = int(ti["type"]); gold, kind = ("No" if tflag == 0 else "Yes"), "yesno"
                out.append(OVOSample(id=int(it["id"]), video=it["video"], task=task,
                                     prompt=ovo_build_prompt(task, None, None, it, j),
                                     clip_path=os.path.join(video_dir, "chunked_videos", f"{it['id']}_{j}.mp4"),
                                     gold=gold, kind=kind, sub_index=j, type_flag=tflag, realtime=float(ti.get("realtime", 0) or 0)))
    return out


def row_for(sample: OVOSample, response: str, extra: Optional[dict] = None) -> dict:
    row = {"id": sample.id, "video": sample.video, "task": sample.task, "question": sample.prompt, "response": response,
           "ground_truth": sample.gold}
    if sample.sub_index is not None:
        row["sub_index"] = sample.sub_index
    if sample.type_flag is not None:
        row["type"] = sample.type_flag
    if extra:
        row.update(extra)
    return row


def score_row(row: dict) -> Optional[int]:
    task = row.get("task")
    if task in MC_TASKS:
        return ovo_score_mc(row.get("response"), str(row["ground_truth"]))
    if task == "REC":
        return ovo_score_rec(row.get("response"), row["ground_truth"])
    if task in ("SSR", "CRR"):
        return ovo_score_yes_no(row.get("response"), int(row["type"]))
    return None


def score_rows(rows: List[dict]) -> Dict[str, object]:
    """Official aggregation: task accuracies, category averages, overall = (backward + realtime + forward) / 3."""
    per_task: Dict[str, List[int]] = {}
    for r in rows:
        s = score_row(r)
        if s is None:
            continue
        per_task.setdefault(r["task"], []).append(s)
    task_acc = {t: 100.0 * sum(v) / len(v) for t, v in per_task.items() if v}
    cats = {"realtime": REALTIME_TASKS, "backward": BACKWARD_TASKS, "forward": FORWARD_TASKS}
    cat_avg = {}
    for c, ts in cats.items():
        present = [task_acc[t] for t in ts if t in task_acc]
        cat_avg[c] = sum(present) / len(present) if present else None
    overall = sum(v or 0.0 for v in cat_avg.values()) / 3.0
    return {"tasks": task_acc, "categories": cat_avg, "overall": overall, "n": sum(len(v) for v in per_task.values()),
            "note": "overall divides by 3 even when a category is absent (official convention); the MC-only mean is "
                    + ("%.2f" % (sum(task_acc[t] for t in MC_TASKS if t in task_acc) / max(1, len([t for t in MC_TASKS if t in task_acc]))))}
