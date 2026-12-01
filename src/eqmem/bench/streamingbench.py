"""StreamingBench (Lin et al., 2024): loading, clips, prompts and scoring.

CSV columns: question_id, task_type, question, options, answer, time_stamp (the official Real_Time_Visual_Understanding.csv /
Contextual_Understanding.csv). Clips: <video_dir>/sample_<sid>/video.mp4 with sid = question_id.split('_')[-2]; the question
is asked at time_stamp, so the model sees [0, time_stamp] (or the last W seconds when a window is used).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional

from .prompts import sb_extract_answer, sb_format_prompt, sb_time_to_seconds


@dataclass
class SBSample:
    question_id: str
    task_type: str
    prompt: str
    clip_path: str
    t_q: float
    answer: str
    has_options: bool
    sample_id: str
    n_options: Optional[int] = None

    @property
    def video_id(self) -> str:
        return f"sample_{self.sample_id}"

    def answer_labels(self) -> Optional[List[str]]:
        return [chr(65 + i) for i in range(int(self.n_options or 0))] if self.has_options and self.n_options else None


def load_samples(task_csv: str, video_dir: str) -> List[SBSample]:
    import pandas as pd
    df = pd.read_csv(task_csv)
    out: List[SBSample] = []
    for _, row in df.iterrows():
        sid = str(row["question_id"]).split("_")[-2]
        opts = row.get("options")
        has_options = not (opts is None or (isinstance(opts, float) and pd.isna(opts)) or str(opts) == "nan" or not str(opts))
        n_opt = None
        if has_options:
            try:
                n_opt = len(eval(str(opts)))  # noqa: S307 - the official loader does the same on its own CSV
            except Exception:
                n_opt = len([l for l in str(opts).split("\n") if l.strip()])
        out.append(SBSample(question_id=str(row["question_id"]), task_type=str(row["task_type"]),
                            prompt=sb_format_prompt(str(row["question"]), opts if has_options else None),
                            clip_path=os.path.join(video_dir, f"sample_{sid}", "video.mp4"),
                            t_q=float(sb_time_to_seconds(str(row["time_stamp"]))), answer=str(row["answer"]).strip(),
                            has_options=has_options, sample_id=sid, n_options=n_opt))
    return out


def row_for(sample: SBSample, response: str, extra: Optional[dict] = None) -> dict:
    if sample.has_options:
        predicted = sb_extract_answer(response)
        correct = predicted == sample.answer
    else:
        predicted, correct = response.strip(), None
    row = {"question_id": sample.question_id, "task_type": sample.task_type, "question": sample.prompt, "answer": sample.answer,
           "predicted_answer": predicted, "response": response, "has_options": sample.has_options, "correct": correct,
           "video": sample.video_id, "timestamp": sample.t_q}
    if extra:
        row.update(extra)
    return row


def score_rows(rows: List[dict]) -> Dict[str, object]:
    stats: Dict[str, Dict[str, int]] = {}
    for r in rows:
        if not r.get("has_options", True):
            continue
        t = r.get("task_type", "unknown")
        for k in ("overall", t):
            stats.setdefault(k, {"total": 0, "correct": 0})
            stats[k]["total"] += 1
            stats[k]["correct"] += int(bool(r.get("correct")))
    return {k: {"total": v["total"], "correct": v["correct"], "accuracy": 100.0 * v["correct"] / max(v["total"], 1)} for k, v in stats.items()}
