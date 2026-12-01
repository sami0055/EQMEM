"""Video-MME (Fu et al., 2025), without subtitles.

Data (HF `lmms-lab/Video-MME`): `videomme/test-00000-of-00001.parquet` with columns video_id, duration (short | medium |
long), domain, sub_category, videoID, question_id, task_type, question, options (["A. ...", ...]), answer (letter); the
video zips extract to `data/<videoID>.mp4`. Prompt: the official frames-only prompt of the benchmark. Score: accuracy per
duration and over all questions (question-weighted), as on the leaderboard.
"""

from __future__ import annotations

import os
from typing import Dict, Iterable, List, Optional

from .base import Question, extract_letter

NAME = "videomme"
PROMPT = ("Select the best answer to the following multiple-choice question based on the video. "
          "Respond with only the letter (A, B, C, or D) of the correct option.")
DURATIONS = ["short", "medium", "long"]


def _video_path(root: str, video_id: str) -> str:
    for ext in ("mp4", "MP4", "mkv"):
        p = os.path.join(root, "data", f"{video_id}.{ext}")
        if os.path.exists(p):
            return p
    return os.path.join(root, "data", f"{video_id}.mp4")


def build_prompt(question: str, options: Iterable[str]) -> str:
    return PROMPT + "\n" + question + "\n" + "\n".join(str(o) for o in options) + "\nThe best answer is:"


def load(data_dir: str, ids: Optional[Iterable[str]] = None, **_) -> List[Question]:
    import pandas as pd
    root = os.path.join(data_dir, "Video-MME")
    df = pd.read_parquet(os.path.join(root, "videomme", "test-00000-of-00001.parquet"))
    keep = set(map(str, ids)) if ids is not None else None
    out: List[Question] = []
    for r in df.to_dict("records"):
        uid = str(r["question_id"])
        if keep is not None and uid not in keep:
            continue
        options = list(r["options"])
        out.append(Question(bench=NAME, uid=uid, video_id=str(r["videoID"]), clip_path=_video_path(root, str(r["videoID"])), t_q=None,
                            prompt=build_prompt(str(r["question"]), options), gold=str(r["answer"]).strip(),
                            labels=[chr(65 + i) for i in range(len(options))], task=str(r["task_type"]),
                            group=f"VMME-{r['duration']}", meta={"duration": str(r["duration"]), "domain": str(r["domain"])}))
    return out


def finish_row(q: Question, response: str, row: dict) -> dict:
    pred = extract_letter(response, len(q.labels or "ABCD"))
    row.update({"pred": pred, "correct": int(pred == q.gold)})
    return row


def aggregate(rows: List[dict]) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for d in DURATIONS:
        rs = [r for r in rows if r.get("duration") == d]
        if rs:
            out[d] = 100.0 * sum(r["correct"] for r in rs) / len(rs)
    out["all"] = 100.0 * sum(r["correct"] for r in rows) / max(len(rows), 1)
    out["n"] = len(rows)
    return out
