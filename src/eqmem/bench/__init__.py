"""Benchmarks: OVO-Bench and StreamingBench (online), Video-MME, MLVU and LongVideoBench (offline).

    questions = bench.load("ovobench", data_dir)             # List[Question]
    row = bench.finish_row(q, response, q.base_row(response))  # adds the benchmark's fields and `correct`
    score = bench.aggregate("ovobench", rows)                 # the official aggregation

Layout under `data_dir` (see experiments.md for the download commands):
    OVO-Bench/data/{ovo_bench_new.json, chunked_videos/<id>.mp4}
    StreamingBench/{StreamingBench/Real_Time_Visual_Understanding.csv, data/real/sample_<n>/video.mp4}
    Video-MME/{videomme/test-00000-of-00001.parquet, data/<videoID>.mp4}
    MLVU/MLVU/{json/<n>_<task>.json, video/<n>_<task>/<file>}
    LongVideoBench/{lvb_val.json, videos/<file>}
"""

from __future__ import annotations

import os
from typing import Dict, Iterable, List, Optional

from . import longvideobench, mlvu, ovobench, streamingbench, videomme
from .base import Question, extract_letter

ONLINE = ("ovobench", "streamingbench")
OFFLINE = ("videomme", "mlvu", "longvideobench")
NAMES = ONLINE + OFFLINE

OVO_TASK_ALIASES = {"realtime": ovobench.REALTIME_TASKS, "backward": ovobench.BACKWARD_TASKS, "forward": ovobench.FORWARD_TASKS,
                    "mc": ovobench.MC_TASKS, "all": ovobench.ALL_TASKS}


def protocol_of(bench: str) -> str:
    return "online" if bench in ONLINE else "offline"


# ------------------------------------------------------------------------------------------ OVO-Bench
def _ovo_group(task: str) -> str:
    return "OVO-RT" if task in ovobench.REALTIME_TASKS else ("OVO-BT" if task in ovobench.BACKWARD_TASKS else "OVO-FW")


def _ovo_load(data_dir: str, ids: Optional[Iterable[str]] = None, tasks: Optional[Iterable[str]] = None, **_) -> List[Question]:
    root = os.path.join(data_dir, "OVO-Bench", "data")
    names: List[str] = []
    for t in (tasks or ["all"]):
        names += OVO_TASK_ALIASES.get(t, [t])
    samples = ovobench.load_samples(os.path.join(root, "ovo_bench_new.json"), root, names)
    keep = set(map(str, ids)) if ids is not None else None
    out = []
    for s in samples:
        if keep is not None and s.key not in keep and str(s.id) not in keep:
            continue
        out.append(Question(bench="ovobench", uid=s.key, video_id=str(s.video), clip_path=s.clip_path, t_q=None, prompt=s.prompt,
                            gold=s.gold, labels=s.answer_labels(), task=s.task, group=_ovo_group(s.task), raw=s))
    return out


def _ovo_finish(q: Question, response: str, row: dict) -> dict:
    row.update(ovobench.row_for(q.raw, response))
    s = ovobench.score_row(row)
    row["correct"] = None if s is None else int(s)
    return row


# ------------------------------------------------------------------------------------------ StreamingBench
def _sb_load(data_dir: str, ids: Optional[Iterable[str]] = None, **_) -> List[Question]:
    import pandas as pd
    root = os.path.join(data_dir, "StreamingBench")
    csv = os.path.join(root, "StreamingBench", "Real_Time_Visual_Understanding.csv")
    samples = streamingbench.load_samples(csv, os.path.join(root, "data", "real"))
    clue = {str(r["question_id"]): str(r.get("temporal_clue_type", "")) for r in pd.read_csv(csv).to_dict("records")}
    keep = set(map(str, ids)) if ids is not None else None
    out = []
    for s in samples:
        if keep is not None and s.question_id not in keep:
            continue
        out.append(Question(bench="streamingbench", uid=s.question_id, video_id=s.video_id, clip_path=s.clip_path, t_q=float(s.t_q),
                            prompt=s.prompt, gold=s.answer, labels=s.answer_labels(), task=s.task_type, group="SB",
                            meta={"clue": clue.get(s.question_id, "")}, raw=s))
    return out


def _sb_finish(q: Question, response: str, row: dict) -> dict:
    row.update(streamingbench.row_for(q.raw, response))
    row["correct"] = None if row.get("correct") is None else int(bool(row["correct"]))
    return row


# ------------------------------------------------------------------------------------------ registry
_LOAD = {"ovobench": _ovo_load, "streamingbench": _sb_load, "videomme": videomme.load, "mlvu": mlvu.load, "longvideobench": longvideobench.load}
_FINISH = {"ovobench": _ovo_finish, "streamingbench": _sb_finish, "videomme": videomme.finish_row, "mlvu": mlvu.finish_row,
           "longvideobench": longvideobench.finish_row}
_AGG = {"ovobench": ovobench.score_rows, "streamingbench": streamingbench.score_rows, "videomme": videomme.aggregate,
        "mlvu": mlvu.aggregate, "longvideobench": longvideobench.aggregate}


def load(bench: str, data_dir: str, ids: Optional[Iterable[str]] = None, tasks: Optional[Iterable[str]] = None) -> List[Question]:
    if bench not in _LOAD:
        raise KeyError(f"unknown benchmark {bench!r}; choose from {NAMES}")
    return _LOAD[bench](data_dir, ids=ids, tasks=tasks)


def finish_row(q: Question, response: str, row: Optional[dict] = None) -> dict:
    return _FINISH[q.bench](q, response, row if row is not None else q.base_row(response))


def aggregate(bench: str, rows: List[dict]) -> Dict[str, object]:
    return _AGG[bench](rows)


__all__ = ["Question", "extract_letter", "load", "finish_row", "aggregate", "protocol_of", "NAMES", "ONLINE", "OFFLINE"]
