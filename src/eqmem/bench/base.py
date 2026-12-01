"""One interface over the five benchmarks.

Every benchmark module exposes `load(data_dir, ...) -> List[Question]`, `finish_row(question, response, row) -> row`
(adds the benchmark's own fields and the 0/1 `correct`) and `aggregate(rows) -> dict` (the official score). A `Question`
is what a reader needs: the clip, the ask time, the prompt, the answer labels whose first-token probabilities are logged,
and the identifiers that rows, traces and statistics are keyed by.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Question:
    bench: str                        # ovobench | streamingbench | videomme | mlvu | longvideobench
    uid: str                          # unique inside the benchmark: the key of rows and traces
    video_id: str                     # the statistical cluster (questions of one video are not independent)
    clip_path: str
    t_q: Optional[float]              # ask time in seconds on the clock of the file; None: the file ends at the ask time
    prompt: str
    gold: str
    labels: Optional[List[str]]       # answer labels (None for counting / open answers)
    task: str                         # sub-task of the benchmark
    group: str                        # reporting split: OVO-RT | OVO-BT | OVO-FW | SB | VMME-short | ... | MLVU | LVB
    meta: dict = field(default_factory=dict)
    raw: object = None                # the benchmark's own sample object

    def base_row(self, response: str) -> dict:
        return {"key": self.uid, "bench": self.bench, "video_id": self.video_id, "task": self.task, "group": self.group,
                "gold": self.gold, "response": response, **self.meta}


_LETTER = re.compile(r"[\(\[]?\b([A-H])\b[\)\]\.:]?")


def extract_letter(response: Optional[str], n_options: int = 4) -> Optional[str]:
    """The option letter a response commits to: the first standalone capital letter within the option range, after the
    usual answer prefixes are removed (the rule of the benchmarks' reference scorers for letter-only prompts)."""
    if not response:
        return None
    s = response.strip()
    for prefix in ("The best answer is", "The correct answer is", "The answer is", "The answer", "The best option is",
                   "The correct option is", "Best answer:", "Best option:", "Answer:", "Option:"):
        s = s.replace(prefix, "")
    valid = {chr(65 + i) for i in range(max(int(n_options), 1))}
    for m in _LETTER.finditer(s):
        if m.group(1) in valid:
            return m.group(1)
    return None
