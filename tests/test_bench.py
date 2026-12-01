"""Benchmark prompts and scoring rules."""

import json

from eqmem.bench import ovobench, streamingbench
from eqmem.bench.prompts import ovo_build_prompt, sb_extract_answer, sb_format_prompt, sb_time_to_seconds


def test_ovo_prompt_and_scores(tmp_path):
    items = [
        {"id": 0, "task": "EPM", "video": "v0.mp4", "realtime": 10, "question": "What?", "options": ["a", "b", "c", "d"], "gt": 2},
        {"id": 1, "task": "OCR", "video": "v1.mp4", "realtime": 5, "question": "Text?", "options": ["x", "y"], "gt": 0},
        {"id": 2, "task": "REC", "video": "v2.mp4", "activity": "jump", "test_info": [{"realtime": 3, "count": 2}, {"realtime": 6, "count": 4}]},
        {"id": 3, "task": "SSR", "video": "v3.mp4", "test_info": [{"realtime": 3, "step": "cut", "type": 1}]},
        {"id": 4, "task": "CRR", "video": "v4.mp4", "question": "enough?", "answer": "x", "test_info": [{"realtime": 3, "type": 0}]},
    ]
    tj = tmp_path / "ovo.json"; tj.write_text(json.dumps(items))
    samples = ovobench.load_samples(str(tj), str(tmp_path))
    assert len(samples) == 1 + 1 + 2 + 1 + 1
    mc = samples[0]
    assert "A. a; B. b; C. c; D. d;" in mc.prompt and mc.gold == "C" and mc.clip_path.endswith("chunked_videos/0.mp4".replace("/", mc.clip_path[-21]))
    rec = [s for s in samples if s.task == "REC"][1]
    assert rec.clip_path.endswith("2_1.mp4") and rec.gold == "4" and "How many times did they jump?" in rec.prompt
    rows = [ovobench.row_for(samples[0], "The answer is C"), ovobench.row_for(samples[1], "B"),
            ovobench.row_for(samples[2], "2"), ovobench.row_for(samples[3], "about 4 times"),
            ovobench.row_for(samples[4], "Yes"), ovobench.row_for(samples[5], "N")]
    assert [ovobench.score_row(r) for r in rows] == [1, 0, 1, 1, 1, 1]
    sc = ovobench.score_rows(rows)
    assert sc["tasks"]["EPM"] == 100.0 and sc["tasks"]["OCR"] == 0.0 and sc["tasks"]["REC"] == 100.0
    assert sc["categories"]["backward"] == 100.0 and sc["categories"]["realtime"] == 0.0 and sc["categories"]["forward"] == 100.0
    assert abs(sc["overall"] - 200.0 / 3) < 1e-9
    assert ovo_build_prompt("EPM", "q", ["a"], None, None).strip().startswith("Question: q")


def test_sb_prompt_extract_and_scores(tmp_path):
    import pandas as pd
    df = pd.DataFrame([
        {"question_id": "real_sample_12_q1", "task_type": "Object Perception", "question": "Which?", "options": "['A. cat', 'B. dog', 'C. cow', 'D. owl']", "answer": "B", "time_stamp": "00:01:05"},
        {"question_id": "real_sample_12_q2", "task_type": "Object Perception", "question": "Which?", "options": "['cat', 'dog']", "answer": "A", "time_stamp": "01:00:00"},
        {"question_id": "real_sample_7_q1", "task_type": "Text-Rich", "question": "Say", "options": None, "answer": "x", "time_stamp": "00:00:30"},
    ])
    csv = tmp_path / "sb.csv"; df.to_csv(csv, index=False)
    samples = streamingbench.load_samples(str(csv), str(tmp_path))
    assert samples[0].t_q == 65 and samples[1].t_q == 3600 and samples[0].sample_id == "12" and samples[0].video_id == "sample_12"
    assert "A. cat\nB. dog\nC. cow\nD. owl" in samples[0].prompt and "A. cat\nB. dog" in samples[1].prompt
    assert samples[0].clip_path.endswith("video.mp4") and "sample_12" in samples[0].clip_path
    assert not samples[2].has_options and "Answer:" in samples[2].prompt
    assert sb_extract_answer("The best option is B") == "B" and sb_extract_answer("(C)") == "C" and sb_extract_answer("D") == "D" and sb_extract_answer("none") == ""
    rows = [streamingbench.row_for(samples[0], "B."), streamingbench.row_for(samples[1], "I think option B"), streamingbench.row_for(samples[2], "free text")]
    assert rows[0]["correct"] is True and rows[1]["correct"] is False and rows[2]["correct"] is None
    sc = streamingbench.score_rows(rows)
    assert sc["overall"]["total"] == 2 and sc["overall"]["correct"] == 1 and sc["Object Perception"]["accuracy"] == 50.0
    assert sb_time_to_seconds("00:02:03") == 123
    assert "Question: q" in sb_format_prompt("q", "['a','b']")
