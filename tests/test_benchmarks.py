"""The benchmark registry and the offline adapters, on small synthetic annotation files in the published layouts."""

import json
import os

import pytest

from eqmem import bench
from eqmem.bench import extract_letter, longvideobench, mlvu, videomme


def test_extract_letter():
    assert extract_letter("A") == "A" and extract_letter("(B) the red car") == "B" and extract_letter("C. foo") == "C"
    assert extract_letter("The best answer is: D") == "D" and extract_letter("Best option: (A)") == "A"
    assert extract_letter("A book is on the table") == "A"                           # the reference scorers do the same
    assert extract_letter("E", n_options=4) is None and extract_letter("E", n_options=5) == "E"
    assert extract_letter("") is None and extract_letter(None) is None and extract_letter("no idea") is None


def test_videomme_adapter(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    root = tmp_path / "Video-MME"
    (root / "videomme").mkdir(parents=True); (root / "data").mkdir()
    rows = [{"video_id": "001", "duration": d, "domain": "Knowledge", "sub_category": "x", "url": "", "videoID": f"vid{i}",
             "question_id": f"{i:03d}-1", "task_type": "Counting Problem", "question": "How many?",
             "options": ["A. 1", "B. 2", "C. 3", "D. 4"], "answer": "B"} for i, d in enumerate(["short", "medium", "long", "long"])]
    pd.DataFrame(rows).to_parquet(root / "videomme" / "test-00000-of-00001.parquet")
    open(root / "data" / "vid1.MP4", "w").close()
    qs = bench.load("videomme", str(tmp_path))
    assert len(qs) == 4 and qs[0].group == "VMME-short" and qs[0].labels == ["A", "B", "C", "D"] and qs[0].t_q is None
    assert qs[1].clip_path.endswith("vid1.MP4") and qs[0].clip_path.endswith("vid0.mp4")
    assert qs[0].prompt == (videomme.PROMPT + "\nHow many?\nA. 1\nB. 2\nC. 3\nD. 4\nThe best answer is:")
    done = [bench.finish_row(q, r) for q, r in zip(qs, ["B", "B.", "A", "(B)"])]
    assert [r["correct"] for r in done] == [1, 1, 0, 1] and done[0]["key"] == "000-1" and done[0]["duration"] == "short"
    score = bench.aggregate("videomme", done)
    assert score["short"] == 100.0 and score["long"] == 50.0 and score["all"] == 75.0
    assert len(bench.load("videomme", str(tmp_path), ids=["002-1"])) == 1
    assert bench.protocol_of("videomme") == "offline" and bench.protocol_of("ovobench") == "online"


def test_mlvu_adapter(tmp_path):
    root = tmp_path / "MLVU" / "MLVU"
    (root / "json").mkdir(parents=True)
    for tf in mlvu.TASK_FILES:
        task = tf.split("_", 1)[1]
        items = [{"video": f"{task}_{i}.mp4", "duration": 300, "question": f"q{i}?", "candidates": ["red", "green", "blue", "pink"],
                  "answer": "blue", "question_type": task} for i in range(2)]
        json.dump(items, open(root / "json" / f"{tf}.json", "w"))
    qs = bench.load("mlvu", str(tmp_path))
    assert len(qs) == 14 and qs[0].gold == "C" and qs[0].uid == "plotQA:0" and qs[0].video_id == "1_plotQA/plotQA_0.mp4"
    assert qs[0].clip_path == os.path.join(str(root), "video", "1_plotQA", "plotQA_0.mp4")
    assert qs[0].prompt == mlvu.SYSTEM + "Question: q0?\nOptions:\n(A) red\n(B) green\n(C) blue\n(D) pink\nOnly give the best option.\nBest option: ("
    rows = [bench.finish_row(q, "C)" if q.task != "count" else "A)") for q in qs]
    score = bench.aggregate("mlvu", rows)
    assert score["tasks"]["count"] == 0.0 and score["tasks"]["ego"] == 100.0 and score["M-Avg"] == pytest.approx(600.0 / 7)
    assert len(bench.load("mlvu", str(tmp_path), tasks=["needle"])) == 2


def test_longvideobench_adapter(tmp_path):
    root = tmp_path / "LongVideoBench"
    root.mkdir()
    items = [{"id": f"q{i}", "video_id": f"v{i // 2}", "video_path": f"v{i // 2}.mp4", "question": "What happens?",
              "candidates": ["a", "b", "c", "d", "e"][: 4 + i % 2], "correct_choice": i % 4, "question_category": "T2E",
              "duration_group": [15, 60, 600, 3600][i % 4], "duration": 100.0} for i in range(4)]
    json.dump(items, open(root / "lvb_val.json", "w"))
    qs = bench.load("longvideobench", str(tmp_path))
    assert [q.gold for q in qs] == ["A", "B", "C", "D"] and qs[1].labels == ["A", "B", "C", "D", "E"] and qs[0].group == "LVB"
    assert qs[0].prompt == "What happens?\nA. a\nB. b\nC. c\nD. d\n" + longvideobench.POST + "\n"
    rows = [bench.finish_row(q, r) for q, r in zip(qs, ["A", "B", "A", "D. d"])]
    score = bench.aggregate("longvideobench", rows)
    assert score["val"] == 75.0 and score["duration_600"] == 0.0 and score["n"] == 4
    assert longvideobench._candidates({"option0": "x", "option1": "y", "option2": "N/A"}) == ["x", "y"]


def test_registry_rejects_unknown_benchmarks():
    with pytest.raises(KeyError):
        bench.load("nope", ".")
