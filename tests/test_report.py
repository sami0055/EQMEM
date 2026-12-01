"""Reporting: official metric conventions, the cross-fitted and the held-out deferral, and the summary of a run directory."""

import json
import os

import numpy as np
import pytest

from eqmem import report


def _write(run, bench, name, rows):
    d = os.path.join(run, bench, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "rows.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_ovo_metrics_follow_the_official_convention():
    rows = ([{"task": "OCR", "correct": 1}] * 3 + [{"task": "OCR", "correct": 0}] + [{"task": "ACR", "correct": 0}] * 2
            + [{"task": "EPM", "correct": 1}] * 2 + [{"task": "REC", "correct": 1}, {"task": "REC", "correct": 0}])
    m = report.metrics("ovobench", rows)
    assert m["OCR"] == 75.0 and m["ACR"] == 0.0 and m["RT"] == 37.5            # mean of the task accuracies, not of the questions
    assert m["BT"] == 100.0 and m["FW"] == 50.0 and m["overall"] == pytest.approx((37.5 + 100 + 50) / 3) and m["RTBT"] == 68.75
    assert "overall" not in report.metrics("ovobench", rows[:8])               # no forward rows: no three-track overall


def test_other_benchmark_metrics():
    sb = [{"task": "Object Perception", "correct": 1, "clue": "Prior"}, {"task": "Counting", "correct": 0, "clue": "Concurrent"},
          {"task": "Counting", "correct": 1, "clue": "Concurrent"}]
    m = report.metrics("streamingbench", sb)
    assert m["OP"] == 100.0 and m["CT"] == 50.0 and m["avg"] == pytest.approx(200 / 3) and m["Prior"] == 100.0
    v = report.metrics("videomme", [{"duration": "short", "correct": 1}, {"duration": "long", "correct": 0}, {"duration": "long", "correct": 1}])
    assert v["short"] == 100.0 and v["long"] == 50.0 and v["all"] == pytest.approx(200 / 3)
    ml = report.metrics("mlvu", [{"task": "count", "correct": 0}, {"task": "ego", "correct": 1}, {"task": "ego", "correct": 1}])
    assert ml["mavg"] == 50.0
    lv = report.metrics("longvideobench", [{"duration_group": 15, "correct": 1}, {"duration_group": 3600, "correct": 0}], correct=[1.0, 0.5])
    assert lv["val"] == 75.0 and lv["d3600"] == 50.0                            # fractional correctness is accepted


def _experts(n=400, seed=0):
    rng = np.random.default_rng(seed)
    rows_p, rows_m = [], []
    for i in range(n):
        conf = float(rng.uniform(0.3, 1.0))
        ok_p = int(rng.uniform() < conf)                                         # a calibrated perception expert
        ok_m = int(rng.uniform() < 0.7)
        base = {"key": str(i), "video_id": f"v{i // 4}", "task": "OCR" if i % 2 else "EPM", "group": "OVO-RT" if i % 2 else "OVO-BT"}
        rows_p.append({**base, "correct": ok_p, "conf": [conf, 0, 0, 1], "n_kept": 1000})
        rows_m.append({**base, "correct": ok_m, "conf": [0.5, 0, 0, 1], "n_kept": 2000})
    return rows_p, rows_m


def test_cross_fitted_deferral_never_calibrates_on_the_video_it_answers():
    rows_p, rows_m = _experts()
    fold = report.video_folds([r["video_id"] for r in rows_p], 5, 0)
    by_video = {}
    for r, f in zip(rows_p, fold):
        by_video.setdefault(r["video_id"], set()).add(int(f))
    assert all(len(s) == 1 for s in by_video.values()) and set(fold.tolist()) == {0, 1, 2, 3, 4}
    d = report.deferral(rows_p, rows_m, alpha=0.05)
    ok_p = np.array([r["correct"] for r in rows_p]); ok_m = np.array([r["correct"] for r in rows_m])
    assert np.array_equal(d["correct"], np.where(d["deferred"], ok_m, ok_p))
    assert d["harm"] <= 0.05 + 0.03 and 0 < d["defer_rate"] < 1                 # the budget is respected up to sampling noise
    assert d["correct"].mean() >= ok_p.mean() - 0.05                            # the no-harm statement, with slack for noise
    assert np.array_equal(d["tokens"], 1000 + d["deferred"] * 2000)
    strict = report.deferral(rows_p, rows_m, alpha=0.01)
    assert strict["defer_rate"] <= d["defer_rate"]                              # a smaller budget looks back less often


def test_held_out_deferral_uses_one_threshold_from_the_calibration_questions():
    rows_p, rows_m = _experts()
    mask = np.arange(len(rows_p)) < 200
    d = report.deferral(rows_p, rows_m, alpha=0.05, calib_mask=mask)
    assert len(d["lambdas"]) == 1 and not d["deferred"][mask].any() and d["eval_mask"].sum() == 200
    score = np.array([report.defer_score(r) for r in rows_p])
    assert np.array_equal(d["deferred"][~mask], score[~mask] > d["lambdas"][0])


def test_summarise_a_run_directory(tmp_path):
    rows_p, rows_m = _experts(200)
    run = str(tmp_path)
    _write(run, "ovobench", "eqmem_perception", rows_p); _write(run, "ovobench", "eqmem_memory", rows_m)
    _write(run, "ovobench", "fluxmem", [{**r, "correct": int(i % 3 == 0), "n_kept": 15000} for i, r in enumerate(rows_p)])
    s = report.summarise(run, "ovobench", alpha=0.05)
    assert set(s["rows"]) == {"P", "M", "FLUX", "EQ", "ORA"} and s["n"] == 200 and s["n_videos"] == 50
    assert s["rows"]["FLUX"]["tok"] == 15.0 and 1.0 <= s["rows"]["EQ"]["tok"] <= 3.0
    assert s["rows"]["ORA"]["RTBT"] >= max(s["rows"]["P"]["RTBT"], s["rows"]["M"]["RTBT"])
    assert set(s["paired"]["EQ-FLUX"]) == {"ALL", "OVO-BT", "OVO-RT"} and "p" in s["paired"]["EQ-FLUX"]["ALL"]
    assert "ALL" in report.format_summary(s)
    half = report.summarise(run, "ovobench", alpha=0.05, calib_keys=[str(i) for i in range(100)])
    assert half["n_eval"] == 100 and half["deferral"]["protocol"] == "held-out"
    assert report.summarise(run, "mlvu") is None and report.available(run, "ovobench") == ["eqmem_memory", "eqmem_perception", "fluxmem"]
