"""Conformal risk control of the deferral threshold, and the confidence features of a pass."""

import math

import pytest
import torch

from eqmem.conformal import (answer_distribution, confidence_features, confidence_score, crc_report, crc_threshold, harm_gain_correct)


def test_crc_threshold_matches_its_definition():
    scores = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
    harms = [1, 0, 1, 0, 0, 0, 0, 0, 0]
    n = len(scores)
    for alpha in (0.12, 0.2, 0.25, 0.35, 0.5):
        lam = crc_threshold(scores, harms, alpha)
        feasible = lambda v: (n / (n + 1)) * sum(h for s, h in zip(scores, harms) if s > v) / n + 1 / (n + 1) <= alpha  # noqa: E731
        assert feasible(lam)
        lower = [v for v in [float("-inf")] + sorted(scores) if v < lam]
        assert all(not feasible(v) for v in lower), (alpha, lam)                 # it is the smallest feasible threshold
    assert crc_threshold(scores, harms, 0.05) == float("inf")                    # n too small to certify anything: never defer
    assert crc_threshold(scores, [0] * n, 0.2) == float("-inf")                  # deferring never hurts: always defer
    assert crc_threshold(scores, harms, 0.3) <= crc_threshold(scores, harms, 0.2)  # a looser alpha defers at least as often


def test_crc_threshold_handles_ties_and_fractional_harm():
    scores = [0.5] * 6 + [0.2] * 6
    harms = [0.5] * 6 + [0.0] * 6
    lam = crc_threshold(scores, harms, alpha=0.2)
    assert lam == 0.5                                                             # deferring the tied block would cost 0.25 + 1/13
    rep = crc_report(scores, harms, [0.0] * 12, lam)
    assert rep["harm"] == 0.0 and rep["deferral_rate"] == 0.0


def test_crc_controls_the_harm_of_a_fresh_exchangeable_question():
    """Monte Carlo check of Theorem 1: calibrate on n questions, test on one more from the same distribution."""
    g = torch.Generator().manual_seed(0)
    alpha, n, trials = 0.1, 150, 1500
    test_harm = []
    for _ in range(trials):
        s = torch.rand(n + 1, generator=g)
        h = (torch.rand(n + 1, generator=g) < 0.45 * s).float()                 # deferring high-score questions is riskier here
        lam = crc_threshold(s[:n].tolist(), h[:n].tolist(), alpha)
        test_harm.append(float(h[n]) * float(s[n] > lam))
    mean = sum(test_harm) / trials
    se = math.sqrt(max(mean * (1 - mean), 1e-9) / trials)
    assert mean <= alpha + 3 * se, (mean, se)
    assert mean >= 0.5 * alpha                                                   # and it is not vacuous: the budget is used


def test_harm_gain_and_confidence():
    cw = torch.tensor([1, 1, 0, 0]); cm = torch.tensor([1, 0, 1, 0])
    harm, gain = harm_gain_correct(cw, cm)
    assert harm.tolist() == [0, 1, 0, 0] and gain.tolist() == [0, 0, 1, 0]
    logits = torch.zeros(50); logits[3] = 5.0; logits[7] = 4.0
    c = confidence_features(logits, {"A": [3], "B": [7], "C": [9, 10], "D": [11]})
    assert c.shape == (4,) and c[3] == 1.0 and 0 < c[0] < 1 and 0 <= c[2] <= 1
    assert abs(float(answer_distribution(logits, {"A": [3], "B": [7]}).sum()) - 1.0) < 1e-6
    open_ended = confidence_features(logits)                                      # no labels: the top-k next-token distribution
    assert open_ended[3] == 0.0 and float(confidence_score(open_ended)) == pytest.approx(1 - float(open_ended[0]))
