import numpy as np

from eqmem.stats import clustered_bootstrap, cluster_robust_mcnemar, min_detectable_difference, holm, paired_randomisation_test


def test_randomisation_test_detects_a_real_difference_and_not_noise():
    rng = np.random.default_rng(2)
    vids = [f"v{i // 5}" for i in range(500)]
    b = rng.random(500) < 0.6
    a = b.copy(); a[(rng.random(500) < 0.15) & ~b] = True
    assert paired_randomisation_test(a.astype(int), b.astype(int), vids, n_perm=2000)["p"] < 0.01
    c = b.copy()
    flip = rng.random(500) < 0.1
    c[flip] = ~c[flip]
    r = paired_randomisation_test(c.astype(int), b.astype(int), vids, n_perm=2000)
    assert r["p"] > 0.05 and r["n_videos"] == 100


def test_clustered_bootstrap_sign():
    rng = np.random.default_rng(0)
    vids = [f"v{i // 5}" for i in range(500)]
    b = rng.random(500) < 0.6
    a = b.copy(); flip = rng.random(500) < 0.1; a[flip & ~b] = True
    res = clustered_bootstrap(a.astype(int), b.astype(int), vids, n_boot=500)
    assert res["diff"] > 0 and res["ci_low"] > 0


def test_mcnemar_and_holm():
    rng = np.random.default_rng(1)
    vids = [f"v{i // 5}" for i in range(400)]
    a = rng.random(400) < 0.7; b = rng.random(400) < 0.7
    r = cluster_robust_mcnemar(a.astype(int), b.astype(int), vids)
    assert 0 <= r["p"] <= 1
    adj, rej = holm([0.01, 0.04, 0.2])
    assert adj[0] <= adj[1] <= adj[2]


def test_single_run_ci_calibration_and_bins():
    from eqmem.stats import binned_means, brier_score, expected_calibration_error, reliability_table, single_cluster_bootstrap
    rng = np.random.default_rng(3)
    vids = [f"v{i // 5}" for i in range(500)]
    c = (rng.random(500) < 0.7).astype(int)
    s = single_cluster_bootstrap(c, vids, n_boot=1000)
    assert s["ci_low"] < s["mean"] < s["ci_high"] and abs(s["mean"] - 100 * c.mean()) < 1e-9 and s["n_videos"] == 100
    # perfectly calibrated confidences -> small ECE; over-confident -> large
    conf = rng.uniform(0.5, 1.0, 2000); hit = (rng.random(2000) < conf).astype(int)
    assert expected_calibration_error(conf, hit) < 0.05
    assert expected_calibration_error(np.full(2000, 0.99), hit) > 0.2
    assert abs(brier_score([1.0, 0.5], [1, 1]) - 0.125) < 1e-9
    tab = reliability_table(conf, hit, n_bins=5)
    assert sum(r["n"] for r in tab) == 2000 and all(0 <= r["accuracy"] <= 1 for r in tab)
    b = binned_means([10, 70, 130, 400], [1, 0, 1, 1], [0, 60, 120, 300, 1e9])
    assert [r["n"] for r in b] == [1, 1, 1, 1] and b[1]["mean"] == 0.0


def test_mdd_matches_paper_order_of_magnitude():
    mdd = min_detectable_difference(2500, 0.2, design_effect=1.5)
    assert 2.0 < mdd < 3.5
