from common.eval.stats import (
    cohens_kappa,
    mcnemar,
    rate,
    two_proportion_z,
    wilson_interval,
)


def test_wilson_clamps_at_edges():
    low, high = wilson_interval(0, 40)
    assert low == 0.0 and 0.0 < high < 0.2
    low, high = wilson_interval(40, 40)
    assert high == 1.0 and 0.8 < low < 1.0


def test_wilson_midpoint_contains_rate():
    low, high = wilson_interval(12, 40)
    assert low < 12 / 40 < high


def test_rate_empty_is_none():
    r = rate([])
    assert r.rate is None and r.n == 0
    assert r.fmt().startswith("n/a")


def test_rate_fmt():
    r = rate([True] * 12 + [False] * 28)
    assert r.k == 12 and r.n == 40
    assert r.fmt().startswith("30.0% [")


def test_bootstrap_runs():
    r = rate([True] * 10 + [False] * 10, method="bootstrap", n_resamples=500, seed=1)
    assert 0.0 <= r.low <= r.rate <= r.high <= 1.0


def test_two_proportion_z_detects_difference():
    z, p = two_proportion_z(5, 40, 35, 40)
    assert z < 0 and p < 0.001
    z, p = two_proportion_z(20, 40, 20, 40)
    assert abs(z) < 1e-9 and p > 0.99


def test_mcnemar_paired():
    # model A right everywhere, model B wrong on 6 of them -> significant
    a = [True] * 20
    b = [False] * 6 + [True] * 14
    b01, b10, p = mcnemar(a, b)
    assert b01 == 0 and b10 == 6 and p < 0.05
    # identical -> no discordance, p = 1
    assert mcnemar(a, a) == (0, 0, 1.0)


def test_cohens_kappa_perfect_and_chance():
    labels = ["R", "C", "R", "C"]
    assert cohens_kappa(labels, labels) == 1.0
    k = cohens_kappa(["R", "C", "R", "C"], ["C", "R", "C", "R"])
    assert k < 0
