"""Ch. 9: the pool of 98 detectors, the F-score, ILS and the Taguchi plan."""
import numpy as np
import pandas as pd

from hsi_ad.evaluation.stats import paired_wilcoxon
from hsi_ad.experiments import edge_pool, report
from hsi_ad.paradigms.edge_detection import pool
from hsi_ad.utils import load_config

CFG = load_config("edge_pool")
FAMILIES = CFG["pool"]


def _score(c):
    """Deterministic score with a single best configuration."""
    order = pool.configurations(FAMILIES)
    return 0.5 + order.index(c) / 200


def test_the_pool_has_98_configurations():
    c = pool.configurations(FAMILIES)
    assert len(c) == len(set(c)) == 98
    assert [sum(x[0] == f for x in c) for f in FAMILIES] == [48, 8, 18, 24]


def test_maps_are_binary(prepared):
    for f in FAMILIES:
        c = [x for x in pool.configurations(FAMILIES) if x[0] == f]
        for x in (c[0], c[-1]):
            m = pool.detect(x, prepared.pc1_u8)
            assert m.shape == prepared.pc1_u8.shape and set(np.unique(m)) <= {0.0, 1.0}


def test_f_score():
    y = np.array([1, 1, 0, 0])
    assert pool.f_score(np.array([0.9, 0.8, 0.2, 0.1]), y) == 1.0
    assert np.isclose(pool.f_score(np.full(4, 0.5), y), 2 / 3)          # every pair predicted 1


def test_perturbation_levels(rng):
    c = ("canny", 1.0, 25, 150)
    for _ in range(50):
        p = pool.perturb(FAMILIES, c, rng, 1.0)
        assert p[0] == "canny" and sum(a != b for a, b in zip(p, c)) == 2
        assert pool.perturb(FAMILIES, c, rng, 0.0)[0] != "canny"


def test_ils_is_repeatable_and_never_gets_worse():
    a, b = (pool.ils(FAMILIES, _score, np.random.default_rng(1), **CFG["hla"]["ils"]) for _ in range(2))
    assert a == b and len(a.history) > CFG["hla"]["ils"]["patience"]
    assert all(x <= y for x, y in zip(a.history, a.history[1:])) and a.score == a.history[-1] == _score(a.configuration)


def test_taguchi_tries_every_detector_four_times():
    chosen, family, runs = pool.taguchi(FAMILIES, _score)
    assert len(runs) == 16 and all(sum(r["design"][0] == f for r in runs) == 4 for f in FAMILIES)
    assert chosen in pool.configurations(FAMILIES) and chosen[0] == max(family, key=family.get)


def test_report_has_one_uncorrected_comparison(rng):
    assert edge_pool.METHODS == ("HED", "ILS-HED")
    a = rng.normal(80, 1, 30)
    b = a + rng.normal(0.4, 1, 30)
    d = pd.DataFrame([{"dataset": "x", "run": r, "method": m, **{k: v[r] for k in report.MEASURES["edge_pool"]}}
                      for m, v in (("HED", a), ("ILS-HED", b)) for r in range(30)])
    t = report.tests(d, "edge_pool", "none")
    assert len(t) == 4 and set(zip(t["a"], t["b"])) == {("HED", "ILS-HED")}
    assert np.allclose(t["p"], paired_wilcoxon(b, a, "zsplit"))


def test_ils_ends_in_a_local_optimum():
    c = ("canny", 0.5, 25, 150)
    around = pool.neighbours(FAMILIES, c)
    assert set(around) == {("canny", 1.0, 25, 150), ("canny", 0.5, 10, 150), ("canny", 0.5, 50, 150),
                           ("canny", 0.5, 25, 100), ("canny", 0.5, 25, 200)}
    for seed in range(5):
        r = pool.ils(FAMILIES, _score, np.random.default_rng(seed), **CFG["hla"]["ils"])
        assert all(_score(n) <= r.score for n in pool.neighbours(FAMILIES, r.configuration))
