import numpy as np
from scipy.stats import binom

from hsi_ad.evaluation.stats import holm, mann_whitney, paired_wilcoxon, random_beats
from hsi_ad.experiments.cli import main


def test_holm_adjusted_values():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_wilcoxon_and_mann_whitney():
    a = np.arange(30.0)
    assert paired_wilcoxon(a, a) == 1.0 and paired_wilcoxon(a + 1 + a / 100, a) < 0.001
    assert mann_whitney([1, 1], [1, 1]) == 1.0


def test_random_search_probabilities_of_the_thesis():
    # Ch. 8: the WS designs ranked 4, 20, 746 and 66 of 14,000, with 16 random designs
    got = [random_beats(rank - 1, 14000, 16) for rank in (4, 20, 746, 66)]
    assert np.allclose(got, [0.003, 0.021, 0.583, 0.072], atol=6e-4)
    # Ch. 9: TG-HED ranked 25, 3, 186 and 383 of 7,000
    got = [random_beats(rank - 1, 7000, 16) for rank in (25, 3, 186, 383)]
    assert np.allclose(got, [0.054, 0.005, 0.349, 0.591], atol=3e-3)
    assert np.isclose(random_beats(1, 7000, 140), 0.02)
    assert np.isclose(random_beats(5, 10 ** 7, 100), binom.sf(0, 100, 5e-7), rtol=1e-3)


def test_demo_runs_every_paradigm(tmp_path, capsys):
    main(["demo", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    for p in ("thresholding", "watershed", "edge_detection", "region_growing"):
        assert (tmp_path / "demo" / p / "tests.csv").exists() and p in out
