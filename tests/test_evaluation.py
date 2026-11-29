import numpy as np

from hsi_ad.evaluation.metrics import region_purity, segmentation_metrics
from hsi_ad.evaluation.stats import holm, paired_test, variance_components


def test_metrics_on_known_confusion():
    y = np.array([1, 1, 1, 1, 2, 2])
    p = np.array([1, 1, 1, 2, 2, 2])
    m = segmentation_metrics(y, p, 2)
    assert np.isclose(m["oa"], 5 / 6)
    assert np.isclose(m["aa"], (0.75 + 1.0) / 2)
    assert np.isclose(m["miou"], (3 / 4 + 2 / 3) / 2)
    f1 = [2 * 1 * 0.75 / 1.75, 2 * (2 / 3) * 1 / (5 / 3)]
    assert np.allclose(m["per_class_f1"], f1)
    assert np.isclose(m["mf1"], np.mean(f1))


def test_purity_is_upper_bound_on_one_label_per_region():
    y = np.array([1, 1, 2, 2, 2, 1])
    r = np.array([1, 1, 1, 2, 2, 2])
    assert np.isclose(region_purity(y, r), 4 / 6)


def test_paired_test_df4_critical_value():
    res = paired_test([0.8, 0.82, 0.81, 0.83, 0.85], [0.7, 0.71, 0.72, 0.7, 0.73])
    assert res["df"] == 4 and abs(res["t_crit"] - 2.132) < 1e-3
    assert res["significant_t"] and res["effect"] == "large"


def test_deterministic_pairs_have_undefined_t():
    res = paired_test([0.8] * 5, [0.7] * 5)
    assert np.isnan(res["t"])


def test_holm_step_down():
    assert holm([0.001, 0.02, 0.04, 0.3], 0.05) == [True, False, False, False]
    assert holm([0.01, 0.012, 0.013], 0.05) == [True, True, True]


def test_variance_components():
    g = np.array([[0.8, 0.8], [0.9, 0.9]])
    v = variance_components(g)
    assert v["within_split_sd"] == 0 and v["across_split_sd"] > 0
