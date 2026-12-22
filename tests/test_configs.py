"""The configuration files state the numbers of the thesis."""
import numpy as np

from hsi_ad.data.datasets import DATASETS
from hsi_ad.hla import DesignSpace
from hsi_ad.paradigms.edge_detection.classical import settings_from_config
from hsi_ad.paradigms.watershed import PC1_OPERATORS
from hsi_ad.utils import load_config


def test_four_scenes():
    c = load_config("datasets")
    assert list(c) == DATASETS == ["indian_pines", "pavia_university", "salinas_valley", "botswana"]
    assert [c[d]["labelled"] for d in DATASETS] == [10249, 42776, 54129, 3248]
    assert set(load_config("reference")) == set(DATASETS)


def test_protocol():
    c = load_config("protocol")
    assert c["splits"] == {"test_runs": 30, "train_fraction": 0.10, "minimum_per_class": 10}
    assert (c["design_split"]["seed"], c["design_split"]["inner_seed"]) == (42, 7)
    assert load_config("region_growing")["fitness"]["group_seed"] == 11


def test_design_space_sizes():
    mlt, ws = load_config("thresholding"), load_config("watershed")["design_space"]
    assert DesignSpace.from_config(mlt["design_space"]).size() == 2500
    n = {k: len(v) for k, v in ws.items()}
    multiband = sum(g not in PC1_OPERATORS for g in ws["g"])
    assert n["sigma"] * (n["g"] - multiband + multiband * n["m"]) * n["h"] * n["c"] * n["A"] == 14000
    s = settings_from_config(load_config("edge_detection")["detectors"])
    assert np.prod([len(v) + 1 for v in s.values()]) == 7000


def test_edge_taguchi_levels_are_the_settings_of_the_thesis():
    c = load_config("edge_detection")
    s, f = settings_from_config(c["detectors"]), c["baseline"]["factors"]
    chosen = {k: [s[k][i - 1] for i in v[1:]] for k, v in f.items()}
    assert chosen["canny"] == [(30, 90, 3), (50, 150, 5), (75, 225, 7)]
    assert chosen["sobel"] == chosen["laplacian"] == [3, 5, 9]
    assert chosen["gabor"] == [(4, 4, 1.0), (8, 8, 1.0), (12, 16, 1.0)]
    assert s["gabor"][4] == (4, 8, 1.0)            # gene value 5, the example of Ch. 9


def test_llm_budget():
    c = load_config("region_growing")["llm"]
    assert 1 + c["offspring"] * c["generations"] == 25 and c["searches"] == 3
