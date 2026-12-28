import itertools

import numpy as np
import pytest
from skimage.measure import label

from hsi_ad.data.splits import design_split, stratified_split
from hsi_ad.evaluation.metrics import accuracy, purity
from hsi_ad.paradigms import edge_detection as edge
from hsi_ad.paradigms import thresholding as mlt
from hsi_ad.paradigms import watershed as wst
from hsi_ad.paradigms.edge_detection.classical import detect, settings_from_config
from hsi_ad.regions import connected_regions, majority_vote, reconstruct
from hsi_ad.utils import load_config


# thresholding -------------------------------------------------------------------------------------

def test_kapur_and_exact_optimum_match_brute_force(rng):
    image = np.clip(np.concatenate([rng.normal(8, 2, 900), rng.normal(20, 3, 900)]), 0, 29).astype(np.uint8)
    P, S = mlt.cumulative(image)
    p = np.bincount(image, minlength=256) / image.size

    def direct(t):
        total = 0
        for a, b in zip((0, *t), (*t, 256)):
            q = p[a:b][p[a:b] > 0]
            if q.size:
                total -= (q / q.sum() * np.log(q / q.sum())).sum()
        return total

    assert np.isclose(mlt.kapur((9, 17), P, S), direct((9, 17)))
    best = max(direct(t) for t in itertools.combinations(range(1, 32), 2))
    assert np.isclose(mlt.exact_optimum(P, S, 2)[1], best)


def test_abc_is_repeatable_valid_and_close_to_the_optimum(prepared):
    P, S = mlt.cumulative(prepared.pc1_u8)
    d = {"CS": 60, "Limit": 60, "MCN": 200, "a": 1.0}
    t, f = mlt.abc(P, S, 4, d, 7)
    assert (t, f) == mlt.abc(P, S, 4, d, 7)
    assert t == sorted(set(t)) and 1 <= t[0] and t[-1] <= 255 and np.isclose(f, mlt.kapur(t, P, S))
    best = mlt.exact_optimum(P, S, 4)[1]
    assert best - 0.05 < f <= best + 1e-9
    score, seed = mlt.best_of_runs(P, S, 4, d, [1, 2, 3])
    assert np.isclose(score, max(mlt.abc(P, S, 4, d, s)[1] for s in (1, 2, 3))) and seed in (1, 2, 3)


# watershed ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("g", ["sobel_pc1", "morph_pc1", "sup_sobel", "rcmg"])
def test_watershed_regions(prepared, g):
    d = {"sigma": 1.0, "g": g, "m": 3, "h": 0.07, "c": 0.0, "A": 20}
    r = wst.segment(prepared.gradient, d)
    assert np.array_equal(np.unique(r), np.arange(r.max() + 1))
    assert np.bincount(r.ravel()).min() >= 20 or r.max() == 0
    assert label(r + 1, connectivity=2).max() == r.max() + 1         # every region is connected
    assert np.array_equal(r, wst.segment(prepared.gradient, d))


def test_global_score_limits(prepared):
    f, w = prepared.features, prepared.feature_weights
    h, n = f.shape[:2], f.shape[0] * f.shape[1]
    every_pixel = wst.global_score(np.arange(n).reshape(h), f, w)
    one_region = wst.global_score(np.zeros(h, int), f, w)
    assert 0.5 <= every_pixel <= 1 and np.isclose(one_region, 2)     # wVar 0; wVar 1 and Moran's I set to 1


# edge detection -----------------------------------------------------------------------------------

def test_detectors_are_scaled(prepared):
    for family, options in settings_from_config(load_config("edge_detection")["detectors"]).items():
        for o in (options[0], options[-1]):
            m = detect(family, o, prepared.pc1_u8)
            assert m.shape == prepared.pc1_u8.shape and m.min() >= 0 and m.max() <= 1


def test_pairs_and_line_maximum():
    gt = np.zeros((1, 40), int)
    gt[0, [0, 10, 30]] = [1, 2, 1]
    a, b, y = edge.pairs(gt, gt > 0, 15)
    assert len(y) == 1 and y[0] == 1
    m = np.zeros((1, 40, 2))
    m[0, 5, 0], m[0, 20, 1] = 0.8, 0.9
    assert np.allclose(edge.describe(m, a, b), [[0.8, 0.0]])


def test_edge_loss_is_balanced():
    y = np.array([1, 0, 0, 0])
    assert np.isclose(edge.edge_loss(np.full(4, 0.5), y), 2 * np.log(2), atol=1e-5)


def test_basins_cover_the_image(prepared):
    ridge = np.zeros((20, 20))
    ridge[:, 10] = 1.0
    assert edge.catchment_basins(ridge).max() == 1
    assert edge.catchment_basins(np.full((5, 5), 0.3)).max() == 0


def test_hed_loading_is_strict(tmp_path):
    torch = pytest.importorskip("torch")
    from hsi_ad.paradigms.edge_detection import hed
    model = hed.HED()
    state = model.state_dict()
    renamed = {hed._aliases(k)[2 if k.startswith("side") else 1]: v for k, v in state.items()}
    torch.save(renamed, tmp_path / "w.pth")
    loaded = hed.load_weights(hed.HED(), tmp_path / "w.pth").state_dict()
    assert all(torch.equal(loaded[k], state[k]) for k in state)
    renamed.popitem()
    torch.save(renamed, tmp_path / "bad.pth")
    with pytest.raises(ValueError):
        hed.load_weights(hed.HED(), tmp_path / "bad.pth")
    with pytest.raises(FileNotFoundError):
        hed.load_weights(hed.HED(), tmp_path / "missing.pth")


# regions and measures -----------------------------------------------------------------------------

def test_vote_ties_go_to_the_smaller_class():
    r = np.array([[0, 0, 1, 1, 1]])
    assert majority_vote(r, np.array([[2, 1, 3, 3, 1]])).tolist() == [[1, 1, 3, 3, 3]]


def test_connected_regions_use_diagonals():
    assert connected_regions(np.array([[1, 0], [0, 1]])).max() == 1
    assert reconstruct(np.array([[0, 0, 1]]), np.array([[1, 3, 9]])).tolist() == [[2, 2, 9]]


def test_measures():
    y, p = np.array([1, 1, 1, 1, 2, 2]), np.array([1, 1, 1, 2, 2, 2])
    m = accuracy(y, p)
    assert np.isclose(m["oa"], 500 / 6) and np.isclose(m["aa"], 87.5) and np.isclose(m["kappa"], 2 / 3)
    assert np.isclose(m["mf1"], (6 / 7 + 4 / 5) / 2)
    assert np.isclose(purity(y, np.array([0, 0, 1, 1, 1, 1])), 4 / 6)


def test_design_pixels_can_be_removed(scene):
    s, d = stratified_split(scene.gt, 1), design_split(scene.gt)
    assert not ((s.test & ~d) & d).any()
