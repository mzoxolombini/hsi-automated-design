import numpy as np
from sklearn.decomposition import PCA

from hsi_ad.data.preprocessing import pca
from hsi_ad.data.splits import block_split, design_split, inner_split, stratified_split
from hsi_ad.seeding import clock_seed, draw_seeds


def test_pca_matches_sklearn_up_to_sign(scene):
    x = scene.cube.reshape(-1, scene.cube.shape[2]).astype(np.float64)
    scores, ratio = pca(scene.cube)
    ref = PCA(3).fit(x)
    assert np.allclose(np.abs(scores[..., :3].reshape(-1, 3)), np.abs(ref.transform(x)), atol=1e-6)
    assert np.allclose(ratio[:3], ref.explained_variance_ratio_)


def test_stratified_split_takes_ten_percent_and_at_least_ten():
    gt = np.concatenate([np.ones(1000), np.full(20, 2), np.zeros(80)]).astype(int).reshape(110, 10)
    s = stratified_split(gt, 0)
    assert [(s.train & (gt == c)).sum() for c in (1, 2)] == [100, 10]
    assert not (s.train & s.test).any() and (s.train | s.test).sum() == 1020
    assert np.array_equal(s.train, stratified_split(gt, 0).train)
    assert not np.array_equal(s.train, stratified_split(gt, 1).train)


def test_inner_split_partitions_the_design_split(scene):
    d = design_split(scene.gt)
    inner, val = inner_split(scene.gt, d)
    assert not (inner & val).any() and np.array_equal(inner | val, d)
    assert abs(inner.sum() / d.sum() - 0.75) < 0.02


def test_block_split(scene):
    s = block_split(scene.gt, 3)
    share = s.train.sum() / (scene.gt > 0).sum()
    assert 0.10 <= share < 0.12 and not (s.train & s.test).any()
    assert set(np.unique(scene.gt[s.test])) <= set(np.unique(scene.gt[s.train]))


def test_seeds():
    assert 100_000 <= clock_seed() <= 999_999
    assert draw_seeds(5, 4) == draw_seeds(5, 4) != draw_seeds(5, 4, stream=1)
