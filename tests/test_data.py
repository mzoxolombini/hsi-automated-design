import numpy as np

from hsi_ad.data.datasets import synthetic_scene
from hsi_ad.data.splits import block_split, inner_split, per_class_split, stratified_split


def test_stratified_split_is_70_30_and_disjoint():
    gt = synthetic_scene().gt
    s = stratified_split(gt, 0.7, 0)
    n = (gt > 0).sum()
    assert not (s.train & s.test).any()
    assert abs(s.train.sum() / n - 0.7) < 0.01
    assert (s.train | s.test).sum() == n


def test_inner_split_stays_inside_train():
    gt = synthetic_scene().gt
    s = stratified_split(gt, 0.7, 0)
    i = inner_split(gt, s)
    assert not ((i.train | i.test) & s.test).any()
    assert ((i.train | i.test) == s.train).all()


def test_block_split_whole_blocks():
    gt = synthetic_scene(h=48, w=48).gt
    s = block_split(gt, 8, 0.7, 0)
    tr_blocks = {(y // 8, x // 8) for y, x in zip(*np.nonzero(s.train))}
    te_blocks = {(y // 8, x // 8) for y, x in zip(*np.nonzero(s.test))}
    assert not tr_blocks & te_blocks


def test_per_class_split_counts():
    gt = synthetic_scene().gt
    s = per_class_split(gt, 50, 0)
    for c in range(1, gt.max() + 1):
        assert (s.train & (gt == c)).sum() == 50
