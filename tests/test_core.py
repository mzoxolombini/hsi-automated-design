import numpy as np
import pytest

from hsi_ad.core.budget import Budget, BudgetExhausted
from hsi_ad.core.search_space import Factor, SearchSpace
from hsi_ad.hla.optimisers import HLA_METHODS
from hsi_ad.lla.doe import grid_levels_for_budget, grid_search, l25, ofat, taguchi


def space():
    return SearchSpace([
        Factor("a", "float", 0, 1, levels=[0.0, 0.25, 0.5, 0.75, 1.0]),
        Factor("b", "int", 1, 5, levels=[1, 2, 3, 4, 5]),
        Factor("c", "cat", levels=["x", "y", "z", "u", "v"]),
    ])


def obj(c):
    return -(c["a"] - 0.75) ** 2 - (c["b"] - 4) ** 2 / 16 + (c["c"] == "z")


def test_encode_decode_roundtrip():
    s = space()
    cfg = {"a": 0.25, "b": 3, "c": "y"}
    assert s.decode(s.encode(cfg)) == cfg


def test_budget_enforced():
    b = Budget(obj, 3)
    for _ in range(3):
        b(space().default())
    with pytest.raises(BudgetExhausted):
        b(space().default())


def test_budget_cost_fn_blocks_overrun():
    b = Budget(obj, 10, cost_fn=lambda c: 4)
    b(space().default()); b(space().default())
    with pytest.raises(BudgetExhausted):
        b(space().default())
    assert b.used == 8


def test_l25_is_orthogonal_strength_two():
    a = l25()
    assert a.shape == (25, 6)
    for i in range(6):
        for j in range(i + 1, 6):
            pairs = set(map(tuple, a[:, [i, j]]))
            assert len(pairs) == 25


def test_ofat_uses_sum_levels_minus_one_plus_one():
    b = ofat(Budget(obj, 100), space())
    assert b.used == 3 * 4 + 1


def test_grid_fits_budget():
    lv = grid_levels_for_budget(space(), 24)
    assert np.prod([len(v) for v in lv.values()]) <= 24
    b = grid_search(Budget(obj, 24), space())
    assert b.used <= 24


def test_taguchi_finds_main_effect_optimum():
    b = taguchi(Budget(obj, 25), space())
    assert b.best.config["c"] == "z" and b.best.config["b"] == 4
    assert b.used == 26                       # 25 array runs + 1 confirmation run, reported


@pytest.mark.parametrize("name", sorted(HLA_METHODS))
def test_hla_respects_budget_and_improves(name):
    b = HLA_METHODS[name](Budget(obj, 60), space(), np.random.default_rng(0))
    assert b.used <= 60
    assert b.best.score >= obj(space().default())
