import numpy as np
import pytest

from hsi_ad.doe import l16, l25, sn_larger, sn_smaller, taguchi
from hsi_ad.doe.plans import grid_search, ofat, taguchi_l25
from hsi_ad.hla import DesignSpace, Gene, ga, ils, pso
from hsi_ad.hla.search import jump_perturbation, selection_perturbation
from hsi_ad.utils import load_config


@pytest.mark.parametrize("array,levels", [(l16(), 4), (l25(), 5)])
def test_arrays_are_orthogonal(array, levels):
    for i in range(array.shape[1]):
        for j in range(i):
            assert len({tuple(r) for r in array[:, [i, j]]}) == levels ** 2 == len(array)


def test_signal_to_noise_ratios():
    assert np.isclose(sn_smaller([0.1]), 20) and np.isclose(sn_larger([10.0, 10.0]), 20)


def test_taguchi_finds_the_best_levels_of_an_additive_response():
    factors = {n: [1, 2, 3, 4] for n in "abcde"}
    r = taguchi(factors, lambda d: [10 ** (d["a"] + abs(d["b"] - 3))], sn_smaller, l16())
    assert (r.design["a"], r.design["b"]) == (1, 3) and len(r.runs) == 16
    assert np.isclose(r.effects["a"], 60) and np.isclose(r.effects["c"], 0)


SPACE = DesignSpace([Gene("a", list(range(7))), Gene("b", list(range(5))), Gene("c", list(range(20)), (3, 8), 2.0)])


def bowl(d, rng=None):
    return (d[0] - 5) ** 2 + (d[1] - 1) ** 2 + 0.1 * (d[2] - 13) ** 2


@pytest.mark.parametrize("search", [ils, ga, pso])
def test_searches_find_the_optimum_and_repeat(search):
    a, b = (search(SPACE, bowl, np.random.default_rng(1)) for _ in range(2))
    assert a.design == b.design == (5, 1, 13) and a.scored == b.scored
    assert a.iterations >= 10 and a.scored < SPACE.size()
    assert [s for _, s in a.history] == sorted((s for _, s in a.history), reverse=True)


@pytest.mark.parametrize("search", [ils, ga])
def test_ties_go_to_the_cheaper_design(search):
    r = search(SPACE, lambda d, rng: 0.0, np.random.default_rng(0), cost=lambda d: d[0] * 10 + d[1] + d[2])
    assert r.design == (0, 0, 0)


def test_perturbations(rng):
    for _ in range(200):
        d = SPACE.random(rng)
        p = jump_perturbation(SPACE, d, rng)
        steps = [abs(x - y) for x, y in zip(d, p)]
        assert sum(s > 0 for s in steps) <= 2                       # a jump may stop at the edge
        for k, (s, new) in enumerate(zip(steps, p)):
            lo, hi = (2, 4) if k < 2 else (3, 8)
            assert s == 0 or lo <= s <= hi or (s < lo and new in (0, SPACE.sizes[k] - 1))
        q = selection_perturbation(SPACE, d, rng)
        assert sum(x != y for x, y in zip(d, q)) == 1


def test_doe_plans_use_25_evaluations():
    c = load_config("region_growing")["doe"]
    count = []

    def evaluate(d):
        count.append(d)
        return 50 + 10 * (d["kernel"] == "rbf_1") - d["T_O"] / 10

    for plan, n in ((ofat, 25), (grid_search, 25), (taguchi_l25, 26)):
        count.clear()
        runs = plan(c["levels"], c["default"], evaluate)
        assert len(runs) == n and len(count) <= n
    assert max(runs, key=lambda r: r["fitness"])["config"]["kernel"] == "rbf_1"


def test_the_abc_generator_is_xoshiro256():
    """First outputs of xoshiro256** seeded by splitmix64(0), against a plain-integer version."""
    from hsi_ad.paradigms.thresholding import _seeded, _uniform
    mask, z, s = 2 ** 64 - 1, 0, []
    for _ in range(4):
        z = (z + 0x9E3779B97F4A7C15) & mask
        y = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        y = ((y ^ (y >> 27)) * 0x94D049BB133111EB) & mask
        s.append(y ^ (y >> 31))

    def rotl(x, k):
        return ((x << k) | (x >> (64 - k))) & mask

    state = _seeded(np.uint64(0))
    assert [int(v) for v in state] == s
    for _ in range(5):
        r, t = (rotl((s[1] * 5) & mask, 7) * 9) & mask, (s[1] << 17) & mask
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45)
        assert _uniform(state) == (r >> 11) / 2 ** 53
