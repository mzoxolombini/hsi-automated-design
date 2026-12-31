import numpy as np
import pytest

from hsi_ad.data.splits import design_split, stratified_split
from hsi_ad.experiments.region_growing import source
from hsi_ad.hla.llm import evolve, prompts
from hsi_ad.hla.llm.clients import LLMClient
from hsi_ad.paradigms.region_growing import harness as rg
from hsi_ad.paradigms.region_growing import rglib
from hsi_ad.utils import load_config

CFG = load_config("region_growing")


def test_growth_rule():
    v = np.array([[0.50, 0.53, 0.56, 0.90]])
    flat = np.zeros_like(v)
    # both distances are to the seed: 0.56 is within 0.04 of 0.53 but not of the seed 0.50
    r = rglib.grow(v, T_I=0.04, T_O=10, grid=1, orient=flat)
    assert r[0, 0] == r[0, 1] != r[0, 2] != r[0, 3]
    # 179 and -179 degrees are 2 degrees apart
    r = rglib.grow(np.zeros((1, 3)), T_I=0.1, T_O=10, grid=1, orient=np.array([[179.0, -179.0, 90.0]]))
    assert r[0, 0] == r[0, 1] != r[0, 2]


def test_growth_stays_in_the_grid_cells_and_uses_diagonals():
    r = rglib.grow(np.zeros((6, 6)), T_I=1, T_O=10, grid=2, orient=np.zeros((6, 6)))
    assert r.max() == 3 and len(np.unique(r[:3, :3])) == 1
    r = rglib.grow(np.array([[0.0, 1.0], [1.0, 0.0]]), T_I=0.1, T_O=10, grid=1, orient=np.zeros((2, 2)))
    assert r[0, 0] == r[1, 1] and r[0, 1] == r[1, 0]


def test_single_pixel_units_match_pixels(prepared):
    units = np.arange(prepared.V.size).reshape(prepared.V.shape)
    a, b = (rglib.grow(prepared.V, u, 0.05, 40, 2) for u in (None, units))
    assert np.array_equal(a, b)


def test_glcm_against_scikit_image(rng):
    from skimage.feature import graycomatrix, graycoprops
    img = rng.random((12, 12))
    f = rglib.glcm88(np.zeros((12, 12), int), img).reshape(4, 22)
    q = np.minimum(((img - img.min()) / (np.ptp(img) + 1e-12) * 8).astype(int), 7).astype(np.uint8)
    g = graycomatrix(q, [1], [0, np.pi / 2], levels=8, symmetric=True, normed=True)
    for column, name in ((1, "contrast"), (2, "correlation"), (5, "dissimilarity"), (6, "ASM"), (20, "homogeneity")):
        assert np.allclose(f[[0, 2], column], graycoprops(g, name)[0])


@pytest.mark.parametrize("name", ["baseline_mrg", "llm_mrg"])
def test_designs_run(prepared, name):
    d = design_split(prepared.gt)
    r = rg.evaluate_isolated(source(name), prepared, d, CFG["fitness"])
    assert r["error"] is None and 50 < r["fitness"] <= 100
    seg = rg.Segmented(rg.load_design(source(name)), rg.Context(prepared))
    out = rg.test(seg, prepared.gt, [stratified_split(prepared.gt, 0)], d)
    assert 50 < out[0]["oa"] <= 100


@pytest.mark.parametrize("old,new,message", [
    ('orient=ctx.orientation)', 'orient=ctx.orientation) // 2', "unchanged"),
    ('orient=ctx.orientation)', 'orient=ctx.orientation, use_orientation=False)', "orientation"),
    ('"grid": 3', '"grid": 1', "grid"),
    ('def segment', 'raise RuntimeError("broken")\ndef segment', "broken")])
def test_a_broken_design_scores_zero(prepared, old, new, message):
    code = source("baseline_mrg").replace(old, new)
    r = rg.evaluate_isolated(code, prepared, design_split(prepared.gt), CFG["fitness"])
    assert r["fitness"] == 0 and message in r["error"]


def test_a_slow_design_is_stopped(prepared):
    code = source("baseline_mrg").replace("def segment(ctx, params):", "def segment(ctx, params):\n    while True: pass")
    r = rg.evaluate_isolated(code, prepared, design_split(prepared.gt), {**CFG["fitness"], "stop_seconds": 1})
    assert r["fitness"] == 0 and "stopped" in r["error"]


class Echo(LLMClient):
    """Returns the seed design with a different C each time."""

    def _ask(self, prompt, reply_path):
        return "```python\n" + source("baseline_mrg").replace('"C": 1.0', f'"C": {self.n}.0') + "```"


def test_llm_search_budget_operators_and_restart(tmp_path):
    calls = []

    def evaluate(code):
        calls.append(code)
        return {"s": {"fitness": float(len(calls)), "oa_val": 1, "oa_grp": 1, "mf1_val": 1, "regions": 1,
                      "mean_size": 1, "train_purity": 1, "seconds": 1, "error": None}}

    def run():
        return evolve.search(Echo(tmp_path), source("baseline_mrg"), evaluate, {"s": (4, 5, 6)}, tmp_path)

    archive = run()
    assert len(archive) == len(calls) == 25
    assert [d["operator"] for d in archive[1:9]] == ["E1", "E1", "M1", "M2", "E1", "E2", "M1", "M2"]
    assert len(archive[6]["parents"]) == 2 and len(archive[5]["parents"]) == 4
    assert [d["id"] for d in run()] == list(range(25)) and len(calls) == 25     # nothing evaluated twice
    assert len(list(tmp_path.glob("prompt_*.md"))) == len(list(tmp_path.glob("reply_*.md"))) == 24


def test_code_extraction():
    assert prompts.extract_code("text\n```python\nx = 1\n```\n") == prompts.extract_code("x = 1") == "x = 1\n"


def test_controls_and_their_report(tmp_path, scene):
    from hsi_ad.experiments.region_growing import controls
    from hsi_ad.experiments.report import control_tests
    from hsi_ad.experiments.workspace import Workspace
    protocol = load_config("protocol")
    protocol["splits"]["test_runs"] = 6
    ws = Workspace("synthetic", out=tmp_path, protocol=protocol, scene=scene)
    controls(ws, {**CFG, "test": {**CFG["test"], "block_grid": 8, "block_draws": 6}})
    t = control_tests(tmp_path)
    assert len(t) == 6 and t["oa"].between(0, 100).all() and set(t["split"]) == {"random", "block"}
