import numpy as np
import pytest

from hsi_ad.core.fitness import validation_objective
from hsi_ad.core.pipeline import get_pipeline
from hsi_ad.data.datasets import synthetic_scene
from hsi_ad.data.splits import inner_split, stratified_split
from hsi_ad.experiments.analysis import compare, load_results
from hsi_ad.experiments.runner import run
from hsi_ad.hla.llm.eoh import EoHSearch, region_grouped_fitness, seed_design
from hsi_ad.paradigms.thresholding import OtsuObjective
from hsi_ad.utils import load_strand_config

SCENE = synthetic_scene()


def cfg(p):
    c = load_strand_config(p)
    if p == "edge_detection":
        c["baseline"]["backbone"] = "none"
    if p == "thresholding":
        c["otsu_evaluations"] = {"2": 200}
    return c


def test_otsu_matches_direct_formula():
    rng = np.random.default_rng(0)
    img = np.concatenate([rng.normal(60, 10, 500), rng.normal(180, 10, 500)]).clip(0, 255).astype(int)
    obj = OtsuObjective(np.bincount(img, minlength=256))
    for t in [(50,), (100,), (40, 170), (10, 90, 200)]:
        cls = np.digitize(img, np.array(t) + 1)
        mu = img.mean()
        direct = sum((cls == c).mean() * (img[cls == c].mean() - mu) ** 2 for c in np.unique(cls))
        assert np.isclose(obj(list(t)), direct)
    best = max(range(255), key=lambda t: obj([t]))
    assert 85 <= best <= 150


@pytest.mark.parametrize("paradigm", ["thresholding", "region_growing", "watershed", "edge_detection"])
def test_pipeline_runs_and_scores(paradigm):
    pipe = get_pipeline(paradigm, cfg(paradigm))
    s = stratified_split(SCENE.gt, 0.7, 0)
    i = inner_split(SCENE.gt, s)
    score, cost, m = validation_objective(pipe, SCENE.cube, SCENE.gt, i.train, i.test)(pipe.default_config())
    assert 0 <= m["oa"] <= 1 and np.isfinite(score)
    assert m["purity"] >= m["oa"] - 1e-9          # one label per region cannot beat purity


def test_runner_and_compare(tmp_path):
    path = run("watershed", "synthetic", ["baseline", "ofat"], out_dir=tmp_path, split_seeds=[0, 1, 2],
               run_seeds=[0], budget_override=6, cfg=cfg("watershed"), scene=SCENE)
    t = compare(load_results([path]), "ofat", "baseline")
    assert len(t) == 1 and t["n"].iloc[0] == 3


class FakeClient:
    def __init__(self):
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        code = seed_design().code.replace('T_I = float(params["intensity_threshold"])',
                                          'T_I = 1.5 * float(params["intensity_threshold"])')
        return "{wider intensity threshold}\n```python\n" + code + "\n```"


def test_eoh_search_budget_and_logging(tmp_path):
    gt = SCENE.gt
    inner = inner_split(gt, stratified_split(gt, 0.7, 0)).train
    params = load_strand_config("region_growing")["baseline"]["defaults"]
    client = FakeClient()
    search = EoHSearch(client, [("synthetic", SCENE.cube, gt, inner)], params, region_grouped_fitness,
                       population=2, offspring=2, budget=5, hard_timeout_s=120, log_dir=tmp_path)
    arch = search.run(generations=8)
    assert len(arch) == 5 and client.calls == 4
    assert all(d.error is None for d in arch), [d.error for d in arch]
    assert (tmp_path / "designs.jsonl").exists()
