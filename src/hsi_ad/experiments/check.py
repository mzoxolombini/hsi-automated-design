"""Recompute the seed-free values of the thesis (``configs/reference.yaml``)."""
from __future__ import annotations

from ..paradigms import watershed as wst
from ..paradigms.region_growing import harness as rg
from ..utils import load_config
from .region_growing import source


def check(ws) -> bool:
    ref, p = load_config("reference")[ws.dataset], ws.prepared
    regions = wst.segment(p.gradient, ref["ws"]["design"])
    score = wst.global_score(regions, p.features, p.feature_weights)
    grown = rg.Segmented(rg.load_design(source("llm_mrg")), rg.Context(p)).regions
    rows = [("PCs for 99% of the variance", p.n_features, ref["feature_pcs"]),
            ("pixels in the design split", int(ws.design_mask.sum()), ref["design_pixels"]),
            ("WS design: global score", round(score, 6), ref["ws"]["score"]),
            ("WS design: regions", int(regions.max()) + 1, ref["ws"]["regions"]),
            ("LLM-MRG: regions", int(grown.max()) + 1, ref["llm_mrg_regions"])]
    ok = True
    for name, got, want in rows:
        same = abs(got - want) <= (1e-6 if isinstance(want, float) else 0)
        ok &= same
        print(f"{'ok  ' if same else 'DIFF'} {ws.dataset:<17} {name:<28} {got:>10}   thesis {want}")
    return ok
