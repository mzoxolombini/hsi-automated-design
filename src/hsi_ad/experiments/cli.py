"""Command line: `hsi-ad run | compare | llm | demo` (or `python -m hsi_ad ...`)."""
from __future__ import annotations

import argparse
from pathlib import Path

from ..data.datasets import DATASETS

PARADIGMS = ["thresholding", "region_growing", "watershed", "edge_detection"]


def _ints(s):
    return [int(x) for x in s.split(",")] if s else None


def main(argv=None):
    ap = argparse.ArgumentParser(prog="hsi-ad", description="Automated design of HSI segmentation (four classical paradigms)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="tune with DoE / HLA on the train split, evaluate on the test split")
    r.add_argument("--paradigm", choices=PARADIGMS, required=True)
    r.add_argument("--dataset", choices=DATASETS + ["synthetic", "all"], default="all")
    r.add_argument("--methods", help="comma list, default: baseline + every DoE + every HLA in the strand config")
    r.add_argument("--split", choices=["stratified", "block", "bridging"], default="stratified")
    r.add_argument("--split-seeds", help="e.g. 0,1,2,3,4")
    r.add_argument("--run-seeds", help="e.g. 0,1,...,9")
    r.add_argument("--k", type=int, help="number of thresholds (thresholding only)")
    r.add_argument("--budget", type=int, help="override the strand budget (for quick checks only)")
    r.add_argument("--data-dir", default="data/raw")
    r.add_argument("--out", default="results")

    c = sub.add_parser("compare", help="split-level paired tests with Holm correction")
    c.add_argument("results", nargs="+", type=Path)
    c.add_argument("--enhanced", required=True)
    c.add_argument("--opponent", default="baseline")
    c.add_argument("--metric", default="oa")
    c.add_argument("--csv", type=Path)

    l = sub.add_parser("llm", help="LLM automated design of region growing (EoH search)")
    l.add_argument("--datasets", default=",".join(DATASETS))
    l.add_argument("--client", choices=["manual", "anthropic", "openai", "ollama"])
    l.add_argument("--model")
    l.add_argument("--data-dir", default="data/raw")
    l.add_argument("--log-dir", default=None)

    sub.add_parser("demo", help="every strand on a small synthetic scene with tiny budgets")

    a = ap.parse_args(argv)
    if a.cmd == "run":
        from .runner import run
        datasets = DATASETS if a.dataset == "all" else [a.dataset]
        for d in datasets:
            try:
                run(a.paradigm, d, a.methods.split(",") if a.methods else None, a.data_dir, a.out, a.split,
                    _ints(a.split_seeds), _ints(a.run_seeds), a.k, a.budget)
            except FileNotFoundError as e:
                print(f"skipping {d}: {e}")
    elif a.cmd == "compare":
        from .analysis import compare, load_results
        t = compare(load_results(a.results), a.enhanced, a.opponent, a.metric)
        print(t.to_string(index=False) if not t.empty else "no matching results")
        if a.csv:
            t.to_csv(a.csv, index=False)
    elif a.cmd == "llm":
        _llm(a)
    elif a.cmd == "demo":
        _demo()


def _llm(a):
    from ..data.datasets import load_scene
    from ..data.splits import inner_split, stratified_split
    from ..hla.llm.clients import make_client
    from ..hla.llm.eoh import EoHSearch, region_grouped_fitness
    from ..utils import CONFIG_DIR, load_strand_config, load_yaml

    cfg = load_strand_config("region_growing")
    h = cfg["hla"]["llm"]
    proto = load_yaml(CONFIG_DIR / "protocol.yaml")["split"]
    scenes = []
    for d in a.datasets.split(","):
        s = load_scene(d, a.data_dir)
        sp = stratified_split(s.gt, proto["train_fraction"], proto["split_seeds"][0])
        scenes.append((d, s.cube, s.gt, inner_split(s.gt, sp, proto["inner_train_fraction"], proto["inner_seed"]).train))
    log_dir = a.log_dir or h["log_dir"]
    client = make_client(a.client or h["client"], log_dir, a.model or h.get("model"))
    params = {**cfg["baseline"]["defaults"]}
    search = EoHSearch(client, scenes, params, region_grouped_fitness, h["population"], h["offspring"],
                       cfg["budget"], h["operators"], h["time_limit_s"], h["hard_timeout_s"], log_dir=log_dir)
    arch = search.run(h["generations"])
    best = max((d for d in arch if d.error is None), key=lambda d: d.fitness)
    print(f"{len(arch)} designs evaluated; best fitness {best.fitness:.4f} (design {best.id}). "
          f"Mark keeps_growth_rule in {log_dir}/designs.jsonl, then pick the proposed design with eoh.propose().")


def _demo():
    from ..data.datasets import synthetic_scene
    from ..utils import load_strand_config
    from .runner import run

    scene = synthetic_scene()
    plans = {"thresholding": (["baseline", "taguchi", "sa"], 26),
             "watershed": (["baseline", "ofat", "pso_benchmark", "ws_ga"], 12),
             "edge_detection": (["baseline", "ils"], 40),
             "region_growing": (["baseline", "ofat"], 8)}
    for paradigm, (methods, budget) in plans.items():
        cfg = load_strand_config(paradigm)
        if paradigm == "edge_detection":
            cfg["baseline"]["backbone"] = "none"           # no torch needed for the demo
        if paradigm == "thresholding":
            cfg["otsu_evaluations"] = {"2": 300}
        run(paradigm, "synthetic", methods, out_dir="results/demo", split_seeds=[0], run_seeds=[0],
            budget_override=budget, cfg=cfg, scene=scene)


if __name__ == "__main__":
    main()
