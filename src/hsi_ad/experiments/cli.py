"""Command line: ``hsi-ad check | prepare | tune | llm | test | repeat | report | demo``."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..data.datasets import DATASETS
from ..utils import load_config

PARADIGMS = ["thresholding", "watershed", "edge_detection", "edge_pool", "region_growing"]


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="hsi-ad", description="Automated design of hyperspectral image segmentation")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, text, paradigm=False, dataset=True):
        p = sub.add_parser(name, help=text)
        if paradigm:
            p.add_argument("paradigm", choices=PARADIGMS)
        if dataset:
            p.add_argument("--dataset", default="all", choices=DATASETS + ["all"])
            p.add_argument("--data-dir", default="data/raw")
        p.add_argument("--out", default="results")
        return p

    add("check", "recompute the seed-free values of the thesis")
    add("prepare", "draw the 30 splits, tune the SVM and store its pixel labels")
    add("tune", "configure the baseline and run the HLAs (region growing: GOA and the DoE plans)", paradigm=True)
    p = add("llm", "run one LLM search for region growing")
    p.add_argument("--search", type=int, default=1, help="number of the search (1, 2, 3)")
    p.add_argument("--client", choices=["manual", "anthropic", "openai", "ollama"])
    p.add_argument("--model")
    add("controls", "region growing: LLM-MRG without region growing, without coordinates, and the nearest training pixel")
    add("test", "30 test runs of the reported designs", paradigm=True)
    add("repeat", "edge_pool: repeat the design on 30 further design splits")
    add("report", "tables and statistical tests", paradigm=True, dataset=False)
    add("demo", "short run of every paradigm on a small synthetic scene", dataset=False)
    return ap


def main(argv=None) -> None:
    a = _parser().parse_args(argv)
    if a.cmd == "report":
        from .report import report
        return report(a.paradigm, a.out)
    if a.cmd == "demo":
        from .demo import demo
        return demo(a.out)
    from .workspace import Workspace
    names = DATASETS if a.dataset == "all" else [a.dataset]
    spaces = (Workspace(n, a.data_dir, a.out) for n in names)          # loaded one at a time
    if a.cmd == "controls":
        from .region_growing import controls
        for ws in spaces:
            controls(ws, load_config("region_growing"))
        return
    if a.cmd == "check":
        from .check import check
        sys.exit(0 if all([check(ws) for ws in spaces]) else 1)
    if a.cmd == "prepare":
        for ws in spaces:
            print(f"{ws.dataset}: master seed {ws.seeds['master_seed']}, SVM {ws.svm}, {len(ws.pixel_labels)} label maps")
        return
    if a.cmd == "repeat":
        from .edge_pool import repeat
        for ws in spaces:
            repeat(ws, load_config("edge_pool"))
        return
    cfg = load_config("region_growing" if a.cmd == "llm" else a.paradigm)
    if a.cmd == "llm":
        from .region_growing import llm_search
        best = llm_search(list(spaces), cfg, Path(a.out), a.search, a.client, a.model)
        print(f"best design {best['id']}: F = {best['fitness']:.2f}")
    elif a.paradigm == "region_growing":
        from . import region_growing as e
        if a.cmd == "tune":
            loaded = list(spaces)                                       # one design serves all scenes
            for ws in loaded:
                e.tune_goa(ws, cfg)
            e.tune_doe(loaded, cfg, Path(a.out))
        else:
            for ws in spaces:
                e.test(ws, cfg, Path(a.out))
    else:
        from . import edge_detection, edge_pool, thresholding, watershed
        e = {"thresholding": thresholding, "watershed": watershed, "edge_detection": edge_detection,
             "edge_pool": edge_pool}[a.paradigm]
        for ws in spaces:
            getattr(e, a.cmd)(ws, cfg)


if __name__ == "__main__":
    main()
