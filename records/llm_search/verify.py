"""Checks the records of the three LLM searches. No LLM and no network are needed.

    python records/llm_search/verify.py                            the records only
    python records/llm_search/verify.py --rescore indian_pines     also rescore all designs on a scene

The first form uses NumPy only. The second runs the archived designs, so it needs the package and the scene.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MU, LAM, GENERATIONS = 4, 4, 6
FIRST, CYCLE = ("E1", "E1", "M1", "M2"), ("E1", "E2", "M1", "M2")
SCENES = {"indian_pines": "IP", "pavia_university": "PU", "salinas_valley": "SA", "botswana": "BO"}


def draw(pop, k, rng):
    ranked = sorted(range(len(pop)), key=lambda i: -pop[i]["F"])
    w = np.arange(len(pop), 0, -1, dtype=float)
    return [pop[ranked[i]] for i in rng.choice(len(pop), size=k, replace=False, p=w / w.sum())]


def code_of(entry):
    return (HERE / "search" / entry["path"].split("/search/")[1]).read_text(encoding="utf-8")


def check_records():
    lines = (HERE / "SHA256SUMS").read_text().splitlines()
    for line in lines:
        digest, name = line.split(maxsplit=1)
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, f"changed: {name}"
    print(f"{len(lines)} files match SHA256SUMS")

    best = {}
    for s in (1, 2, 3):
        folder = HERE / "search" / f"S{s}"
        state = json.loads((folder / "state.json").read_text())
        log = state["log"]
        assert len(log) == 1 + LAM * GENERATIONS
        pop, progress = [log[0]], [log[0]["F"]]
        for g in range(1, GENERATIONS + 1):
            rng, children = np.random.default_rng([s, g]), log[1 + LAM * (g - 1):1 + LAM * g]
            for k, (op, e) in enumerate(zip(FIRST if g == 1 else CYCLE, children), 1):
                shown = pop if op == "E1" else draw(pop, 2 if op == "E2" else 1, rng)
                assert (e["id"], e["op"], e["gen"]) == (f"S{s}g{g}o{k}", op, g)
                assert e["parents"] == [d["id"] for d in shown], f"{e['id']}: other parents"
                prompt = (folder / f"g{g}_o{k}_prompt.txt").read_text(encoding="utf-8")
                assert all(code_of(d) in prompt and f"(fitness {d['F']:.2f})" in prompt for d in shown)
                reply = (folder / f"g{g}_o{k}_reply.txt").read_text(encoding="utf-8")
                assert max(re.findall(r"```(?:python)?\n(.*?)```", reply, re.S), key=len) == code_of(e)
                assert abs(e["F"] - np.mean([v["F"] for v in e["fb"].values()])) < 1e-9
            pop = sorted(pop + children, key=lambda d: -d["F"])[:MU]
            progress.append(pop[0]["F"])
        assert [d["id"] for d in pop] == [d["id"] for d in state["pop"]]
        best[s] = pop[0]
        print(f"search {s}: 24 prompts, 24 replies, 25 scores; best {pop[0]['id']}; "
              + " ".join(f"{f:.2f}" for f in progress))
    assert max(best.values(), key=lambda d: d["F"])["id"] == "S2g6o3"
    print("LLM-MRG is S2g6o3")


def rescore(scene, best_only=False):
    import yaml
    from hsi_ad.experiments.workspace import Workspace
    from hsi_ad.paradigms.region_growing import harness
    cfg = yaml.safe_load((HERE.parents[1] / "configs" / "region_growing.yaml").read_text(encoding="utf-8"))["fitness"]
    ws = Workspace(scene, data_dir=HERE.parents[1] / "data" / "raw")
    ws.prepared.V, ws.prepared.pcs, ws.prepared.bands
    key, worst, n = SCENES[scene], 0.0, 0
    for s in (1, 2, 3):
        for e in json.loads((HERE / "search" / f"S{s}" / "state.json").read_text())["log"][0 if s == 1 else 1:]:
            if best_only and e["id"] not in ("S1g6o3", "S2g6o3", "S3g6o4"):
                continue
            was = e["fb"][key]
            r = harness.evaluate_isolated(code_of(e), ws.prepared, ws.design_mask, cfg)
            assert not r["error"], r["error"]
            d, n = abs(r["fitness"] - was["F"]), n + 1
            worst = max(worst, d)
            print(f"{e['id']:<8} recorded {was['F']:.4f}  now {r['fitness']:.4f}  "
                  f"regions {was['nreg']} / {r['regions']}", flush=True)
    print(f"{n} designs on {scene}: largest difference in fitness {worst:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rescore", choices=SCENES)
    ap.add_argument("--best-only", action="store_true", help="rescore only the best design of each search")
    a = ap.parse_args()
    check_records()
    if a.rescore:
        rescore(a.rescore, a.best_only)
