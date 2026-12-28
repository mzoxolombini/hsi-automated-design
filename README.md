# Automated Design of Hyperspectral Image Segmentation

Code for the PhD thesis *Automated Design of Hyperspectral Image Segmentation* (Mzoxolo Mbini, University of Pretoria).

A meta-optimiser, the high-level algorithm (HLA), designs a classical segmentation method or its base optimiser, the low-level algorithm (LLA). Each automated design is compared with the same method configured by design of experiments (DoE), on four hyperspectral scenes and the same 30 test runs.

| Paradigm | Chapter | LLA | Baseline | HLA | What is designed |
|---|---|---|---|---|---|
| Multilevel thresholding | 7 | ABC maximising Kapur's entropy | Taguchi L16 | ILS and GA | colony size, limit, cycles, step range |
| Watershed transform | 8 | Marker-controlled watershed | Taguchi L16 | PSO and GA | smoothing, gradient, bands, marker depth, compactness, minimum area |
| Edge detection | 9 | HED network, frozen, fused with one classical detector | Taguchi L16 | ILS | the detector and its settings, from a pool of 98 |
| Region growing | 10 | MRG-ASVM | MRG-ASVM, and OFAT, grid search, Taguchi L25 and SMAC | LLM-driven evolutionary search | the code that forms and describes regions |

## Install

Python 3.10 or newer. The thesis used 3.13.

```bash
pip install -e ".[all]"       # everything
pip install -e .              # thresholding, watershed and region growing without SMAC
```

The extras are `hed` (PyTorch, for edge detection), `smac`, `llm` (API clients) and `dev` (tests). Install in editable mode, because the configs are read from the repository.

```bash
hsi-ad demo                   # every paradigm on a small synthetic scene, under a minute
pytest
```

## Data

Put the four scenes in `data/raw/` and the HED weights in `data/weights/`. File names and sources are in [`data/README.md`](data/README.md).

```bash
hsi-ad check                  # recomputes the seed-free values of the thesis
```

`check` compares the number of PCs, the size of the design split, the global score and regions of the Taguchi watershed designs, and the regions grown by LLM-MRG with `configs/reference.yaml`.

## Run the experiments

```bash
hsi-ad prepare                          # 30 splits per scene, SVM settings and pixel labels (shared)

hsi-ad tune thresholding                # Taguchi baseline and 30 runs of each HLA
hsi-ad test thresholding                # 30 test runs of the reported designs
hsi-ad report thresholding              # tables and Wilcoxon tests

hsi-ad tune watershed                   # the same three steps for watershed and edge_pool
hsi-ad tune edge_pool                   # edge detection, Chapter 9

hsi-ad tune region_growing              # GOA feature selection and the four DoE plans
hsi-ad llm --search 1                   # one LLM search; the thesis ran three
hsi-ad test region_growing
hsi-ad report region_growing
```

Add `--dataset indian_pines` to run one scene. Results go to `results/`, and a step that has already finished isn't repeated.

Two steps are slow on two cores. Tuning thresholding with 30 runs per HLA takes hours per scene, and scoring all 14,000 watershed designs takes from a few minutes (Indian Pines) to over an hour (Botswana).

### The two versions of Chapter 9

`edge_pool` is the method in the thesis. It follows the paper *Hyper-Heuristic Enhancement of Holistically-Nested Edge Detection*: one detector from a pool of 98, scored by the F-score on pairs of labelled pixels. It compares HED, the Taguchi baseline, with ILS-HED. Its results are in [`docs/edge_pool.md`](docs/edge_pool.md).

`edge_detection` is the earlier version of the chapter, kept for reference: any combination of the four detectors (7,000 configurations), scored by the edge loss. There, HED means the network without a classical detector, and the Taguchi baseline is called TG-HED.

### The LLM search

By default the search is manual, as in the thesis. It writes `prompt_001.md` and waits for `reply_001.md`, which should come from a new LLM session that is given only the prompt. `--client anthropic`, `openai` or `ollama` sends the prompts through an API. Every prompt, reply, design and score is stored in `results/region_growing/llm_search_<n>/`, and an interrupted search continues from there.

A design is Python code, and the harness runs it in a separate process with a time limit. That stops crashes and endless loops. It isn't a security sandbox, so run searches in a container if you don't trust the model.

LLM-MRG, the design reported in the thesis, is in [`designs/llm_mrg.py`](src/hsi_ad/paradigms/region_growing/designs/llm_mrg.py). `test` uses it without a search. To test other designs, add their `.py` paths to `test.designs` in `configs/region_growing.yaml`.

## Protocol

The settings are in `configs/protocol.yaml` and follow Chapter 6.

- **Scenes:** Indian Pines, Pavia University, Salinas Valley and Botswana.
- **Splits:** 30 random splits per scene, shared by all paradigms. Training takes 10% of every class, at least 10 pixels.
- **Design split:** edge detection (both versions) and region growing choose their designs on one extra split (seed 42). Its pixels are removed from their test sets.
- **Block split:** region growing is also tested on 30 draws of whole blocks from a 16 x 16 grid.
- **Classifier:** an RBF SVM on the PCs that explain 99% of the variance, followed by a majority vote in each region. Region growing classifies region features instead.
- **Measures:** OA, AA and kappa, plus the objective of each paradigm, PSNR and MSE, and the search cost.
- **Tests:** paired Wilcoxon signed-rank over the 30 runs with the Holm correction where a baseline or method is compared more than once (not in Chapters 8 and 9), and Mann-Whitney U between PSO-WS and GA-WS.
- **Seeds:** each scene has a master seed drawn from the clock and stored in `results/shared/<scene>/seeds.json`. Set `master_seed` in the config to repeat a run.

## How closely it reproduces the thesis

The accuracies in the thesis are in [`docs/results.md`](docs/results.md). A new run draws new splits, so its means differ slightly from those tables.

Checked in December 2026 on Indian Pines, Pavia University and Salinas. Botswana wasn't available for this check.

| Value | Scene | Thesis | This code |
|---|---|---|---|
| WS design, global score | Indian Pines / Pavia / Salinas | 0.834538 / 0.853260 / 0.862343 | identical |
| WS design, regions | Indian Pines / Pavia / Salinas | 88 / 4,977 / 71 | identical |
| Best global score of all 14,000 designs | Indian Pines | 0.831736 | identical |
| LLM-MRG, regions | Indian Pines / Pavia / Salinas | 7,122 / 59,136 / 25,564 | identical |
| LLM-MRG, OA | Indian Pines / Pavia / Salinas | 97.60 / 99.83 / 99.92 | 97.60 / 99.82 / 99.92 |
| LLM-MRG, OA on the block split | Indian Pines / Pavia / Salinas | 64.73 / 87.09 / 94.91 | 63.82 / 85.41 / 93.33 |
| Baseline MRG, OA | Indian Pines / Salinas | 77.10 / 92.49 | 76.88 / 92.61 |
| WS, OA | Indian Pines / Salinas | 75.85 / 76.13 | 76.72 / 76.40 |
| HED network alone, test edge loss (earlier Chapter 9) | Indian Pines / Salinas | 1.0428 / 0.7074 | 1.0437 / 0.6912 |
| HED network alone, OA (earlier Chapter 9) | Indian Pines / Salinas | 86.25 / 91.67 | 87.17 / 91.59 |
| ABC at K = 9, OA | Indian Pines | 76.37 | 76.82 |

Three details differ from the text of the thesis, or aren't stated in it:

- **HED runtime.** The thesis ran HED as an ONNX graph in OpenCV. Here the same network, weights and input run in PyTorch. See [`docs/hed_pipelines.md`](docs/hed_pipelines.md).
- **ABC.** Chapter 6 says the ABC was written in C. Here it's compiled with Numba, so no C compiler is needed.
- **Linear SVM in region growing.** It stops after 200,000 iterations (`LINEAR_SVM_ITERATIONS` in `harness.py`), because some DoE settings may not finish otherwise.

The designs LLM-S1 and LLM-S3 and the archive of the three searches (`llm_search_records.zip`) aren't in this repository.

## Layout

```
configs/                    scenes, protocol, one file per paradigm, reference values
data/                       scenes and HED weights (not committed)
docs/                       thesis results, notes on the HED pipelines
src/hsi_ad/
  data/                     loading, PCA and derived images, splits
  classify.py, regions.py   pixel SVM, connected regions, majority vote
  doe/                      Taguchi arrays, OFAT, grid search, SMAC
  hla/search.py             ILS, GA and PSO over discrete design spaces
  hla/llm/                  LLM search: prompts, clients, evolution
  paradigms/                the four segmentation methods
  evaluation/               measures and statistical tests
  experiments/              the experiments of Chapters 7 to 10 and the command line
tests/
```

## Author

Mzoxolo Mbini, University of Pretoria · ORCID [0009-0009-2181-5296](https://orcid.org/0009-0009-2181-5296) 
