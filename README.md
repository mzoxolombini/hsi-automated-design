# Automated Design of Hyperspectral Image Segmentation

Code for the PhD thesis *Automated Design of Hyperspectral Image Segmentation* (Mzoxolo Mbini, University of Pretoria).

A meta-optimiser, the high-level algorithm (HLA), designs a classical segmentation method or its base optimiser, the low-level algorithm (LLA). Each automated design is compared with the same method configured by design of experiments (DoE), on four hyperspectral scenes and the same 30 test runs.

| Paradigm | Chapter | LLA | Baseline | HLA | What is designed |
|---|---|---|---|---|---|
| Multilevel thresholding | 7 | ABC maximising Kapur's entropy | Taguchi L16 | ILS and GA | colony size, limit, cycles, step range |
| Watershed transform | 8 | Marker-controlled watershed | Taguchi L16 | PSO and GA | smoothing, gradient, bands, marker depth, compactness, minimum area |
| Edge detection | 9 | HED network, frozen, fused with one classical detector | Taguchi L16 | ILS | the detector and its settings, from a pool of 98 |
| Region growing | 10 | Modified region growing (MRG) | Baseline MRG, MRG-ASVM, and OFAT, grid search, Taguchi L25 and SMAC | LLM-driven evolutionary search | the code that forms and describes regions |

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
hsi-ad repeat                           # Chapter 9: the design repeated on 30 further design splits

hsi-ad tune region_growing              # GOA feature selection and the four DoE plans
hsi-ad llm --search 1                   # one LLM search; the thesis ran three
hsi-ad test region_growing
hsi-ad controls                         # LLM-MRG without region growing, without coordinates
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
- **Seeds:** `master_seed` is 20261213, the one of the thesis. Set it to `null` to draw one from the clock; it's stored in `results/shared/<scene>/seeds.json`.

## How closely it reproduces the thesis

The accuracies in the thesis are in [`docs/results.md`](docs/results.md). Master seed 20261213, the default, gives the design split, the 30 test splits and the block draws of the thesis.

Checked in December 2026 on Indian Pines, Pavia University and Salinas. Botswana wasn't available for this check.

| Value | Scene | Thesis | This code |
|---|---|---|---|
| ABC, OA at K = 3 / 4 / 7 / 9 | Indian Pines | 51.51 / 63.64 / 73.11 / 76.37 | identical |
| | Pavia University | 48.23 / 48.11 / 61.90 / 67.06 | 48.23 / 48.11 / 61.90 / **67.52** |
| | Salinas | 32.40 / 60.98 / 72.13 / 81.45 | identical |
| WS, OA | Indian Pines / Pavia / Salinas | 75.85 / 91.15 / 76.13 | identical |
| WS, global score and regions | Indian Pines / Pavia / Salinas | 0.834538, 88 / 0.853260, 4,977 / 0.862343, 71 | identical |
| PSO-WS, runs at the optimum and designs scored | Indian Pines / Salinas | 29, 292 / 7, 316 | identical |
| GA-WS, the same | Indian Pines / Salinas | 30, 574 / 2, 801 | identical |
| HED, TG-HED, ILS-HED, OA (earlier Chapter 9) | Indian Pines | 86.25 / 88.31 / 87.42 | identical |
| | Pavia University | 89.26 / 87.93 / 87.96 | identical |
| | Salinas | 91.67 / 93.44 / 92.57 | 91.67 / **93.43** / 92.57 |
| HED, TG-HED, ILS-HED, test edge loss (earlier Chapter 9) | all three | Table "Mean edge loss on the test pairs" | identical |
| ILS-HED, runs at the optimum (earlier Chapter 9) | Indian Pines / Pavia / Salinas | 24 / 21 / 6 | 24 / **16** / 6 |
| LLM-MRG, OA | Indian Pines / Pavia / Salinas | 97.60 / 99.83 / 99.92 | identical |
| LLM-MRG, OA on the block split | Indian Pines / Pavia / Salinas | 64.73 / 87.09 / 94.91 | identical |
| Baseline MRG, OA | Indian Pines / Pavia / Salinas | 77.10 / 91.52 / 92.49 | identical |
| Fitness of all 73 LLM designs | Indian Pines / Pavia / Salinas | `records/llm_search` | identical to 4 decimals |

"Identical" means at the precision printed in the thesis. Three values, in bold, differ:

- **ABC on Pavia University, K = 9.** The original ABC was compiled C. Its result changes with how the compiler rounds one operation (mean Kapur 30.2414 or 30.2484, thesis 30.2495). This code equals the second build.
- **ILS-HED on Pavia University.** The thesis ran HED through OpenCV and this code uses PyTorch. The edge maps differ by at most 0.000004, which reorders a few almost equal configurations and so changes where some runs stop. The reported configuration is the same. See [`docs/hed_pipelines.md`](docs/hed_pipelines.md).
- **TG-HED on Salinas.** The mean OA is 93.4345 here, against 93.44 in the thesis. The configuration and the test edge loss are the same. The PyTorch edge maps are the likely cause, but this wasn't confirmed.

Region growing was checked on all four scenes on 31 December 2026. `hsi-ad check` matches on Botswana too, and the OA of Baseline MRG, the best DoE design, LLM-S1, LLM-MRG and LLM-S3 is identical on both splits. So is the fitness of OFAT, grid search and Taguchi. Two parts don't repeat: SMAC finds another design in newer versions, and the feature selection of MRG-ASVM gives other subsets. See [`records/region_growing_tests/`](records/region_growing_tests/README.md).

Not compared yet: the other paradigms on Botswana, the watershed searches on Pavia University, GAABC, and ILSABC beyond K = 3 on Indian Pines (OA 51.85, identical).

## Layout

```
configs/                    scenes, protocol, one file per paradigm, reference values
data/                       scenes and HED weights (not committed)
docs/                       thesis results, notes on the HED pipelines, source of Figure 11.1
records/llm_search/         prompts, replies, designs and scores of the three LLM searches
records/region_growing_tests/  every test run of Chapter 10 and its control experiments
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
