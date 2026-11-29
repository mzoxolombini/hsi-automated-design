# Automated Design of Hyperspectral Image Segmentation

Code for the PhD thesis *Automated Design of Hyperspectral Image Segmentation* (Mzoxolo Mbini, University of Pretoria).

The repository follows the scope in Chapter 1 of the thesis. A computational-intelligence search, the **high-level algorithm (HLA)**, searches a space of predefined algorithmic primitives and parameters to build or configure a segmentation algorithm for each of four classical paradigms. Each result is compared with the most widely used baseline for that paradigm, tuned by Grid Search and Design of Experiments, the **low-level algorithm (LLA)**. Everything runs on five public benchmark scenes and is scored on segmentation accuracy only.

## Scope at a glance

| Scope item (Ch. 1) | Where it lives |
|---|---|
| Automated design: HLA searching primitives | `src/hsi_ad/hla/` (ILS, SA, meta-GA, DE, PSO, LLM/EoH), `src/hsi_ad/core/search_space.py` |
| Baseline per paradigm, tuned by Grid Search / DoE (LLA) | `src/hsi_ad/paradigms/*`, `src/hsi_ad/lla/doe.py` (OFAT, grid, Taguchi L25, SMAC) |
| Equal budget, same fitness for both sides | `src/hsi_ad/core/budget.py`, `src/hsi_ad/core/fitness.py` |
| Five benchmark datasets | `configs/datasets.yaml`, `src/hsi_ad/data/` |
| Metrics: OA, AA, mIoU, per-class F1, mF1 (+ region purity) | `src/hsi_ad/evaluation/metrics.py` |
| Hypothesis tests, robustness, generalisation | `src/hsi_ad/evaluation/stats.py`, `src/hsi_ad/data/splits.py` |
| Out of scope | embedded latency and energy measurements |

### The four strands

| Paradigm | Baseline (LLA) | Automated design (HLA) | Thesis chapter | Config |
|---|---|---|---|---|
| Multilevel thresholding | GA maximising multilevel Otsu on PC1 | ILS, SA (single-point), meta-GA and DE (multipoint) configure the GA | 7 | `configs/thresholding.yaml` |
| Region growing | MRG-ASVM on the V channel | LLM-driven EoH search that rewrites the region-forming and region-description code | 8 | `configs/region_growing.yaml` |
| Watershed | Marker-controlled watershed | PSO on the gradient threshold; WS-GA jointly over PCA, smoothing, gradient threshold, minimum region size and classifier | 9 | `configs/watershed.yaml` |
| Edge detection | HED (VGG16) edge map | ILS hyper-heuristic adds classical detectors (Canny, Sobel, Laplacian, Gabor) through a learned 1x1 fusion | 10 | `configs/edge_detection.yaml` |

Every strand also faces the four DoE opponents (OFAT, grid search, Taguchi L25(5^6), SMAC) with the same validation fitness and a matched evaluation budget.

## Layout

```
configs/                 datasets, shared protocol, one file per strand (factors, levels, budgets)
data/raw/                put the .mat files here (not committed, see data/README.md)
src/hsi_ad/
  core/                  search space, budget, pipeline interface, shared labelling, fitness
  data/                  dataset loader, synthetic scene, 70/30 / inner / block / bridging splits
  lla/doe.py             OFAT, grid search, Taguchi L25 with S/N main effects, SMAC
  hla/optimisers.py      ILS, SA, meta-GA, DE, PSO over the unit-cube encoding
  hla/llm/               EoH search (E1, E2, M1, M2), LLM clients, region-grouped fitness
  paradigms/             thresholding, region_growing, watershed, edge_detection
  evaluation/            metrics (OA, AA, kappa, mIoU, F1, mF1, purity) and statistics
  experiments/           runner, split-level analysis, CLI
tests/                   unit and end-to-end tests on a synthetic scene
```

## Install

```bash
pip install -e ".[dev]"          # core: thresholding, watershed, region growing, DoE
pip install -e ".[hed]"          # adds torch for the HED backbone
pip install -e ".[smac]"         # adds the SMAC opponent
pip install -e ".[llm]"          # adds API clients for the LLM search (manual mode needs none)
```

Python 3.9 or newer. Install in editable mode so the package can find `configs/`.

## Usage

```bash
# quick check of every strand on a small synthetic scene
hsi-ad demo

# full protocol for one strand: 5 splits x (baseline + DoE + HLA) x 10 run seeds
hsi-ad run --paradigm watershed --dataset indian_pines

# selected methods, the spatially disjoint 8x8 block check, or the 200-per-class bridging split
hsi-ad run --paradigm thresholding --dataset all --k 10 --methods baseline,grid,taguchi,sa,de
hsi-ad run --paradigm edge_detection --dataset pavia_university --split block

# split-level paired tests (df = 4), Wilcoxon cross-check, Holm correction, Cohen's d
hsi-ad compare results/watershed/*.jsonl --enhanced ws_ga --opponent smac --metric oa

# LLM automated design of region growing (manual mode writes prompts to results/llm_logs/)
hsi-ad llm --client manual
```

Results are appended to `results/<paradigm>/<dataset>_<split>.jsonl`, one line per split, method and run seed, with the chosen configuration, the budget actually used and every metric. The split masks are saved next to them so all strands can reuse identical pixels.

## Protocol

These settings live in `configs/protocol.yaml` and follow Chapter 5.

- Uniform 70/30 stratified split of labelled pixels. Tuning uses only the 70% part, cut again 75/25 (seed 7) into inner-train and validation. The 30% test split is touched once, for the final evaluation.
- Five independent splits with ten run seeds each, a 5 x 10 grid per scene and method. The split is the replicate unit for the hypothesis test, so n = 5 and the one-sided critical t is 2.132 at 95%.
- Holm's step-down correction across 4 strands x 5 scenes = 20 p-values per metric. A strand only claims to beat its best DoE opponent if the claim survives the correction.
- Robustness is the across-split SD of OA. Generalisation is checked within a scene with the 8x8 block split and across scenes by requiring the gain on every dataset.
- Absolute 70/30 numbers are not comparable with papers that use fixed-count or DFC splits. The watershed strand has a 200-per-class bridging run for that.

## Datasets

Indian Pines, Pavia University, Salinas Valley, Houston 2013 and Botswana. Sensors, sizes and file names are in `configs/datasets.yaml`, and download notes are in `data/README.md`.

## Reported results (Overall Accuracy)

These are the values reported in thesis Chapter 10 (Tables 10.1, 10.2 and 10.5), mean over 10 runs on a 70/30 stratified split. They come from the thesis, not from running this code, and they predate the 5 x 10 split protocol above.

| Dataset | Baseline HED | ILS-HED | Baseline WS | WS-GA | Baseline GA | DE-GA |
|---|---|---|---|---|---|---|
| Indian Pines | 72.4 % | 78.9 % | 75.3 % | 91.2 % | 74.1 % | 70.6 % |
| Pavia University | 81.2 % | 86.7 % | 81.0 % | 96.5 % | 79.8 % | 76.2 % |
| Salinas Valley | 85.6 % | 90.3 % | 88.2 % | 98.9 % | 86.2 % | 82.5 % |
| Houston | 68.9 % | 75.1 % | 71.5 % | 88.7 % | 70.9 % | 67.4 % |
| Botswana | 70.1 % | 76.4 % | 73.8 % | 90.4 % | 72.3 % | 69.0 % |

- WS-GA and ILS-HED improve significantly on their baselines (p < 0.01, paired t-test, as reported in Chapter 10).
- For thresholding, ILS reproduces Baseline GA quality at lower cost (no significant difference, p > 0.05). DE-GA does worse than Baseline GA on every dataset (p < 0.001), so Baseline GA is the best thresholding result.

## Points to check against the thesis

Some details are reimplemented from the thesis text and need a check before numbers from this code go into a chapter.

- Thresholding budget: the code caps every configured GA run at 2,500 Otsu evaluations (k = 2) or 10,000 (k = 10) and lets each HLA or DoE opponent try 25 configurations. Change `otsu_evaluations` and `budget` in `configs/thresholding.yaml` if Chapter 7 counts the budget differently.
- Region growing: the growth rule and the GLCM features follow the four-part rule described in Chapter 5. Compare them with the MRG adaptation section of Chapter 6. `region_grouped_fitness` should match the LLM fitness equation.
- HED: `pretrained: true` only loads ImageNet VGG16 weights. Point `baseline.weights` at a BSDS-trained HED state dict to get the real baseline.

## Author

Mzoxolo Mbini, University of Pretoria · ORCID [0009-0009-2181-5296](https://orcid.org/0009-0009-2181-5296) · u16350244@tuks.co.za
