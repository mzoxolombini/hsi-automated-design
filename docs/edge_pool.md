# Proposed revision of Chapter 9: the pool of 98 detectors

Run on 28 December 2026 on all four scenes. The revision isn't in the thesis yet.

One classical detector (48 Canny, 8 Sobel, 18 Laplacian or 24 Gabor configurations) is fused with the five frozen HED side outputs by seven scalars. The scenes have no edge ground truth, so the objective is the F-score on pairs of labelled pixels, at the best single threshold.

## Results

Mean of 30 test runs. `*`: significantly better than HED. `+`: ILS-HED significantly better than TG-HED (paired Wilcoxon, Holm-corrected, p < 0.05).

| Measure | Scene | SVM, no regions | HED | TG-HED (Taguchi) | ILS-HED |
|---|---|---|---|---|---|
| OA (%) | Indian Pines | 74.52 | 86.60 | 86.99 | 88.16 * + |
| | Pavia University | 85.54 | 88.47 | 88.72 | 88.65 |
| | Salinas | 89.27 | 92.35 | 92.71 * | 93.33 * + |
| | Botswana | 90.48 | 82.01 | 84.21 * | 82.82 |
| F-score, test pairs | Indian Pines | | 0.684 | 0.696 * | 0.767 * + |
| | Pavia University | | 0.640 | 0.677 * | 0.692 * + |
| | Salinas | | 0.622 | 0.740 * | 0.751 * + |
| | Botswana | | 0.648 | 0.793 * | 0.834 * + |

| Scene | TG-HED (rank of 98) | ILS-HED, best of 30 runs (rank) | Runs that found the best |
|---|---|---|---|
| Indian Pines | Canny 1.5, 50, 200 (56) | Canny 1.0, 25, 150 (1) | 9 |
| Pavia University | Sobel 3, 150 (8) | Gabor 4, 5, 1.0, 100 (1) | 17 |
| Salinas | Canny 1.5, 50, 100 (3) | Canny 1.0, 50, 150 (1) | 5 |
| Botswana | Sobel 3, 150 (21) | Sobel 5, 150 (1) | 25 |

## What to know when reading them

- One ILS run scores about 34 different configurations. A random search of that size finds the best one with probability 0.35, so a single run is more reliable than random search only on Pavia University and Botswana. Scoring all 98 takes less than 10 seconds.
- On Botswana, every detector is 6 to 8 points of OA below the SVM without regions. Its labelled fields are small, and the vote gives them the class of the larger region around them. Only 30 validation pairs come from different classes, so its F-score is less certain.
- The Taguchi baseline is weak on Indian Pines. Its best trial run ranked 3rd, but the combination of the best levels ranked 56th.
- The splits are new, so they differ from those behind the other chapters.

## Differences from the paper

- The F-score is computed on pairs of pixels, not on edge maps.
- The fusion is solved to convergence as a class-balanced logistic regression, not with 20 epochs of Adam.
- A Taguchi baseline was added.
- The FM3 filter is left out, because no configuration in the pool can trigger it. The configuration predictor is left out too, because it needs many training images.

## Repeating the run

The master seeds were 318935 (Indian Pines), 724996 (Pavia University), 509254 (Salinas) and 772806 (Botswana). Set `master_seed` in `configs/protocol.yaml` to the seed of one scene, use an empty results folder, and run that scene:

```bash
hsi-ad prepare --dataset indian_pines
hsi-ad tune edge_pool --dataset indian_pines
hsi-ad test edge_pool --dataset indian_pines
hsi-ad report edge_pool
```
