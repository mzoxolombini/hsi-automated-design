# Edge detection in Chapter 9: a pool of 98 detectors

Run on 28 December 2026 on all four scenes. This is the method of Chapter 9.

One classical detector (48 Canny, 8 Sobel, 18 Laplacian or 24 Gabor configurations) is fused with the five side outputs of the frozen HED network by seven scalars. The scenes have no edge ground truth, so the objective is the F-score on pairs of labelled pixels, at the best single threshold.

Two methods are compared. **HED** is the baseline: the network with the detector chosen by a Taguchi L16 plan. **ILS-HED** is the network with the detector found by iterated local search.

## Results

Mean of 30 test runs. `+` and `-`: ILS-HED significantly better or worse than HED (paired Wilcoxon, p < 0.05). There is one comparison per scene and measure, so the p-values aren't corrected.

| Measure | Scene | SVM, no regions | HED (Taguchi) | ILS-HED | p |
|---|---|---|---|---|---|
| OA (%) | Indian Pines | 74.52 | 86.99 | 88.16 + | <0.001 |
| | Pavia University | 85.54 | 88.72 | 88.65 | 0.570 |
| | Salinas | 89.27 | 92.71 | 93.33 + | 0.006 |
| | Botswana | 90.48 | 84.21 | 82.82 - | 0.031 |
| F-score, test pairs | Indian Pines | | 0.696 | 0.767 + | <0.001 |
| | Pavia University | | 0.677 | 0.692 + | <0.001 |
| | Salinas | | 0.740 | 0.751 + | <0.001 |
| | Botswana | | 0.793 | 0.834 + | <0.001 |

| Scene | HED (rank of 98) | ILS-HED, best of 30 runs (rank) | Runs that found the best |
|---|---|---|---|
| Indian Pines | Canny 1.5, 50, 200 (56) | Canny 1.0, 25, 150 (1) | 9 |
| Pavia University | Sobel 3, 150 (8) | Gabor 4, 5, 1.0, 100 (1) | 17 |
| Salinas | Canny 1.5, 50, 100 (3) | Canny 1.0, 50, 150 (1) | 5 |
| Botswana | Sobel 3, 150 (21) | Sobel 5, 150 (1) | 25 |

## What to know when reading them

- One ILS run scores about 34 different configurations. A random search of that size finds the best one with probability 0.35, so a single run is more reliable than random search only on Pavia University and Botswana. Scoring all 98 takes less than 10 seconds.
- On Botswana, ILS-HED has the higher F-score but a significantly lower OA. Both detectors are 6 to 8 points of OA below the SVM without regions. Its labelled fields are small, and the vote gives them the class of the larger region around them. Only 30 validation pairs come from different classes, so its F-score is less certain.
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
