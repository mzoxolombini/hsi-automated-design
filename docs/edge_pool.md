# Edge detection in Chapter 9: a pool of 98 detectors

Run on 29 December 2026 on all four scenes, with the 30 test splits and the design split of the thesis (master seed 20261213). This is the method of Chapter 9.

One classical detector (48 Canny, 8 Sobel, 18 Laplacian or 24 Gabor configurations) is fused with the five side outputs of the frozen HED network by seven scalars. The scenes have no edge ground truth, so the objective is the F-score on pairs of labelled pixels, at the best single threshold.

Two methods are compared. **HED** is the baseline: the network with the detector chosen by a Taguchi L16 plan. **ILS-HED** is the network with the detector found by iterated local search.

## Results

Mean of 30 test runs. `+` and `-`: ILS-HED significantly better or worse than HED (paired Wilcoxon, p < 0.05). There is one comparison per scene and measure, so the p-values aren't corrected.

| Measure | Scene | SVM, no regions | HED (Taguchi) | ILS-HED | p |
|---|---|---|---|---|---|
| OA (%) | Indian Pines | 74.78 | 86.28 | 87.42 + | <0.001 |
| | Pavia University | 86.08 | 89.45 | 89.56 | 0.730 |
| | Salinas | 89.19 | 92.32 | 92.31 | 0.824 |
| | Botswana | 90.21 | 58.34 | 74.82 + | <0.001 |
| F-score, test pairs | Indian Pines | | 0.702 | 0.757 + | <0.001 |
| | Pavia University | | 0.672 | 0.690 + | <0.001 |
| | Salinas | | 0.736 | 0.743 + | <0.001 |
| | Botswana | | 0.753 | 0.793 + | 0.002 |

| Scene | HED (rank of 98) | ILS-HED, best of 30 runs (rank) | Runs that found the best |
|---|---|---|---|
| Indian Pines | Canny 1.5, 50, 200 (89) | Canny 1.0, 75, 150 (1) | 24 |
| Pavia University | Sobel 3, 150 (8) | Gabor 4, 5, 1.0, 100 (1) | 23 |
| Salinas | Canny 1.5, 50, 100 (4) | Canny 1.0, 75, 150 (1) | 24 |
| Botswana | Sobel 3, 100 (3, tied with 17 others) | Canny 1.0, 10, 100 (1) | 16 |

## The design repeated on 30 further design splits

The tables above rest on one design split (seed 42). `hsi-ad repeat` draws 30 more with seeds 1001 to 1030. On each one, the Taguchi plan and 30 ILS runs choose again, and the choices are tested on the same 30 test splits without the pixels of that design split. The OA (%) is averaged over the test splits, so there is one paired value per design split.

| Scene | HED (SD) | ILS-HED (SD) | Difference | p | Better / worse / equal | Against the best trial run |
|---|---|---|---|---|---|---|
| Indian Pines | 86.88 (0.53) | 87.36 (0.40) | +0.48 | <0.001 | 23 / 5 / 2 | +0.15 (p = 0.021) |
| Pavia University | 89.50 (0.08) | 89.54 (0.32) | +0.04 | 0.210 | 19 / 10 / 1 | +0.35 (p < 0.001) |
| Salinas | 92.34 (0.03) | 92.73 (0.31) | +0.39 | <0.001 | 23 / 7 / 0 | +0.39 (p < 0.001) |
| Botswana | 77.47 (9.44) | 77.12 (4.72) | -0.35 | 0.213 | 7 / 19 / 4 | +1.01 (p = 0.446) |

ILS-HED is significantly better on Indian Pines and Salinas, by less than half a point. The gain of 16.48 points on Botswana in the first table came from its design split and does not hold on the others. The design splits overlap and come from the same scenes, so the p-values describe other draws of pixels, not new scenes. The conclusions of Chapter 9 rest on this table.

## What to know when reading them

- The outcome depends on the splits. An earlier run with another design split and 30 other test splits gave ILS-HED minus HED = +1.17 (Indian Pines, significant), -0.06 (Pavia University), +0.62 (Salinas, significant) and -1.39 (Botswana, significant). Only Indian Pines and Pavia University had the same outcome in both.
- On Botswana, both detectors are far below the SVM without regions, and their OA varies widely between runs (32.8 to 87.4 for HED, 58.9 to 89.0 for ILS-HED). Only 21 fitting and 10 validation pairs come from different classes.
- On Indian Pines, the Taguchi combination ranks 89th, although its best trial run ranks near the top. Against that trial run, ILS-HED gains only 0.05 points (p = 0.984).
- One ILS run scores 43 to 51 different configurations on average. A random search of that size finds the best one with probability 0.44 to 0.52, and 53% to 80% of the ILS runs find it. The difference is significant on all scenes except Botswana (binomial test). Scoring all 98 takes less than 10 seconds.

## Differences from the paper

- The F-score is computed on pairs of pixels, not on edge maps.
- The fusion is solved to convergence as a class-balanced logistic regression, not with 20 epochs of Adam.
- The ILS has a local search over neighbouring configurations (one setting, one option up or down, first improvement), as in Chapter 7. In the paper, the local search is only the fit of the fusion. The perturbation changes two settings instead of one, ties are accepted, and a run stops after 10 iterations without improvement instead of after 50.
- A Taguchi baseline was added.
- The FM3 filter is left out, because no configuration in the pool can trigger it. The configuration predictor is left out too, because it needs many training images.

## Repeating the run

`master_seed` in `configs/protocol.yaml` is already the one of the thesis.

```bash
hsi-ad prepare
hsi-ad tune edge_pool
hsi-ad test edge_pool
hsi-ad report edge_pool
hsi-ad repeat                           # the 30 further design splits
```
