# Results reported in the thesis

Overall accuracy (%), mean of 30 test runs. These numbers come from the chapters, not from a run of this repository. The full tables (AA, kappa, objectives, cost and tests) are in the thesis.

## Multilevel thresholding (Chapter 7)

| Scene | K | ABC (Taguchi) | ILSABC | GAABC |
|---|---|---|---|---|
| Indian Pines | 3 | 51.51 | 51.85 | 52.04 |
| | 4 | 63.64 | 64.05 | 64.06 |
| | 7 | 73.11 | 70.83 | 70.85 |
| | 9 | 76.37 | 74.96 | 75.29 |
| Pavia University | 3 | 48.23 | 48.23 | 48.23 |
| | 4 | 48.11 | 48.05 | 47.97 |
| | 7 | 61.90 | 61.45 | 59.92 |
| | 9 | 67.06 | 67.74 | 68.02 |
| Salinas | 3 | 32.40 | 32.31 | 32.25 |
| | 4 | 60.98 | 66.06 + | 66.48 + |
| | 7 | 72.13 | 75.17 | 75.52 |
| | 9 | 81.45 | 79.79 | 80.90 |
| Botswana | 3 | 29.89 | 30.32 + | 30.32 + |
| | 4 | 40.28 | 38.88 | 39.83 |
| | 7 | 66.90 | 64.87 | 64.87 |
| | 9 | 71.93 | 73.60 | 75.73 |

`+` and `-`: significantly better or worse than the Taguchi baseline.

## Watershed transform (Chapter 8)

| Scene | WS (Taguchi) | PSO-WS | GA-WS |
|---|---|---|---|
| Indian Pines | 75.85 | 75.99 | 75.99 |
| Pavia University | 91.15 | 91.74 + | 91.74 + |
| Salinas | 76.13 | 78.44 + | 78.44 + |
| Botswana | 93.59 | 91.49 - | 62.36 - |

## Edge detection (Chapter 9)

| Scene | SVM, no regions | HED | TG-HED (Taguchi) | ILS-HED |
|---|---|---|---|---|
| Indian Pines | 74.78 | 86.25 | 88.31 | 87.42 - |
| Pavia University | 86.08 | 89.26 | 87.93 | 87.96 |
| Salinas | 89.19 | 91.67 | 93.44 | 92.57 |
| Botswana | 90.21 | 82.27 | 42.96 | 47.21 |

`-`: ILS-HED significantly worse than TG-HED.

## Region growing (Chapter 10)

| Scene | Baseline MRG | MRG-ASVM | Best DoE (SMAC) | LLM-MRG |
|---|---|---|---|---|
| Indian Pines | 77.10 | 76.92 | 87.42 | 97.60 + |
| Pavia University | 91.52 | 90.43 | 95.42 | 99.83 + |
| Salinas | 92.49 | 92.02 | 95.52 | 99.92 + |
| Botswana | 89.43 | 88.71 | 92.56 | 99.49 + |

Block split:

| Scene | Baseline MRG | MRG-ASVM | Best DoE (SMAC) | LLM-MRG |
|---|---|---|---|---|
| Indian Pines | 58.59 | 58.82 | 61.19 | 64.73 + |
| Pavia University | 79.69 | 79.32 | 79.73 | 87.09 + |
| Salinas | 83.37 | 83.35 | 85.13 | 94.91 + |
| Botswana | 81.30 | 81.32 | 80.85 | 81.25 |

`+`: LLM-MRG significantly better than every method it was compared with.

Baseline MRG with the SVM of LLM-MRG, block split: 53.76, 73.24, 78.42 and 74.18 on the four scenes. LLM-MRG is significantly better on all of them.

Control experiments (`hsi-ad controls`), mean OA. `*`: significantly different from LLM-MRG, Holm over the three controls.

| Split | Scene | LLM-MRG | No region growing | No coordinates | Nearest training pixel |
|---|---|---|---|---|---|
| Random | Indian Pines | 97.60 | 98.08 * | 97.23 * | 97.28 * |
| Random | Pavia University | 99.83 | 99.91 * | 99.74 * | 98.90 * |
| Random | Salinas | 99.92 | 99.94 * | 99.82 * | 99.80 * |
| Random | Botswana | 99.49 | 99.78 * | 99.41 * | 99.11 * |
| Block | Indian Pines | 64.73 | 64.31 | 62.47 * | 57.84 * |
| Block | Pavia University | 87.09 | 86.76 | 87.19 | 58.99 * |
| Block | Salinas | 94.91 | 94.76 | 89.96 * | 76.38 * |
| Block | Botswana | 81.25 | 82.47 * | 82.31 * | 53.99 * |

The same features are as accurate without region growing, so the gain of LLM-MRG comes from how it describes the pixels and their surroundings.
