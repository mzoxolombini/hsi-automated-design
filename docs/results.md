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

The design spaces aren't matched. The Taguchi L16 varied only the colony size and the limit, with 30 cycles, whereas ILSABC and GAABC chose between 100 and 1,000 cycles and also set the step range. A further Taguchi design, an L25(5^4) array over the same four parameters as ILSABC and GAABC, was run as a reference (Chapter 11, Limitations). Its mean Kapur's entropy is higher than both in all 12 cases with K of 4 or more, with 150 ABC runs against several thousand for one tuning run. The gain of ILSABC and GAABC in Kapur's entropy therefore appears to come from the wider design space, not from the search.

Mean Kapur's entropy over the 30 test runs, and mean CPU time of one tuning run:

| Scene | K | ABC (L16) | ILSABC | GAABC | Taguchi L25 | ILSABC, s | GAABC, s |
|---|---|---|---|---|---|---|---|
| Indian Pines | 3 | 15.6333 | 15.6336 | 15.6336 | 15.6336 | 2.9 | 17.4 |
| | 4 | 18.6079 | 18.6114 | 18.6115 | 18.6117 | 3.5 | 20.9 |
| | 7 | 25.9976 | 26.0316 | 26.0337 | 26.0927 | 15.0 | 45.2 |
| | 9 | 30.3121 | 30.4163 | 30.4332 | 30.4761 | 31.1 | 66.1 |
| Pavia University | 3 | 15.3784 | 15.3796 | 15.3797 | 15.3794 | 2.9 | 17.2 |
| | 4 | 18.1470 | 18.1599 | 18.1585 | 18.1634 | 4.0 | 20.5 |
| | 7 | 25.8281 | 25.8986 | 25.8906 | 25.9483 | 11.0 | 42.8 |
| | 9 | 30.2495 | 30.3736 | 30.3651 | 30.5071 | 21.3 | 63.7 |
| Salinas | 3 | 15.6902 | 15.6909 | 15.6913 | 15.6913 | 3.1 | 16.6 |
| | 4 | 18.6690 | 18.6804 | 18.6790 | 18.6818 | 3.7 | 19.4 |
| | 7 | 26.4371 | 26.4919 | 26.5013 | 26.5216 | 13.9 | 52.5 |
| | 9 | 30.8309 | 30.9499 | 30.9882 | 31.0984 | 20.0 | 59.7 |
| Botswana | 3 | 14.5607 | 14.5613 | 14.5613 | 14.5613 | 3.3 | 16.7 |
| | 4 | 17.3313 | 17.3418 | 17.3404 | 17.3426 | 3.7 | 20.6 |
| | 7 | 24.6746 | 24.6699 | 24.6699 | 24.8057 | 12.3 | 55.5 |
| | 9 | 28.8712 | 29.0981 | 29.1041 | 29.1221 | 33.9 | 72.6 |

The L25 levels of the colony size, limit and cycles are those of `design_space` in `configs/thresholding.yaml`; the step range has the levels 0.2, 0.6, 1.0, 1.4 and 1.8. Each design was run six times and scored by the larger-the-better S/N ratio. The times were measured with the original ABC, which was compiled C; the Numba version here is slower. GAABC took 2.1 to 6.0 times as long as ILSABC.

The L25 column was repeated with the functions of this repository on 1 January 2027: 15 of the 16 values are identical to four decimals, and Pavia University at K = 9 gives 30.5072. There is no `hsi-ad` command for this reference yet.

## Watershed transform (Chapter 8)

| Scene | WS (Taguchi) | PSO-WS | GA-WS |
|---|---|---|---|
| Indian Pines | 75.85 | 75.99 | 75.99 |
| Pavia University | 91.15 | 91.74 + | 91.74 + |
| Salinas | 76.13 | 78.44 + | 78.44 + |
| Botswana | 93.59 | 91.49 - | 62.36 - |

## Edge detection (Chapter 9)

| Scene | SVM, no regions | HED (Taguchi) | ILS-HED |
|---|---|---|---|
| Indian Pines | 74.78 | 86.28 | 87.42 + |
| Pavia University | 86.08 | 89.45 | 89.56 |
| Salinas | 89.19 | 92.32 | 92.31 |
| Botswana | 90.21 | 58.34 | 74.82 + |

`+`: ILS-HED significantly better than HED. This table uses one design split. Over 30 further design splits, ILS-HED is significantly better on Indian Pines (+0.48) and Salinas (+0.39), and there is no significant difference on Pavia University (+0.04) and Botswana (-0.35). More results are in [`edge_pool.md`](edge_pool.md).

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

Without region growing, the same features are not significantly less accurate on any scene. The gain of LLM-MRG therefore comes mainly from how it describes the pixels and their surroundings. The controls were run only for LLM-MRG, not for LLM-S1 or LLM-S3.

## Comparison across paradigms (Chapter 11)

Gain in mean OA of the automated design over its DoE baseline, in percentage points. `*`: significant difference.

| Scene | Thresholding (K = 9) | Watershed | Edge detection | Region growing, random split | Region growing, block split |
|---|---|---|---|---|---|
| Indian Pines | -1.08 | +0.14 | +1.15 * | +10.18 * | +3.54 * |
| Pavia University | +0.96 | +0.59 * | +0.11 | +4.41 * | +7.36 * |
| Salinas | -0.55 | +2.31 * | -0.01 | +4.40 * | +9.78 * |
| Botswana | +3.80 | -2.10 * | +16.48 * | +6.93 * | +0.40 |

Each value is for the better automated design (ILSABC or GAABC, PSO-WS or GA-WS). On Botswana, GA-WS lost 31.23 points. Edge detection is shown for the main design split; its gain on Botswana was not reproduced on the 30 further design splits. For region growing, the baseline is the best DoE design (SMAC). The gains were computed from unrounded values, so they may differ by 0.01 from the tables above.

The pipelines have different design objectives and classification stages, so this table compares complete pipelines and doesn't rank the segmentation methods. The LaTeX source of the figure is [`figures/fig11_oa_gain.tex`](figures/fig11_oa_gain.tex).
