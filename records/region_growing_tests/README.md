# Test runs of Chapter 10

Results of 31 December 2026, made with this code on all four scenes (master seed 20261213).

- `runs.csv`: OA, AA, kappa and mF1 of every run, on the 30 random splits and the 30 block draws.
- `controls.csv`: OA of LLM-MRG and of the three control experiments on the same splits.

The mean OA of every method in `runs.csv` is identical to the thesis at the precision printed there.

**MRG-ASVM isn't included.** The feature selection used for the thesis isn't in this repository, so its values can't be repeated exactly. The selection here gives other subsets, and the OA depends on the seed: on Indian Pines it was 76.98 and 79.31 with two seeds, against 76.92 in the thesis.

**SMAC.** A rerun with SMAC3 2.4.1 found another design (fitness 90.21) than the thesis (91.26). The thesis design was identified from the region counts printed in the figures, which match on all four scenes, and from its fitness. It's fixed as `test.thesis_smac` in `configs/region_growing.yaml`.
