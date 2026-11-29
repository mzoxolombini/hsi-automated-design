# Data

Put the benchmark `.mat` files in `data/raw/`. They're not committed. File and variable names are set in `configs/datasets.yaml`, so edit that file if your copies are named differently.

| Scene | Files | Source |
|---|---|---|
| Indian Pines | `Indian_pines_corrected.mat`, `Indian_pines_gt.mat` | GIC, University of the Basque Country (EHU) hyperspectral scenes page |
| Pavia University | `PaviaU.mat`, `PaviaU_gt.mat` | same |
| Salinas Valley | `Salinas_corrected.mat`, `Salinas_gt.mat` | same |
| Botswana | `Botswana.mat`, `Botswana_gt.mat` | same |
| Houston 2013 | `Houston.mat`, `Houston_gt.mat` | IEEE GRSS Data Fusion Contest 2013 (convert the released GeoTIFFs to .mat) |

If a cube and its ground truth sit in one file, set `gt_file` to the same name as `file`.
