# Data

Nothing in this folder is committed. File names, variable names, shapes and pixel counts are in `configs/datasets.yaml`, and every scene is checked against them when it's loaded.

## Scenes: `data/raw/`

| Scene | Files |
|---|---|
| Indian Pines | `Indian_pines_corrected.mat`, `Indian_pines_gt.mat` |
| Pavia University | `PaviaU.mat`, `PaviaU_gt.mat` |
| Salinas Valley | `Salinas_corrected.mat`, `Salinas_gt.mat` |
| Botswana | `Botswana.mat`, `Botswana_gt.mat` |

All four are on the hyperspectral scenes page of the University of the Basque Country (EHU).

## HED weights: `data/weights/`

Edge detection needs a HED model trained on BSDS500. The default is the file inside the `hed-tensor` package (version 2.0.0, MIT licence):

```bash
pip download hed-tensor==2.0.0 --no-deps -d /tmp/hed
unzip -j /tmp/hed/hed_tensor-2.0.0-py3-none-any.whl 'hed_tensor/weights/*.h5' -d data/weights
```

To use another checkpoint, change `hed.weights` in `configs/edge_pool.yaml` (and `configs/edge_detection.yaml` for the earlier version of Chapter 9) and read `docs/hed_pipelines.md` first.
