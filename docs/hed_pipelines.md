# The HED input pipeline

HED weights only work with the input scaling they were trained with. The code has two pipelines, set by `hed.pipeline` in `configs/edge_pool.yaml`. Chapter 9 uses `caffe`.

| | `caffe` (default, Chapter 9) | `imagenet` |
|---|---|---|
| Input | BGR, grey levels minus the mean (104.007, 116.669, 122.679) | RGB scaled to [0, 1], standardised with the ImageNet mean and SD |
| 2 x 2 pooling | rounds up | rounds down |
| Weights | `hed-tensor` 2.0.0, trained with the original authors' recipe | checkpoints trained with that scaling |

The `imagenet` pipeline doesn't reproduce the thesis. It is there for other checkpoints.

The sign of a principal component is arbitrary, but HED reacts to it. Every component is therefore signed so that it correlates positively with the mean of the bands, as in the thesis experiments.
