# Which HED pipeline produced the results of Chapter 9

This check was made on the earlier version of Chapter 9 (`edge_detection`), where HED means the network without a classical detector. The current version (`edge_pool`) uses the same `caffe` pipeline and weights.

HED weights only work with the input scaling they were trained with. The code has two pipelines, set by `hed.pipeline` in `configs/edge_pool.yaml` and `configs/edge_detection.yaml`.

| | `caffe` (default) | `imagenet` |
|---|---|---|
| Input | BGR, grey levels minus the mean (104.007, 116.669, 122.679) | RGB scaled to [0, 1], standardised with the ImageNet mean and SD |
| 2 x 2 pooling | rounds up | rounds down |
| Weights | `hed-tensor` 2.0.0, trained with the original authors' recipe | `hed_pretrained_bsds.pth` |
| Described in | Chapter 9 and the technical specifications of Chapter 6 | an earlier draft of Chapter 9 |

Both were run with the `hed-tensor` weights and compared with the mean edge loss on the test pairs (Table "Mean edge loss on the test pairs"). The loss is averaged over 16 random splits. The seeds of the thesis splits aren't in this repository, so differences of 0.01 to 0.02 are expected.

| Scene | Detector | Thesis | `caffe` | `imagenet` |
|---|---|---|---|---|
| Indian Pines | HED | 1.0428 | 1.044 | 1.137 |
| | TG-HED | 0.9055 | 0.891 | 0.886 |
| Pavia University | HED | 0.4114 | 0.414 | 0.649 |
| | TG-HED | 0.3773 | 0.382 | 0.526 |
| Salinas | HED | 0.7074 | 0.713 | 0.889 |
| | TG-HED | 0.4460 | 0.442 | 0.548 |

`caffe` reproduces the thesis and `imagenet` doesn't, so `caffe` is the default. `hed_pretrained_bsds.pth` itself wasn't available for this comparison.

The sign of a principal component is arbitrary, but HED reacts to it. The loadings of every component are therefore signed so that they sum to a positive number. With PC3 the other way round, the losses on Pavia University and Salinas no longer match.
