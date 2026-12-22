"""HED side outputs (Xie and Tu, 2015) in PyTorch. The weights are never changed.

VGG-16 convolutions with one pixel of zero padding, 2 x 2 max pooling, a 1 x 1 convolution per
block, and bilinear upsampling to the input size. Two pipelines are provided, because the weights,
the input scaling and the pooling have to agree (see docs/hed_pipelines.md):

* ``caffe``     BGR minus the mean in grey levels, pooling rounds up; the input that HED weights
                trained with the authors' recipe expect (hed-tensor 2.0.0). Reproduces Ch. 9.
* ``imagenet``  RGB scaled to [0, 1] and standardised with the ImageNet mean and SD, pooling rounds
                down; the pipeline the text of Ch. 9 describes for hed_pretrained_bsds.pth.

Loading is strict: a file without all 13 backbone and 5 side convolutions raises an error, so a
run can never use randomly initialised layers without saying so.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BLOCKS = [(1, 3, 64, 2), (2, 64, 128, 2), (3, 128, 256, 3), (4, 256, 512, 3), (5, 512, 512, 3)]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
BGR_MEAN = (104.00699, 116.66877, 122.67892)
_SNIKLAUS = ("One", "Two", "Thr", "Fou", "Fiv")


class HED(nn.Module):
    def __init__(self, ceil_mode: bool = False):
        super().__init__()
        self.ceil_mode = ceil_mode
        for b, cin, cout, n in BLOCKS:
            for i in range(1, n + 1):
                setattr(self, f"conv{b}_{i}", nn.Conv2d(cin if i == 1 else cout, cout, 3, padding=1))
            setattr(self, f"side{b}", nn.Conv2d(cout, 1, 1))

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        size, out = x.shape[2:], []
        for b, _, _, n in BLOCKS:
            if b > 1:
                x = F.max_pool2d(x, 2, 2, ceil_mode=self.ceil_mode)
            for i in range(1, n + 1):
                x = F.relu(getattr(self, f"conv{b}_{i}")(x))
            s = getattr(self, f"side{b}")(x)
            out.append(torch.sigmoid(F.interpolate(s, size=size, mode="bilinear", align_corners=False)))
        return out


def _aliases(name: str) -> List[str]:
    """Names the same layer has in the common HED checkpoints."""
    layer, kind = name.rsplit(".", 1)
    if layer.startswith("side"):
        b = int(layer[4:])
        stems = [f"score_dsn{b}", f"dsn{b}", f"netScore{_SNIKLAUS[b - 1]}", f"moduleScore{_SNIKLAUS[b - 1]}"]
    else:
        b, i = map(int, layer[4:].split("_"))
        pos = 2 * (i - 1) + (b > 1)                   # position in a Sequential: [pool], conv, relu, ...
        stems = [f"conv{b}.{pos}", f"netVgg{_SNIKLAUS[b - 1]}.{pos}", f"moduleVgg{_SNIKLAUS[b - 1]}.{pos}"]
    return [name] + [f"{s}.{kind}" for s in stems]


def _read_keras(path) -> Dict[str, torch.Tensor]:
    """Weights of the hed-tensor package (Keras .weights.h5), renamed and transposed."""
    import h5py
    out = {}
    with h5py.File(path, "r") as f:
        for b, _, _, n in BLOCKS:
            layers = {f"conv{b}_{i}": f"block{b}/layers/conv2d{'' if i == 1 else f'_{i - 1}'}/vars" for i in range(1, n + 1)}
            layers[f"side{b}"] = f"dsn{b}/vars"
            for name, group in layers.items():
                out[f"{name}.weight"] = torch.from_numpy(f[group]["0"][()].transpose(3, 2, 0, 1).copy())
                out[f"{name}.bias"] = torch.from_numpy(f[group]["1"][()])
    return out


def load_weights(model: HED, path) -> HED:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. See data/README.md for the HED weights.")
    if str(path).endswith(".h5"):
        raw = _read_keras(path)
    else:
        raw = torch.load(path, map_location="cpu", weights_only=True)
    raw = raw.get("state_dict", raw.get("net", raw))
    raw = {k[7:] if k.startswith("module.") else k: v for k, v in raw.items()}
    state: Dict[str, torch.Tensor] = {}
    for name, param in model.state_dict().items():
        hit = next((raw[a] for a in _aliases(name) if a in raw), None)
        if hit is None or hit.shape != param.shape:
            raise ValueError(f"{path}: no weights for {name} {tuple(param.shape)}. Tried {_aliases(name)}")
        state[name] = hit
    model.load_state_dict(state, strict=True)
    return model


def preprocess(rgb_u8: np.ndarray, pipeline: str) -> np.ndarray:
    x = rgb_u8.astype(np.float32)
    if pipeline == "caffe":
        return x[..., ::-1] - np.float32(BGR_MEAN)
    if pipeline == "imagenet":
        return (x / 255 - np.float32(MEAN)) / np.float32(STD)
    raise ValueError(f"unknown HED pipeline {pipeline!r}")


@torch.no_grad()
def side_outputs(rgb_u8: np.ndarray, weights, pipeline: str = "caffe") -> List[np.ndarray]:
    """Five edge maps with values in [0, 1], at the size of the input."""
    model = load_weights(HED(ceil_mode=pipeline == "caffe"), weights).eval()
    x = torch.from_numpy(np.ascontiguousarray(preprocess(rgb_u8, pipeline))).permute(2, 0, 1)[None]
    return [s[0, 0].numpy().astype(np.float64) for s in model(x)]
