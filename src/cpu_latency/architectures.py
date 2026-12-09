"""Reference classifiers (one-hidden-layer MLP, two-convolution CNN) and their exact cost.

Both families scale with an integer width multiplier ``w``:

* MLP: flatten -> Linear(in, 64 w) -> ReLU -> Linear(64 w, classes)
* CNN: Conv3x3(c, 8 w) -> ReLU -> MaxPool2 -> Conv3x3(8 w, 16 w) -> ReLU -> MaxPool2
       -> flatten -> Linear(16 w * (h // 4) * (wd // 4), 64 w) -> ReLU -> Linear(64 w, classes)

Parameters and multiply-accumulate operations (MACs, one forward pass of one image) are given in
closed form. Only Conv2d and Linear layers count; biases, ReLU and pooling are neglected.
"""
from dataclasses import dataclass

import torch
from torch import nn

NUM_CLASSES = 10
INPUT_SHAPES = {"fashion-mnist": (1, 28, 28), "cifar10": (3, 32, 32)}
KINDS = ("mlp", "cnn")


@dataclass(frozen=True)
class ModelSpec:
    dataset: str
    kind: str
    width: int

    def __post_init__(self):
        if self.dataset not in INPUT_SHAPES:
            raise ValueError("unknown dataset: {!r}".format(self.dataset))
        if self.kind not in KINDS:
            raise ValueError("unknown kind: {!r}".format(self.kind))
        if self.width < 1:
            raise ValueError("width must be >= 1")

    @property
    def name(self):
        return "{}-{}-w{}".format(self.dataset, self.kind, self.width)

    @property
    def input_shape(self):
        return INPUT_SHAPES[self.dataset]


def mlp_cost(input_shape, width, num_classes=NUM_CLASSES):
    """(parameters, MACs) of the MLP."""
    c, h, w = input_shape
    n_in, hidden = c * h * w, 64 * width
    params = n_in * hidden + hidden + hidden * num_classes + num_classes
    macs = n_in * hidden + hidden * num_classes
    return params, macs


def cnn_cost(input_shape, width, num_classes=NUM_CLASSES):
    """(parameters, MACs) of the CNN."""
    c, h, w = input_shape
    ch1, ch2, hidden = 8 * width, 16 * width, 64 * width
    flat = ch2 * (h // 4) * (w // 4)
    params = (c * 9 * ch1 + ch1) + (ch1 * 9 * ch2 + ch2) + (flat * hidden + hidden) \
        + (hidden * num_classes + num_classes)
    macs = ch1 * h * w * c * 9 + ch2 * (h // 2) * (w // 2) * ch1 * 9 + flat * hidden + hidden * num_classes
    return params, macs


def cost(spec):
    """(parameters, MACs) of a ModelSpec."""
    fn = mlp_cost if spec.kind == "mlp" else cnn_cost
    return fn(spec.input_shape, spec.width)


def build(spec, seed=0):
    """Instantiate the model with seeded random weights (latency does not depend on their values)."""
    c, h, w = spec.input_shape
    k = 64 * spec.width
    torch.manual_seed(seed)
    if spec.kind == "mlp":
        net = nn.Sequential(nn.Flatten(), nn.Linear(c * h * w, k), nn.ReLU(), nn.Linear(k, NUM_CLASSES))
    else:
        ch1, ch2 = 8 * spec.width, 16 * spec.width
        net = nn.Sequential(
            nn.Conv2d(c, ch1, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(ch1, ch2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(ch2 * (h // 4) * (w // 4), k), nn.ReLU(), nn.Linear(k, NUM_CLASSES))
    return net.eval()
