import itertools

import pytest
import torch
from torch import nn

from cpu_latency.architectures import INPUT_SHAPES, ModelSpec, build, cnn_cost, cost, mlp_cost


@torch.no_grad()
def hook_macs(model, input_shape):
    """Independent oracle: MACs counted with forward hooks on Conv2d and Linear layers."""
    total = [0]

    def conv(m, inp, out):
        total[0] += out.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    def linear(m, inp, out):
        total[0] += out.numel() * m.in_features

    handles = [m.register_forward_hook(conv if isinstance(m, nn.Conv2d) else linear)
               for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    model(torch.zeros(1, *input_shape))
    for h in handles:
        h.remove()
    return total[0]


@pytest.mark.parametrize("dataset,kind,width", list(itertools.product(INPUT_SHAPES, ("mlp", "cnn"), (1, 2, 4))))
def test_closed_form_matches_instantiated_model(dataset, kind, width):
    spec = ModelSpec(dataset, kind, width)
    model = build(spec)
    params = sum(p.numel() for p in model.parameters())
    assert cost(spec) == (params, hook_macs(model, spec.input_shape))


def test_known_values():
    assert mlp_cost((1, 28, 28), 1) == (50890, 50816)
    assert cnn_cost((1, 28, 28), 1) == (52138, 333056)
    assert cnn_cost((3, 32, 32), 2) == (268650, 1885440)


def test_output_shape_and_eval_mode():
    for spec in (ModelSpec("fashion-mnist", "mlp", 1), ModelSpec("cifar10", "cnn", 2)):
        model = build(spec)
        assert not model.training
        assert model(torch.zeros(3, *spec.input_shape)).shape == (3, 10)


def test_build_is_seeded():
    a, b = build(ModelSpec("cifar10", "cnn", 1), seed=3), build(ModelSpec("cifar10", "cnn", 1), seed=3)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


def test_invalid_spec():
    for args in (("mnist", "mlp", 1), ("cifar10", "rnn", 1), ("cifar10", "mlp", 0)):
        with pytest.raises(ValueError):
            ModelSpec(*args)
