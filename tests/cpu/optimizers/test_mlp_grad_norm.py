"""Clipping must recompute the norm if a fused gradient has changed."""

from types import SimpleNamespace

import pytest
import torch

from halo.models import mlp_backward
from halo.optimizers.mlp_grad_norm import MlpGradNorm, install_mlp_grad_norm


def test_norm_consumes_partials_once_and_rejects_stale_gradients():
    layer = torch.nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
    model = torch.nn.Sequential(layer, torch.nn.Linear(128, 1, bias=False, dtype=torch.bfloat16))
    plan = MlpGradNorm.__new__(MlpGradNorm)
    plan.parameters = tuple(model.parameters())
    plan.weights = (layer.weight,)
    plan.rest = [model[1].weight]
    plan.order = torch.arange(2)
    plan.reported = False
    plan.sums = torch.tensor([[9.0]])
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    layer.weight.grad[0, 0] = 3
    model[1].weight.grad[0, 0] = 4
    grads = [p.grad for p in plan.parameters]
    signature = (grads[0].data_ptr(), grads[0]._version)
    plan.written = {0: signature}
    assert plan.total(plan.parameters, grads).item() == 5
    assert not plan.written and plan.reported
    plan.written = {0: signature}
    grads[0].zero_()
    assert plan.total(plan.parameters, grads).item() == 4
    assert not plan.written


def test_accumulation_excludes_fusion():
    trainer = SimpleNamespace(model=None, args=SimpleNamespace(gradient_accumulation_steps=2))
    assert install_mlp_grad_norm(trainer) is None


def test_grouped_backward_preserves_projection_order(monkeypatch):
    # Small CPU products expose swapped weights and wrong clipping slots without a CUDA launch.
    def project(x, gate, up):
        g, u = x @ gate.T, x @ up.T
        return g, u, torch.nn.functional.silu(g) * u

    def derivative(g, u, grad):
        s = g.sigmoid()
        return grad * u * s * (1 + g * (1 - s)), grad * g * s

    calls = {}

    def gradient(dy, x, weight, index):
        calls[index] = weight
        return dy.T @ x

    monkeypatch.setattr(mlp_backward, "project_swiglu", project)
    monkeypatch.setattr(mlp_backward, "swiglu_backward", derivative)
    plan = SimpleNamespace(gradient=gradient)
    generator = torch.Generator().manual_seed(1)
    inputs = tuple(
        torch.randn(shape, generator=generator, dtype=torch.float64, requires_grad=True)
        for shape in ((1, 5, 3), (7, 3), (7, 3), (3, 7))
    )
    hidden, gate, up, down = inputs
    expected = project(hidden, gate, up)[2] @ down.T
    actual = mlp_backward.FeedForward.apply(*inputs, None, plan, (12, 13, 14))
    torch.testing.assert_close(actual, expected)
    dy = torch.randn(expected.shape, generator=generator, dtype=expected.dtype)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, dy), torch.autograd.grad(expected, inputs, dy))
    assert calls[12] is gate and calls[13] is up and calls[14] is down


def test_input_gradient_dispatch():
    expected = set(range(481, 577))
    assert {n for n in range(6145) if mlp_backward._fuse_mlp_input(n)} == expected


def test_input_product_tail_depends_on_available_multiprocessors():
    # 800 output tiles. On 188 SMs the two 48-tile tails fit in one wave.
    assert mlp_backward._pair_input_products(5120, 2560, 188)
    assert not mlp_backward._pair_input_products(5120, 2560, 160)
    assert not mlp_backward._pair_input_products(5120, 5120, 188)
    assert not mlp_backward._pair_input_products(2048, 2560, 188)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
