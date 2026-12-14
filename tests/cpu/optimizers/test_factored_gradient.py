"""Exact deferred gradient products and their ordinary Tensor behavior."""

import weakref

import pytest
import torch

from halo.optimizers.factored_gradient import FactoredGradient


def _product(dy, x):
    return dy.T @ x


def _inputs():
    dy = torch.arange(20, dtype=torch.bfloat16).view(4, 5)
    x = torch.arange(12, dtype=torch.bfloat16).view(4, 3).sub_(3)
    return dy, x


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x)
        return x @ weight.T

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        return None, FactoredGradient(dy, x, _product)


def test_factors_are_private_and_expansion_is_temporary():
    dy, x = _inputs()
    expected = _product(dy, x)
    grad = FactoredGradient(dy.requires_grad_(), x.requires_grad_(), _product)
    refs = weakref.ref(dy), weakref.ref(x)
    dy.detach().zero_()
    x.detach().zero_()
    del dy, x
    assert all(ref() is None for ref in refs)
    assert grad.shape == expected.shape and grad.is_contiguous()
    assert grad.dtype == expected.dtype and grad.device == expected.device
    assert not grad.requires_grad and grad.grad_fn is None
    dense = grad.expand_product()
    assert torch.equal(dense, expected)
    dense.zero_()
    assert torch.equal(grad.expand_product(), expected)
    assert grad.intact


def test_detach_aliases_share_updates_but_clones_are_independent():
    dy, x = _inputs()
    grad = FactoredGradient(dy, x, _product)
    clone = grad.clone()
    assert grad.exclusive and clone.exclusive
    alias = grad.detach()
    assert alias.identity is grad.identity and not grad.exclusive
    assert alias.intact and grad.intact and clone.intact
    assert alias.mul_(0.5) is alias
    grad[:, 1].zero_()
    expected = _product(dy, x).mul_(0.5)
    expected[:, 1].zero_()
    assert not grad.intact and not alias.intact
    assert grad.materialize() is grad.expand_product()
    assert alias.data_ptr() == grad.data_ptr()
    assert torch.equal(alias, expected)
    assert clone.intact and torch.equal(clone, _product(dy, x))


def test_accumulate_grad_defers_first_product_and_preserves_addition():
    dy, x = _inputs()
    weight = torch.nn.Parameter(torch.zeros(5, 3, dtype=x.dtype))
    _Projection.apply(x, weight).backward(dy)
    assert isinstance(weight.grad, FactoredGradient)
    assert weight.grad.intact and weight.grad.exclusive
    expected = _product(dy, x)
    assert torch.equal(weight.grad.expand_product(), expected)
    _Projection.apply(x, weight).backward(-dy)
    assert torch.equal(weight.grad, torch.zeros_like(expected))


def test_accumulate_grad_copies_retained_input_and_clipping_is_visible():
    dy, x = _inputs()
    incoming = FactoredGradient(dy, x, _product)
    weight = torch.nn.Parameter(torch.zeros(5, 3, dtype=x.dtype))
    weight.backward(incoming)
    assert weight.grad.intact and weight.grad.identity is incoming.identity
    reference = torch.nn.Parameter(torch.zeros_like(weight))
    reference.grad = _product(dy, x)
    torch.nn.utils.clip_grad_norm_([weight], 1.0)
    torch.nn.utils.clip_grad_norm_([reference], 1.0)
    assert not weight.grad.intact
    assert torch.equal(weight.grad, reference.grad)
    assert incoming.intact and torch.equal(incoming, _product(dy, x))


def test_general_operation_materializes_once_and_returns_mutable_views():
    dy, x = _inputs()
    grad = FactoredGradient(dy, x, _product)
    expected = _product(dy, x)
    assert torch.equal(grad.sum(dim=1), expected.sum(dim=1))
    assert not grad.intact
    grad.T[0].fill_(42)
    expected[:, 0].fill_(42)
    assert grad.tolist() == expected.tolist()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
