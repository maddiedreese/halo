"""Guard the compact embedding backward and the dense tied-gradient eligibility checks."""

import pytest
import torch
from torch.nn import functional as F

from halo.models.tied_vocabulary import (
    _add_embedding,
    _Contribution,
    _Gather,
    _Project,
    supports_tied_gradients,
    tied_gradients,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_repeated_ids_match_native_accumulation(dtype):
    ids = torch.tensor([[3, 31, 0, 3, 22, 3, 0, 31]])
    grad = torch.randn(1, 8, 64, dtype=dtype)
    dense = torch.randn(32, 64, dtype=dtype)
    expected = dense + torch.ops.aten.embedding_dense_backward.default(grad, ids, 32, -1, False)
    assert torch.equal(_add_embedding(dense, grad, ids), expected)


@pytest.mark.parametrize("higher_order", [False, True])
def test_projection_and_embedding_both_contribute_to_weight(higher_order):
    weight = torch.randn(32, 8, dtype=torch.float64, requires_grad=True)
    ids = torch.tensor([[3, 31, 3, 3, 0]])
    seen = []
    pair = _Contribution(lambda: seen.append(True))
    x, dependency = _Gather.apply(weight, ids, pair)
    logits = _Project.apply(x[:, 1:], weight, dependency, pair)
    reference = F.linear(F.embedding(ids, weight)[:, 1:], weight)
    (actual,) = torch.autograd.grad(logits.square().sum(), weight, create_graph=higher_order)
    (expected,) = torch.autograd.grad(reference.square().sum(), weight, create_graph=higher_order)
    torch.testing.assert_close(actual, expected)
    assert seen == ([] if higher_order else [True])
    assert pair.dense is None
    if higher_order:
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), weight), torch.autograd.grad(expected.sum(), weight)
        )


def test_shared_vocabulary_guards():
    root = torch.nn.Module()
    root.model = torch.nn.Module()
    root.model.embed_tokens = embed = torch.nn.Embedding(64, 8)
    root.lm_head = head = torch.nn.Linear(8, 64, bias=False)
    assert not supports_tied_gradients(embed, head)
    head.weight = embed.weight
    assert supports_tied_gradients(embed, head)
    with tied_gradients(root, enabled=True):
        assert "forward" not in vars(embed) and "forward" not in vars(head)
    assert not root._forward_pre_hooks and not root._forward_hooks
    embed.padding_idx = 3
    assert not supports_tied_gradients(embed, head)
    embed.padding_idx = None
    with head.weight.register_hook(lambda g: g):
        assert not supports_tied_gradients(embed, head)
    with tied_gradients(torch.nn.Identity(), enabled=False):
        assert "forward" not in vars(head)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
