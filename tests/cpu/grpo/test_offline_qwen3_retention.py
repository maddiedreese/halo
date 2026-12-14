from functools import partial
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from halo.trainers.grpo.offline.compact_mlp import retain_packed_attention


def make_model():
    model = nn.Module()
    model.config = SimpleNamespace(num_attention_heads=2, num_key_value_heads=1, hidden_size=4, intermediate_size=12)
    model.model = nn.Module()
    model.model.embed_tokens = nn.Embedding(5, 4)
    model.model.layers = nn.ModuleList()
    for _ in range(3):
        layer = nn.Module()
        layer.mlp = nn.Linear(4, 4)
        layer.gradient_checkpointing = True
        layer._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)
        layer.self_attn = SimpleNamespace(head_dim=2)
        model.model.layers.append(layer)
    return model


def test_retention_budget_and_exception_cleanup(monkeypatch):
    model = make_model()
    layers = model.model.layers
    original = layers[1].mlp.forward
    layers[1].mlp.forward = original
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (15360, 30000))
    with pytest.raises(RuntimeError, match="interrupted"):
        with retain_packed_attention(model, 10):
            assert [layer.gradient_checkpointing for layer in layers] == [False, False, True]
            assert "forward" not in vars(layers[0].mlp)
            assert isinstance(layers[1].mlp.forward, partial)
            x = torch.ones(2, 4, requires_grad=True)
            layers[0].mlp(x).sum().backward()
            torch.testing.assert_close(x.grad, layers[0].mlp.weight.sum(dim=0).expand(2, 4))
            raise RuntimeError("interrupted")
    assert all(layer.gradient_checkpointing for layer in layers)
    assert "forward" not in vars(layers[0].mlp)
    assert layers[1].mlp.forward is original
    with retain_packed_attention(model, 1000):
        assert all(layer.gradient_checkpointing for layer in layers)


@pytest.mark.parametrize(
    ("free", "reserved", "allocated", "tokens", "enabled", "expected"),
    [
        (53, 41, 23, 5713, True, 36),
        (53, 41, 23, 5713, False, 19),
        (53, 41, 39, 5713, True, 19),
        (39, 55, 23, 5713, True, 13),
        (53, 41, 23, 9000, True, 12),
    ],
)
def test_cached_budget_only_when_the_complete_batch_fits(
    monkeypatch, free, reserved, allocated, tokens, enabled, expected
):
    model = make_model()
    model.config = SimpleNamespace(
        num_attention_heads=32, num_key_value_heads=8, hidden_size=2560, intermediate_size=9728
    )
    model.model.embed_tokens = nn.Embedding(5, 4, dtype=torch.bfloat16)
    layers = model.model.layers
    for _ in range(11):
        layers.extend(make_model().model.layers)
    for layer in layers:
        layer.self_attn.head_dim = 128
    gib = 1024**3
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free * gib, 96 * gib))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: reserved * gib)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: allocated * gib)
    with retain_packed_attention(model, tokens, include_cache=enabled):
        kept = [not layer.gradient_checkpointing and "forward" not in vars(layer.mlp) for layer in layers]
        assert kept == [i < expected for i in range(36)]
    assert all(layer.gradient_checkpointing and "forward" not in vars(layer.mlp) for layer in layers)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
