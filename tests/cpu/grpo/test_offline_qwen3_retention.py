from functools import partial
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from halo.optimizers.gradient_budget import GradientBudget, plan_storage
from halo.trainers.grpo.offline.compact_mlp import compact_qwen3_mlps, retain_packed_attention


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


@pytest.mark.parametrize("packed", [False, True])
def test_checkpoint_policy_preserves_reentrant_and_disabled_layers(monkeypatch, packed):
    model = make_model()
    layers = model.model.layers
    for layer in layers:
        layer.self_attn = nn.Linear(4, 4)
        layer.self_attn.head_dim = 2
    layers[0]._gradient_checkpointing_func = partial(checkpoint, use_reentrant=True)
    layers[2].gradient_checkpointing = False
    # The packed budget covers three attention blocks and one MLP.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (23040, 30000))
    mask = torch.ones(1, 5)
    inputs = {"prompt_attention_mask": mask, "completion_attention_mask": mask}
    policy = retain_packed_attention(model, 10) if packed else compact_qwen3_mlps(model, inputs)
    target = layers[1].mlp if packed else layers[1].self_attn
    with policy:
        assert [layer.gradient_checkpointing for layer in layers] == [True, False, False]
        assert isinstance(target.forward, partial)
        assert all("forward" not in vars(m) for m in model.modules() if m is not target)
    assert [layer.gradient_checkpointing for layer in layers] == [True, True, False]
    assert all("forward" not in vars(m) for m in model.modules())


def decoder():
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
    return model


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
    model = decoder()
    layers = model.model.layers
    gib = 1024**3
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free * gib, 96 * gib))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: reserved * gib)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: allocated * gib)
    with retain_packed_attention(model, tokens, include_cache=enabled):
        kept = [not layer.gradient_checkpointing and "forward" not in vars(layer.mlp) for layer in layers]
        assert kept == [i < expected for i in range(36)]
    assert all(layer.gradient_checkpointing and "forward" not in vars(layer.mlp) for layer in layers)


def test_staged_retention_releases_output_layers_first(monkeypatch):
    model = decoder().to(device="meta", dtype=torch.bfloat16)
    # Account for a large model's gradients without allocating any actual storage.
    model.extra = nn.Parameter(torch.empty(7 * 2**29, dtype=torch.bfloat16, device="meta"))
    layers = model.model.layers
    gib = 1024**3
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (gib, 24 * gib))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 22 * gib)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 14 * gib)
    with pytest.raises(RuntimeError, match="interrupted"):
        with retain_packed_attention(model, 400, include_cache=False, staged=True):
            assert [layer.gradient_checkpointing for layer in layers] == [True] * 14 + [False] * 22
            assert all("forward" not in vars(layer.mlp) for layer in layers)
            raise RuntimeError("interrupted")
    assert all(layer.gradient_checkpointing for layer in layers)


@pytest.mark.parametrize("case", ["packed", "low_free", "long", "small_cache", "accumulating", "fp32"])
def test_staged_retention_preserves_checkpoint_fallback(monkeypatch, case):
    model = decoder().to(device="meta", dtype=torch.bfloat16)
    model.extra = nn.Parameter(torch.empty(7 * 2**29, dtype=torch.bfloat16, device="meta"))
    if case == "accumulating":
        model.extra.grad = torch.empty_like(model.extra)
    if case == "fp32":
        model.float()
    gib = 1024**3
    free = gib // 2 if case == "low_free" else gib
    reserved = 21 * gib if case == "small_cache" else 22 * gib
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free, 24 * gib))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: reserved)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 14 * gib)

    def plan(enabled):
        with retain_packed_attention(
            model, 1100 if case == "long" else 400, include_cache=case == "packed", staged=enabled
        ):
            return [(layer.gradient_checkpointing, "forward" in vars(layer.mlp)) for layer in model.model.layers]

    assert plan(True) == plan(False)
    assert all(layer.gradient_checkpointing and "forward" not in vars(layer.mlp) for layer in model.model.layers)


def test_factored_gradient_budget_keeps_only_a_fitting_suffix(monkeypatch):
    model = decoder().to(device="meta", dtype=torch.bfloat16)
    model.extra = nn.Parameter(torch.empty(7 * 2**29, dtype=torch.bfloat16, device="meta"))
    gib = 1024**3
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (gib, 24 * gib))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 22 * gib)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 17 * gib)
    layers = model.model.layers

    def plan(storage=None, completion=0, tokens=800):
        with retain_packed_attention(
            model, tokens, include_cache=False, staged=True, storage=storage, completion=completion
        ):
            return [not layer.gradient_checkpointing and "forward" not in vars(layer.mlp) for layer in layers]

    assert plan(GradientBudget(gib, 0, False)) == plan()
    expected = 3 * gib // (800 * 2 * (4 * 6144 + 10 * 2560 + 4 * 9728))
    assert plan(GradientBudget(3 * gib, 0, False)) == [False] * (36 - expected) + [True] * expected
    # The backward peak fits once two GiB of previous payloads return to the host.
    assert plan(GradientBudget(gib, -2 * gib, False)) == plan(GradientBudget(3 * gib, 0, False))
    # Forward cannot use future demotions. Promotions consume room immediately.
    assert plan(GradientBudget(gib, -3 * gib, False)) == plan(GradientBudget(gib, -2 * gib, False))
    assert sum(plan(GradientBudget(3 * gib, gib, True))) < sum(plan(GradientBudget(3 * gib, 0, True)))
    assert sum(plan(GradientBudget(3 * gib, 0, True), tokens=671)) == len(layers)
    assert all(layer.gradient_checkpointing and "forward" not in vars(layer.mlp) for layer in layers)


def test_storage_plan_prices_reconstruction_and_transfers():
    weight = torch.empty((9728, 2560), device="meta", dtype=torch.bfloat16)
    weights = (weight, weight.T) * 54
    payload = 3 * weight.numel() + weight.numel() // 32
    host = SimpleNamespace(
        resident_bytes=0, planned_bytes=lambda saved: min(54, max(0, (saved - 384 * 2**20) // payload)) * payload
    )

    def budget(tokens, enabled=True):
        return plan_storage(tokens, weights, host, can_factor=enabled, fused=True)

    short = budget(373)
    assert short.saved_bytes == 108 * (weight.nbytes - 373 * sum(weight.shape) * weight.element_size())
    assert short.fused and short.payload_delta > 0
    assert not budget(1199).saved_bytes
    host.resident_bytes = short.payload_delta
    assert budget(1199).saved_bytes and budget(1199).payload_delta < 0
    assert budget(373, False) == budget(2089) == GradientBudget(0, -host.resident_bytes, False)


def test_low_driver_memory_can_reuse_cache_with_a_head_reserve(monkeypatch):
    model = decoder().to(device="meta", dtype=torch.bfloat16)
    model.model.embed_tokens = nn.Embedding(151936, 2560, dtype=torch.bfloat16, device="meta")
    gib = 1024**3
    model.extra = nn.Parameter(torch.empty(7 * 2**29, dtype=torch.bfloat16, device="meta"))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (gib // 2, 24 * gib))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 22 * gib)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 17 * gib)

    def retained(completion):
        with retain_packed_attention(
            model,
            1721,
            include_cache=False,
            staged=True,
            storage=GradientBudget(0, -4 * gib, False),
            completion=completion,
        ):
            return sum(not layer.gradient_checkpointing for layer in model.model.layers)

    assert 0 < retained(1661) < retained(500)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
