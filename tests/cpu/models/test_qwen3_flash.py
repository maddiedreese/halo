"""Qwen3 flash attention preserves packed documents and invalidates the single-row decision."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import modeling_flash_attention_utils as flash_utils

from halo.models.attention import qwen3_flash
from halo.models.attention.qwen3_flash import Qwen3FlashRegistry, _dense_positions


def test_reuses_decision_until_position_edit(monkeypatch):
    calls = []
    probe = flash_utils._is_packed_sequence

    def counted(positions, batch_size):
        calls.append(batch_size)
        return probe(positions, batch_size)

    monkeypatch.setattr(flash_utils, "_is_packed_sequence", counted)
    ids = torch.arange(3, 9).unsqueeze(0)
    assert _dense_positions(ids)
    assert _dense_positions(ids)
    assert calls == [1]
    ids[:, 3:] -= 3
    assert not _dense_positions(ids)
    assert calls == [1, 1]
    with torch.inference_mode():
        assert not _dense_positions(ids.clone())


def test_keeps_masks_and_packed_boundaries():
    def original(module, query, key, value, attention_mask, **kwargs):
        return attention_mask, kwargs

    call = Qwen3FlashRegistry(None).wrap_flash_interface(original)
    mod = SimpleNamespace(training=True, config=SimpleNamespace(_attn_implementation="flash_attention_4"))
    q = torch.zeros(1, 2, 6, 4)
    ids = torch.arange(6).unsqueeze(0)
    assert call(mod, q, q, q, None, position_ids=ids)[1]["position_ids"] is ids
    assert call(mod, q, q, q, ids, position_ids=ids)[1]["position_ids"] is ids
    bounds = torch.tensor([0, 3, 6], dtype=torch.int32)
    _, kw = call(mod, q, q, q, None, position_ids=ids, cu_seq_lens_q=bounds, cu_seq_lens_k=bounds)
    assert kw["position_ids"] is ids and kw["cu_seq_lens_q"] is bounds and kw["cu_seq_lens_k"] is bounds
    packed = torch.tensor([[0, 1, 2, 0, 1, 2]])
    assert call(mod, q, q, q, None, position_ids=packed)[1]["position_ids"] is packed
    mod.training = False
    assert call(mod, q, q, q, None, position_ids=ids)[1]["position_ids"] is ids


def test_only_direct_for_one_dense_row(monkeypatch):
    q = torch.randn(1, 4, 6, 8)
    k = torch.randn(1, 2, 6, 8)
    ids = torch.arange(6).unsqueeze(0)
    kernel = Mock(return_value=(q.transpose(1, 2), None))
    monkeypatch.setitem(sys.modules, "flash_attn.cute", SimpleNamespace(flash_attn_func=kernel))
    monkeypatch.setattr(qwen3_flash, "_supported", lambda *args: True)
    original = Mock(return_value=(None, None))
    call = Qwen3FlashRegistry(None).wrap_flash_interface(original)
    out, _ = call(None, q, k, k, None, position_ids=ids, scaling=0.5)
    assert torch.equal(out, q.transpose(1, 2))
    assert kernel.call_args.kwargs == {"causal": True, "softmax_scale": 0.5}
    ids[0, 3:] -= 3
    call(None, q, k, k, None, position_ids=ids)
    kernel.assert_called_once()
    original.assert_called_once()
    assert original.call_args.kwargs["position_ids"] is ids


def test_unscoped_flash_calls_leave_inference_and_distributed_attention_alone(monkeypatch):
    # None of these callers may reach the CUDA specialization.
    module = SimpleNamespace(training=True)
    supported = qwen3_flash._supported
    with torch.no_grad():
        assert not supported(module, None, None, None, None, {})
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    assert not supported(module, None, None, None, None, {})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
