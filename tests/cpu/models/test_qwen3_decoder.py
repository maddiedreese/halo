"""Exercise the direct decoder's per-call guards without loading model weights or launching kernels."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from halo.models import qwen3_decoder


class _Backbone(nn.Module):
    def forward(self, input_ids, **kwargs):
        return self.layers[0].mlp(input_ids)


def _norm():
    norm = nn.RMSNorm(4, dtype=torch.bfloat16)
    norm.casting_mode, norm.offset, norm.row_mode, norm.variance_epsilon = "llama", 0.0, None, 1e-6
    return norm


@pytest.fixture
def decoder(monkeypatch):
    model = _Backbone()
    model.config = SimpleNamespace(num_hidden_layers=1, rms_norm_eps=1e-6, use_cache=False)
    model.has_sliding_layers = model.gradient_checkpointing = False
    model.norm, model.embed_tokens, model.rotary_emb = _norm(), nn.Identity(), nn.Identity()
    layer = nn.Module()
    model.layers = nn.ModuleList([layer])
    layer.gradient_checkpointing = False
    layer.input_layernorm, layer.post_attention_layernorm = _norm(), _norm()
    layer.mlp = nn.Embedding(2, 4, dtype=torch.bfloat16)
    layer.self_attn = att = nn.Module()
    att.config, att.q_norm, att.k_norm = model.config, _norm(), _norm()
    att.is_causal, att.head_dim, att.sliding_window, att.attention_dropout = True, 128, None, 0.0

    monkeypatch.setattr(qwen3_decoder, "_supported", lambda config: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: None)  # CPU tensor device index
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    handle = qwen3_decoder._Decoder(model, (layer,), ((att,),), short_limit=128)
    model.forward = handle.bridge
    inputs = {"input_ids": torch.zeros((1, 128), dtype=torch.long)}
    assert handle._eligible(inputs)
    return handle, inputs


def test_late_hook_runs_on_original_module_and_removal_restores_eligibility(decoder):
    handle, inputs = decoder
    model = handle.model
    mlp = model.layers[0].mlp
    seen = []
    with mlp.register_forward_hook(lambda module, args, output: seen.append(module)):
        assert not handle._eligible(inputs)
        actual = model(**inputs)
    assert seen == [mlp]
    torch.testing.assert_close(actual, mlp(inputs["input_ids"]))
    assert handle._eligible(inputs)
    handle.close()
    assert "forward" not in vars(model)
    torch.testing.assert_close(model(**inputs), actual)


def test_checkpointing_accumulation_and_replacement_disable_dispatch(decoder):
    handle, inputs = decoder
    layer = handle.model.layers[0]
    assert not handle._eligible({"input_ids": torch.zeros((1, 129), dtype=torch.long)})
    layer.gradient_checkpointing = True
    assert not handle._eligible(inputs)
    layer.gradient_checkpointing = False
    weight = layer.mlp.weight
    with weight.register_hook(lambda grad: grad):
        assert not handle._eligible(inputs)
    weight.grad = torch.zeros_like(weight)
    assert not handle._eligible(inputs)
    weight.grad = None
    assert handle._eligible(inputs)
    layer.mlp.weight = nn.Parameter(weight.detach().clone())
    assert not handle._eligible(inputs)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
