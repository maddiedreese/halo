#!/usr/bin/env python
"""Compare Qwen3 heads bit for bit with Liger RMSNorm followed by rotary embedding."""

import sys
from functools import partial
from types import SimpleNamespace

import torch
from liger_kernel.transformers.rms_norm import LigerRMSNorm
from liger_kernel.transformers.rope import liger_rotary_pos_emb
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

from halo.kernels.jit_cache import pin_liger_impls
from halo.models.attention import qwen3_qk
from halo.models.qwen3_heads import forward, supports, warmup
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

EPS = 1e-6


def _norm():
    return LigerRMSNorm(128, eps=EPS, casting_mode="llama").to(device="cuda", dtype=torch.bfloat16)


def check_warmup() -> None:
    qn, kn = _norm(), _norm()
    att = SimpleNamespace(
        q_norm=qn,
        k_norm=kn,
        q_proj=SimpleNamespace(weight=qn.weight.new_empty((4096, 2560))),
        k_proj=SimpleNamespace(weight=kn.weight.new_empty((1024, 2560))),
    )
    state, cpu_state = torch.cuda.get_rng_state(), torch.get_rng_state()
    weights = [n.weight.detach().clone() for n in (qn, kn)]
    assert warmup(((att,),), EPS)
    assert torch.equal(state, torch.cuda.get_rng_state())
    assert torch.equal(cpu_state, torch.get_rng_state())
    for norm, before in zip((qn, kn), weights, strict=True):
        assert norm.weight.grad is None and torch.equal(before, norm.weight)
    att.k_proj = att.q_proj
    assert not warmup(((att,),), EPS)


def check_prepared() -> None:
    c = torch.ones((1, 1024, 128), device="cuda", dtype=torch.bfloat16)
    s = torch.zeros_like(c)
    q, k = (c.new_zeros((1, 1024, h, 128)) for h in (32, 8))
    att = SimpleNamespace(q_norm=_norm(), k_norm=_norm())
    assert not qwen3_qk._prepared(att, q, k, c, s)
    att._halo_heads_device = q.device
    assert qwen3_qk._prepared(att, q, k, c, s)
    assert not qwen3_qk._prepared(att, q, q, c, s)
    assert not qwen3_qk._prepared(att, q[:, :1], k[:, :1], c[:, :1], s[:, :1])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert not qwen3_qk._prepared(att, q, k, c, s)
    with torch.nn.modules.module.register_module_forward_hook(lambda *_: None):
        assert not qwen3_qk._prepared(att, q, k, c, s)


def check_guards() -> None:
    c = torch.ones((1, 6145, 128), device="cuda", dtype=torch.bfloat16)
    s = torch.zeros_like(c)
    assert not supports(0, c[:, :0], s[:, :0])
    assert not supports(6145, c, s)
    for length in (1023, 1024, 1025, 4095, 4096, 4097, 6144):
        assert supports(length, c[:, :length], s[:, :length])
    c, s = c[:, :17], s[:, :17]
    assert supports(17, c, s)
    assert not supports(17, c.float(), s)
    assert not supports(17, c, s[:, :-1])
    assert not supports(17, c.transpose(1, 2).contiguous().transpose(1, 2), s)
    assert not supports(17, c, s.requires_grad_())


@torch.no_grad()
def check_heads(rows: int, theta: float) -> None:
    rng = torch.Generator(device="cuda").manual_seed(71355 + rows)
    qn, kn = _norm(), _norm()
    for norm in (qn, kn):
        norm.weight.normal_(generator=rng)
    q, k = (torch.randn((1, rows, h, 128), device="cuda", generator=rng).bfloat16() for h in (32, 8))
    # Exercise zero heads, the epsilon-dominated regime and large outliers.
    for x in (q, k):
        x[:, :, 0].zero_()
        x[:, :, 1].mul_(2.0**-20)
        x[:, :, 2, 13].mul_(2.0**20)
        # Mix large and small values in the same reduction, including the final K tail.
        x[:, :, -1, ::2].mul_(2.0**-15)
        x[:, :, -1, 1::2].mul_(2.0**15)
    config = Qwen3Config(head_dim=128, rope_parameters={"rope_type": "default", "rope_theta": theta})
    c, s = Qwen3RotaryEmbedding(config)(q, torch.arange(rows, device="cuda")[None])
    assert supports(rows, c, s)
    expected = liger_rotary_pos_emb(qn(q).transpose(1, 2), kn(k).transpose(1, 2), c, s)
    # The existing backward needs both original projections.
    inputs = (q.clone(), k.clone())
    actual = forward(q, k, qn.weight, kn.weight, c, s, EPS)
    names = ("rotated_q", "rotated_k", "q", "k")
    for name, ref, result in zip(names, (*expected, *inputs), (*actual, q, k), strict=True):
        assert ref.dtype == result.dtype == torch.bfloat16 and ref.shape == result.shape, name
        assert torch.isfinite(ref).all(), name
        assert torch.equal(ref.view(torch.int16), result.view(torch.int16)), name


@gpu_test_main(exact_world_size=1, prefix="qwen3_heads", partial_state=False)
def run(ctx) -> dict:
    if torch.cuda.get_device_capability() != (12, 0):
        log("SKIP: fused Qwen3 heads require SM120")
        sys.exit(0)
    pin_liger_impls()
    checks: dict[str, bool] = {}
    record_check(checks, "warmup", check_warmup)
    record_check(checks, "guards", check_guards)
    record_check(checks, "prepared", check_prepared)
    for rows in (1, 17, 128, 570, 819, 1023, 1024, 1025, 4095, 4096, 4097, 6143, 6144):
        record_check(checks, f"heads_{rows}", partial(check_heads, rows, 5_000_000.0))
    for rows in (257, 1537, 4369):
        record_check(checks, f"alternate_theta_{rows}", partial(check_heads, rows, 1_000_000.0))
    return {"checks": checks}


if __name__ == "__main__":
    run()
