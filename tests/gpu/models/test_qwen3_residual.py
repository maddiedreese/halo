#!/usr/bin/env python
"""Check the Qwen3 residual join bit for bit against BF16 addition and Liger RMSNorm."""

from functools import partial

import torch
from liger_kernel.transformers.rms_norm import LigerRMSNorm

from halo.models.qwen3_residual import fused, warmup
from tests.common.harness import gpu_test_main, record_check

WIDTH = 2560


def _norm():
    return LigerRMSNorm(WIDTH, eps=1e-6, casting_mode="llama").to(device="cuda", dtype=torch.bfloat16)


def check_warmup() -> None:
    norm = _norm()
    weight = norm.weight.detach().clone()
    state = torch.cuda.get_rng_state()
    with torch.no_grad():
        warmup(norm.weight, norm.variance_epsilon)
    assert torch.equal(state, torch.cuda.get_rng_state())
    assert norm.weight.grad is None and torch.equal(weight, norm.weight)


def check_join(rows: int, final: bool, shared: bool = False) -> None:
    generator = torch.Generator(device="cuda").manual_seed(50081 + rows)

    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)

    norm = _norm()
    with torch.no_grad():
        norm.weight.copy_(rand(WIDTH))
    branch = rand(1, rows, WIDTH).requires_grad_()
    residual = rand(1, rows, WIDTH).requires_grad_()
    inputs = (branch, residual, norm.weight)
    dr = rand(1, rows, WIDTH)
    dy = dr if shared else rand(1, rows, WIDTH)
    x = residual + branch
    y = norm(x)
    # Liger can overwrite the incoming gradient. Give each reference edge its own buffer.
    if final:
        expected = torch.autograd.grad(y, inputs, dy.clone())
    else:
        expected = torch.autograd.grad((x, y), inputs, (dr.clone(), dy.clone()))

    x_out, y_out = fused(norm, branch, residual)
    actual = torch.autograd.grad(y_out, inputs, dy) if final else torch.autograd.grad((x_out, y_out), inputs, (dr, dy))
    labels = ("residual", "normalized", "branch_grad", "residual_grad", "weight_grad")
    for name, ref, result in zip(labels, (x, y, *expected), (x_out, y_out, *actual), strict=True):
        assert ref.dtype == result.dtype == torch.bfloat16 and ref.shape == result.shape, name
        assert torch.isfinite(ref).all(), name
        assert torch.equal(ref.view(torch.int16), result.view(torch.int16)), name


def check_residual_only() -> None:
    norm = _norm()
    branch = torch.zeros((1, 7, WIDTH), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    residual = torch.ones_like(branch, requires_grad=True)
    x, _ = fused(norm, branch, residual)
    dr = torch.ones_like(x)
    db, dx, dw = torch.autograd.grad(x, (branch, residual, norm.weight), dr, allow_unused=True)
    assert torch.equal(db, dr) and torch.equal(dx, dr) and dw is None


@gpu_test_main(exact_world_size=1, prefix="qwen3_residual", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "warmup", check_warmup)
    for rows in (1, 173, 470, 4097, 6144):
        record_check(checks, f"intermediate_{rows}", partial(check_join, rows, False))
        record_check(checks, f"final_{rows}", partial(check_join, rows, True))
    record_check(checks, "shared_grad", partial(check_join, 257, False, shared=True))
    record_check(checks, "residual_only", check_residual_only)
    return {"checks": checks}


if __name__ == "__main__":
    run()
