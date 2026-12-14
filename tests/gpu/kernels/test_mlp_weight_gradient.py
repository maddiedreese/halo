#!/usr/bin/env python
"""Check exact BF16 MLP weight gradients on the main and auxiliary CUDA streams."""

import sys
from functools import partial
from unittest.mock import patch

import torch

from halo.kernels import mlp_weight_gradient
from halo.kernels.dense_swiglu import differentiate_swiglu, project_swiglu
from halo.models.mlp_backward import FeedForward
from halo.optimizers.mlp_grad_norm import MlpGradNorm
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log


def _setup(device, side):
    main = torch.cuda.current_stream(device)
    cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state(device)
    with torch.enable_grad():
        handle = mlp_weight_gradient.make(device, side)
        assert handle is not None and torch.is_grad_enabled()
    try:
        assert torch.cuda.current_stream(device) == main
        assert torch.equal(cpu, torch.get_rng_state())
        assert torch.equal(gpu, torch.cuda.get_rng_state(device))
        assert mlp_weight_gradient.make(torch.device("cpu"), side) is None
    finally:
        handle.close()


@torch.no_grad()
def _compare(handle, side, rows):
    main = torch.cuda.current_stream()
    generator = torch.Generator(device=main.device).manual_seed(437 + rows)

    def sample(cols):
        return torch.randn((rows, cols), device=main.device, dtype=torch.bfloat16, generator=generator)

    dy, product, up, gate, x = (sample(n) for n in (2560, 9728, 9728, 9728, 2560))
    down = dy.new_empty((2560, 9728)).fill_(float("nan"))
    versions = [t._version for t in (dy, product, up, gate, x)]
    with patch.object(torch, "mm", wraps=torch.mm) as native:
        side.wait_stream(main)
        try:
            with torch.cuda.stream(side):
                assert handle.gradient(dy, product, out=down) is down
            a = handle.gradient(up, x)
            b = handle.gradient(gate, x)
        finally:
            main.wait_stream(side)
    assert native.call_count == (0 if 1536 <= rows <= 6144 else 3)
    assert torch.cuda.current_stream() == main
    assert versions == [t._version for t in (dy, product, up, gate, x)]
    for result, left, right in ((down, dy, product), (a, up, x), (b, gate, x)):
        ref = torch.mm(left.T, right)
        assert result.shape == ref.shape and result.dtype == torch.bfloat16 and result.is_contiguous()
        assert torch.isfinite(result).all() and torch.equal(result.view(torch.int16), ref.view(torch.int16))


@torch.no_grad()
def _fallback(handle, side):
    main = torch.cuda.current_stream()
    x = torch.ones((1536, 2560), device=main.device, dtype=torch.bfloat16)
    dy = x.new_full((1536, 9728), 0.125)
    ref = torch.mm(dy.T, x)
    side.wait_stream(main)
    try:
        with torch.cuda.stream(side), patch.object(torch, "mm", wraps=torch.mm) as native:
            got = handle.gradient(dy, x)
            native.assert_called_once()
            pair = handle.gradient(torch.cat([dy, dy], dim=1), x)
            assert native.call_count == 3
            assert all(torch.equal(t, ref) for t in pair.chunk(2))
    finally:
        main.wait_stream(side)
    assert torch.equal(ref.view(torch.int16), got.view(torch.int16))
    with patch.object(torch, "mm", wraps=torch.mm) as native:
        got = handle.gradient(dy[:, :16], x)
        native.assert_called_once()
    assert torch.equal(ref[:16], got)


def _paired_backward(handle, side, rows):
    generator = torch.Generator(device=side.device).manual_seed(678 + rows)

    def sample(shape):
        return torch.randn(shape, device=side.device, dtype=torch.bfloat16, generator=generator).mul_(0.03125)

    x, gate, up, down = (sample(s) for s in ((rows, 2560), (9728, 2560), (9728, 2560), (2560, 9728)))
    dy = sample(x.shape)
    g, u, product = project_swiglu(x, gate, up)
    dg, du = differentiate_swiglu(dy, down, g, u)
    expected = (
        torch.mm(du, up).add_(torch.mm(dg, gate)),
        torch.mm(dg.T, x),
        torch.mm(du.T, x),
        torch.mm(dy.T, product),
    )
    inputs = tuple(t.requires_grad_() for t in (x, gate, up, down))
    with patch.object(handle, "gradient", wraps=handle.gradient) as product_call:
        out = FeedForward.apply(*inputs, side, None, (), product_call)
        observed = torch.autograd.grad(out, inputs, dy)
    packed = 1536 <= rows <= 6144
    assert [call.args[0].size(1) for call in product_call.call_args_list] == (
        [2560, 19456] if packed else [2560, 9728, 9728]
    )
    if packed:
        joined = product_call.call_args_list[-1].args[0]
        assert joined.is_contiguous()
        for got, ref in zip(joined.chunk(2, dim=1), (dg, du), strict=True):
            assert torch.equal(got.view(torch.int16), ref.view(torch.int16))
        a, b = observed[1:3]
        assert b.data_ptr() == a.data_ptr() + a.numel() * a.element_size()
    for got, ref in zip(observed, expected, strict=True):
        assert got.is_contiguous() and torch.equal(got.view(torch.int16), ref.view(torch.int16))


def _short_backward(side, rows):
    generator = torch.Generator(device=side.device).manual_seed(143 + rows)

    def sample(shape):
        return torch.randn(shape, generator=generator, device=side.device, dtype=torch.bfloat16).mul_(0.03125)

    x = sample((1, rows, 2560)).requires_grad_()
    layers = torch.nn.ModuleList()
    for out_features, in_features in ((9728, 2560), (9728, 2560), (2560, 9728)):
        layer = torch.nn.Linear(in_features, out_features, bias=False, device="meta")
        layer.weight = torch.nn.Parameter(sample((out_features, in_features)))
        layers.append(layer)
    plan = MlpGradNorm(layers, layers)
    inputs = (x, *plan.weights)
    dy = sample(inputs[0].shape)

    def run_backward(stream):
        plan.sums.fill_(float("nan"))
        plan.written.clear()
        out = FeedForward.apply(*inputs, stream, plan, (0, 1, 2))
        grads = torch.autograd.grad(out, inputs, dy)
        assert set(plan.written) == {0, 1, 2}
        return (*grads, plan.sums.clone())

    main = torch.cuda.current_stream()
    serial = run_backward(None)
    parallel = run_backward(side)
    assert torch.cuda.current_stream() == main
    for got, ref in zip(parallel, serial, strict=True):
        assert torch.isfinite(got).all() and torch.equal(got.view(torch.int16), ref.view(torch.int16))


@gpu_test_main(exact_world_size=1, prefix="mlp_weight_gradient", partial_state=False)
def run(ctx) -> dict:
    if torch.cuda.get_device_capability() != (12, 0):
        log("SKIP: cuBLASLt MLP weight gradients require SM120")
        sys.exit(0)
    device = torch.cuda.current_stream().device
    side = torch.cuda.Stream(device=device)
    checks: dict[str, bool] = {}
    record_check(checks, "setup", partial(_setup, device, side))
    handle = mlp_weight_gradient.make(device, side)
    assert handle is not None
    try:
        record_check(checks, "fallback", partial(_fallback, handle, side))
        for rows in (1281, 1442, 1535, 1536, 1537, 2048, 3077, 4095, 4096, 6143, 6144, 6145):
            record_check(checks, f"gradients_{rows}", partial(_compare, handle, side, rows))
        for rows in (480, 481, 576, 577, 975, 1280):
            record_check(checks, f"short_{rows}", partial(_short_backward, side, rows))
        for rows in (1535, 1536, 3077, 5120, 6144, 6145):
            record_check(checks, f"paired_{rows}", partial(_paired_backward, handle, side, rows))
    finally:
        handle.close()
    return {"checks": checks}


if __name__ == "__main__":
    run()
