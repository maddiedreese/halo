"""Group the dense Liger MLP and fuse the gate and up projections with SwiGLU."""

import logging
from functools import partial

import torch
from liger_kernel.ops.swiglu import swiglu_backward
from liger_kernel.transformers.swiglu import LigerSwiGLUMLP
from torch.autograd.function import once_differentiable
from torch.nn.modules import module as nn_module

from halo.kernels import mlp_weight_gradient
from halo.kernels.dense_swiglu import differentiate_swiglu, mlp_input_gradient, project_swiglu

logger = logging.getLogger(__name__)

# Shorter products do not cover the cost of a second stream.
_MIN_OVERLAP_ROWS = 481


def _fuse_mlp_input(rows):
    # On RTX PRO 6000 the fused path was faster and matched the BF16 sum
    # throughout this range. Nearby sizes can use a different reduction order.
    return 480 < rows <= 576


def _pair_input_products(rows, width, sms):
    # Approximate the final wave of a 128 by 128 output tile on SM120.
    # Overlap two long products when their last waves fit together.
    tiles = ((rows + 127) // 128) * ((width + 127) // 128)
    waves, last = divmod(tiles - 1, sms)
    return (waves >= 4 and 2 * (last + 1) <= sms) or (waves == 3 and 8 * (last + 1) <= sms)


def _projection_gradients(ctx, x, gate, up, dg, du, packed, overlap):
    def weights():
        # Keep the weight-gradient plans and their clipping bookkeeping on the main stream.
        if packed is not None:
            return ctx.long_gradient(packed, x).chunk(2, dim=0)
        if ctx.plan is None:
            project = ctx.long_gradient
            dw_up = torch.mm(du.T, x) if project is None else project(du, x)
            dw_gate = torch.mm(dg.T, x) if project is None else project(dg, x)
        else:
            gate_id, up_id, _ = ctx.indices
            dw_up = ctx.plan.gradient(du, x, up, up_id)
            dw_gate = ctx.plan.gradient(dg, x, gate, gate_id)
        return dw_gate, dw_up

    fused = (
        ctx.plan is not None
        and du.is_cuda
        and _fuse_mlp_input(du.size(0))
        and du.is_contiguous()
        and dg.is_contiguous()
    )
    if not overlap or fused:
        dw_gate, dw_up = weights()
        dx = mlp_input_gradient(du, up, dg, gate) if fused else torch.mm(du, up).add_(torch.mm(dg, gate))
        return dx, dw_gate, dw_up

    main, side = torch.cuda.current_stream(x.device), ctx.side
    pair = packed is not None and _pair_input_products(
        x.size(0), x.size(1), torch.cuda.get_device_properties(x.device).multi_processor_count
    )
    if pair:
        dw_gate, dw_up = weights()
    # Allocate both outputs on main, then join before reading or recycling either buffer.
    left, right = torch.empty_like(x), torch.empty_like(x)
    side.wait_stream(main)
    try:
        with torch.cuda.stream(side):
            torch.mm(dg, gate, out=right)
            if not pair:
                torch.mm(du, up, out=left)
        if pair:
            torch.mm(du, up, out=left)
        else:
            dw_gate, dw_up = weights()
    finally:
        main.wait_stream(side)
    return left.add_(right), dw_gate, dw_up


class FeedForward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, gate, up, down, side, plan, indices, long_gradient=None):
        x = hidden.view(-1, hidden.size(-1))
        g, u, product = project_swiglu(x, gate, up)
        ctx.save_for_backward(x, g, u, product, gate, up, down)
        ctx.long_gradient = long_gradient
        ctx.side, ctx.plan, ctx.indices = side, plan, indices
        return torch.mm(product, down.T).view_as(hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, g, u, product, gate, up, down = ctx.saved_tensors
        dy = grad.reshape(-1, grad.size(-1)).contiguous()
        plan = ctx.plan
        pair = None
        if plan is None:
            # The two products read the same incoming gradient. Join before any storage is reused.
            main, side = torch.cuda.current_stream(dy.device), ctx.side
            project = ctx.long_gradient
            packed = project is not None and mlp_weight_gradient.supports_pair(x)
            dd = torch.empty_like(down)
            side.wait_stream(main)
            try:
                with torch.cuda.stream(side):
                    if project is None:
                        torch.mm(dy.T, product, out=dd)
                    else:
                        project(dy, product, out=dd)
                derivatives = differentiate_swiglu(dy, down, g, u, packed=packed)
            finally:
                main.wait_stream(side)
            if packed:
                pair = derivatives
                dg, du = derivatives.chunk(2, dim=1)
            else:
                dg, du = derivatives
            overlap = packed
        else:
            down_id = ctx.indices[2]
            overlap = (
                dy.is_cuda
                and ctx.side is not None
                and x.size(0) >= _MIN_OVERLAP_ROWS
                and not torch.are_deterministic_algorithms_enabled()
                and not torch.cuda.is_current_stream_capturing()
            )
            if overlap:
                main, side = torch.cuda.current_stream(dy.device), ctx.side
                dact = torch.empty_like(product)
                side.wait_stream(main)
                try:
                    with torch.cuda.stream(side):
                        torch.mm(dy, down, out=dact)
                    dd = plan.gradient(dy, product, down, down_id)
                finally:
                    main.wait_stream(side)
            else:
                dact = torch.mm(dy, down)
                dd = plan.gradient(dy, product, down, down_id)
            dg, du = swiglu_backward(g, u, dact)
            dg, du = dg.view_as(product), du.view_as(product)
        dx, dw_gate, dw_up = _projection_gradients(ctx, x, gate, up, dg, du, pair, overlap)
        grads = (dx.view_as(grad), dw_gate, dw_up, dd, None, None, None)
        return grads if len(ctx.needs_input_grad) == 7 else (*grads, None)


def _unobserved(module):
    return not (
        module._forward_pre_hooks
        or module._forward_hooks
        or module._backward_pre_hooks
        or module._backward_hooks
        or module.weight._backward_hooks
        or module.weight._post_accumulate_grad_hooks
    )


def mlp_forward(x, *, original, side, short_limit, projections, forwards, plan, indices, long_gradient):
    mlp = original.__self__
    if (
        torch.compiler.is_compiling()
        or x.ndim != 3
        or x.size(0) != 1
        or x.size(1) == 0
        or x.size(2) != 2560
        or (x.size(1) + 128) * 9728 >= 2**31
        or not mlp.training
        or not torch.is_grad_enabled()
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
        or x.device != side.device
        or x.data_ptr() % 16
        or x.device.index != torch.cuda.current_device()
        or (torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") != torch.bfloat16)
        or torch.are_deterministic_algorithms_enabled()
        or torch.cuda.is_current_stream_capturing()
        or nn_module._global_forward_pre_hooks
        or nn_module._global_forward_hooks
        or nn_module._global_backward_pre_hooks
        or nn_module._global_backward_hooks
        or (mlp.gate_proj, mlp.up_proj, mlp.down_proj) != projections
    ):
        return original(x)
    for proj, forward, index in zip(projections, forwards, indices, strict=True):
        w = proj.weight
        if (
            not proj.training
            or proj.forward is not forward
            or proj.bias is not None
            or not _unobserved(proj)
            or w.dtype != x.dtype
            or w.device != x.device
            or not w.is_contiguous()
            or not w.requires_grad
            or w.grad is not None
            or w is not plan.weights[index]
            or w.shape != plan.shapes[index]
            or w.data_ptr() % 32
        ):
            return original(x)
    return FeedForward.apply(
        x,
        mlp.gate_proj.weight,
        mlp.up_proj.weight,
        mlp.down_proj.weight,
        side,
        plan if x.size(1) <= short_limit else None,
        indices,
        long_gradient,
    )


def install_mlp_backward(mlps, short_limit, plan):
    """Keep short rows on the norm-producing path, and fuse long rows with their activation."""
    if not mlps or any(type(m) is not LigerSwiGLUMLP or "forward" in vars(m) for m in mlps):
        return
    if any(
        m.gate_proj.weight.shape != (9728, 2560)
        or m.up_proj.weight.shape != (9728, 2560)
        or m.down_proj.weight.shape != (2560, 9728)
        for m in mlps
    ):
        return
    device = mlps[0].down_proj.weight.device
    if device.index != torch.cuda.current_device() or any(w.data_ptr() % 32 for w in plan.weights):
        return
    side = torch.cuda.Stream(device=device)
    with torch.no_grad():
        first = mlps[0]
        x = first.gate_proj.weight.new_zeros((128, 2560))
        g, u, _ = project_swiglu(x, first.gate_proj.weight, first.up_proj.weight)
        differentiate_swiglu(x, first.down_proj.weight, g, u)
        d = u.new_zeros((512, 9728))
        mlp_input_gradient(d, first.up_proj.weight, d, first.gate_proj.weight)
    gradients = mlp_weight_gradient.make(device, side)
    if gradients is not None:
        with torch.no_grad():
            differentiate_swiglu(x, first.down_proj.weight, g, u, packed=True)
    # Warm both orientations on the same side stream used by the backward pass.
    main = torch.cuda.current_stream(device)
    side.wait_stream(main)
    try:
        with torch.no_grad(), torch.cuda.stream(side):
            torch.mm(x, first.down_proj.weight)
            torch.mm(d, first.gate_proj.weight)
            torch.mm(d.new_zeros((512, 19456))[:, :9728], first.gate_proj.weight)
    finally:
        main.wait_stream(side)
    for i, module in enumerate(mlps):
        projections = (module.gate_proj, module.up_proj, module.down_proj)
        module.forward = partial(
            mlp_forward,
            original=module.forward,
            side=side,
            short_limit=short_limit,
            projections=projections,
            forwards=tuple(p.forward for p in projections),
            long_gradient=gradients.gradient if gradients is not None else None,
            plan=plan,
            indices=(3 * i, 3 * i + 1, 3 * i + 2),
        )
    logger.info("Enabled fused SwiGLU forward on all lengths and backward above %d tokens on %s", short_limit, device)
