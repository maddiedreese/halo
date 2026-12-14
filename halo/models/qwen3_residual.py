"""Fuse a dense Qwen3 residual addition and the following RMSNorm in both passes.

The BF16 rounding points and per-SM weight reduction follow llama mode in
Liger-Kernel 0.8.4 (liger_kernel/ops/rms_norm.py, which credits Unsloth).
"""

# Liger-Kernel incorporates code from Unsloth (https://github.com/unslothai/unsloth)
# under Apache-2.0, with modifications by Yanning Chen, 2024. Here the two residual
# edges share one gradient and the norm keeps its original BF16 rounding.

import torch
import triton
import triton.language as tl
from liger_kernel.ops.utils import calculate_settings
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda.libdevice import rsqrt

WIDTH = 2560
BLOCK, WARPS = calculate_settings(WIDTH)


@triton.jit
def _forward(B, R, W, X, Y, Inv, eps, offset, D, TILE: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, TILE)
    ok = c < D
    i = row * D + c
    r = tl.load(R + i, ok, 0.0)
    b = tl.load(B + i, ok, 0.0)
    w = tl.load(W + c, ok, 0.0)
    residual = (r + b).to(tl.bfloat16)
    tl.store(X + i, residual, ok)
    x = residual.to(tl.float32)
    inv = rsqrt(tl.sum(x * x, axis=0) / D + eps.to(tl.float32))
    tl.store(Inv + row, inv)
    scaled = (x * inv).to(tl.bfloat16)
    tl.store(Y + i, scaled * (offset.to(tl.float32) + w), ok)


@triton.jit(do_not_specialize=["rows", "chunk"])
def _backward(DY, DR, X, W, Inv, DX, DW, rows, chunk, offset, D, TILE: tl.constexpr):
    pid = tl.program_id(0)
    c = tl.arange(0, TILE)
    ok = c < D
    w = tl.load(W + c, ok, 0.0) + offset.to(tl.float32)
    dw = tl.zeros((TILE,), tl.float32)
    start = pid * chunk
    for row in range(start, tl.minimum(start + chunk, rows)):
        i = row * D + c
        x = tl.load(X + i, ok, 0.0).to(tl.float32)
        dy = tl.load(DY + i, ok, 0.0)
        inv = tl.load(Inv + row)
        g = (dy * w).to(tl.float32)
        dot = tl.sum(g * x, axis=0)
        dx = inv * g + inv * ((-(1 / D) * inv * inv * dot) * x)
        dx = dx.to(tl.bfloat16)
        if DR is not None:
            dr = tl.load(DR + i, ok, 0.0)
            dx = (dr + dx).to(tl.bfloat16)
        tl.store(DX + i, dx, ok)
        dw += (dy * (x * inv).to(tl.bfloat16)).to(tl.float32)
    tl.store(DW + pid * D + c, dw, ok)


class _Join(torch.autograd.Function):
    @staticmethod
    def forward(ctx, branch, residual, weight, eps):
        rows = branch.size(1)
        x = torch.empty_like(branch)
        y = torch.empty_like(branch)
        inv = branch.new_empty((rows,), dtype=torch.float32)
        _forward[(rows,)](branch, residual, weight, x, y, inv, eps, 0.0, WIDTH, BLOCK, num_warps=WARPS)
        ctx.save_for_backward(x, weight, inv)
        # The final norm has no outgoing residual edge.
        ctx.set_materialize_grads(False)
        return x, y

    @staticmethod
    @once_differentiable
    def backward(ctx, dr, dy):
        if dy is None:
            return dr, dr, None, None
        x, weight, inv = ctx.saved_tensors
        rows = x.size(1)
        groups = torch.cuda.get_device_properties(x.device).multi_processor_count
        chunk = triton.cdiv(rows, groups)
        partial = weight.new_empty((groups, WIDTH), dtype=torch.float32)
        # Incoming gradients can share storage. Leave both intact.
        dx = torch.empty_like(x)
        _backward[(groups,)](
            dy.contiguous(),
            None if dr is None else dr.contiguous(),
            x,
            weight,
            inv,
            dx,
            partial,
            rows,
            chunk,
            0.0,
            WIDTH,
            BLOCK,
            num_warps=WARPS,
        )
        return dx, dx, partial.sum(0).to(weight.dtype), None


def fused(norm, branch, residual):
    """Return the rounded residual and its normalization for the validated Qwen3 decoder."""
    weight = norm.weight
    if not (
        branch.ndim == 3
        and branch.shape == residual.shape == (1, branch.size(1), WIDTH)
        and 0 < branch.size(1) <= 6144
        and weight.shape == (WIDTH,)
        and branch.is_cuda
        and branch.device == residual.device == weight.device
        and branch.device.index == torch.cuda.current_device()
        and branch.dtype == residual.dtype == weight.dtype == torch.bfloat16
        and branch.is_contiguous()
        and residual.is_contiguous()
        and weight.is_contiguous()
        and norm.casting_mode == "llama"
        and norm.offset == 0
        and norm.row_mode is None
    ):
        raise ValueError("Expected the contiguous CUDA BF16 Qwen3 llama norm path")
    return _Join.apply(branch, residual, weight, norm.variance_epsilon)


def warmup(weight, eps):
    """Compile the intermediate and final joins with fresh tensors before installing the decoder."""
    if not weight.is_cuda or weight.shape != (WIDTH,) or weight.dtype != torch.bfloat16:
        raise ValueError("Expected a CUDA BF16 Qwen3 norm weight")
    with torch.cuda.device(weight.device), torch.inference_mode(False), torch.enable_grad():
        branch = weight.new_zeros((1, 128, WIDTH), requires_grad=True)
        residual = torch.zeros_like(branch, requires_grad=True)
        scale = torch.ones_like(weight, requires_grad=True)
        inputs = (branch, residual, scale)
        grad = torch.ones_like(branch)
        x, y = _Join.apply(*inputs, eps)
        torch.autograd.grad((x, y), inputs, (grad, grad))
        _, y = _Join.apply(*inputs, eps)
        torch.autograd.grad(y, inputs, grad)
