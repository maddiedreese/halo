"""Fuse Qwen3 head normalization and rotary embedding in the decoder.

BF16 rounding follows LinkedIn Liger-Kernel 0.8.4, liger_kernel/ops/rms_norm.py
and liger_kernel/ops/rope.py. Qwen3QK still owns the backward.
"""

# Liger-Kernel incorporates code from Unsloth (https://github.com/unslothai/unsloth)
# under Apache-2.0, with modifications by Yanning Chen, 2024.

import os

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda.libdevice import rsqrt


@triton.jit
def _head(X, W, C, S, Y, pid, eps, offset, d, H: tl.constexpr):
    j = tl.arange(0, 128)
    pos = pid * 128 + j
    x = tl.load(X + pos, j < d, 0).to(tl.float32)
    inv = rsqrt(tl.sum(x * x, axis=0) / d + eps.to(tl.float32))
    w = tl.load(W + j, j < d, 0)
    z = ((x * inv).to(tl.bfloat16) * (offset.to(tl.float32) + w)).to(tl.bfloat16)
    ptr = (pid // H) * 128 + tl.arange(0, 64)
    cs, sn = tl.load(C + ptr), tl.load(S + ptr)
    left, right = tl.split(tl.permute(tl.reshape(z, (2, 64)), (1, 0)))
    # Product order affects which BF16 multiply the compiler contracts.
    a = left * cs - right * sn
    b = left * sn + right * cs
    col = pid * 128 + tl.arange(0, 64)
    tl.store(Y + col, a)
    tl.store(Y + col + 64, b)


@triton.jit
def _block(X, W, C, S, Y, pid, rows, eps, offset, d, H: tl.constexpr):
    # Preserve the 16-row reduction layout in Liger's block RMSNorm.
    i = pid * 16 + tl.arange(0, 16)
    j = tl.arange(0, 128)
    valid = i < rows * H
    idx = i[:, None] * 128 + j[None, :]
    x = tl.load(X + idx, valid[:, None] & (j[None, :] < d), 0).to(tl.float32)
    w = tl.load(W + j, j < d, 0)
    ptr = (i // H)[:, None] * 128 + tl.arange(0, 64)[None, :]
    cs = tl.load(C + ptr, valid[:, None], 0)
    sn = tl.load(S + ptr, valid[:, None], 0)
    inv = rsqrt(tl.sum(x * x, axis=1) / d + eps.to(tl.float32))
    z = ((x * inv[:, None]).to(tl.bfloat16) * (offset.to(tl.float32) + w)[None, :]).to(tl.bfloat16)
    left, right = tl.split(tl.permute(tl.reshape(z, (16, 2, 64)), (0, 2, 1)))
    # The block layout contracts the other addend compared with a single row.
    a = left * cs - right * sn
    b = right * cs + left * sn
    y = tl.reshape(tl.permute(tl.join(a, b), (0, 2, 1)), (16, 128))
    tl.store(Y + idx, y, valid[:, None])


@triton.jit(do_not_specialize=["rows"])
def _pair(Q, K, QW, KW, C, S, RQ, RK, rows, eps, offset, d, BQ: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    cut = tl.cdiv(rows * 32, BQ)
    if pid < cut:
        if BQ == 1:
            _head(Q, QW, C, S, RQ, pid, eps, offset, d, 32)
        else:
            _block(Q, QW, C, S, RQ, pid, rows, eps, offset, d, 32)
    else:
        if BK == 1:
            _head(K, KW, C, S, RK, pid - cut, eps, offset, d, 8)
        else:
            _block(K, KW, C, S, RK, pid - cut, rows, eps, offset, d, 8)


def supports(rows, cos, sin):
    """Check prepared rotary tables after the decoder's training and Q/K guards."""
    return (
        0 < rows <= 6144
        and os.environ.get("LIGER_KERNEL_IMPL_ROPE") == "nvidia-triton"
        and cos.shape == sin.shape == (1, rows, 128)
        and cos.is_cuda
        and cos.device == sin.device
        and cos.dtype == sin.dtype == torch.bfloat16
        and cos.is_contiguous()
        and sin.is_contiguous()
        and cos.data_ptr() % 16 == sin.data_ptr() % 16 == 0
        and not cos.requires_grad
        and not sin.requires_grad
    )


def forward(q, k, qnw, knw, cos, sin, eps):
    """Return rotated BHSD views for Qwen3QK.apply inside the validated decoder."""
    rows = q.size(1)
    rq, rk = torch.empty_like(q), torch.empty_like(k)
    # Liger switches to blocks at 32,768 flattened heads independently for Q and K.
    bq = 16 if rows >= 1024 else 1
    bk = 16 if rows >= 4096 else 1
    grid = (triton.cdiv(rows * 32, bq) + triton.cdiv(rows * 8, bk),)
    _pair[grid](q, k, qnw, knw, cos, sin, rq, rk, rows, eps, 0.0, 128, bq, bk, num_warps=4)
    return rq.transpose(1, 2), rk.transpose(1, 2)


def warmup(blocks, eps):
    """Validate the decoder's static projection geometry and compile on fresh tensors."""
    if not blocks or os.environ.get("LIGER_KERNEL_IMPL_ROPE") != "nvidia-triton":
        return False
    weight = blocks[0][0].q_norm.weight
    # BF16 rotary contraction is compiler and architecture sensitive.
    if not weight.is_cuda or torch.cuda.get_device_capability(weight.device) != (12, 0):
        return False
    for block in blocks:
        att = block[0]
        if att.q_proj.weight.shape != (4096, 2560) or att.k_proj.weight.shape != (1024, 2560):
            return False
        for norm in (att.q_norm, att.k_norm):
            w = norm.weight
            if (
                w.shape != (128,)
                or w.device != weight.device
                or w.dtype != torch.bfloat16
                or not w.is_contiguous()
                or w.data_ptr() % 16
            ):
                return False
    with torch.cuda.device(weight.device), torch.no_grad():
        qnw, knw = torch.ones_like(weight), torch.ones_like(weight)
        for rows in (128, 1024, 4096):
            q = weight.new_zeros((1, rows, 32, 128))
            k = weight.new_zeros((1, rows, 8, 128))
            c = weight.new_ones((1, rows, 128))
            s = torch.zeros_like(c)
            forward(q, k, qnw, knw, c, s, eps)
    return True
