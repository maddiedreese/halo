"""Fuse dense BF16 projections with SwiGLU while preserving the Liger rounding points."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows"])
def _project(
    X,
    Gate,
    Up,
    G,
    U,
    Product,
    rows,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
):
    pid = tl.program_id(0)
    first = (pid // (GROUP * (N // BN))) * GROUP
    span = tl.minimum(GROUP, tl.cdiv(rows, BM) - first)
    local = pid % (GROUP * (N // BN))
    m = (first + local % span) * BM + tl.arange(0, BM)
    base = (local // span) * BN
    n = base + tl.arange(0, BN)
    k = tl.arange(0, BK)
    valid = m[:, None] < rows
    x_ptr = X + m[:, None] * K + k[None, :]

    # Alternate rows from the original weights so adjacent dot outputs form a gate/up pair.
    lane = tl.arange(0, BN * 2)
    w_row = (base + lane // 2) * K
    w_ptr = tl.where(lane % 2 == 0, Gate + w_row, Up + w_row)
    w_ptr = tl.multiple_of(w_ptr, 16)[:, None] + k[None, :]
    acc = tl.zeros((BM, BN * 2), tl.float32)
    for i in range(0, K // BK):
        a = tl.load(x_ptr + i * BK, valid, other=0.0)
        w = tl.load(w_ptr + i * BK)
        acc = tl.dot(a, tl.trans(w), acc)
    g, u = tl.split(tl.reshape(acc.to(tl.bfloat16), (BM, BN, 2)))

    dst = m[:, None] * N + n[None, :]
    tl.store(G + dst, g, valid)
    tl.store(U + dst, u, valid)
    # Match Liger's rounding of both projections and the SiLU result before multiplication.
    gf = g.to(tl.float32)
    silu = (gf * tl.sigmoid(gf)).to(tl.bfloat16)
    tl.store(Product + dst, (silu * u).to(tl.bfloat16), valid)


def project_swiglu(x, gate, up):
    """Return both saved projections and their gated product on contiguous BF16 matrices."""
    rows, k = x.shape
    n = gate.shape[0]
    g = x.new_empty((rows, n))
    u, product = torch.empty_like(g), torch.empty_like(g)
    grid = (triton.cdiv(rows, 128) * (n // 64),)
    _project[grid](x, gate, up, g, u, product, rows, k, n, 128, 64, 32, 8, num_warps=8, num_stages=4)
    return g, u, product


@triton.jit
def _emit(acc, G, U, DG, DU, row, col, rows, N: tl.constexpr, STRIDE: tl.constexpr):
    index = row[:, None] * N + col[None, :]
    valid = row[:, None] < rows
    gate = tl.load(G + index, valid, 0.0, eviction_policy="evict_first").to(tl.float32)
    up = tl.load(U + index, valid, 0.0, eviction_policy="evict_first")
    # Round where torch.mm would store its output. Liger keeps swish in FP32 in backward.
    dact = acc.to(tl.bfloat16)
    sigmoid = tl.sigmoid(gate)
    swish = gate * sigmoid
    derivative = swish * (1.0 - sigmoid) + sigmoid
    dg = (dact * derivative * up).to(tl.bfloat16)
    du = (dact * swish).to(tl.bfloat16)
    dst = row[:, None] * STRIDE + col[None, :]
    tl.store(DG + dst, dg, valid)
    tl.store(DU + dst, du, valid)


@triton.jit(do_not_specialize=["rows"])
def _backward(DY, DOWN, G, U, DG, DU, rows, K: tl.constexpr, N: tl.constexpr, STRIDE: tl.constexpr):
    # Reuse each strip of down weights across up to eight row tiles.
    pid = tl.program_id(0)
    bands: tl.constexpr = N // 128
    first = pid // (8 * bands) * 8
    group = tl.minimum(8, tl.cdiv(rows, 128) - first)
    local = pid % (8 * bands)
    row = (first + local % group) * 128 + tl.arange(0, 128)
    start = local // group * 128
    col = start + tl.arange(0, 128)
    acc = tl.zeros((128, 128), dtype=tl.float32)
    for part in range(0, K // 32):
        k = part * 32 + tl.arange(0, 32)
        a = tl.load(DY + row[:, None] * K + k[None, :], row[:, None] < rows, 0.0)
        b = tl.load(DOWN + k[:, None] * N + col[None, :])
        acc = tl.dot(a, b, acc)
    # Process half the columns at a time to limit register pressure.
    left, right = tl.split(tl.permute(tl.reshape(acc, (128, 2, 64)), (0, 2, 1)))
    first_col = start + tl.arange(0, 64)
    _emit(left, G, U, DG, DU, row, first_col, rows, N, STRIDE)
    _emit(right, G, U, DG, DU, row, first_col + 64, rows, N, STRIDE)


def differentiate_swiglu(dy, down, g, u, *, packed=False):
    """Return BF16 gate and up derivatives, optionally packed side by side for a single weight product."""
    rows, k = dy.shape
    n = down.shape[1]
    pair = g.new_empty((rows, 2 * n)) if packed else None
    if pair is None:
        dg, du = torch.empty_like(g), torch.empty_like(u)
    else:
        dg, du = pair.chunk(2, dim=1)
    grid = (triton.cdiv(rows, 128) * (n // 128),)
    _backward[grid](dy, down, g, u, dg, du, rows, k, n, dg.stride(0), num_warps=4, num_stages=3)
    return (dg, du) if pair is None else pair


@triton.jit
def _branch_product(D, W, rows, row, col, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for part in range(0, 9728 // BK):
        k = part * BK + tl.arange(0, BK)
        a = tl.load(D + row[:, None] * 9728 + k[None, :], row[:, None] < rows, 0.0)
        b = tl.load(W + k[:, None] * 2560 + col[None, :])
        acc = tl.dot(a, b, acc)
    return acc.to(tl.bfloat16)


@triton.jit(do_not_specialize=["rows"])
def _input_gradient(
    DU,
    DG,
    UP,
    GATE,
    OUT,
    rows,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
):
    pid = tl.program_id(0)
    width: tl.constexpr = 2560 // BN
    first = pid // (GROUP * width) * GROUP
    span = tl.minimum(GROUP, tl.cdiv(rows, BM) - first)
    local = pid % (GROUP * width)
    row = (first + local % span) * BM + tl.arange(0, BM)
    col = (local // span) * BN + tl.arange(0, BN)

    # Each product must round separately before the sum, as in two BF16 matrix multiplies.
    left = _branch_product(DU, UP, rows, row, col, BM, BN, BK)
    right = _branch_product(DG, GATE, rows, row, col, BM, BN, BK)
    result = (left.to(tl.float32) + right.to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT + row[:, None] * 2560 + col[None, :], result, row[:, None] < rows)


def mlp_input_gradient(du, up, dg, gate):
    """Join the up and gate paths in registers for a dense Qwen3 block."""
    rows = du.size(0)
    out = du.new_empty((rows, 2560))
    grid = (triton.cdiv(rows, 64) * (2560 // 128),)
    _input_gradient[grid](du, dg, up, gate, out, rows, 64, 128, 32, 8, num_warps=4, num_stages=4)
    return out
