"""Lossless BF16 moment storage for the aligned RTX AdamWBF16 kernel."""

import torch
import triton
import triton.language as tl

from halo.optimizers.stochastic_rounding import sr_round_to_bf16

_TILE = 128


@triton.jit
def _spread(z, T: tl.constexpr):
    return tl.reshape(tl.broadcast_to(z[:, None], 1024 // T, T), (256, 4))


@triton.jit
def _encode(A, B, C, H, start, idx, m, v, T: tl.constexpr):
    # Each 128-element tile stores two minimum exponents in one 32-bit header. Its first
    # plane holds both mantissas, the sign of m and the low bit of v's exponent delta.
    # The second plane holds four more bits of each delta. When a tile cannot fit, a
    # negative header selects zero bases and a third plane with both high nibbles.
    # This saves memory traffic on fitting tiles. Capacity includes the full raw path.
    x = m.to(tl.uint16, bitcast=True).to(tl.int32)
    y = v.to(tl.uint16, bitcast=True).to(tl.int32)
    me = tl.reshape((x >> 7) & 255, (1024 // T, T))
    ve = tl.reshape(y >> 7, (1024 // T, T))
    mn = tl.min(me, axis=1)
    mx = tl.max(me, axis=1)
    vn = tl.min(ve, axis=1)
    vx = tl.max(ve, axis=1)
    # ve includes the sign bit, so negative v (including -0) always uses the raw path.
    # Exponent 255 also escapes. No special value is rounded away by the codec.
    fit = (mx - mn <= 15) & (vx - vn <= 31) & (mx < 255) & (vx < 255)
    hdr = tl.where(fit, (mn << 7) | (vn << 23), -2147483648)
    tl.store(H + (start // T + tl.arange(0, 1024 // T)), hdr)
    header = _spread(hdr, T)
    p = x - (header & 0x7FFF)
    q = y - ((header >> 16) & 0x7FFF)
    tl.store(A + idx, (p & 0x807F) | ((q & 255) << 7))
    tl.store(B + idx, ((p >> 3) & 240) | ((q >> 8) & 15))
    tl.store(C + idx, ((x >> 7) & 240) | (y >> 12), mask=header < 0)


@triton.jit
def _decode(A, B, C, H, start, idx, T: tl.constexpr):
    h = tl.load(H + (start // T + tl.arange(0, 1024 // T)))
    header = _spread(h, T)
    low = tl.load(A + idx).to(tl.int32)
    middle = tl.load(B + idx).to(tl.int32)
    extra = tl.load(C + idx, mask=header < 0, other=0).to(tl.int32)
    x = (low & 0x807F) | ((middle & 240) << 3) | ((extra & 240) << 7)
    y = ((low >> 7) & 255) | ((middle & 15) << 8) | ((extra & 15) << 12)
    x = (x + (header & 0x7FFF)).to(tl.uint16)
    y = (y + ((header >> 16) & 0x7FFF)).to(tl.uint16)
    return x.to(tl.bfloat16, bitcast=True), y.to(tl.bfloat16, bitcast=True)


@triton.jit
def _unpack(A, B, C, H, M, V, T: tl.constexpr):
    start = tl.program_id(0) * 1024
    idx = start + tl.reshape(tl.arange(0, 1024), (256, 4))
    m, v = _decode(A, B, C, H, start, idx, T)
    tl.store(M + idx, m)
    tl.store(V + idx, v)


@triton.jit(do_not_specialize=["count"])
def _step(P, G, words, bytes_view, headers, index, hp, count, clip, skip, T: tl.constexpr):
    # Same upper-bound lookup as AdamWBF16 for a 16-tensor launch. Only complete
    # 4096-element programs enter this specialization, with four Philox blocks each.
    pid = tl.program_id(0)
    slot = 0
    for level in tl.static_range(4):
        probe = tl.minimum(slot + (8 >> level), count - 1)
        slot = tl.where(tl.load(index + probe) <= pid, probe, slot)
    first = (pid - tl.load(index + slot)) * 4
    n = tl.multiple_of(tl.load(index + count + slot), 4096)
    seed = tl.load(index + 2 * count + slot)
    off = tl.multiple_of(tl.load(index + 3 * count + slot), 8)
    goff = tl.multiple_of(tl.load(index + 4 * count + slot), 8)
    state = tl.multiple_of(tl.load(index + 5 * count + slot), 8)
    # The three views share a base address. Row 5 counts uint16 elements from
    # the first storage and may go backwards independently of P and G.
    A = words + state
    B = bytes_view + 2 * (state + n)
    C = B + n
    H = headers + (state // 2 + n)
    beta1 = tl.load(hp + slot)
    beta2 = tl.load(hp + count + slot)
    step_size = tl.load(hp + 2 * count + slot)
    bc2_sqrt = tl.load(hp + 3 * count + slot)
    eps = tl.load(hp + 4 * count + slot)
    wd_factor = tl.load(hp + 5 * count + slot)
    end = tl.where(tl.load(skip), first, first + 4)
    for block in range(first, end):
        lane = tl.arange(0, 256)
        offsets = block * 1024 + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
        start = block * 1024
        old = tl.load(P + off + offsets)
        p = old.to(tl.float32)
        raw = tl.load(G + goff + offsets)
        scale = tl.load(clip).to(tl.bfloat16).to(tl.float32)
        g = (raw.to(tl.float32) * scale).to(tl.bfloat16).to(tl.float32)
        m, v = _decode(A, B, C, H, start, offsets, T)
        one_minus_beta1 = tl.load(hp + 6 * count + slot)
        one_minus_beta2 = tl.load(hp + 7 * count + slot)
        ea = tl.fma(one_minus_beta1, g, beta1 * m.to(tl.float32))
        easq = tl.fma(one_minus_beta2 * g, g, beta2 * v.to(tl.float32))
        r0, r1, r2, r3 = tl.randint4x(seed, block * 256 + lane)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (256, 4)).to(tl.uint32, bitcast=True)
        vn = sr_round_to_bf16(easq, (bits >> 16).to(tl.int32))
        # Header loads may be duplicated across warps. All old headers must have been
        # consumed before any warp can replace them in this in-place tile.
        tl.debug_barrier()
        _encode(A, B, C, H, start, offsets, ea.to(tl.bfloat16), vn, T)
        denom = tl.math.sqrt(easq) / bc2_sqrt + eps
        next_p = p * wd_factor - step_size * ea / denom
        updated = sr_round_to_bf16(next_p, (bits & 0xFFFF).to(tl.int32))
        changed = old.to(tl.int16, bitcast=True) != updated.to(tl.int16, bitcast=True)
        dirty = tl.max(tl.reshape(changed, (64, 16)).to(tl.int32), axis=1) != 0
        store = tl.reshape(tl.broadcast_to(dirty[:, None], 64, 16), (256, 4))
        tl.store(P + off + offsets, updated, mask=store)


def _size(t: torch.Tensor) -> int:
    if not t.is_cuda or t.dtype != torch.bfloat16 or not t.is_contiguous() or not t.numel() or t.numel() % 4096:
        raise ValueError("Packed Adam moments require a contiguous CUDA BF16 tensor of complete 4096-element groups")
    return 2 * t.numel() + t.numel() // 64


def allocate(p: torch.Tensor) -> torch.Tensor:
    """A zero header and zero payload encode two positive zeros in every lane."""
    return torch.zeros(_size(p), dtype=torch.uint16, device=p.device)


def unpack(storage: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Materialize conventional BF16 moments for inspection, checkpointing or fallback."""
    if (
        storage.dtype != torch.uint16
        or storage.device != p.device
        or storage.shape != (_size(p),)
        or not storage.is_contiguous()
        or storage.data_ptr() % 4
    ):
        raise ValueError("Invalid packed Adam moment buffer")
    m, v = torch.empty_like(p), torch.empty_like(p)
    n = p.numel()
    a = storage[:n]
    b, c = storage[n : 2 * n].view(torch.uint8).chunk(2)
    h = storage[2 * n :].view(torch.int32)
    with torch.cuda.device(p.device):
        _unpack[(n // 1024,)](a, b, c, h, m, v, _TILE, num_warps=8)
    return m, v


def launch(p, g, storage, index, scale, skip, hparams, count, blocks):
    """Step a validated group with deferred gradient clipping and private gradients.

    The caller checks every tensor for 16-byte alignment and a complete number of
    programs. Each launch uses the first member's pointers and offsets to the rest.
    """
    if not 1 <= count <= 16 or blocks <= 0 or index.shape != (7, count) or hparams.shape != (8, count):
        raise ValueError("Invalid packed Adam launch tables")
    with torch.cuda.device(p.device):
        _step[(blocks,)](
            p,
            g,
            storage,
            storage.view(torch.uint8),
            storage.view(torch.int32),
            index,
            hparams,
            count,
            scale,
            skip,
            _TILE,
            num_warps=8,
        )
