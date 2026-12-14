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
def _encode(A, B, C, H, start, idx, m, v, pool, control, T: tl.constexpr, INLINE: tl.constexpr):
    # Each 128-element tile stores two exponent bases in one 32-bit header. Its first
    # plane holds both mantissas, the sign of m and the low bit of v's exponent delta.
    # The second plane holds four more bits of each delta. When a tile cannot fit, a
    # negative header selects zero bases and a third plane with both high nibbles.
    # This saves memory traffic on fitting tiles. Capacity includes the full raw path.
    x = m.to(tl.uint16, bitcast=True).to(tl.int32)
    y = v.to(tl.uint16, bitcast=True).to(tl.int32)
    me = tl.reshape((x >> 7) & 255, (1024 // T, T))
    ve = tl.reshape(y >> 7, (1024 // T, T))
    mx = tl.max(me, axis=1)
    vx = tl.max(ve, axis=1)
    # ve includes the sign bit, so negative v (including -0) always uses the raw path.
    finite = (mx < 255) & (vx < 255)
    if INLINE:
        # Anchor at the largest exponent. One low outlier can borrow the header's
        # spare bits for its lane (0..6) and both high nibbles (15..22). Subtraction
        # and reconstruction wrap modulo 2**16, including across the sign bit.
        mb = tl.maximum(mx - 15, 0)
        vb = tl.maximum(vx - 31, 0)
        dm = x - (_spread(mb, T) << 7)
        dv = y - (_spread(vb, T) << 7)
        high = tl.reshape(((dm >> 7) & 240) | ((dv >> 12) & 15), (1024 // T, T))
        count = tl.sum((high != 0).to(tl.int32), axis=1)
        lane = tl.arange(0, T)[None, :]
        code = tl.max(tl.where(high != 0, (high << 15) | lane, 0), axis=1)
        hdr = tl.where(finite & (count <= 1), (mb << 7) | (vb << 23) | code, -2147483648)
    else:
        mn = tl.min(me, axis=1)
        vn = tl.min(ve, axis=1)
        fit = (mx - mn <= 15) & (vx - vn <= 31) & finite
        hdr = tl.where(fit, (mn << 7) | (vn << 23), -2147483648)
    raw = ((x >> 7) & 240) | (y >> 12)
    if pool is not None:
        # Each escaping tile claims a slot in the output bank. Its absolute
        # one-based index fits in the low 31 bits of a negative header.
        ones = tl.full((1024 // T,), 1, tl.int32)
        slot = tl.atomic_add(control + ones, ones, mask=hdr < 0, sem="relaxed")
        cached = (hdr < 0) & (slot < tl.load(control + 2))
        address = tl.load(control) + slot
        target = _spread(tl.where(cached, address, 0), T) * T + idx % T
        tl.store(pool + target, raw, mask=_spread(cached, T))
        hdr = tl.where(cached, -2147483648 + (address + 1), hdr)
    tl.store(H + (start // T + tl.arange(0, 1024 // T)), hdr)
    header = _spread(tl.maximum(hdr, 0), T)
    p = x - (header & 0x7F80)
    q = y - ((header >> 16) & 0x7F80)
    tl.store(A + idx, (p & 0x807F) | ((q & 255) << 7))
    tl.store(B + idx, ((p >> 3) & 240) | ((q >> 8) & 15))
    tl.store(C + idx, raw, mask=_spread(hdr == -2147483648, T))


@triton.jit
def _decode(A, B, C, H, start, idx, pool, T: tl.constexpr, INLINE: tl.constexpr):
    h = tl.load(H + (start // T + tl.arange(0, 1024 // T)))
    header = _spread(h, T)
    low = tl.load(A + idx).to(tl.int32)
    middle = tl.load(B + idx).to(tl.int32)
    extra = tl.load(C + idx, mask=header == -2147483648, other=0).to(tl.int32)
    if pool is not None:
        cached = (header < 0) & (header != -2147483648)
        slot = tl.where(cached, (header & 0x7FFFFFFF) - 1, 0)
        saved = tl.load(pool + slot * T + idx % T, mask=cached, other=0)
        extra = tl.where(cached, saved.to(tl.int32), extra)
        header = tl.where(cached, -2147483648, header)
    if INLINE:
        borrow = (header >= 0) & ((idx % T) == (header & 127))
        extra = tl.where(borrow, (header >> 15) & 255, extra)
    x = (low & 0x807F) | ((middle & 240) << 3) | ((extra & 240) << 7)
    y = ((low >> 7) & 255) | ((middle & 15) << 8) | ((extra & 15) << 12)
    x = (x + (header & 0x7F80)).to(tl.uint16)
    y = (y + ((header >> 16) & 0x7F80)).to(tl.uint16)
    return x.to(tl.bfloat16, bitcast=True), y.to(tl.bfloat16, bitcast=True)


@triton.jit
def _pack(A, B, C, H, M, V, T: tl.constexpr):
    start = tl.program_id(0) * 1024
    idx = start + tl.reshape(tl.arange(0, 1024), (256, 4))
    _encode(A, B, C, H, start, idx, tl.load(M + idx), tl.load(V + idx), None, None, T, True)


@triton.jit
def _unpack(A, B, C, H, M, V, pool, T: tl.constexpr, INLINE: tl.constexpr):
    start = tl.program_id(0) * 1024
    idx = start + tl.reshape(tl.arange(0, 1024), (256, 4))
    m, v = _decode(A, B, C, H, start, idx, pool, T, INLINE)
    tl.store(M + idx, m)
    tl.store(V + idx, v)


@triton.jit(do_not_specialize=["count"])
def _step(P, G, words, bytes_view, headers, index, hp, count, clip, skip, exceptions, pool, control, T: tl.constexpr):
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
    if exceptions is None:
        C = B + n
        H = headers + (state // 2 + n)
    else:
        # Both compact layouts keep the header immediately after B. Row 6
        # indexes the mapped high bytes independently of the CUDA storage.
        C = exceptions + tl.multiple_of(tl.load(index + 6 * count + slot), 16)
        H = headers + state // 2 + 3 * n // 4
    beta1 = tl.load(hp + slot)
    beta2 = tl.load(hp + count + slot)
    step_size = tl.load(hp + 2 * count + slot)
    bc2_sqrt = tl.load(hp + 3 * count + slot)
    eps = tl.load(hp + 4 * count + slot)
    wd_factor = tl.load(hp + 5 * count + slot)
    one_minus_beta1 = tl.load(hp + 6 * count + slot)
    one_minus_beta2 = tl.load(hp + 7 * count + slot)
    params = (beta1, beta2, step_size, bc2_sqrt, eps, wd_factor, one_minus_beta1, one_minus_beta2)
    _update(P + off, G + goff, A, B, C, H, first, seed, clip, skip, pool, control, params, T, exceptions is not None)


@triton.jit(do_not_specialize=["seed"])
def _single(
    P,
    G,
    words,
    bytes_view,
    C,
    headers,
    seed,
    clip,
    skip,
    pool,
    control,
    beta1,
    beta2,
    step_size,
    bc2_sqrt,
    eps,
    wd_factor,
    one_minus_beta1,
    one_minus_beta2,
    T: tl.constexpr,
):
    # The storage tensor is a view of the first plane. The other planes
    # follow it in the same allocation, just as in a grouped launch.
    n = tl.num_programs(0).to(tl.int64) * 4096
    B = bytes_view + 2 * n
    H = headers + 3 * n // 4
    first = tl.program_id(0) * 4
    params = (beta1, beta2, step_size, bc2_sqrt, eps, wd_factor, one_minus_beta1, one_minus_beta2)
    _update(P, G, words, B, C, H, first, seed.to(tl.int64), clip, skip, pool, control, params, T, True)


@triton.jit
def _update(P, G, A, B, C, H, first, seed, clip, skip, pool, control, params, T: tl.constexpr, INLINE: tl.constexpr):
    beta1, beta2, step_size, bc2_sqrt, eps, wd_factor, one_minus_beta1, one_minus_beta2 = params
    end = tl.where(tl.load(skip), first, first + 4)
    for block in range(first, end):
        lane = tl.arange(0, 256)
        offsets = block * 1024 + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
        start = block * 1024
        old = tl.load(P + offsets)
        p = old.to(tl.float32)
        raw = tl.load(G + offsets)
        scale = tl.load(clip).to(tl.bfloat16).to(tl.float32)
        g = (raw.to(tl.float32) * scale).to(tl.bfloat16).to(tl.float32)
        m, v = _decode(A, B, C, H, start, offsets, pool, T, INLINE)
        ea = tl.fma(one_minus_beta1, g, beta1 * m.to(tl.float32))
        easq = tl.fma(one_minus_beta2 * g, g, beta2 * v.to(tl.float32))
        r0, r1, r2, r3 = tl.randint4x(seed, block * 256 + lane)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (256, 4)).to(tl.uint32, bitcast=True)
        vn = sr_round_to_bf16(easq, (bits >> 16).to(tl.int32))
        # Header loads may be duplicated across warps. All old headers must have been
        # consumed before any warp can replace them in this in-place tile.
        tl.debug_barrier()
        _encode(A, B, C, H, start, offsets, ea.to(tl.bfloat16), vn, pool, control, T, INLINE)
        denom = tl.math.sqrt(easq) / bc2_sqrt + eps
        next_p = p * wd_factor - step_size * ea / denom
        updated = sr_round_to_bf16(next_p, (bits & 0xFFFF).to(tl.int32))
        changed = old.to(tl.int16, bitcast=True) != updated.to(tl.int16, bitcast=True)
        dirty = tl.max(tl.reshape(changed, (64, 16)).to(tl.int32), axis=1) != 0
        store = tl.reshape(tl.broadcast_to(dirty[:, None], 64, 16), (256, 4))
        tl.store(P + offsets, updated, mask=store)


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
        _unpack[(n // 1024,)](a, b, c, h, m, v, None, _TILE, False, num_warps=8)
    return m, v


@triton.jit
def _next_bank(control, skip, COMPLETE: tl.constexpr):
    limit = tl.load(control + 2)
    if COMPLETE:
        base = tl.load(control)
        tl.store(control, tl.where(tl.load(skip), base, limit - base))
        tl.store(control + 1, 0)
    else:
        # An absent gradient can leave a live reference to the current bank.
        # Keep it intact and route this step's fresh outliers to mapped memory.
        tl.store(control + 1, limit)


class ExceptionPool:
    """Two compact banks shared by all moment tensors of a single optimizer."""

    def __init__(self, device, elements):
        slots = self.bytes_needed(elements) // (2 * _TILE)
        self.data = torch.empty(2 * slots * _TILE, dtype=torch.uint8, device=device)
        self.control = torch.tensor([0, 0, slots], dtype=torch.int32, device=device)

    @staticmethod
    def bytes_needed(elements):
        return 2 * _TILE * max(1, min(2**20, elements // (48 * _TILE)))

    def start(self, skip, complete):
        with torch.cuda.device(self.data.device):
            _next_bank[(1,)](self.control, skip, complete, num_warps=1)


def payload_bytes(elements: int) -> int:
    """Two BF16 moments use three bytes per weight plus a four-byte header per complete tile."""
    return 3 * elements + 4 * (elements // _TILE)


class MomentTransport:
    """A dense payload and one mapped high byte per element for tiles that need it.

    The owner must keep both buffers alive until its CUDA stream finishes.
    """

    def __init__(self, p: torch.Tensor, *, resident: bool = False, pool: ExceptionPool | None = None):
        self.pool = pool
        _size(p)
        n = p.numel()
        size = payload_bytes(n)
        if resident:
            self.payload = torch.zeros(size, dtype=torch.uint8, device=p.device)
            self.exceptions = torch.empty(n, dtype=torch.uint8, pin_memory=True)
        else:
            data = torch.empty(size + n, dtype=torch.uint8, pin_memory=True)
            self.payload = data[:size].zero_()
            self.exceptions = data[size:]
            self.host_payload = self.payload

    def set_resident(self, device, resident, stream=None):
        """Allocate on the training stream and optionally move the payload during backward."""
        if resident == self.payload.is_cuda:
            return
        if stream is None:
            stream = torch.cuda.current_stream(device)
        target = torch.empty_like(self.host_payload, device=device) if resident else self.host_payload
        # Newly allocated memory may still be in use on the training stream.
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            target.copy_(self.payload, non_blocking=True)
            # Keep a demoted payload alive until its asynchronous writeback completes.
            if not resident:
                self.payload.record_stream(stream)
        self.payload = target

    def encode(self, m: torch.Tensor, v: torch.Tensor) -> None:
        """Pack an ordinary CUDA moment pair into the same format as a fused update."""
        if _size(m) != _size(v) or m.device != v.device or m.numel() != self.exceptions.numel():
            raise ValueError("Moment transport requires two matching CUDA BF16 moment buffers")
        with torch.cuda.device(m.device):
            data = torch.empty_like(self.payload, device=m.device)
            _pack[(m.numel() // 1024,)](*self._planes(data), m, v, _TILE, num_warps=8)
            self.payload.copy_(data, non_blocking=True)

    def decode(self, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Restore both CUDA tensors for inspection or checkpointing."""
        _size(p)
        if p.numel() != self.exceptions.numel():
            raise ValueError("Moment transport and parameter sizes differ")
        m, v = torch.empty_like(p), torch.empty_like(p)
        with torch.cuda.device(p.device):
            data = self.payload.to(p.device, non_blocking=True)
            pool = None if self.pool is None else self.pool.data
            _unpack[(p.numel() // 1024,)](*self._planes(data), m, v, pool, _TILE, True, num_warps=8)
        return m, v

    def exception_bytes(self) -> int:
        """Return the size of the active high bytes after the owner has synchronized."""
        headers = self.payload[3 * self.exceptions.numel() :].view(torch.int32)
        return int(torch.count_nonzero(headers < 0)) * _TILE

    def mapped_bytes(self) -> int:
        """Count the active exception bytes outside the GPU pool after synchronization."""
        headers = self.payload[3 * self.exceptions.numel() :].view(torch.int32)
        return int(torch.count_nonzero(headers == -2147483648)) * _TILE

    def _planes(self, data):
        n = self.exceptions.numel()
        return data[: 2 * n].view(torch.uint16), data[2 * n : 3 * n], self.exceptions, data[3 * n :].view(torch.int32)


def launch_single(p, g, storage, scale, skip, seed, hparams, exceptions, pool):
    """Send one tensor's seed and FP32 coefficients by value, without two queued transfers."""
    n = p.numel()
    if n % 4096 or exceptions.numel() != n or not exceptions.is_pinned():
        raise ValueError("A packed update requires complete programs and one pinned byte per element")
    with torch.cuda.device(p.device):
        _single[(n // 4096,)](
            p,
            g,
            storage,
            storage.view(torch.uint8),
            exceptions,
            storage.view(torch.int32),
            seed,
            scale,
            skip,
            pool.data,
            pool.control,
            *hparams,
            _TILE,
            num_warps=8,
        )


def launch(p, g, storage, index, scale, skip, hparams, count, blocks, exceptions=None, pool=None):
    """Step a validated group with deferred gradient clipping and private gradients.

    The caller checks every tensor for 16-byte alignment and a complete number of
    programs. Each launch uses the first member's pointers and offsets to the rest.
    """
    if not 1 <= count <= 16 or blocks <= 0 or index.shape != (7, count) or hparams.shape != (8, count):
        raise ValueError("Invalid packed Adam launch tables")
    if exceptions is not None and (exceptions.numel() != p.numel() or not exceptions.is_pinned()):
        raise ValueError("Host transport requires a pinned exception plane matching the parameter")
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
            exceptions,
            None if pool is None else pool.data,
            None if pool is None else pool.control,
            _TILE,
            num_warps=8,
        )
