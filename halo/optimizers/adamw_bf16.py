"""AdamW with bf16 master weights and moments (6 B/param), stochastically rounded so a sub-ULP ``lr*step`` update
and the non-negative second moment stay unbiased. The fused step advances ``_version`` itself, as its Triton stores
are invisible to ATen and every reader of the counter, autograd's check on saved tensors among them, must see each
write."""

import functools
import logging
import math
import sys
import weakref
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from typing import Any, NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor

from halo.optimizers import packed_moments
from halo.optimizers.factored_gradient import FactoredGradient
from halo.optimizers.host_moments import HostMoments, RestoredMoments
from halo.optimizers.param_groups import decay_groups
from halo.optimizers.step_skip import DeviceStepSkipMixin, write_unless_skipped
from halo.optimizers.stochastic_rounding import (
    SR_BLOCK_SIZE,
    require_param_names,
    sr_param_index,
    sr_round_to_bf16,
    sr_seed_pair,
    stochastic_round_to_bf16,
)
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Key of this optimizer's rounding noise; Muon keys its own, so the two never share a stream.
_SR_KEY = 0xB165EED
# One thread per Philox lane of four elements, which beats Triton's default 4 warps on a memory-bound step.
_ADAM_NUM_WARPS = SR_BLOCK_SIZE // 4 // 32
# Rows of the int64 index table (_launch_tables): first program, element count, seed, each role's element offset.
_ROW_FIRST_PROGRAM = tl.constexpr(0)
_ROW_NUMEL = tl.constexpr(1)
_ROW_SEED = tl.constexpr(2)
_ROW_P = tl.constexpr(3)
_ROW_GRAD = tl.constexpr(4)
_ROW_EA = tl.constexpr(5)
_ROW_EASQ = tl.constexpr(6)
_ROLE_ROWS = tuple(row.value for row in (_ROW_P, _ROW_GRAD, _ROW_EA, _ROW_EASQ))
_INDEX_ROWS = _ROW_EASQ.value + 1
# Rows of the fp32 scalar table, in _FusedUpdate.hparams order.
_ROW_BETA1 = tl.constexpr(0)
_ROW_BETA2 = tl.constexpr(1)
_ROW_STEP_SIZE = tl.constexpr(2)
_ROW_BC2_SQRT = tl.constexpr(3)
_ROW_EPS = tl.constexpr(4)
_ROW_WD_FACTOR = tl.constexpr(5)
# 1 - beta from the float64 betas, as the eager step and the bias corrections take it: 1 minus the fp32-rounded beta
# is off by that rounding over 1 - beta (1.3e-5 relative at beta2 0.999), which the bias correction does not cancel.
_ROW_ONE_MINUS_BETA1 = tl.constexpr(6)
_ROW_ONE_MINUS_BETA2 = tl.constexpr(7)
# Each program binary-searches its launch's first-program row, one probe per halving: 8 probes at this cap.
_MAX_TENSORS_PER_LAUNCH = 256
_RTX_PRO_6000_TENSORS_PER_LAUNCH = 16
# B200 and B300 use the full 256-entry launch table.
_MULTI_TENSOR_LAUNCH_CAPABILITIES = frozenset({(10, 0), (10, 3)})
# A program's lookup and table reads run once for all its blocks (the two 1 - beta reads run per block), so a block
# costs about what a lone launch's program does; more would leave a launch of small tensors too few programs to fill
# the GPU.
_BLOCKS_PER_PROGRAM = 16
# 64K registers over 2,048 threads, a lone tensor's launch's count. Uncapped, the per-tensor scalars a program holds
# across its blocks take 48, and an SM fits 5 programs instead of 8.
_ADAM_MAX_REGISTERS = 32
# Triton's launcher specializes an integer argument as divisible when it is a multiple of this, and a pointer
# argument when its address is.
_DIVISIBILITY = tl.constexpr(16)
_DIVISIBILITY_FLAGS = ("NUMEL_DIVISIBLE", "P_ALIGNED", "GRAD_ALIGNED", "EA_ALIGNED", "EASQ_ALIGNED")


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit
def _program_blocks(
    index_table,
    num_tensors,
    NUMEL_DIVISIBLE: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """The tensor slot this program steps, its element count and the range ``[first, end)`` of its blocks. The slot is
    binary-searched in the sorted first-program row; a probe past ``num_tensors`` reads the last tensor's entry."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)
    n_elements = tl.load(index_table + _ROW_NUMEL * num_tensors + tensor)
    # Hinted on the load, as Triton drops a hint applied to the value this call returns.
    if NUMEL_DIVISIBLE:
        n_elements = tl.multiple_of(n_elements, _DIVISIBILITY)
    first = (pid - tl.load(index_table + tensor)) * BLOCKS_PER_PROGRAM
    return tensor, n_elements, first, tl.minimum(first + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_bf16_sr_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    num_tensors,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    WRITE_SCALED_GRAD: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused Adam step for a group of bf16 params: reads bf16, computes fp32, stochastically rounds the writes.
    A block's index within its tensor keys the noise exactly as a launch over that tensor alone would. The clip scale
    applies as CUDA's ``grad.mul_(scale)`` computes it, scale and product rounded to the gradient's dtype. The
    divisibility flags restore what the table loads hide from the compiler: the per-element code, each element's FMA
    association included, depends on them, so a tensor matches its lone launch bit for bit only under its own flags.
    ``num_tensors`` is unspecialized, so how many tensors a launch steps selects no variant."""
    # One Philox call per lane of four elements: 4 x 32 bits give each element two 16-bit draws (high half for the
    # second moment, low half for the weight). A call per element would make the Philox rounds the bound over memory.
    QUARTER: tl.constexpr = BLOCK_SIZE // 4
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    seed = tl.load(index_table + _ROW_SEED * num_tensors + tensor)
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _ROW_STEP_SIZE * num_tensors + tensor)
    bc2_sqrt = tl.load(hparam_table + _ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _ROW_WD_FACTOR * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)

    if HAS_SKIP:
        skipped = tl.load(skip_ptr)
        if WRITE_SCALED_GRAD:  # noqa: SIM102 - Triton constexpr must guard the runtime branch.
            if skipped:
                scale = tl.load(grad_scale_ptr).to(grad_base.dtype.element_ty).to(tl.float32)
                for block in range(first_block, end_block):
                    offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                    mask = offsets < n_elements
                    ptr = grad_base + grad_off + offsets
                    raw = tl.load(ptr, mask=mask).to(tl.float32)
                    tl.store(ptr, raw * scale, mask=mask)
        end_block = tl.where(skipped, first_block, end_block)

    for block in range(first_block, end_block):
        lane = tl.arange(0, QUARTER)
        offsets = block * BLOCK_SIZE + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
        mask = offsets < n_elements

        if TABLE_SIZE == 16 and P_ALIGNED and NUMEL_DIVISIBLE:
            previous = tl.load(p_base + p_off + offsets, mask=mask, other=0)
            p = previous.to(tl.float32)
        else:
            p = tl.load(p_base + p_off + offsets, mask=mask).to(tl.float32)
        grad_raw = tl.load(grad_base + grad_off + offsets, mask=mask)
        grad = grad_raw.to(tl.float32)
        if HAS_GRAD_SCALE:
            scale = tl.load(grad_scale_ptr).to(grad_raw.dtype).to(tl.float32)
            scaled = (grad * scale).to(grad_raw.dtype)
            if WRITE_SCALED_GRAD:
                tl.store(grad_base + grad_off + offsets, scaled, mask=mask)
            grad = scaled.to(tl.float32)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask).to(tl.float32)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask).to(tl.float32)

        # Read here: hoisted, they change sm_100/sm_103's f32x2 pairing against the per-parameter kernel.
        one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
        one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)
        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        easq = tl.fma(one_minus_beta2 * grad, grad, beta2 * easq)

        # exp_avg is a signed ~zero-mean EMA, so nearest rounding is already unbiased.
        tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), mask=mask)

        r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + lane)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
        easq_noise = (bits >> 16).to(tl.int32)
        rand_noise = (bits & 0xFFFF).to(tl.int32)

        # Near the bf16 underflow floor nearest rounding biases this accumulator, and the step, by tens of percent.
        tl.store(easq_base + easq_off + offsets, sr_round_to_bf16(easq, easq_noise), mask=mask)

        # The weight update reads the un-rounded second moment.
        p = p * wd_factor
        denom = tl.math.sqrt(easq) / bc2_sqrt + eps
        p = p - step_size * ea / denom
        updated = sr_round_to_bf16(p, rand_noise)
        if TABLE_SIZE == 16 and P_ALIGNED and NUMEL_DIVISIBLE:
            # Compare the final bits, after both stochastic draws and moment updates.
            changed = previous.to(tl.int16, bitcast=True) != updated.to(tl.int16, bitcast=True)
            groups = tl.reshape(changed, (BLOCK_SIZE // 16, 16))
            dirty = tl.max(groups.to(tl.int32), axis=1) != 0
            store = tl.reshape(tl.broadcast_to(dirty[:, None], BLOCK_SIZE // 16, 16), (QUARTER, 4))
            mask = mask & store
        tl.store(p_base + p_off + offsets, updated, mask=mask)


class _FusedUpdate(NamedTuple):
    param: Tensor
    tensors: tuple[Tensor, Tensor, Tensor, Tensor]  # local p, grad, exp_avg, exp_avg_sq
    hparams: tuple[float, float, float, float, float, float, float, float]  # _ROW_BETA1 .. _ROW_ONE_MINUS_BETA2
    seed: int
    divisible: tuple[bool, bool, bool, bool, bool]  # _divisibility(tensors)

    @property
    def group_key(self) -> tuple:
        """A launch specializes on each role's dtype and device and on the divisibility flags."""
        return (*((tensor.device, tensor.dtype) for tensor in self.tensors), self.divisible)


def _step_hparams(group: dict, step: int) -> tuple[float, float, float, float, float, float]:
    """In ``_ROW_BETA1 .. _ROW_WD_FACTOR`` order."""
    beta1, beta2 = group["betas"]
    lr = group["lr"]
    step_size = lr / (1.0 - beta1**step)
    bc2_sqrt = math.sqrt(1.0 - beta2**step)
    return beta1, beta2, step_size, bc2_sqrt, group["eps"], 1.0 - lr * group["weight_decay"]


def _flagged_fp32_operands(
    skip: Tensor, dtype: torch.dtype, beta1: float, beta2: float, wd_factor: float, eps: float
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """0-dim operands that let the skip flag ride the update's own ops: a -0.0 gradient, the moment decays, the weight
    decay factor and ``eps``. Unset, each holds its float's value, so the step writes the same bits. Set, the factors
    are one and ``eps`` is infinite: the moments keep their values and the weight update is a signed zero, which keeps
    every weight except a -0.0 one beside a negative (or -0.0) ``exp_avg``, which turns +0.0."""
    factors = tuple(
        torch.full((), value, dtype=dtype, device=skip.device).masked_fill_(skip, identity)
        for value, identity in ((beta1, 1.0), (beta2, 1.0), (wd_factor, 1.0), (eps, math.inf))
    )
    return torch.full((), -0.0, dtype=torch.float32, device=skip.device), *factors


def _divisibility(tensors: Sequence[Tensor]) -> tuple[bool, bool, bool, bool, bool]:
    """What Triton would mark divisible in a launch over ``tensors`` alone: the element count, each tensor's start."""
    divisor = _DIVISIBILITY.value
    return (tensors[0].numel() % divisor == 0, *(tensor.data_ptr() % divisor == 0 for tensor in tensors))


def _specialization(divisible: Iterable[tuple[bool, ...]]) -> dict[str, bool]:
    """The flags must agree, as flags other than a tensor's own compile other per-element code for it."""
    distinct = set(divisible)
    if len(distinct) != 1:
        raise ValueError(f"a fused AdamWBF16 launch takes one specialization, got {sorted(distinct)}")
    return dict(zip(_DIVISIBILITY_FLAGS, distinct.pop(), strict=True))


def _fused_update(p: Tensor, name: str, state: dict, group: dict) -> _FusedUpdate:
    grad = p.grad.expand_product() if type(p.grad) is FactoredGradient else p.grad
    if "transport" in state:
        pair = state["transport"]
        tensors = (p, grad, pair.payload.view(torch.uint16)[: p.numel()], pair.exceptions)
    elif "packed" in state:
        # The kernel uses only the first moment offset. The final view can
        # overlap the first when the exception plane stays on the host.
        n = p.numel()
        words = state["packed"]
        tensors = (p, grad, words[:n], words[-n:])
    else:
        tensors = (to_local(p), to_local(grad), to_local(state["exp_avg"]), to_local(state["exp_avg_sq"]))
    step = state["step"]
    # The kernel derives both noise streams from the first seed.
    seed = sr_seed_pair(_SR_KEY, step, sr_param_index(name))[0]
    beta1, beta2 = group["betas"]
    hparams = (*_step_hparams(group, step), 1.0 - beta1, 1.0 - beta2)
    return _FusedUpdate(p, tensors, hparams, seed, _divisibility(tensors))


@functools.cache
def _kernel_tiling(device: torch.device) -> tuple[int, int | None]:
    if device.type == "cuda" and _tensors_per_launch(device) == _RTX_PRO_6000_TENSORS_PER_LAUNCH:
        logger.info("AdamWBF16 uses 4 blocks per program and the compiler register limit on %s", device)
        return 4, None
    return _BLOCKS_PER_PROGRAM, _ADAM_MAX_REGISTERS


def _launch_tables(updates: Sequence[_FusedUpdate]) -> tuple[Tensor, Tensor, int]:
    """The int64 index table, the fp32 scalar table (rounded from Python floats as the launcher rounds a float
    argument) and the total program count. An empty update owns no program."""
    # One launch shares each role's dtype, so the first update's tensors give every role's base and element size.
    bases = [tensor.data_ptr() for tensor in updates[0].tensors]
    sizes = [tensor.element_size() for tensor in updates[0].tensors]
    blocks_per_program, _ = _kernel_tiling(updates[0].tensors[0].device)
    per_program = SR_BLOCK_SIZE * blocks_per_program
    rows: list[list[int]] = [[] for _ in range(_INDEX_ROWS)]
    first_programs, numels, seeds = rows[_ROW_FIRST_PROGRAM], rows[_ROW_NUMEL], rows[_ROW_SEED]
    offsets = [rows[row] for row in _ROLE_ROWS]
    num_programs = 0
    for update in updates:
        n = update.tensors[0].numel()
        first_programs.append(num_programs)
        numels.append(n)
        seeds.append(update.seed)
        for column, tensor, base, size in zip(offsets, update.tensors, bases, sizes, strict=True):
            byte_offset = tensor.data_ptr() - base
            if tensor.numel() != n or not tensor.is_contiguous() or byte_offset % size:
                raise ValueError(
                    f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(tensor.shape)} "
                    f"tensor with strides {tensor.stride()} at byte offset {byte_offset} beside a "
                    f"{n}-element parameter"
                )
            column.append(byte_offset // size)
        num_programs += (n + per_program - 1) // per_program
    index = torch.tensor(rows, dtype=torch.int64)
    hparams = torch.tensor(list(zip(*(update.hparams for update in updates), strict=True)), dtype=torch.float32)
    return index, hparams, num_programs


def _launch_fused(
    updates: Sequence[_FusedUpdate],
    index: Tensor,
    hparams: Tensor,
    num_programs: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
    write_scaled_grad: bool = False,
) -> None:
    if len(updates) > table_size or table_size & (table_size - 1):
        raise ValueError(
            f"a fused AdamWBF16 launch searches a power-of-two table no smaller than its tensors: got a table of "
            f"{table_size} for {len(updates)} tensors"
        )
    p, grad, exp_avg, exp_avg_sq = updates[0].tensors
    blocks_per_program, max_registers = _kernel_tiling(p.device)
    _adam_bf16_sr_kernel[(num_programs,)](
        p,
        grad,
        exp_avg,
        exp_avg_sq,
        index,
        hparams,
        len(updates),
        grad_scale if grad_scale is not None else grad,
        skip if skip is not None else grad,
        HAS_GRAD_SCALE=grad_scale is not None,
        WRITE_SCALED_GRAD=write_scaled_grad and grad_scale is not None,
        HAS_SKIP=skip is not None,
        TABLE_SIZE=table_size,
        BLOCKS_PER_PROGRAM=blocks_per_program,
        BLOCK_SIZE=SR_BLOCK_SIZE,
        num_warps=_ADAM_NUM_WARPS,
        maxnreg=max_registers,
        **_specialization(update.divisible for update in updates),
    )


@functools.cache
def _tensors_per_launch(device: torch.device) -> int:
    capability = torch.cuda.get_device_capability(device)
    if capability == (12, 0) and torch.cuda.get_device_name(device) == "NVIDIA RTX PRO 6000 Blackwell Server Edition":
        return _RTX_PRO_6000_TENSORS_PER_LAUNCH
    if capability in _MULTI_TENSOR_LAUNCH_CAPABILITIES:
        return _MAX_TENSORS_PER_LAUNCH
    return 1


def _fused_adam_bf16_step(
    updates: Sequence[_FusedUpdate],
    grad_scale: Tensor | None,
    skip: Tensor | None,
    write_scaled_grad: bool = False,
    exceptions: Tensor | None = None,
    pool: packed_moments.ExceptionPool | None = None,
) -> None:
    """Step non-empty ``updates``, at most :func:`_tensors_per_launch` sharing a group key, in one kernel launch."""
    if pool is not None and len(updates) == 1:
        update = updates[0]
        p, grad, first, second = update.tensors
        if first.dtype == torch.uint16 and (second.is_cpu or exceptions is not None):
            packed_moments.launch_single(
                p,
                grad,
                first,
                grad_scale,
                skip,
                update.seed,
                update.hparams,
                second if second.is_cpu else exceptions,
                pool,
            )
            return
    index, hparams, num_programs = _launch_tables(updates)
    device = updates[0].tensors[0].device
    # A pageable copy would synchronize the stream at the step's head.
    index = index.pin_memory().to(device, non_blocking=True)
    hparams = hparams.pin_memory().to(device, non_blocking=True)
    p, grad, first, second = updates[0].tensors
    if first.dtype == torch.uint16:
        if second.is_cpu:
            exceptions = second
        packed_moments.launch(
            p,
            grad,
            first,
            index,
            grad_scale,
            skip,
            hparams,
            len(updates),
            num_programs,
            exceptions,
            pool if exceptions is not None else None,
        )
    else:
        _launch_fused(
            updates, index, hparams, num_programs, grad_scale, skip, _tensors_per_launch(device), write_scaled_grad
        )


def _private_gradient(parameter: Tensor, *, owners: int = 1) -> bool:
    """Require one gradient owner and exactly the expected storage owners in the pinned PyTorch runtime."""
    grad = parameter.grad
    if type(grad) is FactoredGradient:
        return (
            grad.intact
            and grad.exclusive
            and sys.getrefcount(grad) == 3
            and grad._use_count() == 2
            and not weakref.getweakrefcount(grad)
        )
    storage = grad.untyped_storage()
    # Python's three references are the native owner, this local, and getrefcount's argument.
    # Native storage owners include each tensor and the Python storage wrapper.
    return (
        type(grad) is Tensor
        and not grad._is_view()
        and not grad.requires_grad
        and sys.getrefcount(grad) == 3
        and grad._use_count() == 2
        and sys.getrefcount(storage) == 3
        and torch._C._storage_Use_Count(storage._cdata) == owners + 1
        and not weakref.getweakrefcount(grad)
        and not weakref.getweakrefcount(storage)
    )


def _private_pair(first: Tensor, second: Tensor) -> bool:
    """Require two exclusive, detached gradients that exactly partition one allocation."""
    if (
        type(first.grad) is not Tensor
        or type(second.grad) is not Tensor
        or second.grad.storage_offset() == 0
        or not _private_gradient(first, owners=2)
        or not _private_gradient(second, owners=2)
    ):
        return False
    a, b = first.grad, second.grad
    storage = a.untyped_storage()
    return (
        a.dtype == b.dtype == torch.bfloat16
        and a.is_contiguous()
        and b.is_contiguous()
        and a.shape == b.shape
        and a.storage_offset() == 0
        and b.storage_offset() == a.numel()
        and storage._cdata == b.untyped_storage()._cdata
        and storage.nbytes() == a.nbytes + b.nbytes
    )


def _scaled_grad(grad: Tensor, grad_scale: Tensor | None) -> Tensor:
    return grad if grad_scale is None else grad * grad_scale


def _eager_adam_bf16_step(
    p: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    step_size: float,
    bc2_sqrt: float,
    eps: float,
    wd_factor: float,
    beta1: float,
    beta2: float,
    sr_seeds: tuple[int, int],
    grad_scale: Tensor | None = None,
    skip: Tensor | None = None,
):
    """Eager Adam step for one bf16 parameter, seeding its two SR writes with ``sr_seeds``."""
    easq_seed, weight_seed = sr_seeds
    p_data = to_local(p).detach()
    grad_fp32 = _scaled_grad(to_local(grad), grad_scale).float()
    exp_avg = to_local(exp_avg)
    exp_avg_sq = to_local(exp_avg_sq)

    # In fp32, as in the kernel, since in-place bf16 ops would lose small gradients.
    ea_fp32 = exp_avg.float()
    ea_fp32.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
    write_unless_skipped(exp_avg, ea_fp32.bfloat16(), skip)

    easq_fp32 = exp_avg_sq.float()
    easq_fp32.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)

    # sqrt() stays out of place, as the SR store below reads the un-rounded second moment.
    p_fp32 = p_data.float() * wd_factor
    denom = easq_fp32.sqrt().div_(bc2_sqrt).add_(eps)
    p_fp32.addcdiv_(ea_fp32, denom, value=-step_size)
    del denom

    write_unless_skipped(exp_avg_sq, stochastic_round_to_bf16(easq_fp32, seed=easq_seed), skip)
    write_unless_skipped(p_data, stochastic_round_to_bf16(p_fp32, seed=weight_seed), skip)
    # A DTensor's copy_ bumps only the local shard's counter, not the wrapper's cached_fake_quant reads.
    torch.autograd.graph.increment_version(p)


class AdamWBF16(DeviceStepSkipMixin, torch.optim.Optimizer):
    """bf16 params take the fused Triton step (eager with ``use_triton=False`` or off CUDA), many per launch on
    sm_100/103 and RTX PRO 6000 Blackwell Server Edition; fp32 params (``fp32_router`` / ``fp32_experts``) take plain AdamW."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        use_triton: bool = True,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2: {betas[1]}")

        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})
        require_param_names(self.param_groups, type(self).__name__)
        self._use_triton = use_triton
        self._write_scaled_grad = False
        self._discard_if: Callable[[], bool] | None = None
        self._reported_discard = False
        self._grad_scale: Tensor | None = None

    _host: HostMoments | None = None
    _state_exposed = False
    _gradient_pairs: tuple[tuple[Tensor, Tensor], ...] = ()

    def _step_states(self):
        return self._states

    @staticmethod
    def _materialize(p, entry):
        if "packed" in entry:
            entry["exp_avg"], entry["exp_avg_sq"] = packed_moments.unpack(entry["packed"], p)
            del entry["packed"]
        elif "transport" in entry:
            m, v = entry["transport"].decode(p)
            entry["exp_avg"] = HostMoments.allocate(p, m)
            entry["exp_avg_sq"] = HostMoments.allocate(p, v)
            del entry["transport"]

    @property
    def state(self):
        """Expose ordinary, mutable BF16 moments, including for state_dict and pickle.

        Once visible to callers, these tensors remain authoritative. Restoring a
        checkpoint also keeps the standard layout for the rest of training.
        """
        if not self._state_exposed:
            self._discard_prefetch()
            # A caller can retain even an empty dictionary before the first update.
            for p, entry in self._states.items():
                self._materialize(p, entry)
            # A pending rollback must keep the same visible moment tensors.
            for p, before in self._state_before_step or ():
                if before is not None and ("packed" in before or "transport" in before):
                    before.pop("packed", None)
                    before.pop("transport", None)
                    before["exp_avg"] = self._states[p]["exp_avg"]
                    before["exp_avg_sq"] = self._states[p]["exp_avg_sq"]
            self._state_exposed = True
        return self._states

    @state.setter
    def state(self, states):
        # Optimizer.__init__ creates the first mapping. A caller replacing it
        # later can retain and mutate any moment without going through the getter.
        if hasattr(self, "_states"):
            self._discard_prefetch()
            self._state_exposed = True
        self._states = states

    def enable_host_moments(self, parameters: Iterable[Tensor], *, compact: Iterable[Tensor] = ()) -> None:
        """Choose the parameters whose BF16 Adam moments stay in pinned RAM before the first step."""
        if self._states or self._host is not None or not self._use_triton:
            raise ValueError("Enable host moments once on a fresh fused AdamWBF16 optimizer")
        self._host = HostMoments(self.param_groups, parameters, compact)
        logger.info(
            "Staging BF16 Adam moments for %d tensors from %.3f GiB of host memory",
            len(self._host.parameters),
            sum(2 * p.numel() * p.element_size() for p in self._host.parameters) / 2**30,
        )

    def prefetch_host_moments(self) -> None:
        """Stage private moments at the start of backward. Public state can change between backward and step."""
        if self._host is not None and not self._state_exposed and self._state_before_step is None:
            self._host.prefetch(self._states)

    def _discard_prefetch(self):
        if self._host is not None and (self._host.pending or self._host.migrating):
            self._host.finish()

    def load_state_dict(self, state_dict):
        if self._host is None:
            return super().load_state_dict(state_dict)
        self._discard_prefetch()

        # The caller's pre-hooks must see ordinary moment dictionaries. Pin the
        # final values after those hooks and before PyTorch moves state to CUDA.
        def stage(optimizer, checkpoint):
            return optimizer._host.prepare_load(optimizer.param_groups, checkpoint)

        with self.register_load_state_dict_pre_hook(stage):
            return super().load_state_dict(state_dict)

    def __setstate__(self, state):
        # Optimizer.load_state_dict uses __dict__.update, bypassing property setters.
        if "state" in state:
            state = dict(state)
            # Accelerator setup can round-trip an empty state dict before training.
            # Only the old mapping has been exposed in that case.
            restored = state.pop("state")
            if restored is not getattr(self, "_states", None):
                self._state_exposed = bool(restored)
            if self._host is not None:
                for p, entry in restored.items():
                    if isinstance(entry, RestoredMoments):
                        restored[p] = entry.entry
            self._discard_prefetch()
            self._states = restored
        super().__setstate__(state)

    def _can_pack(self, p):
        return (
            not self._state_exposed
            and self._use_triton
            and type(p) in (Tensor, torch.nn.Parameter)
            and p.is_cuda
            and p.dtype == torch.bfloat16
            and type(p.grad) in (Tensor, FactoredGradient)
            and p.grad.dtype == torch.bfloat16
            and p.numel() >= 2**20
            and p.numel() % 4096 == 0
            and p.is_contiguous()
            and p.grad.is_contiguous()
            and p.data_ptr() % 16 == 0
            and (type(p.grad) is FactoredGradient or p.grad.data_ptr() % 16 == 0)
            and _tensors_per_launch(p.device) == _RTX_PRO_6000_TENSORS_PER_LAUNCH
        )

    def defer_grad_scale(
        self,
        scale: Tensor,
        *,
        discard_if: Callable[[], bool] | None = None,
        gradient_pairs: tuple[tuple[Tensor, Tensor], ...] = (),
    ) -> None:
        """Multiply every gradient by ``scale`` (a device fp32 scalar) once, inside the next :meth:`step`. Each is
        scaled exactly as ``grad.mul_(scale)`` would, product rounded to its dtype, so the step matches clip-then-step
        bit for bit and bf16 rounding absorbs the coefficient's last-bit run-to-run noise as the in-place clip does."""
        self._discard_if = discard_if
        self._gradient_pairs = gradient_pairs
        self._grad_scale = scale.detach().to(dtype=torch.float32).reshape(())

    def zero_grad(self, set_to_none: bool = True) -> None:
        self._discard_prefetch()
        # A scale deferred for gradients that are being discarded must not reach the next step's.
        self._grad_scale = None
        self._discard_if = None
        self._gradient_pairs = ()
        super().zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        grad_scale, self._grad_scale = self._grad_scale, None
        discard_if, self._discard_if = self._discard_if, None
        discard_private = grad_scale is not None and closure is None and discard_if is not None and discard_if()
        pairs, self._gradient_pairs = self._gradient_pairs, ()
        paired = {p for a, b in pairs if _private_pair(a, b) for p in (a, b)} if discard_private and pairs else ()
        skipped_stores = 0
        skip = self._take_step_skip(self.param_groups)
        pool = self._host.pool if self._host is not None else None
        ready = self._host.prepare_updates(skip) if pool is not None else None
        # A full launch goes out at once, so the GPU starts on it while the host builds the rest.
        pending: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        fused_params = []
        staged = []
        for group in self.param_groups:
            # They carry the group's hyperparameters, so they live per group (and dtype).
            flagged_operands: dict[torch.dtype, tuple[Tensor, ...]] = {}
            for p, name in zip(group["params"], group["param_names"], strict=True):
                # A param with no grad counts too, so replicas whose grad presence differs agree on its seed's step.
                state = self._states[p]
                private = discard_private and p.grad is not None and (p in paired or _private_gradient(p))
                factored = type(p.grad) is FactoredGradient
                if factored and not private:
                    p.grad = p.grad.materialize()
                    # The early event predates this product. Staging streams must
                    # wait for the training stream again before they read it.
                    ready = None
                promoted = self._host is not None and p in self._host.promoted
                on_host = self._host is not None and p in self._host.parameters and not promoted
                compact = promoted or (self._host is not None and p in self._host.compact)
                use_packed = private and skip is not None and self._can_pack(p)
                if not state:
                    state["step"] = 0
                    if use_packed and (on_host or compact):
                        state["transport"] = self._host.transport(p)
                    elif use_packed:
                        state["packed"] = packed_moments.allocate(p)
                    else:
                        allocate = HostMoments.allocate if on_host or compact else torch.zeros_like
                        state["exp_avg"] = allocate(p)
                        state["exp_avg_sq"] = allocate(p)
                elif not use_packed and p.grad is not None:
                    if "transport" in state:
                        self._discard_prefetch()
                    self._materialize(p, state)
                state["step"] += 1
                if p.grad is None:
                    continue

                if p.dtype == torch.bfloat16 and self._use_triton and p.is_cuda:
                    fused_params.append(p)
                    write_grad = self._write_scaled_grad
                    if private:
                        write_grad = False
                        skipped_stores += 1
                    if on_host or (compact and "transport" not in state):
                        staged.append((p, name, state, group, write_grad))
                        continue
                    update = _fused_update(p, name, state, group)
                    if not update.tensors[0].numel():
                        continue
                    if factored:
                        # Release the transient product on this stream before reconstructing the next.
                        _fused_adam_bf16_step([update], grad_scale, skip, write_grad, pool=pool)
                        del update
                        continue
                    launch = pending[update.group_key, write_grad]
                    launch.append(update)
                    if len(launch) == _tensors_per_launch(update.tensors[0].device):
                        _fused_adam_bf16_step(launch, grad_scale, skip, write_grad, pool=pool)
                        launch.clear()
                    continue
                beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, state["step"])
                if p.dtype == torch.bfloat16:
                    _eager_adam_bf16_step(
                        p,
                        p.grad,
                        state["exp_avg"],
                        state["exp_avg_sq"],
                        step_size,
                        bc2_sqrt,
                        eps,
                        wd_factor,
                        beta1,
                        beta2,
                        sr_seed_pair(_SR_KEY, state["step"], sr_param_index(name)),
                        grad_scale,
                        skip,
                    )
                    continue

                # _foreach_* cannot mix FSDP2 DTensor params with plain tensors. All four tensors share one sharding,
                # so the pointwise update on local shards writes through.
                p_data = to_local(p).detach()
                exp_avg = to_local(state["exp_avg"])
                exp_avg_sq = to_local(state["exp_avg_sq"])
                grad_fp32 = _scaled_grad(to_local(p.grad), grad_scale).float()
                ea_decay, easq_decay, p_decay, denom_eps = beta1, beta2, wd_factor, eps
                if skip is not None:
                    if p_data.dtype not in flagged_operands:
                        flagged_operands[p_data.dtype] = _flagged_fp32_operands(
                            skip, p_data.dtype, beta1, beta2, wd_factor, eps
                        )
                    skipped_grad, ea_decay, easq_decay, p_decay, denom_eps = flagged_operands[p_data.dtype]
                    # A select, as a non-finite gradient survives multiplication by zero.
                    grad_fp32 = torch.where(skip, skipped_grad, grad_fp32)
                exp_avg.mul_(ea_decay).add_(grad_fp32, alpha=1.0 - beta1)
                exp_avg_sq.mul_(easq_decay).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
                if group["weight_decay"] != 0.0:
                    p_data.mul_(p_decay)
                denom = (exp_avg_sq.sqrt() / bc2_sqrt).add_(denom_eps)
                p_data.addcdiv_(exp_avg, denom, value=-step_size)

        for (_, write_grad), launch in pending.items():
            if launch:
                _fused_adam_bf16_step(launch, grad_scale, skip, write_grad, pool=pool)
        if staged:
            self._step_host_moments(staged, grad_scale, skip, ready)
        else:
            self._discard_prefetch()
        if skipped_stores and not self._reported_discard:
            logger.info("Omitted clipped-gradient stores for %d of %d tensors", skipped_stores, len(fused_params))
            packed_count = sum("packed" in self._states[p] for p in fused_params)
            logger.info("Lossless paired BF16 moments enabled for %d tensors", packed_count)
            self._reported_discard = True
        if fused_params:
            torch.autograd.graph.increment_version(fused_params)
            if grad_scale is not None and self._write_scaled_grad:
                torch.autograd.graph.increment_version([p.grad for p in fused_params])
        return loss

    def _step_host_moments(self, staged, grad_scale, skip, ready=None):
        # Each stream reuses its staging pair only after the previous writeback.
        try:
            self._host.begin_updates(len(staged), self.param_groups, ready)
            for i, (p, name, state, group, write_grad) in enumerate(staged):
                stream, local = self._host.take(i, p)
                with torch.cuda.stream(stream):
                    if local is None:
                        local = self._host.read(p, state)
                    local["step"] = state["step"]
                    update = _fused_update(p, name, local, group)
                    transport = state.get("transport")
                    if transport is not None:
                        _fused_adam_bf16_step(
                            [update], grad_scale, skip, write_grad, transport.exceptions, transport.pool
                        )
                        transport.payload.copy_(local["packed"].view(torch.uint8), non_blocking=True)
                    else:
                        _fused_adam_bf16_step([update], grad_scale, skip, write_grad)
                        for key in ("exp_avg", "exp_avg_sq"):
                            state[key].copy_(local[key], non_blocking=True)
                    del update, local
        finally:
            # Checkpoints and callbacks can read the host state immediately after step.
            self._host.finish()


def adamw_bf16_optimizer_from_args(model: torch.nn.Module, args: Any, decay_parameters: Sequence[str]):
    # Two groups even when one is empty, as the count defines the index space of a saved state dict.
    grouped = decay_groups(model.named_parameters(), decay_parameters, args.weight_decay, keep_empty=True)
    optimizer = AdamWBF16(
        grouped,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_epsilon,
        weight_decay=args.weight_decay,
    )
    if is_global_main_process():
        bf16_params = [p for g in grouped for p in g["params"] if p.dtype == torch.bfloat16]
        bf16_count = sum(p.numel() for p in bf16_params)
        fp32_count = sum(p.numel() for g in grouped for p in g["params"] if p.dtype == torch.float32)
        launch_device = next((p.device for p in bf16_params if p.is_cuda), None)
        bf16_step = (
            "eager step"
            if launch_device is None
            else f"fused Triton step, up to {_tensors_per_launch(launch_device)} per launch"
        )
        logger.info(
            f"✓ AdamWBF16 optimizer: {bf16_count / 1e6:.1f}M bf16 params (SR, {bf16_step}), "
            f"{fp32_count / 1e6:.1f}M fp32 params (standard)"
        )
    return optimizer
