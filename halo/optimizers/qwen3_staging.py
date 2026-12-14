"""Select Qwen3 MLP moments for pinned storage and start their reads during backward."""

import logging
import weakref

import torch

from halo.optimizers.packed_moments import ExceptionPool, payload_bytes

logger = logging.getLogger(__name__)


def _host_projections(parameters, projections, free_bytes):
    """Keep complete MLP layers resident when the memory left after model load permits it."""
    # Reserve all gradients, both moments of the other weights, two staging
    # pairs and scratch for activations and allocator fragmentation. Ignore
    # cached blocks. Leave at least one layer staged when explicitly requested.
    weights = sum(p.numel() * p.element_size() for p in parameters)
    pairs = [2 * p.numel() * p.element_size() for p in projections]
    reserve = 3 * weights - sum(pairs) + 2 * max(pairs) + max(2**31, weights // 4)
    remaining = min(2**30, free_bytes - reserve)
    start = 0
    while start + 3 < len(pairs):
        cost = sum(pairs[start : start + 3])
        if cost > remaining:
            break
        remaining -= cost
        start += 3
    return projections[start:]


def _resident_projections(parameters, projections, free_bytes):
    """Return the staged and resident tensors after budgeting for all gradients and three in-flight pairs."""
    eligible = {p for p in parameters if p.numel() >= 2**20 and p.numel() % 4096 == 0 and p.data_ptr() % 16 == 0}
    if not eligible.issuperset(projections):
        return _host_projections(parameters, projections, free_bytes), ()
    # Every dense payload contains three bytes per element and a four-byte header for each tile of 128.
    sizes = {p: payload_bytes(p.numel()) for p in eligible}
    workspace = 2**31 + ExceptionPool.bytes_needed(sum(p.numel() for p in eligible))
    need = sum(p.numel() * p.element_size() for p in parameters)
    need += sum(sizes.get(p, 4 * p.numel()) for p in parameters)
    need += workspace + 3 * max(sizes[p] for p in projections)
    start = len(projections)
    while start and (start == len(projections) or need > free_bytes):
        start -= 3
        need -= sum(sizes[p] for p in projections[start : start + 3])
    staged = projections[start:]
    return staged, eligible.difference(staged)


def _prefetch_on_backward(backbone, optimizer, plan=None):
    owner = weakref.ref(optimizer)

    def start(grad):
        if (opt := owner()) is not None:
            if plan is not None:
                plan.prepare_factors(grad, opt)
            opt.prefetch_host_moments()

    def attach(module, inputs, output):
        if module.training and torch.is_grad_enabled() and output[0].requires_grad:
            output[0].register_hook(start)

    backbone.register_forward_hook(attach)


def stage_moments(trainer, optimizer, parameters):
    """Configure the optional staging path before the gradient plan allocates its workspace."""
    projections = tuple(
        projection.weight
        for layer in trainer.model.model.layers
        for projection in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)
    )
    if not projections or len(set(projections)) != len(projections):
        logger.warning("HALO_QWEN3_HOST_MOMENTS requires distinct MLP projections")
        return False
    device = parameters[0].device
    free_bytes, _ = torch.cuda.mem_get_info(device)
    if torch.cuda.get_device_name(device) == "NVIDIA RTX PRO 6000 Blackwell Server Edition":
        available = free_bytes + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        staged, compact = _resident_projections(parameters, projections, available)
    else:
        staged, compact = _host_projections(parameters, projections, free_bytes), ()
    logger.info(
        "Keeping BF16 Adam moments on device for %d of %d MLP projections",
        len(projections) - len(staged),
        len(projections),
    )
    optimizer.enable_host_moments(staged, compact=compact)
    trainer._staged_qwen3_moments = True
    return True


def attach_prefetch(trainer, optimizer, plan):
    active = plan if optimizer._host.pool is not None else None
    _prefetch_on_backward(trainer.model.model, optimizer, active)
    if active is not None:
        owner = weakref.ref(optimizer)
        trainer._qwen3_storage_budget = lambda tokens: active.storage_budget(tokens, owner())
