"""Run dense Qwen3 MLPs on the attended tokens of one offline GRPO micro-batch."""

import logging
from contextlib import ExitStack, contextmanager
from functools import cache, partial

import torch
from torch.utils.checkpoint import checkpoint

logger = logging.getLogger(__name__)
_ACTIVATION_CAP = 24 * 1024**3
_STAGED_CACHE_LIMIT = 1024**3
_STAGED_WORKSPACE = 768 * 1024**2


@cache
def _report_retention():
    logger.info("Retained packed Qwen3 activations using cached CUDA memory")


@cache
def _report_suffix():
    logger.info("Retained complete output-side Qwen3 layers with staged Adam moments")


def _staged_suffix(model, free_bytes, layer_bytes, storage=None, head_bytes=0):
    """Bound short-row activations by the gradients that replace them during backward."""
    weight = model.model.embed_tokens.weight
    projection = model.config.hidden_size * model.config.intermediate_size * weight.element_size()
    if layer_bytes <= 0:
        return 0
    cached = torch.cuda.memory_reserved(weight.device) - torch.cuda.memory_allocated(weight.device)
    # Require room in the existing pool for gradients and two pairs of staged moments.
    required = 4 * projection
    for parameter in model.parameters():
        if parameter.grad is not None or parameter.dtype != torch.bfloat16 or parameter.device != weight.device:
            return 0
        required += parameter.numel() * parameter.element_size()
    if storage is not None:
        # Forward has to fit *before* any old payloads can leave. At the
        # backward peak we can also count the bytes returned to pinned RAM.
        available = cached + free_bytes - _STAGED_WORKSPACE
        gradients = required - storage.saved_bytes
        if gradients <= 0 or available - storage.payload_delta < gradients:
            return 0
        forward = available - max(0, storage.payload_delta) - max(2 * _STAGED_WORKSPACE, head_bytes)
        credit = min(gradients - _STAGED_WORKSPACE, forward, 3 * 1024**3)
        return min(len(model.model.layers), max(0, credit) // layer_bytes)
    if free_bytes < _STAGED_WORKSPACE or layer_bytes > 3 * projection or cached < required:
        return 0
    credit = min(_STAGED_CACHE_LIMIT, cached // 8)
    return min(len(model.model.layers), (free_bytes // 2 + credit) // layer_bytes)


def _cache_fits(device, free_bytes, attention_bytes, mlp_bytes):
    # The CUDA driver excludes blocks PyTorch already owns. Count unallocated cache only
    # when the entire estimate would still leave 8 GiB of driver headroom without reuse.
    total = attention_bytes + mlp_bytes
    if (
        free_bytes <= _ACTIVATION_CAP
        or total + 8 * 1024**3 > free_bytes
        or max(attention_bytes, mlp_bytes) > _ACTIVATION_CAP
    ):
        return False
    cached = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
    available = free_bytes + cached
    return attention_bytes <= available // 3 and total <= available // 2


def _suspend_layer_checkpoint(layer, restore):
    """Suspend only the standard non-reentrant checkpoint and return it for submodule reuse."""
    inner = getattr(layer, "_gradient_checkpointing_func", None)
    if not layer.gradient_checkpointing or not isinstance(inner, partial):
        return None
    if inner.func is not checkpoint or inner.keywords != {"use_reentrant": False}:
        return None
    layer.gradient_checkpointing = False
    restore.callback(setattr, layer, "gradient_checkpointing", True)
    return inner


def _checkpoint_module(module, inner, restore):
    """Checkpoint this instance for one step, preserving any instrumented forward on exit."""
    original = module.forward
    if "forward" in vars(module):
        restore.callback(setattr, module, "forward", original)
    else:
        restore.callback(delattr, module, "forward")
    module.forward = partial(inner, original)


@contextmanager
def _checkpoint_attention(model, tokens):
    """Keep MLP activations for short single rows and still checkpoint every attention block."""
    config = model.config
    layers = model.model.layers
    weight = model.model.embed_tokens.weight
    # Allow for both SwiGLU inputs, its product and the hidden states around both residuals.
    bytes_needed = (
        tokens * len(layers) * weight.element_size() * (4 * config.intermediate_size + 8 * config.hidden_size)
    )
    cap = 4 * 1024**3
    if weight.is_cuda:
        cap = min(cap, torch.cuda.mem_get_info(weight.device)[0] // 8)
    with ExitStack() as restore:
        if bytes_needed <= cap:
            for layer in layers:
                inner = _suspend_layer_checkpoint(layer, restore)
                if inner is not None:
                    _checkpoint_module(layer.self_attn, inner, restore)
        yield


@contextmanager
def retain_packed_attention(model, tokens, *, include_cache=True, staged=False, storage=None, completion=0):
    """Keep attention and feed-forward activations within the available memory budget."""
    layers = model.model.layers
    weight = model.model.embed_tokens.weight
    config = model.config
    head_dim = layers[0].self_attn.head_dim
    projection_width = (config.num_attention_heads + 2 * config.num_key_value_heads) * head_dim
    # Account for Q/K/V, rotary and normalized projections, plus residual and norm inputs.
    per_layer = tokens * weight.element_size() * (4 * projection_width + 8 * config.hidden_size)
    free_bytes, _ = torch.cuda.mem_get_info(weight.device)
    budget = min(_ACTIVATION_CAP, free_bytes // 3)
    count = min(len(layers), budget // max(per_layer, 1))
    # Reserve the attention allocation first. SwiGLU may save both projections,
    # the activation and the product as well as hidden-width inputs.
    mlp_bytes = tokens * weight.element_size() * (4 * config.intermediate_size + 2 * config.hidden_size)
    mlp_budget = min(_ACTIVATION_CAP, max(0, free_bytes // 2 - count * per_layer))
    keep_mlp = min(count, mlp_budget // max(mlp_bytes, 1))
    start = 0
    original_keep = keep_mlp
    report = _report_retention
    if (
        include_cache
        and keep_mlp < len(layers)
        and _cache_fits(weight.device, free_bytes, len(layers) * per_layer, len(layers) * mlp_bytes)
    ):
        count = keep_mlp = len(layers)
    elif staged and not include_cache and keep_mlp < len(layers):
        layer_bytes = per_layer + mlp_bytes
        head_bytes = 0
        if storage is not None:
            # Reserve the tied gradient and three buffers for completion scores.
            head_bytes = weight.nbytes + 3 * (completion + 1) * weight.size(0) * weight.element_size()
            if storage.fused:
                # Q/K before rotation, QKV and attention output, residuals and
                # normalization inputs, SwiGLU inputs/product, and FA logsumexp.
                width = 3 * projection_width + 6 * config.hidden_size + 3 * config.intermediate_size
                layer_bytes = tokens * (weight.element_size() * width + 4 * config.num_attention_heads)
        suffix = _staged_suffix(model, free_bytes, layer_bytes, storage, head_bytes)
        # Backward releases the output layers first, before most weight gradients exist.
        if suffix >= count and suffix > keep_mlp:
            start = len(layers) - suffix
            count = keep_mlp = suffix
            report = _report_suffix
    with ExitStack() as restore:
        for index, layer in enumerate(layers[start : start + count]):
            inner = _suspend_layer_checkpoint(layer, restore)
            if inner is None:
                continue
            if original_keep <= index < keep_mlp:
                report()
            if index >= keep_mlp:
                _checkpoint_module(layer.mlp, inner, restore)
        yield


@contextmanager
def compact_qwen3_mlps(model, inputs, *, staged=False, storage_budget=None):
    """Keep the gather/scatter active through the backward pass's checkpoint recomputations."""
    prompt_mask = inputs["prompt_attention_mask"]
    if prompt_mask.size(0) == 1:
        completion = inputs["completion_attention_mask"].size(1)
        tokens = prompt_mask.size(1) + completion
        policy = _checkpoint_attention
        if model.model.embed_tokens.weight.is_cuda and model.config._attn_implementation == "flash_attention_4":
            storage = storage_budget(tokens) if staged and storage_budget is not None else None
            policy = partial(
                retain_packed_attention, include_cache=False, staged=staged, storage=storage, completion=completion
            )
        with policy(model, tokens):
            yield
        return

    mask = torch.cat((prompt_mask, inputs["completion_attention_mask"]), dim=1)
    rows = mask.flatten().nonzero().flatten()
    if rows.numel() == mask.numel():
        yield
        return
    rows = rows.to(model.model.embed_tokens.weight.device, non_blocking=True)

    def gather(module, args):
        (hidden,) = args
        return (hidden.flatten(0, 1).index_select(0, rows),)

    def scatter(module, args, values):
        width = values.size(-1)
        padded = values.new_zeros((mask.numel(), width))
        return padded.index_copy_(0, rows, values).view(*mask.shape, width)

    with ExitStack() as hooks:
        for layer in model.model.layers:
            attention = layer.self_attn
            # Restore the padded layout before the native attention and residual paths.
            for module in (layer.mlp, attention.q_proj, attention.k_proj, attention.v_proj, attention.o_proj):
                hooks.callback(module.register_forward_pre_hook(gather).remove)
                hooks.callback(module.register_forward_hook(scatter).remove)
        yield
