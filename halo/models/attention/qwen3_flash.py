"""Reuse Transformers' single-row packing decision across Qwen3 layers."""

import functools

import torch
from transformers import modeling_flash_attention_utils as flash_utils

from halo.models.attention.packed_position_ids import FlashInterfaceViewBase
from halo.models.attention.qwen3_qk import install_qwen3_qk
from halo.models.attention.selection import flash_attention_deterministic


def _dense_positions(positions):
    """Only drop attention's copy of the indices after checking the actual rotary positions."""
    if type(positions) is not torch.Tensor or positions.ndim != 2 or positions.size(0) != 1:
        return False
    if positions.is_inference() or positions.size(1) <= 1:
        return False
    memo = getattr(positions, "_halo_qwen3_dense", None)
    if memo is None or memo[0] != positions._version:
        memo = (positions._version, not flash_utils._is_packed_sequence(positions, 1))
        positions._halo_qwen3_dense = memo
    return memo[1]


def _supported(module, q, k, v, mask, kw):
    return (
        module.training
        and torch.is_grad_enabled()
        and not torch.are_deterministic_algorithms_enabled()
        and not (torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1)
        and module.config._attn_implementation == "flash_attention_4"
        and kw.get("cu_seq_lens_q") is None
        and kw.get("cu_seq_lens_k") is None
        and q.is_cuda
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.size(0) == 1
        and q.size(2) == k.size(2) > 1
        and q.size(-1) == k.size(-1) == v.size(-1)
        and mask is None
        and module.is_causal
        and kw.get("is_causal", True)
        and not kw.get("dropout")
        and kw.get("sliding_window") is None
        and kw.get("softcap") is None
        and kw.get("s_aux") is None
        and kw.get("block_table") is None
        and not kw.get("output_attentions")
        and not kw.get("deterministic")
        and not flash_attention_deterministic()
        and not torch.compiler.is_compiling()
    )


class Qwen3FlashRegistry(FlashInterfaceViewBase):
    def wrap_flash_interface(self, fn):
        @functools.wraps(fn)
        def forward(module, query, key, value, attention_mask, **kwargs):
            # Check packing once per position tensor to avoid synchronizing each layer.
            if _supported(module, query, key, value, attention_mask, kwargs) and _dense_positions(
                kwargs.get("position_ids")
            ):
                from flash_attn.cute import flash_attn_func  # noqa: PLC0415

                result = flash_attn_func(
                    query.transpose(1, 2),
                    key.transpose(1, 2),
                    value.transpose(1, 2),
                    causal=True,
                    softmax_scale=kwargs.get("scaling"),
                )
                return (result[0] if isinstance(result, tuple) else result), None
            return fn(module, query, key, value, attention_mask, **kwargs)

        return forward


def install_qwen3_flash_registry():
    from transformers.models.qwen3 import modeling_qwen3  # noqa: PLC0415

    registry = modeling_qwen3.ALL_ATTENTION_FUNCTIONS
    if not isinstance(registry, Qwen3FlashRegistry):
        modeling_qwen3.ALL_ATTENTION_FUNCTIONS = Qwen3FlashRegistry(registry)

    install_qwen3_qk(modeling_qwen3)
