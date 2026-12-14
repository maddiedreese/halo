"""Dispatch a fully retained Qwen3 training stack as a unit on one GPU.

Transformers still prepares embeddings, positions, masks and the return value.
"""

# Adapted the layer order and call contract of Transformers 5.26.0 modeling_qwen3.py
# for direct training dispatch with fused residuals. Licensed under Apache-2.0.
# Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.

import logging
from functools import partial, wraps

import torch
from torch.nn.functional import linear
from torch.nn.modules import module as nn_module
from transformers.models.qwen3 import modeling_qwen3 as qwen

from halo.models import mlp_backward, qwen3_heads
from halo.models.attention import qwen3_qk
from halo.models.qwen3_residual import fused, warmup

logger = logging.getLogger(__name__)

_ALLOWED = frozenset(
    {
        "input_ids",
        "attention_mask",
        "position_ids",
        "cache",
        "inputs_embeds",
        "use_cache",
        "cu_seq_lens_q",
        "cu_seq_lens_k",
        "max_length_q",
        "max_length_k",
    }
)


def _supported(config):
    return (
        config._attn_implementation == "flash_attention_4"
        and config.hidden_size == 2560
        and config.intermediate_size == 9728
        and config.num_attention_heads == 32
        and config.num_key_value_heads == 8
        and set(config.layer_types) == {"full_attention"}
        and getattr(config, "is_causal", True) is not False
        and not config.output_attentions
        and (config.output_hidden_states is None or config.output_hidden_states is False)
        and getattr(qwen.apply_rotary_pos_emb, "__module__", "").startswith("liger_kernel.")
    )


def _block(layer, following):
    att, mlp = layer.self_attn, layer.mlp
    projections = (att.q_proj, att.k_proj, att.v_proj, att.o_proj)
    if (
        type(layer) is not qwen.Qwen3DecoderLayer
        or type(att) is not qwen.Qwen3Attention
        or "forward" in vars(layer)
        or "forward" in vars(att)
        or not getattr(att.forward, "_halo_qwen3_qk", False)
        or any(type(p) is not torch.nn.Linear or "forward" in vars(p) for p in projections)
        or not isinstance(mlp.forward, partial)
        or mlp.forward.func is not mlp_backward.mlp_forward
    ):
        return None
    opts = mlp.forward.keywords
    if (mlp.gate_proj, mlp.up_proj, mlp.down_proj) != opts["projections"]:
        return None
    for p, fn, i in zip(opts["projections"], opts["forwards"], opts["indices"], strict=True):
        if p.forward is not fn or p.weight is not opts["plan"].weights[i]:
            return None
    # Bind the parameter objects, never snapshots of their values. Adam updates them in place.
    return (
        att,
        *(p.weight for p in projections),
        att.q_norm.forward,
        att.k_norm.forward,
        att.q_norm.weight,
        att.k_norm.weight,
        layer.post_attention_layernorm,
        following,
        *(p.weight for p in opts["projections"]),
        opts["side"],
        opts["plan"],
        opts["indices"],
        opts["short_limit"],
    )


class _Decoder:
    """Plain Python receiver for the pinned Qwen3Model.forward call.

    Its single callable represents the whole decoder, including the final norm.
    The real module tree stays intact even during forward and after exceptions.
    """

    has_sliding_layers = False
    training = True

    def __init__(self, model, layers, blocks, short_limit):
        self.model = model
        self.original = model.forward
        self.bridge = wraps(self.original)(partial(self._forward))
        self.config = model.config
        self.embed_tokens = model.embed_tokens
        self.rotary_emb = model.rotary_emb
        self.layers = (self._stack,)
        self.real_layers = layers
        self.blocks = blocks
        self.short_limit = short_limit
        self.device = model.norm.weight.device
        self.root = model._modules.copy()
        self.first = layers[0].input_layernorm.forward
        self.reported = False
        self.heads_reported = False
        self.qk_ready = False
        norms = [model.norm]
        for layer in layers:
            att = layer.self_attn
            norms.extend((att.q_norm, att.k_norm, layer.input_layernorm, layer.post_attention_layernorm))
        self.norms = tuple(norms)
        modules = (*model.layers.modules(), model.norm)
        self.forwards = {type(m): type(m).forward for m in modules}
        self.modules = [(m, m._modules.copy(), vars(m).get("forward")) for m in modules]
        self.weights = [
            (m, w, w.shape, w.data_ptr()) for m in modules if (w := m._parameters.get("weight")) is not None
        ]

    @property
    def gradient_checkpointing(self):
        return self.model.gradient_checkpointing

    @staticmethod
    def norm(x):
        return x

    def close(self):
        if self.qk_ready:
            for att, *_ in self.blocks:
                if getattr(att, "_halo_heads_device", None) == self.device:
                    del att._halo_heads_device
        if vars(self.model).get("forward") is self.bridge:
            del self.model.forward

    def _eligible(self, kw):
        ids = kw.get("input_ids")
        if (
            not self.model.training
            or not torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or torch.are_deterministic_algorithms_enabled()
            or torch.is_autocast_enabled("cuda")
            or not kw.keys() <= _ALLOWED
            or kw.get("cache") is not None
            or kw.get("use_cache")
            or kw.get("inputs_embeds") is not None
            or type(ids) is not torch.Tensor
            or ids.ndim != 2
            or ids.size(0) != 1
            or ids.device != self.device
            # Long rows already keep the GPU busy. Stay on the ordinary layer path there.
            or ids.size(1) > self.short_limit
            or not qwen3_qk.supports_qk_shape(ids.size(1), 32, 8)
            or (kw.get("use_cache") is None and self.config.use_cache and not self.gradient_checkpointing)
            or self.device.index != torch.cuda.current_device()
            or torch.cuda.is_current_stream_capturing()
            or nn_module._global_forward_hooks
            or nn_module._global_forward_pre_hooks
            or nn_module._global_backward_hooks
            or nn_module._global_backward_pre_hooks
            or self.model.config is not self.config
            or self.model.has_sliding_layers
            or not _supported(self.config)
            or len(self.real_layers) != self.config.num_hidden_layers
            or self.model._modules != self.root
            or any(layer.gradient_checkpointing for layer in self.real_layers)
            or any(cls.forward is not fn for cls, fn in self.forwards.items())
        ):
            return False
        # The trainer may checkpoint just the MLP. A new forward, hook, or replacement
        # anywhere inside a block must also see its normal nn.Module call.
        for module, children, forward in self.modules:
            if (
                not module.training
                or module._modules != children
                or vars(module).get("forward") is not forward
                or module._forward_hooks
                or module._forward_pre_hooks
                or module._backward_hooks
                or module._backward_pre_hooks
            ):
                return False
        for module, w, shape, ptr in self.weights:
            if (
                module._parameters.get("weight") is not w
                or module._parameters.get("bias") is not None
                or w.grad is not None
                or not w.requires_grad
                or w.dtype != torch.bfloat16
                or w.device != self.device
                or w.shape != shape
                or w.data_ptr() != ptr
                or not w.is_contiguous()
                or w._backward_hooks
                or w._post_accumulate_grad_hooks
            ):
                return False
        eps = self.config.rms_norm_eps
        for norm in self.norms:
            if (
                norm.casting_mode != "llama"
                or norm.offset != 0
                or norm.row_mode is not None
                or norm.variance_epsilon != eps
            ):
                return False
        for block in self.blocks:
            att = block[0]
            if (
                att.config is not self.config
                or att.head_dim != 128
                or not att.is_causal
                or att.attention_dropout
                or att.sliding_window is not None
            ):
                return False
        return True

    def _forward(self, *args, **kwargs):
        if args or not self._eligible(kwargs):
            return self.original(*args, **kwargs)
        return qwen.Qwen3Model.forward(self, **kwargs)

    def _stack(self, hidden_states, attention_mask, position_embeddings, cache=None, **kwargs):
        if (
            not hidden_states.is_contiguous()
            or hidden_states.data_ptr() % 16
            or hidden_states.device != self.device
            or hidden_states.shape[-1] != 2560
            or not qwen3_qk.eligible_qk(
                self.blocks[0][0], hidden_states, position_embeddings, attention_mask, cache, kwargs
            )
        ):
            # A real mask or unsupported rotary layout is only known after preparation.
            # Use the ordinary layers here to avoid calling the tied embedding twice.
            for layer in self.real_layers:
                hidden_states = layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_embeddings=position_embeddings,
                    cache=cache,
                    **kwargs,
                )
            return self.model.norm(hidden_states)

        attention = qwen.ALL_ATTENTION_FUNCTIONS.get_interface("flash_attention_4", qwen.eager_attention_forward)
        rotate = qwen.apply_rotary_pos_emb
        norm_qk, feed = qwen3_qk.Qwen3QK.apply, mlp_backward.FeedForward.apply
        rows = hidden_states.size(1)
        shape = (1, rows, -1, 128)
        eps = self.config.rms_norm_eps
        c, s = position_embeddings
        cos, sin = c.contiguous(), s.contiguous()
        fuse_heads = self.qk_ready and qwen3_heads.supports(rows, cos, sin)
        if fuse_heads and not self.heads_reported:
            logger.info("Using fused Qwen3 head normalization and rotation")
            self.heads_reported = True
        residual = hidden_states
        x = self.first(residual)
        for (
            att,
            qw,
            kw,
            vw,
            ow,
            q_norm,
            k_norm,
            qnw,
            knw,
            post,
            following,
            gate,
            up,
            down,
            side,
            plan,
            indices,
            short_limit,
        ) in self.blocks:
            q = linear(x, qw).view(shape).contiguous()
            k = linear(x, kw).view(shape).contiguous()
            v = linear(x, vw).view(shape).transpose(1, 2)
            if fuse_heads:
                rq, rk = qwen3_heads.forward(q, k, qnw, knw, cos, sin, eps)
            else:
                rq, rk = rotate(q_norm(q).transpose(1, 2), k_norm(k).transpose(1, 2), c, s)
            q, k = norm_qk(q, k, qnw, knw, cos, sin, eps, rq.detach(), rk.detach())
            del rq, rk
            out, _ = attention(att, q, k, v, None, dropout=0.0, scaling=att.scaling, sliding_window=None, **kwargs)
            branch = linear(out.reshape(1, rows, -1).contiguous(), ow)
            residual, x = fused(post, branch, residual)
            branch = feed(x, gate, up, down, side, plan if rows <= short_limit else None, indices)
            residual, x = fused(following, branch, residual)
        if not self.reported:
            logger.info("Using direct Qwen3 decoder dispatch with fused residual RMSNorm")
            self.reported = True
        return x


def install_qwen3_decoder(model, short_limit):
    """Install after MLP setup on a single training instance. Return a removable handle or None."""
    if type(model) is not qwen.Qwen3ForCausalLM or type(model.model) is not qwen.Qwen3Model:
        return None
    backbone = model.model
    if "forward" in vars(backbone) or backbone.has_sliding_layers or not _supported(backbone.config):
        return None
    layers = tuple(backbone.layers)
    if not layers or len(layers) != backbone.config.num_hidden_layers:
        return None
    following = [layer.input_layernorm for layer in layers[1:]] + [backbone.norm]
    blocks = tuple(_block(layer, norm) for layer, norm in zip(layers, following, strict=True))
    if any(block is None for block in blocks):
        return None
    decoder = _Decoder(backbone, layers, blocks, short_limit)
    hidden_norms = [n for layer in layers for n in (layer.input_layernorm, layer.post_attention_layernorm)]
    if (
        not backbone.norm.weight.is_cuda
        or decoder.device.index != torch.cuda.current_device()
        or any(not getattr(n.forward, "__module__", "").startswith("liger_kernel.") for n in decoder.norms)
        or any(n.weight.shape != (2560,) for n in [backbone.norm, *hidden_norms])
        or any(w.dtype != torch.bfloat16 or w.device != decoder.device or ptr % 32 for _, w, _, ptr in decoder.weights)
    ):
        return None
    warmup(backbone.norm.weight, backbone.norm.variance_epsilon)
    decoder.qk_ready = qwen3_heads.warmup(blocks, backbone.config.rms_norm_eps)
    if decoder.qk_ready:
        # The ordinary layer path also runs when long sequences bypass the short decoder.
        for att, *_ in blocks:
            att._halo_heads_device = decoder.device
    else:
        logger.info("Keeping separate Qwen3 head normalization and rotation for this layout or backend")
    backbone.forward = decoder.bridge
    return decoder
