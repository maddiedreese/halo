"""Fused rotary and RMSNorm backward for Qwen3's BF16 query/key heads.

The forward uses Liger or the prepared Qwen3 head kernel on long inputs.
The backward follows Liger Kernel 0.8.4's llama casting convention and
reduces per-block weight gradients in float32.
"""

import functools
import logging
import os

import torch
import triton
import triton.language as tl
from torch.nn.modules import module as nn_module
from triton.language.extra.cuda.libdevice import rsqrt

from halo.models import qwen3_heads
from halo.models.gradient_checkpointing import patch_layer_forward

logger = logging.getLogger(__name__)


@triton.jit
def _head_backward(X, W, C, S, Y, eps, DY, DW, pid, n, H: tl.constexpr, B: tl.constexpr):
    rows = pid * B + tl.arange(0, B)
    valid = rows < n * H
    col = tl.arange(0, 128)
    idx = rows[:, None] * 128 + col[None, :]
    cs = (rows // H)[:, None] * 128 + tl.arange(0, 64)[None, :]
    x = tl.load(X + idx, valid[:, None], 0).to(tl.float32)
    w = tl.load(W + col)
    c = tl.load(C + cs, valid[:, None], 0)
    s = tl.load(S + cs, valid[:, None], 0)
    inv = rsqrt(tl.sum(x * x, axis=1) * 0.0078125 + eps)
    dy = tl.load(DY + idx, valid[:, None], 0)
    a, b = tl.split(tl.permute(tl.reshape(dy, (B, 2, 64)), (0, 2, 1)))
    left, right = a * c + b * s, b * c - a * s
    g = tl.reshape(tl.permute(tl.join(left, right), (0, 2, 1)), (B, 128)).to(tl.bfloat16)
    m = (g * w[None, :]).to(tl.float32)
    dot = tl.sum(m * x, axis=1)
    dx = inv[:, None] * m + inv[:, None] * ((-0.0078125 * inv * inv * dot)[:, None] * x)
    tl.store(Y + idx, dx, valid[:, None])
    partial_w = (g * (x * inv[:, None]).to(tl.bfloat16)).to(tl.float32)
    tl.store(DW + pid * 128 + col, tl.sum(partial_w, axis=0))


@triton.jit(do_not_specialize=["n"])
def _pair(Q, K, WQ, WK, C, S, YQ, YK, eps, DQ, DK, DWQ, DWK, n, HQ: tl.constexpr, HK: tl.constexpr, B: tl.constexpr):
    pid = tl.program_id(0)
    nq = tl.cdiv(n * HQ, B)
    if pid < nq:
        _head_backward(Q, WQ, C, S, YQ, eps, DQ, DWQ, pid, n, HQ, B)
    else:
        _head_backward(K, WK, C, S, YK, eps, DK, DWK, pid - nq, n, HK, B)


class Qwen3QK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, wq, wk, c, s, eps, rotated_q, rotated_k):
        # Keep the exact model forward (including the public dispatcher's grad mode).
        # Recompute row statistics during backward, without retaining the normalizers' graphs.
        ctx.save_for_backward(q, k, wq, wk, c, s)
        ctx.eps = eps
        return rotated_q, rotated_k

    @staticmethod
    def backward(ctx, gq, gk):
        q, k, wq, wk, c, s = ctx.saved_tensors
        n, hq, hk = q.size(1), q.size(2), k.size(2)
        dq, dk = torch.empty_like(q), torch.empty_like(k)
        block = 16
        nq, nk = triton.cdiv(n * hq, block), triton.cdiv(n * hk, block)
        tmp = torch.empty((nq + nk, 128), device=q.device, dtype=torch.float32)
        a, b = tmp[:nq], tmp[nq:]
        with torch.cuda.device(q.device):
            _pair[(nq + nk,)](
                q,
                k,
                wq,
                wk,
                c,
                s,
                dq,
                dk,
                ctx.eps,
                gq.transpose(1, 2).contiguous(),
                gk.transpose(1, 2).contiguous(),
                a,
                b,
                n,
                hq,
                hk,
                block,
                num_warps=4,
            )
        return dq, dk, a.sum(0).to(wq.dtype), b.sum(0).to(wk.dtype), None, None, None, None, None


def supports_qk_shape(tokens, query_heads, key_heads):
    # Long rows agree with the pinned Triton backend. Other rotary kernels
    # can switch implementations at 4096 and need their own backward.
    if query_heads != 32 or key_heads != 8 or not 0 < tokens <= 6144:
        return False
    return tokens < 4096 or os.environ.get("LIGER_KERNEL_IMPL_ROPE") == "nvidia-triton"


def eligible_qk(module, x, embeddings, mask, cache, kw):
    """Only intercept single-device dense BF16 training with matching Liger kernels."""
    if (
        not module.training
        or not torch.is_grad_enabled()
        or not x.is_cuda
        or torch.compiler.is_compiling()
        or torch.are_deterministic_algorithms_enabled()
        or x.dtype != torch.bfloat16
        or x.ndim != 3
        or x.size(0) != 1
        or not supports_qk_shape(x.size(1), module.config.num_attention_heads, module.config.num_key_value_heads)
        or module.head_dim != 128
        or module.config._attn_implementation != "flash_attention_4"
        or mask is not None
        or cache is not None
        or "past_key_values" in kw
        or kw.get("deterministic")
        or kw.get("use_cache")
        or module.attention_dropout
        or module.sliding_window is not None
        or not isinstance(embeddings, tuple)
        or len(embeddings) != 2
        or any(not projection.weight.requires_grad for projection in (module.q_proj, module.k_proj))
        or (torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1)
    ):
        return False
    for t in embeddings:
        if t.shape != (1, x.size(1), 128) or t.requires_grad or t.device != x.device or t.dtype != x.dtype:
            return False
    for norm in (module.q_norm, module.k_norm):
        if (
            getattr(norm, "casting_mode", None) != "llama"
            or norm.offset != 0.0
            or norm.variance_epsilon != module.config.rms_norm_eps
            or norm.row_mode is not None
            or norm.weight.device != x.device
            or norm.weight.dtype != x.dtype
            or not norm.weight.is_contiguous()
            or norm.weight.shape != (128,)
            or not norm.weight.requires_grad
            or norm._forward_hooks
            or norm._forward_pre_hooks
            or norm._backward_hooks
            or norm._backward_pre_hooks
            or not getattr(norm.forward, "__module__", "").startswith("liger_kernel.")
        ):
            return False
    return True


def _prepared(module, q, k, c, s):
    """Keep the ordinary module calls when hooks, a new projection or another device need them."""
    rows = q.size(1)
    return (
        rows >= 1024
        and getattr(module, "_halo_heads_device", None) == q.device
        and q.shape == (1, rows, 32, 128)
        and k.shape == (1, rows, 8, 128)
        and q.dtype == k.dtype == torch.bfloat16
        and q.device == k.device == c.device
        and q.device.index == torch.cuda.current_device()
        and not torch.is_autocast_enabled("cuda")
        and not torch.cuda.is_current_stream_capturing()
        and not nn_module._global_forward_hooks
        and not nn_module._global_forward_pre_hooks
        and not nn_module._global_backward_hooks
        and not nn_module._global_backward_pre_hooks
        and all(t.data_ptr() % 16 == 0 for t in (q, k, module.q_norm.weight, module.k_norm.weight))
        and qwen3_heads.supports(rows, c, s)
    )


def install_qwen3_qk(modeling):
    """Install once. All unsupported inputs retain Transformers' forward method."""
    owner = modeling.Qwen3Attention
    original = owner.forward
    if getattr(original, "_halo_qwen3_qk", False):
        return

    @functools.wraps(original)
    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        if not eligible_qk(
            self, hidden_states, position_embeddings, attention_mask, cache, kwargs
        ) or not modeling.apply_rotary_pos_emb.__module__.startswith("liger_kernel."):
            if cache is None:
                return original(self, hidden_states, position_embeddings, attention_mask, **kwargs)
            return original(self, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)
        shape = (1, hidden_states.size(1), -1, 128)
        q = self.q_proj(hidden_states).view(shape).contiguous()
        k = self.k_proj(hidden_states).view(shape).contiguous()
        v = self.v_proj(hidden_states).view(shape).transpose(1, 2)
        c, s = position_embeddings
        prepared = _prepared(self, q, k, c, s)
        if prepared:
            rotated_q, rotated_k = qwen3_heads.forward(
                q, k, self.q_norm.weight, self.k_norm.weight, c, s, self.config.rms_norm_eps
            )
        else:
            rotated_q, rotated_k = modeling.apply_rotary_pos_emb(
                self.q_norm(q).transpose(1, 2), self.k_norm(k).transpose(1, 2), c, s
            )
        if q.dtype == k.dtype == hidden_states.dtype and q.device == k.device == hidden_states.device:
            if not getattr(self, "_halo_qk_seen", False):
                if self.layer_idx == 0:
                    logger.info("Using fused Qwen3 rotary and RMSNorm backward")
                    logger.info(
                        "Qwen3 head normalization and rotation in attention layers use %s",
                        "the fused kernel" if prepared else "Liger",
                    )
                self._halo_qk_seen = True
            q, k = Qwen3QK.apply(
                q,
                k,
                self.q_norm.weight,
                self.k_norm.weight,
                c.contiguous(),
                s.contiguous(),
                self.config.rms_norm_eps,
                rotated_q.detach(),
                rotated_k.detach(),
            )
        else:
            q, k = rotated_q, rotated_k
        del rotated_q, rotated_k
        fn = modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, modeling.eager_attention_forward
        )
        out, weights = fn(
            self,
            q,
            k,
            v,
            attention_mask,
            dropout=self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )
        return self.o_proj(out.reshape(*hidden_states.shape[:2], -1).contiguous()), weights

    forward._halo_qwen3_qk = True
    patch_layer_forward(owner, forward)
