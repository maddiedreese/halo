"""Accumulate a tied input embedding's sparse contribution into the freshly computed head gradient."""

import logging
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

logger = logging.getLogger(__name__)


def _add_embedding(dense, grad, ids):
    ids = ids.reshape(-1).contiguous()
    ordered = ids.sort().values
    # Repeated IDs map to the first slot in their run. ATen reduces in the original occurrence order
    # and rounds to BF16 before addition. The other slots contain zero.
    compact = torch.searchsorted(ordered, ids)
    values = torch.ops.aten.embedding_dense_backward.default(
        grad.reshape(ids.numel(), dense.size(1)), compact, ids.numel(), -1, False
    )
    return dense.index_add_(0, ordered, values)


class _Contribution:
    dense = None

    def __init__(self, report):
        self.report = report


class _Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, ids, pair):
        ctx.save_for_backward(ids)
        ctx.pair, ctx.rows = pair, weight.size(0)
        ctx.set_materialize_grads(False)
        # This empty output orders the two backwards even if the decoder detaches its input.
        return F.embedding(ids, weight), weight.new_empty(0)

    @staticmethod
    def backward(ctx, grad, dependency):
        (ids,) = ctx.saved_tensors
        dense, ctx.pair.dense = ctx.pair.dense, None
        if dependency is None:
            dense = None
        if grad is not None:
            if dense is None:
                dense = torch.ops.aten.embedding_dense_backward.default(grad, ids, ctx.rows, -1, False)
            else:
                _add_embedding(dense, grad, ids)
                ctx.pair.report()
        return dense, None, None


class _Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, dependency, pair):
        ctx.save_for_backward(hidden, weight)
        ctx.pair = pair
        return F.linear(hidden, weight)

    @staticmethod
    def backward(ctx, grad):
        hidden, weight = ctx.saved_tensors
        dy = grad.reshape(-1, weight.size(0))
        dx = torch.mm(dy, weight)
        dw = torch.mm(dy.T, hidden.reshape(-1, weight.size(1)))
        if torch.is_grad_enabled():
            return dx.view_as(hidden), dw, None, None
        # Only this fresh allocation is safe to mutate. No gradient supplied by the caller is written.
        ctx.pair.dense = dw
        return dx.view_as(hidden), None, weight.new_empty(0), None


def supports_tied_gradients(embed, head):
    return (
        type(embed) is nn.Embedding
        and type(head) is nn.Linear
        and "forward" not in vars(embed)
        and "forward" not in vars(head)
        and embed.weight is head.weight
        and embed.padding_idx is None
        and embed.max_norm is None
        and not embed.sparse
        and not embed.scale_grad_by_freq
        and head.bias is None
        and not embed._backward_hooks
        and not head._backward_hooks
        and not embed.weight._backward_hooks
        and not embed.weight._post_accumulate_grad_hooks
    )


@contextmanager
def tied_gradients(model, *, enabled):
    """Scope joint gradient computation to eligible forwards during single-device dense training."""
    if not enabled:
        yield
        return
    embed, head = model.model.embed_tokens, model.lm_head
    pending = None
    active = False
    reported = False

    def report():
        nonlocal reported
        if not reported:
            logger.info("Merged input embedding gradients into the tied output projection gradient")
            reported = True

    def gather(input):
        nonlocal pending
        weight = embed.weight
        pending = None
        if (
            input.device != weight.device
            or input.dtype != torch.long
            or not 0 < input.numel() < weight.size(0)
            or not torch.is_grad_enabled()
        ):
            return nn.Embedding.forward(embed, input)
        pair = _Contribution(report)
        hidden, dependency = _Gather.apply(weight, input, pair)
        pending = (dependency, pair)
        return hidden

    def project(input):
        nonlocal pending
        transfer, pending = pending, None
        weight = head.weight
        if (
            transfer is None
            or input.dtype != weight.dtype
            or weight is not embed.weight
            or not torch.is_grad_enabled()
            or input.device != weight.device
            or head.bias is not None
        ):
            return nn.Linear.forward(head, input)
        return _Project.apply(input, weight, *transfer)

    def begin(module, args):
        nonlocal active
        if (
            module.training
            and torch.is_grad_enabled()
            and supports_tied_gradients(embed, head)
            and embed.weight.requires_grad
            and embed.weight.is_cuda
            and embed.weight.dtype == torch.bfloat16
            and embed.weight.is_contiguous()
            and not torch.is_autocast_enabled("cuda")
            and not torch.are_deterministic_algorithms_enabled()
        ):
            embed.forward, head.forward = gather, project
            active = True

    def end(module, args, output):
        nonlocal active, pending
        if active:
            del embed.forward, head.forward
            pending = None
            active = False

    with model.register_forward_pre_hook(begin), model.register_forward_hook(end, always_call=True):
        yield
