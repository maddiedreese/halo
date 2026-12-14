"""Collect clipping statistics while writing short-sequence dense MLP weight gradients."""

import logging
from functools import partial

import torch
import triton
import triton.language as tl

from halo.models.mlp_backward import install_mlp_backward
from halo.models.qwen3_decoder import install_qwen3_decoder

logger = logging.getLogger(__name__)

# The separate vendor GEMM plus norm wins on longer inputs on the RTX PRO 6000.
_MAX_TOKENS = 1280
_TILE = 128
_GROUP = 8


@triton.jit(do_not_specialize=["tokens"])
def _weight_gradient(
    dy, x, dw, sums, tokens, M: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr, GROUP: tl.constexpr
):
    pid = tl.program_id(0)
    columns = N // BLOCK
    start = pid // (GROUP * columns) * GROUP
    width = tl.minimum(M // BLOCK - start, GROUP)
    tile = pid % (GROUP * columns)
    m = (start + tile % width) * BLOCK + tl.arange(0, BLOCK)
    n = tile // width * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    for block in range(0, tl.cdiv(tokens, 32)):
        t = block * 32 + tl.arange(0, 32)
        a = tl.load(dy + t[:, None] * M + m[None, :], t[:, None] < tokens, 0.0)
        b = tl.load(x + t[:, None] * N + n[None, :], t[:, None] < tokens, 0.0)
        acc = tl.dot(tl.trans(a), b, acc)
    rounded = acc.to(tl.bfloat16)
    tl.store(dw + m[:, None] * N + n[None, :], rounded)
    # Clip the gradient Adam sees, including the rounding at the BF16 store.
    values = rounded.to(tl.float32)
    tl.store(sums + pid, tl.sum(tl.sum(values * values, axis=1), axis=0))


def _gradient(dy, x, weight, sums):
    dw = torch.empty_like(weight)
    _weight_gradient[(sums.numel(),)](
        dy, x, dw, sums, dy.shape[0], *weight.shape, _TILE, _GROUP, num_warps=4, num_stages=3
    )
    return dw


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, plan, index):
        ctx.save_for_backward(x, weight)
        ctx.plan, ctx.index = plan, index
        return torch.nn.functional.linear(x, weight)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        dy = grad.reshape(-1, grad.size(-1)).contiguous()
        dx = torch.mm(dy, weight)
        flat = x.reshape(-1, x.size(-1)).contiguous()
        plan, index = ctx.plan, ctx.index
        if torch.is_grad_enabled() or dy.dtype != torch.bfloat16 or dy.data_ptr() % 16:
            dw = torch.mm(dy.T, flat)
        else:
            dw = plan.gradient(dy, flat, weight, index)
        return dx.view_as(x), dw, None, None


def _project(input, *, module, plan, index):
    weight = module.weight
    if (
        module.training
        and torch.is_grad_enabled()
        and weight.grad is None
        and weight.requires_grad
        and input.dtype == weight.dtype == torch.bfloat16
        and input.device == weight.device == plan.sums.device
        and 0 < input.numel() <= _MAX_TOKENS * weight.size(1)
        and input.data_ptr() % 16 == 0
        and input.shape[-1] == weight.size(1)
        and module.bias is None
        and weight is plan.weights[index]
        and weight.is_contiguous()
        and weight.shape == plan.shapes[index]
        and not weight._backward_hooks
        and not weight._post_accumulate_grad_hooks
    ):
        return _Projection.apply(input, weight, plan, index)
    return torch.nn.Linear.forward(module, input)


class MlpGradNorm:
    """Keep only partial sums and storage signatures across backward. Consume them once, at clipping."""

    def __init__(self, model, modules):
        self.parameters = tuple(model.parameters())
        self.weights = tuple(m.weight for m in modules)
        self.shapes = tuple(w.shape for w in self.weights)
        indices = {id(w): i for i, w in enumerate(self.weights)}
        self.rest = [p for p in self.parameters if id(p) not in indices]
        indices.update({id(p): len(modules) + i for i, p in enumerate(self.rest)})
        self.order = torch.tensor([indices[id(p)] for p in self.parameters], device=self.weights[0].device)
        tiles = self.weights[0].numel() // (_TILE * _TILE)
        self.sums = torch.empty((len(modules), tiles), dtype=torch.float32, device=self.order.device)
        self.tiles = self.sums.unbind()
        self.written = {}
        self.reported = False
        warmed = set()
        for w in self.weights:
            if w.shape not in warmed:
                m, n = w.shape
                _gradient(w.new_zeros((32, m)), w.new_zeros((32, n)), w, self.tiles[0])
                warmed.add(w.shape)
        model.register_forward_pre_hook(self._begin)
        for i, module in enumerate(modules):
            module.forward = partial(_project, module=module, plan=self, index=i)

    def gradient(self, dy, x, weight, index):
        dw = _gradient(dy, x, weight, self.tiles[index])
        self.written[index] = (dw.data_ptr(), dw._version)
        return dw

    def total(self, params, grads):
        written, self.written = self.written, {}
        if not written:
            return torch.nn.utils.get_total_norm(grads, 2)
        # A hook, accumulation or a gradient replacement can invalidate a partial sum.
        if (
            len(written) != len(self.weights)
            or len(grads) != len(self.parameters)
            or any(p is not q for p, q in zip(params, self.parameters, strict=True))
            or any(written[i] != (p.grad.data_ptr(), p.grad._version) for i, p in enumerate(self.weights))
        ):
            logger.debug("Recomputing gradient norm after gradient storage or layout changed")
            return torch.nn.utils.get_total_norm(grads, 2)
        if not self.reported:
            logger.info("Using MLP weight gradient tile sums for clipping")
            self.reported = True
        mlp = self.sums.sum(1).sqrt().bfloat16()
        rest = torch.stack(torch._foreach_norm([p.grad for p in self.rest], 2.0))
        return torch.linalg.vector_norm(torch.cat((mlp, rest)).index_select(0, self.order), 2.0)

    def _begin(self, model, inputs):
        self.written.clear()


def install_mlp_grad_norm(trainer):
    """Only single-device dense Qwen3 training enters here, through install_dense_clip."""
    model = trainer.model
    if trainer.args.gradient_accumulation_steps != 1 or (trainer.args.max_grad_norm or 0) <= 0:
        return None
    device = model.model.embed_tokens.weight.device
    if torch.cuda.get_device_name(device) != "NVIDIA RTX PRO 6000 Blackwell Server Edition":
        return None
    modules = [
        m for layer in model.model.layers for m in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)
    ]
    if not modules or len({id(m.weight) for m in modules}) != len(modules):
        return None
    if any(
        type(m) is not torch.nn.Linear
        or m.bias is not None
        or "forward" in m.__dict__
        or sorted(m.weight.shape) != [2560, 9728]
        or m.weight.dtype != torch.bfloat16
        or not m.weight.is_contiguous()
        or m.weight.device != device
        for m in modules
    ):
        return None
    logger.info("Enabled short-input MLP weight gradient fusion through %d tokens", _MAX_TOKENS)
    plan = MlpGradNorm(model, modules)
    install_mlp_backward([layer.mlp for layer in model.model.layers], _MAX_TOKENS, plan)
    install_qwen3_decoder(model, _MAX_TOKENS)
    return plan
