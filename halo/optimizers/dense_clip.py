"""Pass dense single-device clipping to Halo's BF16 optimizer, retaining observable clipped gradients."""

import logging

import torch
from accelerate.scheduler import AcceleratedScheduler
from torch.optim import optimizer as torch_optimizer
from transformers import TrainerCallback
from transformers.optimization import _get_constant_lambda

from halo.env import env_flag
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.optimizers.mlp_grad_norm import install_mlp_grad_norm
from halo.optimizers.qwen3_staging import attach_prefetch, stage_moments

logger = logging.getLogger(__name__)


def _clears_gradients_unread(trainer, optimizer) -> bool:
    """Only the standard constant scheduler and empty post-step callbacks may precede gradient clearing."""
    schedule = trainer.lr_scheduler
    if type(schedule) is AcceleratedScheduler:
        schedule = schedule.scheduler
    if type(schedule) is not torch.optim.lr_scheduler.LambdaLR or any(
        fn is not _get_constant_lambda for fn in schedule.lr_lambdas
    ):
        return False
    return (
        getattr(trainer.model_wrapped.zero_grad, "__func__", None) is torch.nn.Module.zero_grad
        and not torch_optimizer._global_optimizer_post_hooks
        and not optimizer._optimizer_step_post_hooks
        and not getattr(trainer.optimizer, "_optimizer_step_post_hooks", None)
        and all(
            getattr(cb.on_optimizer_step, "__func__", None) is TrainerCallback.on_optimizer_step
            for cb in trainer.callback_handler.callbacks
        )
    )


def _install_clip(trainer, optimizer, parameters, plan):
    pairs = tuple(zip(plan.weights[::3], plan.weights[1::3], strict=True)) if plan is not None else ()
    owned = set(parameters)
    original = trainer.accelerator.clip_grad_norm_
    optimizer._write_scaled_grad = True
    reported = False

    def discard_if():
        return _clears_gradients_unread(trainer, optimizer)

    def clip(params, max_norm, norm_type=2):
        nonlocal reported
        params = list(params)
        # Process-wide optimizer hooks see the inputs to AdamWBF16.step, including
        # its pending scale. An instance hook or a Trainer callback can instead
        # require the clipped values before the optimizer takes control.
        if (
            norm_type != 2
            or optimizer._optimizer_step_pre_hooks
            or getattr(trainer.optimizer, "_optimizer_step_pre_hooks", None)
            or any(
                getattr(cb.on_pre_optimizer_step, "__func__", None) is not TrainerCallback.on_pre_optimizer_step
                for cb in trainer.callback_handler.callbacks
            )
            or len(params) != len(owned)
            or set(params) != owned
        ):
            return original(params, max_norm, norm_type)
        grads = [p.grad for p in params if p.grad is not None]
        if not grads or any(g.layout != torch.strided or not g.is_contiguous() for g in grads):
            return original(params, max_norm, norm_type)
        # Only the long MLP backward can emit gate and up gradients from the same allocation.
        candidates = pairs if plan is not None and not plan.written else ()
        norm = plan.total(params, grads) if plan is not None else torch.nn.utils.get_total_norm(grads, norm_type)
        optimizer.defer_grad_scale(
            torch.clamp(max_norm / (norm + 1e-6), max=1.0),
            discard_if=discard_if,
            gradient_pairs=candidates,
        )
        if not reported:
            logger.info("Applied fused Qwen gradient scaling and AdamWBF16")
            reported = True
        return norm

    trainer.accelerator.clip_grad_norm_ = clip


def _unsupported_reason(trainer, optimizer, parameters, staging):
    if type(optimizer) is not AdamWBF16 or not optimizer._use_triton or trainer.accelerator.scaler is not None:
        return "requires fused AdamWBF16 without a gradient scaler"
    if staging and (optimizer._states or optimizer._host is not None):
        return "requires a fresh optimizer before restoring any checkpoint"
    owned = set(parameters)
    if not owned or len(owned) != len(parameters) or owned != set(trainer.model.parameters()):
        return "the optimizer must own every model parameter exactly once"
    if any(isinstance(m, torch.nn.Embedding) and m.sparse for m in trainer.model.modules()):
        return "sparse embedding gradients cannot use dense clipping"
    if not all(
        type(p) in (torch.nn.Parameter, torch.Tensor)
        and p.requires_grad
        and p.is_cuda
        and p.device == parameters[0].device
        and p.dtype == torch.bfloat16
        and p.is_contiguous()
        and p.numel()
        for p in parameters
    ):
        return "requires nonempty trainable contiguous BF16 weights on one CUDA device"
    return None


def install_dense_clip(trainer, optimizer):
    if type(optimizer) is AdamWBF16 and optimizer._write_scaled_grad:
        return
    staging = env_flag("HALO_QWEN3_HOST_MOMENTS")
    parameters = (
        [p for group in optimizer.param_groups for p in group["params"]] if type(optimizer) is AdamWBF16 else []
    )
    reason = _unsupported_reason(trainer, optimizer, parameters, staging)
    if reason:
        if staging:
            logger.warning("HALO_QWEN3_HOST_MOMENTS disabled (%s)", reason)
        return
    if staging and not stage_moments(trainer, optimizer, parameters):
        return
    plan = install_mlp_grad_norm(trainer)
    if staging:
        attach_prefetch(trainer, optimizer, plan)
    _install_clip(trainer, optimizer, parameters, plan)
