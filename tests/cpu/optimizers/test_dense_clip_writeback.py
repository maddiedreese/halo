import weakref
from types import SimpleNamespace

import pytest
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook
from transformers import TrainerCallback
from transformers.optimization import get_constant_schedule

from halo.optimizers.adamw_bf16 import AdamWBF16, _private_gradient, _private_pair
from halo.optimizers.dense_clip import _clears_gradients_unread, _install_clip


def test_retained_grad_tensor_view_and_storage_require_writeback():
    p = torch.nn.Parameter(torch.ones(8))
    p.grad = torch.ones_like(p)
    assert _private_gradient(p)
    ref = p.grad
    assert not _private_gradient(p)
    del ref
    view = p.grad.detach()
    assert not _private_gradient(p)
    del view
    storage = p.grad.untyped_storage()
    assert not _private_gradient(p)
    del storage
    assert _private_gradient(p)


def _partition(rows=8, start=4):
    storage = torch.ones((rows, 4), dtype=torch.bfloat16)
    a, b = (torch.nn.Parameter(storage.new_zeros((4, 4))) for _ in range(2))
    a.grad, b.grad = storage[:4].detach(), storage[start : start + 4].detach()
    return a, b


def test_two_gradient_owners_require_exclusive_storage():
    a, b = _partition()
    assert not _private_gradient(a) and not _private_gradient(b)
    assert _private_pair(a, b)
    ref = a.grad
    assert not _private_pair(a, b)
    del ref
    view = b.grad.detach()
    assert not _private_pair(a, b)
    del view
    storage = b.grad.untyped_storage()
    assert not _private_pair(a, b)
    del storage
    observer = weakref.ref(b.grad)
    assert not _private_pair(a, b)
    del observer
    assert _private_pair(a, b)


def test_reject_incomplete_overlapping_and_unrelated_partitions():
    assert not _private_pair(*_partition(8, 3))
    assert not _private_pair(*_partition(9, 4))
    a, b = _partition()
    c, d = _partition()
    assert not _private_pair(a, d)
    assert not _private_pair(b, a)
    assert not _private_pair(a, a)
    assert _private_pair(c, d)
    b.grad = b.grad.T.detach()
    assert not _private_pair(a, b)
    b.grad = None
    assert not _private_pair(a, b)


def test_pair_candidates_expire_with_the_deferred_scale():
    a, b = _partition()
    opt = AdamWBF16([("gate", a), ("up", b)])
    for clear in (False, True):
        opt.defer_grad_scale(torch.tensor(0.25), discard_if=lambda: False, gradient_pairs=((a, b),))
        if clear:
            opt.zero_grad()
        else:
            opt.step()
        assert opt._gradient_pairs == ()


def test_post_step_observer_and_custom_schedule_keep_writeback():
    model = torch.nn.Linear(4, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    trainer = SimpleNamespace(
        optimizer=optimizer,
        model_wrapped=model,
        lr_scheduler=get_constant_schedule(optimizer),
        callback_handler=SimpleNamespace(callbacks=[TrainerCallback()]),
    )
    assert _clears_gradients_unread(trainer, optimizer)
    hook = optimizer.register_step_post_hook(lambda *args: None)
    assert not _clears_gradients_unread(trainer, optimizer)
    hook.remove()
    trainer.callback_handler.callbacks[0].on_optimizer_step = lambda *args, **kwargs: None
    assert not _clears_gradients_unread(trainer, optimizer)
    trainer.callback_handler.callbacks.clear()
    trainer.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
    assert not _clears_gradients_unread(trainer, optimizer)


@pytest.mark.parametrize("observer", ["optimizer", "wrapper", "global", "callback"])
def test_pre_step_observer_can_read_and_change_clipped_gradients(observer):
    p = torch.nn.Parameter(torch.ones(4))
    opt = AdamWBF16([("weight", p)])
    callback = TrainerCallback()
    trainer = SimpleNamespace(
        optimizer=torch.optim.SGD([p], lr=0) if observer == "wrapper" else opt,
        accelerator=SimpleNamespace(clip_grad_norm_=torch.nn.utils.clip_grad_norm_),
        callback_handler=SimpleNamespace(callbacks=[callback]),
    )
    _install_clip(trainer, opt, [p], None)
    p.grad = torch.ones_like(p)
    assert trainer.accelerator.clip_grad_norm_([p], 1) == 2
    assert opt._grad_scale is not None
    opt.zero_grad()

    def observe(*args):
        torch.testing.assert_close(p.grad, torch.full_like(p, 0.5))
        p.grad.add_(1)

    if observer == "callback":
        callback.on_pre_optimizer_step = observe
        handle = None
    elif observer == "global":
        handle = register_optimizer_step_pre_hook(observe)
    else:
        handle = trainer.optimizer.register_step_pre_hook(observe)
    try:
        p.grad = torch.ones_like(p)
        assert trainer.accelerator.clip_grad_norm_([p], 1) == 2
        assert opt._grad_scale is None
        if observer == "callback":
            callback.on_pre_optimizer_step()
        trainer.optimizer.step()
        torch.testing.assert_close(p.grad, torch.full_like(p, 1.5))
    finally:
        if handle is not None:
            handle.remove()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
