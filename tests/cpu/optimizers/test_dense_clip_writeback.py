import weakref
from types import SimpleNamespace

import pytest
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook
from transformers import TrainerCallback
from transformers.optimization import get_constant_schedule

from halo.optimizers.adamw_bf16 import AdamWBF16, _private_gradient, _private_pair
from halo.optimizers.dense_clip import _clears_gradients_unread, _install_clip, install_dense_clip
from halo.optimizers.qwen3_staging import _host_projections, _prefetch_on_backward, _resident_projections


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


def test_global_pre_hook_observes_fused_step_inputs_and_the_update_matches_eager_clipping():
    model = torch.nn.Linear(4, 1, bias=False)
    p = model.weight
    reference = torch.nn.Parameter(p.detach().clone())
    opt = AdamWBF16([("weight", p)])
    eager = AdamWBF16([("weight", reference)])
    trainer = SimpleNamespace(
        optimizer=opt,
        model_wrapped=model,
        lr_scheduler=get_constant_schedule(opt),
        accelerator=SimpleNamespace(clip_grad_norm_=torch.nn.utils.clip_grad_norm_),
        callback_handler=SimpleNamespace(callbacks=[]),
    )
    _install_clip(trainer, opt, [p], None)
    p.grad = torch.ones_like(p)
    reference.grad = p.grad.clone()
    norm = torch.nn.utils.clip_grad_norm_([reference], 1)
    eager.step()
    inputs = []

    def observe(optimizer, args, kwargs):
        inputs.append((p.grad.clone(), optimizer._grad_scale))

    with register_optimizer_step_pre_hook(observe):
        assert trainer.accelerator.clip_grad_norm_([p], 1) == norm
        opt.step()
    assert len(inputs) == 1
    grad, scale = inputs[0]
    assert torch.equal(grad, torch.ones_like(p)) and torch.equal(grad * scale, reference.grad)
    assert opt._grad_scale is None
    assert torch.equal(p, reference)
    for key in ("exp_avg", "exp_avg_sq"):
        assert torch.equal(opt.state[p][key], eager.state[reference][key])


@pytest.mark.parametrize("observer", ["optimizer", "wrapper", "callback"])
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


@pytest.mark.parametrize("case", ["subset", "duplicate", "foreign", "sparse"])
def test_unsupported_staging_leaves_original_clipping_intact(case, monkeypatch, caplog):
    model = torch.nn.Embedding(4, 2, sparse=True) if case == "sparse" else torch.nn.Linear(2, 2)
    opt = AdamWBF16(model.named_parameters())
    params = opt.param_groups[0]["params"]
    if case == "subset":
        params.pop()
    elif case == "duplicate":
        params.append(params[0])
    elif case == "foreign":
        params[0] = torch.nn.Parameter(params[0].clone())
    original = torch.nn.utils.clip_grad_norm_
    trainer = SimpleNamespace(model=model, accelerator=SimpleNamespace(scaler=None, clip_grad_norm_=original))
    monkeypatch.setenv("HALO_QWEN3_HOST_MOMENTS", "1")
    install_dense_clip(trainer, opt)
    assert ("sparse embedding" if case == "sparse" else "exactly once") in caplog.text
    assert trainer.accelerator.clip_grad_norm_ is original
    assert not opt._write_scaled_grad and opt._host is None


def test_host_moments_require_owned_cuda_parameters_and_fresh_fused_optimizer():
    p = torch.nn.Parameter(torch.ones(8, dtype=torch.bfloat16))
    opt = AdamWBF16([("gate", p)])
    with pytest.raises(ValueError, match="owned"):
        opt.enable_host_moments([])
    with pytest.raises(ValueError, match="owned"):
        opt.enable_host_moments([torch.nn.Parameter(p.clone())])
    with pytest.raises(ValueError, match="CUDA"):
        opt.enable_host_moments([p])
    with pytest.raises(ValueError, match="fused"):
        AdamWBF16([("gate", p)], use_triton=False).enable_host_moments([p])
    assert opt._host is None
    opt.step()
    with pytest.raises(ValueError, match="fresh"):
        opt.enable_host_moments([p])


def test_host_selection_accounts_for_other_parameters_and_whole_layers():
    # Meta tensors exercise the real memory arithmetic without allocating model storage.
    weights = tuple(torch.empty((2560, 9728), dtype=torch.bfloat16, device="meta") for _ in range(108))
    other = torch.empty(4_022_468_096 - sum(p.numel() for p in weights), dtype=torch.bfloat16, device="meta")
    parameters = (*weights, other)
    gib = 2**30
    assert _host_projections(parameters, weights, 14 * gib) == weights
    assert _host_projections(parameters, weights, 15 * gib) == weights[3:]
    assert _host_projections(parameters, weights, 16 * gib) == weights[9:]
    assert _host_projections(parameters, weights, 80 * gib) == weights[9:]
    assert _host_projections(weights[:3], weights[:3], 16 * gib) == weights[:3]


def test_resident_payloads_budget_gradients_headers_and_inflight_copies():
    weights = tuple(torch.empty(2**20, dtype=torch.bfloat16, device="meta") for _ in range(6))
    embedding = weights[0].new_empty((2**21,))
    norm = weights[0].new_empty((128,))
    params = (*weights, embedding, norm)
    payload = 3 * 2**20 + 4 * (2**20 // 128)
    # One layer, the embedding and three in-flight projection payloads fit at this exact boundary.
    pool = 2 * 128 * ((8 * 2**20) // (48 * 128))
    limit = 2**31 + pool + sum(p.nbytes for p in params) + 2 * norm.nbytes + (3 + 2 + 3) * payload
    assert _resident_projections(params, weights, limit - 1) == (weights, {embedding})
    assert _resident_projections(params, weights, limit) == (weights[3:], {*weights[:3], embedding})
    assert _resident_projections(params, weights, 2 * limit) == (weights[3:], {*weights[:3], embedding})
    assert _resident_projections(params, (norm, *weights[:2]), limit) == ((norm, *weights[:2]), ())


def test_prefetch_starts_on_backbone_backward_and_preserves_gradient():
    calls = []

    class Recorder:
        def prefetch_host_moments(self):
            calls.append("read")

    class Backbone(torch.nn.Module):
        def forward(self, x):
            return (x.square(),)

    backbone = Backbone()
    opt = Recorder()
    _prefetch_on_backward(backbone, opt)
    x = torch.tensor([2.0, 3.0], requires_grad=True)
    (hidden,) = backbone(x)
    assert not calls
    hidden.sum().backward()
    assert calls == ["read"]
    assert torch.equal(x.grad, 2 * x.detach())
    backbone.eval()(x)[0].sum().backward()
    assert calls == ["read"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
