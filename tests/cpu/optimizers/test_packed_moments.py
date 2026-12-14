#!/usr/bin/env python
"""The public Adam state stays mutable across rollback and checkpointing."""

import pytest
import torch

from halo.optimizers import packed_moments
from halo.optimizers.adamw_bf16 import AdamWBF16


def _optimizer():
    p = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
    opt = AdamWBF16([{"params": [p], "param_names": ["layer.weight"]}])
    return p, opt


def test_read_pending_skip_keeps_both_public_moments(monkeypatch):
    p, opt = _optimizer()
    marker = object()
    opt._states[p] = {"packed": marker, "step": 2}

    def decode(storage, param):
        assert storage is marker and param is p
        return torch.ones_like(p), torch.full_like(p, 2)

    monkeypatch.setattr(packed_moments, "unpack", decode)
    opt.skip_next_step_if(torch.tensor(True))
    opt._take_step_skip(opt.param_groups)
    opt._states[p]["step"] += 1
    public = opt.state[p]
    opt.settle_step(True)
    assert opt.state[p]["step"] == 2
    for name in ("exp_avg", "exp_avg_sq"):
        assert opt.state[p][name] is public[name]
    public["exp_avg"].zero_()
    snapshot = opt.state_dict()
    q, restored = _optimizer()
    restored.load_state_dict(snapshot)
    assert set(restored.state[q]) == {"exp_avg", "exp_avg_sq", "step"}
    assert restored.state[q]["step"] == 2
    assert torch.equal(restored.state[q]["exp_avg"], torch.zeros_like(q))
    assert torch.equal(restored.state[q]["exp_avg_sq"], torch.full_like(q, 2))


def test_initial_state_reference_keeps_conventional_entries():
    p, opt = _optimizer()
    retained = opt.state
    p.grad = torch.ones_like(p)
    opt.step()
    assert retained is opt.state
    assert retained[p]["step"] == 1
    assert set(retained[p]) == {"exp_avg", "exp_avg_sq", "step"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
