"""A compact language-model head must score each completion using its preceding token."""

from types import SimpleNamespace

import pytest
import torch

from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model


@pytest.mark.parametrize("short_length", [0, 1, 3])
def test_compact_completion_head(short_length):
    torch.manual_seed(42)
    model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"]).float().train()
    ids = torch.tensor([[0, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 7]])
    mask = ids.ne(0)
    mask[1, 3 + short_length :] = False
    valid = mask[:, -3:]
    host = SimpleNamespace(_scores_full_logits=True, model=model)

    def backward(compact):
        model.zero_grad(set_to_none=True)
        host._compact_qwen3_mlps = compact
        sizes = []

        def observe(module, args, values):
            sizes.append(values.numel() // values.size(-1))

        with model.lm_head.register_forward_hook(observe):
            scores = OfflineGRPOTrainer._get_per_token_logps(host, model, ids, mask, 3, {})
            scores[valid].exp().sum().backward()
        return scores[valid].detach(), [p.grad.clone() for p in model.parameters()], sizes

    dense, reference, _ = backward(False)
    compact, gradients, sizes = backward(True)
    assert sizes == [3 + short_length if short_length < 3 else 8]
    torch.testing.assert_close(compact, dense)
    for observed, expected in zip(gradients, reference, strict=True):
        torch.testing.assert_close(observed, expected, atol=1e-6, rtol=1e-4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
