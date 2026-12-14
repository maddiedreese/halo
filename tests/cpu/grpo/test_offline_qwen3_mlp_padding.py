"""Real-token MLP compaction preserves the objective and checkpointed gradients."""

from contextlib import nullcontext

import pytest
import torch

from halo.trainers.grpo.offline.compact_mlp import compact_qwen3_mlps
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model


@pytest.mark.parametrize("batch_size", [1, 2])
def test_checkpointed_qwen3_mlp_padding(batch_size):
    torch.manual_seed(42)
    model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"]).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    ids = torch.tensor([[2, 3, 4, 5, 6], [0, 2, 3, 4, 0]])[:batch_size]
    mask = ids.ne(0)
    inputs = {"prompt_attention_mask": mask[:, :2], "completion_attention_mask": mask[:, 2:]}

    def backward(compact):
        model.zero_grad(set_to_none=True)
        shapes = []
        projection = model.model.layers[0].mlp.gate_proj
        hook = projection.register_forward_pre_hook(lambda module, args: shapes.append(tuple(args[0].shape[:-1])))
        try:
            with compact_qwen3_mlps(model, inputs) if compact else nullcontext():
                logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
                loss = logits[mask].float().square().mean()
                loss.backward()
        finally:
            hook.remove()
        return loss.detach(), [p.grad.clone() for p in model.parameters()], shapes

    expected, gradients, original_shapes = backward(False)
    actual, compact_gradients, shapes = backward(True)
    assert shapes and set(shapes) == ({(1, 5)} if batch_size == 1 else {(8,)})
    if batch_size == 1:
        assert len(original_shapes) == 2 and len(shapes) == 1
        assert model.model.layers[0].gradient_checkpointing
        assert "forward" not in model.model.layers[0].self_attn.__dict__
    torch.testing.assert_close(actual, expected)
    for grad, ref in zip(compact_gradients, gradients, strict=True):
        torch.testing.assert_close(grad, ref, atol=1e-6, rtol=1e-4)
    assert not model.model.layers[0].mlp._forward_pre_hooks


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
