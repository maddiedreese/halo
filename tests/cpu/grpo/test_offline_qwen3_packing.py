"""The packed FA4 scorer preserves padded rotary positions and per-example completion targets."""

from types import SimpleNamespace

import pytest
import torch

from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer


def test_packed_completion_boundaries_and_scores():
    class RecordingModel(torch.nn.Module):
        config = SimpleNamespace(_attn_implementation="flash_attention_4", layer_types=["full_attention"])

        def forward(self, *, input_ids, position_ids, attention_mask, logits_to_keep, use_cache, **kwargs):
            assert input_ids.tolist() == [[2, 3, 4, 5, 6, 7, 8]]
            assert position_ids.tolist() == [[1, 2, 3, 1, 2, 3, 4]]
            assert logits_to_keep.tolist() == [1, 4, 5]
            assert kwargs["cu_seq_lens_q"].tolist() == kwargs["cu_seq_lens_k"].tolist() == [0, 3, 7]
            assert kwargs["max_length_q"] == kwargs["max_length_k"] == 4
            assert attention_mask == {"full_attention": None}
            assert not use_cache
            return SimpleNamespace(logits=logits)

    model = RecordingModel()
    logits = torch.arange(30, dtype=torch.float32).reshape(1, 3, 10).requires_grad_()
    inputs = {
        "prompt_attention_mask": torch.tensor([[0, 1, 1], [1, 1, 0]]),
        "completion_attention_mask": torch.tensor([[1, 0], [1, 1]]),
    }
    # Both prompts must end immediately before the first completion.
    assert OfflineGRPOTrainer._packed_qwen_layout(None, model, inputs) is None
    inputs["prompt_attention_mask"] = torch.tensor([[0, 1, 1], [0, 1, 1]])
    ids = torch.tensor([[0, 2, 3, 4, 0], [0, 5, 6, 7, 8]])
    mask = torch.cat(tuple(inputs.values()), dim=1)
    layout = OfflineGRPOTrainer._packed_qwen_layout(None, model, inputs)
    host = SimpleNamespace(model=model, _active_qwen_layout=layout)
    result = OfflineGRPOTrainer._get_per_token_logps(host, model, ids, mask, 2, {})
    expected = logits.log_softmax(-1)[0, torch.arange(3), [4, 7, 8]]
    torch.testing.assert_close(result[inputs["completion_attention_mask"].bool()], expected)
    assert result[0, 1] == 0
    result.sum().backward()
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize(
    "prompt,completion",
    [
        ([[0, 1]], [[1, 1]]),
        ([[1, 1], [1, 1]], [[1, 1], [1, 1]]),
        ([[0, 1], [1, 1]], [[0, 1], [1, 1]]),
        ([[0, 1], [1, 1]], [[0, 0], [0, 0]]),
    ],
)
def test_packing_fallback(prompt, completion):
    model = SimpleNamespace(config=SimpleNamespace(_attn_implementation="flash_attention_4"))
    inputs = {"prompt_attention_mask": torch.tensor(prompt), "completion_attention_mask": torch.tensor(completion)}
    assert OfflineGRPOTrainer._packed_qwen_layout(None, model, inputs) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
