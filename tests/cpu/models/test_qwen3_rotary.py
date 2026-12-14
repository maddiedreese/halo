"""Check Qwen3 rotary dispatch on either side of the long-row backend change."""

import pytest

from halo.models.attention.qwen3_qk import supports_qk_shape


def test_long_rows_require_pinned_triton(monkeypatch):
    key = "LIGER_KERNEL_IMPL_ROPE"
    monkeypatch.delenv(key, raising=False)
    assert supports_qk_shape(4095, 32, 8)
    assert not supports_qk_shape(4096, 32, 8)
    monkeypatch.setenv(key, "nvidia-cutedsl")
    assert not supports_qk_shape(4096, 32, 8)
    monkeypatch.setenv(key, "nvidia-triton")
    assert supports_qk_shape(4096, 32, 8)
    assert supports_qk_shape(6144, 32, 8)
    assert not supports_qk_shape(6145, 32, 8)
    assert not supports_qk_shape(0, 32, 8)
    assert not supports_qk_shape(6144, 16, 8)
    assert not supports_qk_shape(6144, 32, 4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
