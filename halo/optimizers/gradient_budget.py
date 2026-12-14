"""Estimate storage and transfer costs for single-device BF16 MLP gradients."""

from dataclasses import dataclass

# RTX PRO 6000 measurements. One byte of duplex work counts a read and its writeback.
# 36 payloads of 75,489,280 bytes took 55.47 ms. The 768–1,280 row contractions
# sustained 279–295 TFLOP/s. Charge factor copies against a conservative memory rate.
_DUPLEX_BYTES_PER_SECOND = 49e9
_PRODUCT_FLOPS = 280e12
_COPY_BYTES_PER_SECOND = 1.3e12


@dataclass(frozen=True)
class GradientBudget:
    saved_bytes: int
    payload_delta: int
    fused: bool


def plan_storage(tokens, weights, host, *, can_factor, fused):
    """Compare the cost of materializing a weight product twice to the traffic saved.

    The host stages whole tensors. A new resident payload still needs an initial
    read. An already resident one avoids both the read and the writeback.
    """
    resident = host.resident_bytes
    dense = GradientBudget(0, -resident, False)
    if not can_factor or tokens <= 0:
        return dense
    # The installation guard checks the same dimensions (possibly transposed),
    # layout and dtype on all projections.
    weight = weights[0]
    elements = weight.numel() * len(weights)
    factors = tokens * sum(weight.shape) * weight.element_size() * len(weights)
    saved = elements * weight.element_size() - factors
    if saved <= 0:
        return dense
    target = host.planned_bytes(saved)
    avoided = (target + min(resident, target)) / (2 * _DUPLEX_BYTES_PER_SECOND)
    recompute = 2 * tokens * elements / _PRODUCT_FLOPS + 2 * factors / _COPY_BYTES_PER_SECOND
    if avoided <= recompute:
        return dense
    return GradientBudget(saved, target - resident, fused)
