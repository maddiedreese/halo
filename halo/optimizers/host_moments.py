"""Pinned BF16 Adam moments and bounded staging for a single CUDA device."""

import logging
from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import accumulate

import torch
from torch import Tensor

from halo.optimizers.packed_moments import ExceptionPool, MomentTransport, payload_bytes

logger = logging.getLogger(__name__)
_WORKSPACE_BYTES = 768 * 1024**2


@dataclass(frozen=True)
class RestoredMoments:
    # Optimizer.load_state_dict recursively moves tensors in dicts and sequences onto the parameter device.
    entry: dict


class HostMoments:
    """Keep selected Adam moments on the host. Only whole tensors cross the device boundary."""

    def __init__(self, groups: list[dict], parameters: Iterable[Tensor], compact: Iterable[Tensor] = ()):
        self.parameters = frozenset(parameters)
        self.compact = frozenset(compact)
        owned = {p for group in groups for p in group["params"]}
        if not self.parameters or not (self.parameters | self.compact) <= owned or self.parameters & self.compact:
            raise ValueError("Select at least one parameter owned by this optimizer")
        device = next(iter(self.parameters)).device
        if device.type != "cuda" or any(
            type(p) not in (Tensor, torch.nn.Parameter)
            or p.device != device
            or p.dtype != torch.bfloat16
            or not p.is_contiguous()
            or not p.numel()
            for p in self.parameters | self.compact
        ):
            raise ValueError("Host moments require nonempty contiguous BF16 parameters on one CUDA device")
        self.pool = (
            ExceptionPool(device, sum(p.numel() for p in self.parameters | self.compact)) if self.compact else None
        )
        self.streams = (torch.cuda.Stream(device=device), torch.cuda.Stream(device=device))
        self._transfer = torch.cuda.Stream(device=device) if self.pool is not None else None
        self.migrating = False
        self._updates: tuple[torch.cuda.Stream, ...] = self.streams
        self._use_current: bool | None = None

        ordered = [p for group in groups for p in group["params"] if p in self.parameters]
        self.first = ordered[: len(self.streams)]
        self.flexible = tuple(reversed(ordered[len(self.streams) :]))
        # Bound the resident set so a short row leaves room for the next forward.
        sizes = (payload_bytes(p.numel()) for p in self.flexible[:54])
        self._payload_bytes = tuple(accumulate(sizes, initial=0))
        self.promoted = set()
        self.pending: dict[Tensor, tuple[torch.cuda.Stream, dict]] = {}
        self.reported = False
        self._reported_transport = False
        if self.compact:
            logger.info("Keeping compressed Adam payloads on device for %d tensors", len(self.compact))

    def transport(self, p: Tensor) -> MomentTransport:
        pair = MomentTransport(p, resident=p in self.compact, pool=self.pool)
        if p in self.promoted:
            pair.set_resident(p.device, True)
        if not self._reported_transport:
            logger.info("Lossless BF16 moment transport enabled")
            self._reported_transport = True
        return pair

    @property
    def resident_bytes(self):
        return self._payload_bytes[len(self.promoted)]

    def _count(self, savings):
        # Leave room for transient products on all four streams and allocator slack.
        return bisect_right(self._payload_bytes, max(0, savings - 384 * 1024**2)) - 1

    def planned_bytes(self, savings):
        return self._payload_bytes[self._count(savings)]

    def reserve_payloads(self, states, savings):
        target = set(self.flexible[: self._count(savings)])
        for p in self.promoted ^ target:
            state = states.get(p)
            if state and "transport" in state:
                self.migrating = True
                state["transport"].set_resident(p.device, p in target, self._transfer)
        self.promoted = target

    @staticmethod
    def read(p, state):
        if "transport" in state:
            payload = state["transport"].payload.to(p.device, non_blocking=True)
            return {"packed": payload.view(torch.uint16)}
        return {key: state[key].to(p.device, non_blocking=True) for key in ("exp_avg", "exp_avg_sq")}

    def prefetch(self, states):
        # Each transfer reuses the same stream and space as its first update.
        # Never capture the step, clip coefficient or skip flag during backward.
        if self.pending:
            return
        for p, stream in zip(self.first, self.streams, strict=False):
            state = states.get(p)
            if state:
                with torch.cuda.stream(stream):
                    self.pending[p] = (stream, self.read(p, state))

    def prepare_updates(self, skip):
        if self.migrating:
            torch.cuda.current_stream(self._transfer.device).wait_stream(self._transfer)
        if self.pool is None or skip is None:
            return None
        complete = all(p.grad is not None for p in self.parameters | self.compact)
        self.pool.start(skip, complete)
        if complete and len(self.pending) == len(self.streams):
            # Inputs and the clipping decision are ready before any resident
            # Adam launches. The two copy streams may work alongside them.
            return torch.cuda.current_stream(self.streams[0].device).record_event()
        return None

    def begin_updates(self, count, groups, ready=None):
        current = torch.cuda.current_stream(self.streams[0].device)
        for stream in self.streams:
            if ready is None:
                stream.wait_stream(current)
            else:
                stream.wait_event(ready)
        if (
            len(self.pending) != len(self.streams)
            or count != len(self.parameters) - len(self.promoted)
            or count <= len(self.streams)
        ):
            return
        if self._use_current is None:
            if any(p.grad is None for group in groups for p in group["params"]):
                return
            # Measure with all gradients, resident moments and both early reads present.
            pair = max(2 * p.numel() * p.element_size() for p in self.parameters)
            free, _ = torch.cuda.mem_get_info(current.device)
            self._use_current = free >= pair + _WORKSPACE_BYTES
            logger.info("Staged Adam update streams: %d", len(self.streams) + int(self._use_current))
        if self._use_current:
            # With independent resident updates a borrowed training stream
            # would serialize every third transfer behind their reconstructions.
            if ready is not None and self._transfer is not None:
                self._transfer.wait_event(ready)
                self._updates = (*self.streams, self._transfer)
            else:
                self._updates = (*self.streams, current)

    def take(self, index, p):
        early = self.pending.pop(p, None)
        if early is not None:
            if not self.reported:
                logger.info("Prefetched BF16 Adam moments during backward")
                self.reported = True
            return early
        return self._updates[index % len(self._updates)], None

    def finish(self):
        # A missing gradient may leave a read without a corresponding update.
        for stream in self._updates:
            stream.synchronize()
        if self._transfer in self._updates:
            torch.cuda.current_stream(self._transfer.device).synchronize()
        elif self.migrating:
            self._transfer.synchronize()
        self.migrating = False
        self._updates = self.streams
        self.pending.clear()

    @staticmethod
    def allocate(p: Tensor, source: Tensor | None = None) -> Tensor:
        if source is not None and (source.shape != p.shape or source.dtype != p.dtype):
            raise ValueError("Restored Adam moments must match the parameter shape and BF16 dtype")
        output = torch.empty_like(p, device="cpu", pin_memory=True)
        return output.zero_() if source is None else output.copy_(source)

    def prepare_load(self, groups: list[dict], checkpoint: dict) -> dict:
        states = checkpoint["state"].copy()
        for group, saved in zip(groups, checkpoint["param_groups"], strict=True):
            for p, key in zip(group["params"], saved["params"], strict=True):
                if (p in self.parameters or p in self.compact) and states.get(key):
                    entry = states[key].copy()
                    for field in ("exp_avg", "exp_avg_sq"):
                        entry[field] = self.allocate(p, entry[field])
                    states[key] = RestoredMoments(entry)
        return {**checkpoint, "state": states}
