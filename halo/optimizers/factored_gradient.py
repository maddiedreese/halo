"""Store a detached weight gradient as the two inputs to its exact matrix product."""

import sys
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import torch
from torch import Tensor
from torch.utils._python_dispatch import return_and_correct_aliasing
from torch.utils._pytree import tree_map_only


@dataclass
class _Product:
    compute: Callable[[], Tensor] | None
    identity: object | None
    value: Tensor | None = None


class FactoredGradient(Tensor):
    """A contiguous gradient whose detached aliases share the first materialized product."""

    __torch_function__ = torch._C._disabled_torch_function_impl

    def __new__(cls, dy: Tensor, x: Tensor, product: Callable[[Tensor, Tensor], Tensor]):
        if dy.ndim != 2 or x.ndim != 2 or dy.size(0) != x.size(0) or dy.dtype != x.dtype or dy.device != x.device:
            raise ValueError("FactoredGradient needs two matrices with matching row counts, devices and dtypes")
        # The caller may reuse either input as soon as backward returns.
        left = dy.detach().clone(memory_format=torch.contiguous_format)
        right = x.detach().clone(memory_format=torch.contiguous_format)
        return cls._wrap((dy.size(1), x.size(1)), x, _Product(partial(product, left, right), object()))

    @property
    def intact(self) -> bool:
        return self._product.value is None and self.identity is not None

    @property
    def exclusive(self) -> bool:
        """A detached alias would also own this product, independently of tensor references."""
        return sys.getrefcount(self._product) == 2

    @property
    def identity(self):
        """A provenance token that cannot keep either factor alive."""
        return self._product.identity

    @torch.no_grad()
    def expand_product(self) -> Tensor:
        """Recompute an unobserved product without pinning its dense result in the gradient."""
        if self.intact:
            return self._product.compute()
        return self.materialize()

    @torch.no_grad()
    def materialize(self) -> Tensor:
        """Retain the mutable dense tensor for all subsequent operations on this alias group."""
        if self._product.value is None:
            self._product.value = self._product.compute()
            self._product.compute = None
        if self._view is None:
            # Detach aliases share storage, but an in-place transpose changes only one tensor's metadata.
            self._view = self._product.value.detach()
        return self._view

    def data_ptr(self):
        return self.materialize().data_ptr()

    def untyped_storage(self):
        return self.materialize().untyped_storage()

    def tolist(self):
        return self.materialize().tolist()

    def numpy(self, *, force=False):
        return self.materialize().numpy(force=force)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.ops.aten.detach.default:
            source = args[0]
            if source._product.value is None:
                return cls._wrap(source.shape, source, source._product)
        if (
            func is torch.ops.aten.clone.default
            and args[0].intact
            and kwargs.get("memory_format") in (None, torch.preserve_format, torch.contiguous_format)
        ):
            # AccumulateGrad can clone an incoming gradient. Only the frozen inputs are shared.
            source = args[0]
            return cls._wrap(source.shape, source, _Product(source._product.compute, source.identity))
        if func is torch.ops.aten.new_empty_strided.default:
            source, shape, stride = args
            if (
                tuple(shape) == source.shape
                and tuple(stride) == source.stride()
                and source.is_contiguous()
                and kwargs.get("dtype", source.dtype) == source.dtype
                and kwargs.get("device", source.device) == source.device
                and kwargs.get("layout", source.layout) == source.layout
                and not kwargs.get("pin_memory")
            ):
                options = {"dtype": source.dtype, "device": source.device}
                empty = partial(torch.empty_strided, tuple(shape), tuple(stride), **options)
                return cls._wrap(shape, source, _Product(empty, None))
        if func is torch.ops.aten.copy_.default:
            dst, src = args[:2]
            if (
                isinstance(dst, cls)
                and isinstance(src, cls)
                and dst._product.value is None
                and src.intact
                and dst.shape == src.shape
                and dst.dtype == src.dtype
                and dst.device == src.device
            ):
                dst._product.compute = src._product.compute
                dst._product.identity = src.identity
                return dst
        values, options = tree_map_only(cls, cls.materialize, (args, kwargs))
        result = func(*values, **options)
        if func._schema.is_mutable:
            return return_and_correct_aliasing(func, args, kwargs, result)
        return result

    @classmethod
    def _wrap(cls, shape, like, product):
        value = Tensor._make_wrapper_subclass(cls, shape, dtype=like.dtype, device=like.device, requires_grad=False)
        value._product = product
        value._view = None
        return value
