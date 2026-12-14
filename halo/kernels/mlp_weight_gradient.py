"""BF16 MLP weight gradients for SM120 using the public cuBLASLt 13.8 ABI."""

import ctypes as ct
import logging
import weakref
from contextlib import ExitStack

import torch

logger = logging.getLogger(__name__)

# cublasLt.h and library_types.h. Only bind the ABI and algorithm version verified below.
_BF16, _FP32, _COMPUTE_FP32 = 14, 0, 68
_TRANSB, _TRANSPOSE = 4, 1
_TILE, _CUSTOM_OPTION, _STAGES = 1, 5, 6
_ALGORITHM = 67
_WORKSPACE = 32 << 20
_MIN_ROWS, _MAX_ROWS = 1536, 6144
_Algo = ct.c_uint64 * 8


class _Result(ct.Structure):
    _fields_ = [
        ("algo", _Algo),
        ("workspace", ct.c_size_t),
        ("state", ct.c_int),
        ("waves", ct.c_float),
        ("reserved", ct.c_int * 4),
    ]


def _library():
    lib = ct.CDLL("libcublasLt.so.13")
    lib.cublasLtGetVersion.restype = ct.c_size_t
    if lib.cublasLtGetVersion() != 130800 or ct.sizeof(_Result) != 96:
        return None
    ptr, integer, size = ct.c_void_p, ct.c_int, ct.c_size_t
    lib.cublasLtCreate.argtypes = [ptr]
    lib.cublasLtDestroy.argtypes = [ptr]
    lib.cublasLtMatmulDescCreate.argtypes = [ptr, integer, integer]
    lib.cublasLtMatmulDescDestroy.argtypes = [ptr]
    lib.cublasLtMatmulDescSetAttribute.argtypes = [ptr, integer, ptr, size]
    lib.cublasLtMatrixLayoutCreate.argtypes = [ptr, integer, ct.c_uint64, ct.c_uint64, ct.c_int64]
    lib.cublasLtMatrixLayoutDestroy.argtypes = [ptr]
    lib.cublasLtMatmulAlgoInit.argtypes = [ptr] + [integer] * 7 + [ptr]
    lib.cublasLtMatmulAlgoConfigSetAttribute.argtypes = [ptr, integer, ptr, size]
    lib.cublasLtMatmulAlgoCheck.argtypes = [ptr] * 8
    lib.cublasLtMatmul.argtypes = [ptr] * 14 + [size, ptr]
    return lib


def _call(fn, *args):
    status = fn(*args)
    if status:
        raise RuntimeError(f"{fn.__name__} failed with status {status}. Check the CUDA device and cuBLASLt version.")


def _resource(stack, init, destroy, *args):
    obj = ct.c_void_p()
    _call(init, ct.byref(obj), *args)
    stack.callback(destroy, obj)
    return obj


class _Projection:
    def __init__(self, lib, stream, stack, m, n, tile):
        self.lib = lib
        self.stream = stream
        self.shape = (m, n)
        self.handle = _resource(stack, lib.cublasLtCreate, lib.cublasLtDestroy)
        self.op = _resource(stack, lib.cublasLtMatmulDescCreate, lib.cublasLtMatmulDescDestroy, _COMPUTE_FP32, _FP32)
        _call(lib.cublasLtMatmulDescSetAttribute, self.op, _TRANSB, ct.byref(ct.c_int(_TRANSPOSE)), 4)
        self.algo = _Algo()
        _call(
            lib.cublasLtMatmulAlgoInit,
            self.handle,
            _COMPUTE_FP32,
            _FP32,
            _BF16,
            _BF16,
            _BF16,
            _BF16,
            _ALGORITHM,
            self.algo,
        )
        for attr, value in ((_TILE, tile), (_CUSTOM_OPTION, 30), (_STAGES, 35)):
            _call(lib.cublasLtMatmulAlgoConfigSetAttribute, self.algo, attr, ct.byref(ct.c_uint32(value)), 4)
        self.one, self.zero = ct.byref(ct.c_float(1)), ct.byref(ct.c_float(0))
        self.work = torch.empty(_WORKSPACE, device=stream.device, dtype=torch.uint8)
        self.c = self._layout(stack, n, m)
        self.inputs = stack.enter_context(ExitStack())
        self.rows = None

    def run(self, dy, x, y):
        rows = dy.size(0)
        if rows != self.rows:
            self._prepare(rows)
        _call(
            self.lib.cublasLtMatmul,
            self.handle,
            self.op,
            self.one,
            x.data_ptr(),
            self.a,
            dy.data_ptr(),
            self.b,
            self.zero,
            y.data_ptr(),
            self.c,
            y.data_ptr(),
            self.c,
            self.algo,
            self.work.data_ptr(),
            _WORKSPACE,
            self.stream.cuda_stream,
        )
        return y

    def _layout(self, stack, height, width):
        return _resource(
            stack,
            self.lib.cublasLtMatrixLayoutCreate,
            self.lib.cublasLtMatrixLayoutDestroy,
            _BF16,
            height,
            width,
            height,
        )

    def _prepare(self, rows):
        # Column-major X^T @ (dY^T)^T writes contiguous row-major dW without a transpose or padding.
        self.rows = None
        self.inputs.close()
        m, n = self.shape
        self.a = self._layout(self.inputs, n, rows)
        self.b = self._layout(self.inputs, m, rows)
        result = _Result()
        _call(
            self.lib.cublasLtMatmulAlgoCheck,
            self.handle,
            self.op,
            self.a,
            self.b,
            self.c,
            self.c,
            self.algo,
            ct.byref(result),
        )
        if result.state or result.workspace > _WORKSPACE:
            raise RuntimeError(f"cuBLASLt cannot run the BF16 MLP gradient for {rows} rows within the workspace")
        self.rows = rows


def supports_pair(x):
    """Check the retained BF16 activation before packing two projections into one gradient."""
    return (
        x.ndim == 2
        and x.size(1) == 2560
        and _MIN_ROWS <= x.size(0) <= _MAX_ROWS
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.data_ptr() % 256 == 0
        and not torch.are_deterministic_algorithms_enabled()
        and not torch.cuda.is_current_stream_capturing()
    )


def _native_gradient(dy, x, out):
    # A different stream can miss the warmed plan. Keep the original reduction geometry.
    if dy.ndim == 2 and dy.size(1) == 19456 and out is None:
        return torch.cat([torch.mm(d.contiguous().T, x) for d in dy.chunk(2, dim=1)])
    return torch.mm(dy.T, x, out=out)


class _Gradients:
    def __init__(self, lib, device, side):
        self.device = device
        self.plans = {}
        with ExitStack() as stack:
            generator = torch.Generator(device=device).manual_seed(0)
            main = torch.cuda.current_stream(device)
            for stream, m, n, tile in ((main, 9728, 2560, 409), (main, 19456, 2560, 409), (side, 2560, 9728, 497)):
                with torch.cuda.stream(stream):
                    plan = _Projection(lib, stream, stack, m, n, tile)
                    self.plans[m] = plan
                    dy = torch.randn((2049, m), generator=generator, device=device, dtype=torch.bfloat16)
                    x = torch.randn((2049, n), generator=generator, device=device, dtype=torch.bfloat16)
                    if m == 19456:
                        ref = torch.cat([torch.mm(d.contiguous().T, x) for d in dy.chunk(2, dim=1)])
                    else:
                        ref = torch.mm(dy.T, x)
                    out = plan.run(dy, x, torch.empty_like(ref))
                    if not torch.equal(ref.view(torch.int16), out.view(torch.int16)):
                        raise RuntimeError(f"BF16 cuBLASLt MLP gradient differs from torch.mm for {m} by {n}")
            self.release = weakref.finalize(self, stack.pop_all().close)

    def gradient(self, dy, x, out=None):
        # Smaller reductions can use a different BF16 accumulation order in torch.mm.
        # Keep the native product outside the range checked for both projections.
        plan = self.plans.get(dy.size(1)) if dy.ndim == 2 else None
        if (
            plan is None
            or x.shape != (dy.size(0), plan.shape[1])
            or not _MIN_ROWS <= dy.size(0) <= _MAX_ROWS
            or dy.dtype != torch.bfloat16
            or x.dtype != dy.dtype
            or x.device != self.device
            or dy.device != self.device
            or not dy.is_contiguous()
            or not x.is_contiguous()
            or dy.data_ptr() % 256
            or x.data_ptr() % 256
            or torch.is_grad_enabled()
            or torch.are_deterministic_algorithms_enabled()
            or torch.cuda.current_device() != self.device.index
            or torch.cuda.current_stream(self.device) != plan.stream
            or torch.cuda.is_current_stream_capturing()
        ):
            return _native_gradient(dy, x, out)
        y = dy.new_empty(plan.shape) if out is None else out
        if (
            y.shape != plan.shape
            or y.device != self.device
            or y.dtype != dy.dtype
            or not y.is_contiguous()
            or y.data_ptr() % 256
        ):
            return _native_gradient(dy, x, out)
        return plan.run(dy, x, y)

    def close(self):
        self.release()
        self.plans.clear()


@torch.no_grad()
def make(device, side):
    """Warm stream-local projections, or return None for an unsupported backend."""
    if (
        device.type != "cuda"
        or torch.cuda.get_device_capability(device) != (12, 0)
        or device.index != torch.cuda.current_device()
        or side.device != device
        or torch.are_deterministic_algorithms_enabled()
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    try:
        lib = _library()
    except (OSError, AttributeError) as exc:
        logger.info("Keeping torch.mm for MLP gradients because cuBLASLt is unavailable: %s", exc)
        return None
    if lib is None:
        logger.info("Keeping torch.mm for MLP gradients because the cuBLASLt ABI differs")
        return None
    gradients = _Gradients(lib, device, side)
    logger.info("Enabled cuBLASLt BF16 MLP weight gradients on %s", device)
    return gradients
