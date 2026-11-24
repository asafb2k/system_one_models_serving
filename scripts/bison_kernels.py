"""Loads scripts/kernels/bison.cu: compiled once with nvcc into BISON_KERNEL_DIR (default /cache/bison), keyed by
the source's hash, and called through ctypes on tensors that already live on the GPU."""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import threading
from pathlib import Path

import torch

SOURCE = Path(__file__).parent / "kernels" / "bison.cu"
_lib = None
_lock = threading.Lock()


def _load():
    global _lib
    if _lib is not None:
        return _lib
    with _lock:
        if _lib is None:
            src = SOURCE.read_bytes()
            out = Path(os.environ.get("BISON_KERNEL_DIR", "/cache/bison")) \
                / f"bison-{hashlib.sha256(src).hexdigest()[:12]}.so"
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_suffix(f".{os.getpid()}.tmp")
                # --cudart shared: use the CUDA runtime PyTorch already loaded, so its stream handles are valid here.
                subprocess.run(["nvcc", "-O3", "-shared", "--cudart", "shared", "-Wno-deprecated-gpu-targets",
                                "-Xcompiler", "-fPIC", "-o", str(tmp), str(SOURCE)], check=True)
                tmp.replace(out)
            torch.cuda.init()  # libcudart is loaded and the device context exists before the library is used
            lib = ctypes.CDLL(str(out))
            lib.bison_dequant.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_longlong, ctypes.c_void_p]
            lib.bison_dequant.restype = ctypes.c_int
            lib.bison_rmsnorm.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_longlong, ctypes.c_float,
                                                                 ctypes.c_void_p]
            lib.bison_rmsnorm.restype = ctypes.c_int
            _lib = lib  # published only once its signatures are set
    return _lib


def dequant(packed: torch.Tensor, scale: torch.Tensor, scales: torch.Tensor, levels: torch.Tensor, out: torch.Tensor,
            bits: int) -> None:
    """out (bfloat16, flat or not, contiguous) <- levels[codes] * scales[scale]. All tensors on one CUDA device."""
    n_units = out.numel() // 8
    if (packed.dtype, scale.dtype, scales.dtype, levels.dtype, out.dtype) != (
            torch.uint8, torch.uint8, torch.float32, torch.float32, torch.bfloat16):
        raise TypeError("dequant expects uint8 codes and scale codes, float32 tables and a bfloat16 output")
    if out.numel() % 64 or packed.numel() != n_units * bits or scale.numel() * 8 != n_units or out.data_ptr() % 8:
        raise ValueError("dequant: sizes or alignment do not match the format")
    if not all(t.is_contiguous() for t in (out, packed, scale, scales, levels)) \
            or levels.numel() != 2 ** bits or scales.numel() != 256:
        raise ValueError("dequant: tensors must be contiguous, with 2**bits levels and 256 scales")
    if not 1 <= bits <= 8 or not out.is_cuda or any(t.device != out.device for t in (packed, scale, scales, levels)):
        raise ValueError("dequant: bits must be 1..8 and all tensors on the same CUDA device")
    with torch.cuda.device(out.device):
        rc = _load().bison_dequant(packed.data_ptr(), scale.data_ptr(), scales.data_ptr(), levels.data_ptr(),
                                   out.data_ptr(), bits, n_units, torch.cuda.current_stream(out.device).cuda_stream)
    if rc:
        raise RuntimeError(f"dequant kernel launch failed with CUDA error {rc}")


def rmsnorm(x: torch.Tensor, weight: torch.Tensor | None, eps: float, inplace: bool = False) -> torch.Tensor:
    """Gemma's RMS norm over the last axis of a bfloat16 CUDA tensor, in one pass and without float32 temporaries."""
    if x.dtype != torch.bfloat16 or not x.is_cuda:
        raise TypeError("rmsnorm expects a bfloat16 CUDA tensor")
    dim = x.shape[-1]
    if weight is not None and (weight.dtype != torch.bfloat16 or weight.device != x.device
                               or weight.numel() != dim or not weight.is_contiguous()):
        raise ValueError("rmsnorm: the weight must be a contiguous bfloat16 vector of the last axis, on x's device")
    if not x.is_contiguous():
        x, inplace = x.contiguous(), True
    out = x if inplace else torch.empty_like(x)
    if x.numel():
        with torch.cuda.device(x.device):
            rc = _load().bison_rmsnorm(x.data_ptr(), None if weight is None else weight.data_ptr(), out.data_ptr(),
                                       dim, x.numel() // dim, eps, torch.cuda.current_stream(x.device).cuda_stream)
        if rc:
            raise RuntimeError(f"rmsnorm kernel launch failed with CUDA error {rc}")
    return out
