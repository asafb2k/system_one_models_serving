"""Loads bison/kernels/bison.cu: compiled once with nvcc into BISON_KERNEL_DIR (default /cache/bison), keyed by the
target architecture and the source's hash (`bison-<arch>-<hash>.so`), and called through ctypes on tensors that
already live on the GPU.

Pre-compilation at container build time:
    python -m bison.kernels build --arch sm_89 --out-dir /opt/bison/kernels

When BISON_KERNEL_STRICT=1 (production runtime image without nvcc), refuses to compile at runtime and fails loudly
if the pre-compiled .so for this architecture and this bison.cu is missing.

Every wrapper checks dtype, device, contiguity and shape of each tensor it passes down: the kernels take raw
pointers, so a wrong tensor would otherwise read or write out of bounds instead of raising.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import os
import subprocess
import threading
from pathlib import Path

import torch

SOURCE = Path(__file__).parent / "kernels" / "bison.cu"
DEFAULT_ARCH = "sm_89"
_lib = None
_lock = threading.Lock()


def kernel_hash() -> str:
    return hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:12]


def target_arch() -> str:
    """The architecture the kernels are built for: BISON_CUDA_ARCH, else this GPU's, else sm_89."""
    env_arch = os.environ.get("BISON_CUDA_ARCH", "").strip()
    if env_arch:
        return env_arch
    try:
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            return f"sm_{major}{minor}"
    except Exception:
        pass
    return DEFAULT_ARCH


def kernel_path(kernel_dir: str | Path | None = None, arch: str | None = None) -> Path:
    base = Path(kernel_dir or os.environ.get("BISON_KERNEL_DIR", "/cache/bison"))
    return base / f"bison-{arch or target_arch()}-{kernel_hash()}.so"


def compile_kernels(out_dir: str | Path | None = None, arch: str | None = None) -> Path:
    target = arch or target_arch()
    out = kernel_path(out_dir, target)
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    # --cudart shared: use the CUDA runtime PyTorch already loaded, so its stream handles are valid here.
    cmd = ["nvcc", "-O3", "-shared", "--cudart", "shared", f"-arch={target}",
           "-Wno-deprecated-gpu-targets", "-Xcompiler", "-fPIC", "-o", str(tmp), str(SOURCE)]
    subprocess.run(cmd, check=True)
    tmp.replace(out)
    return out


def _load():
    global _lib
    if _lib is not None:
        return _lib
    with _lock:
        if _lib is None:
            out = kernel_path()
            if not out.exists():
                if os.environ.get("BISON_KERNEL_STRICT", "").lower() in ("1", "true", "yes"):
                    raise RuntimeError(
                        f"BISON_KERNEL_STRICT=1: pre-compiled kernel {out} is missing "
                        f"(arch {target_arch()}, hash {kernel_hash()})"
                    )
                out = compile_kernels()
            torch.cuda.init()  # libcudart is loaded and the device context exists before the library is used
            lib = ctypes.CDLL(str(out))
            vp = ctypes.c_void_p
            ci = ctypes.c_int
            cll = ctypes.c_longlong
            cf = ctypes.c_float

            signatures = {
                "bison_dequant": [vp, vp, vp, vp, vp, ci, cll, vp],
                "bison_rmsnorm": [vp, vp, vp, ci, cll, cf, vp],
                "bison_rmsnorm_fp8": [vp, vp, vp, vp, ci, cll, cf, vp],
                "bison_resid_rmsnorm": [vp, vp, vp, vp, vp, vp, vp, vp, ci, cll, cf, vp],
                "bison_geglu_bf16": [vp, vp, ci, cll, vp],
                "bison_geglu_fp8": [vp, vp, vp, ci, cll, vp],
                "bison_quant_fp8": [vp, vp, vp, ci, cll, vp],
                "bison_qk_norm_rope": [vp, vp, vp, vp, vp, vp, vp, vp, cll, ci, ci, ci, ci, ci, cf, vp],
            }
            for name, argtypes in signatures.items():
                fn = getattr(lib, name)
                fn.argtypes, fn.restype = argtypes, ci
            _lib = lib  # published only once its signatures are set
    return _lib


# ---------------------------------------------------------------------------------------------- validation
def _rows_input(name: str, x: torch.Tensor, *, min_dims: int = 1) -> torch.Tensor:
    """The main input of a kernel: a bfloat16 CUDA tensor with a non-empty last axis. Returned contiguous (a copy
    if it was not), because the kernels index it as flat rows."""
    if not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16 or not x.is_cuda:
        raise TypeError(f"{name} expects a bfloat16 CUDA tensor")
    if x.dim() < min_dims or x.shape[-1] == 0:
        raise ValueError(f"{name}: the input needs at least {min_dims} axes and a non-empty last axis, "
                         f"got shape {tuple(x.shape)}")
    return x if x.is_contiguous() else x.contiguous()


def _vector(name: str, what: str, t: torch.Tensor | None, like: torch.Tensor, numel: int,
            optional: bool = True) -> None:
    """A weight the kernel reads `numel` bfloat16 values of: contiguous, on the input's device."""
    if t is None:
        if optional:
            return
        raise ValueError(f"{name}: {what} is required")
    if not isinstance(t, torch.Tensor) or t.dtype != torch.bfloat16:
        raise TypeError(f"{name}: {what} must be a bfloat16 tensor")
    if t.device != like.device:
        raise ValueError(f"{name}: {what} is on {t.device}, the input on {like.device}")
    if t.numel() != numel or not t.is_contiguous():
        raise ValueError(f"{name}: {what} must be contiguous with {numel} elements, got shape {tuple(t.shape)}")


def _ptr(t: torch.Tensor | None):
    return None if t is None else t.data_ptr()


def _launch(name: str, device: torch.device, fn, *args) -> None:
    with torch.cuda.device(device):
        rc = fn(*args, torch.cuda.current_stream(device).cuda_stream)
    if rc:
        raise RuntimeError(f"{name} kernel launch failed with CUDA error {rc}")


# ---------------------------------------------------------------------------------------------- kernels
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
    _launch("dequant", out.device, _load().bison_dequant, packed.data_ptr(), scale.data_ptr(), scales.data_ptr(),
            levels.data_ptr(), out.data_ptr(), bits, n_units)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor | None, eps: float, inplace: bool = False) -> torch.Tensor:
    """Gemma's RMS norm over the last axis of a bfloat16 CUDA tensor, in one pass and without float32 temporaries."""
    if x.dtype != torch.bfloat16 or not x.is_cuda:
        raise TypeError("rmsnorm expects a bfloat16 CUDA tensor")
    dim = x.shape[-1]
    _vector("rmsnorm", "the weight", weight, x, dim)
    if not x.is_contiguous():
        x, inplace = x.contiguous(), True
    out = x if inplace else torch.empty_like(x)
    if x.numel():
        _launch("rmsnorm", x.device, _load().bison_rmsnorm, x.data_ptr(), _ptr(weight), out.data_ptr(), dim,
                x.numel() // dim, eps)
    return out


def rmsnorm_fp8(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused RMSNorm + dynamic per-row FP8 E4M3 quantization -> (out_fp8 [..., dim], scale [rows, 1] fp32)."""
    x = _rows_input("rmsnorm_fp8", x)
    dim = x.shape[-1]
    _vector("rmsnorm_fp8", "the weight", weight, x, dim)
    rows = x.numel() // dim
    out_fp8 = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    scale = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    if rows > 0:
        _launch("rmsnorm_fp8", x.device, _load().bison_rmsnorm_fp8, x.data_ptr(), _ptr(weight), out_fp8.data_ptr(),
                scale.data_ptr(), dim, rows, eps)
    return out_fp8, scale


def resid_rmsnorm(
    h: torch.Tensor,
    y: torch.Tensor,
    post_weight: torch.Tensor | None,
    eps: float,
    *,
    scalar: torch.Tensor | None = None,
    next_weight: torch.Tensor | None = None,
    next_mode: str | None = None,  # None | "bf16" | "fp8"
):
    """Fused h += rmsnorm(y, post_weight); if scalar: h *= scalar; optionally computes next RMSNorm of h.

    h is updated in place, so it must be contiguous (a copy would be updated instead).

    Returns:
      - None if next_mode is None
      - out_bf16 if next_mode == "bf16"
      - (out_fp8, scale_fp32) if next_mode == "fp8"
    """
    if next_mode not in (None, "bf16", "fp8"):
        raise ValueError(f"resid_rmsnorm: next_mode must be None, 'bf16' or 'fp8', got {next_mode!r}")
    for name, t in (("h", h), ("y", y)):
        if not isinstance(t, torch.Tensor) or t.dtype != torch.bfloat16 or not t.is_cuda:
            raise TypeError(f"resid_rmsnorm expects bfloat16 CUDA tensors, {name} is not one")
    if h.shape != y.shape or h.device != y.device or h.dim() < 1 or h.shape[-1] == 0:
        raise ValueError(f"resid_rmsnorm: h {tuple(h.shape)} on {h.device} and y {tuple(y.shape)} on {y.device} "
                         "must match and have a non-empty last axis")
    if not h.is_contiguous() or not y.is_contiguous():
        raise ValueError("resid_rmsnorm expects contiguous h and y")
    dim = h.shape[-1]
    _vector("resid_rmsnorm", "post_weight", post_weight, h, dim)
    _vector("resid_rmsnorm", "next_weight", next_weight, h, dim)
    _vector("resid_rmsnorm", "scalar", scalar, h, 1)
    if next_weight is not None and next_mode is None:
        raise ValueError("resid_rmsnorm: next_weight needs next_mode")
    rows = h.numel() // dim
    next_bf16 = torch.empty_like(h) if next_mode == "bf16" else None
    next_fp8 = torch.empty(h.shape, dtype=torch.float8_e4m3fn, device=h.device) if next_mode == "fp8" else None
    scale = torch.empty((rows, 1), dtype=torch.float32, device=h.device) if next_mode == "fp8" else None
    if rows > 0:
        _launch("resid_rmsnorm", h.device, _load().bison_resid_rmsnorm, h.data_ptr(), y.data_ptr(),
                _ptr(post_weight), _ptr(next_weight), _ptr(next_bf16), _ptr(next_fp8), _ptr(scale), _ptr(scalar),
                dim, rows, eps)
    if next_mode == "bf16":
        return next_bf16
    if next_mode == "fp8":
        return next_fp8, scale
    return None


def _gate_up(name: str, gate_up: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    gate_up = _rows_input(name, gate_up)
    if gate_up.shape[-1] % 2:
        raise ValueError(f"{name}: the last axis holds gate and up halves, so it must be even, "
                         f"got {gate_up.shape[-1]}")
    inter = gate_up.shape[-1] // 2
    return gate_up, inter, gate_up.numel() // (2 * inter)


def geglu_bf16(gate_up: torch.Tensor) -> torch.Tensor:
    """Fused gelu_tanh(gate) * up on split-half [rows, 2*inter] BF16 -> [rows, inter] BF16."""
    gate_up, inter, rows = _gate_up("geglu_bf16", gate_up)
    out = torch.empty((*gate_up.shape[:-1], inter), dtype=torch.bfloat16, device=gate_up.device)
    if rows > 0:
        _launch("geglu_bf16", gate_up.device, _load().bison_geglu_bf16, gate_up.data_ptr(), out.data_ptr(), inter,
                rows)
    return out


def geglu_fp8(gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused gelu_tanh(gate) * up + dynamic per-row FP8 E4M3 quant -> (out_fp8 [rows, inter], scale [rows, 1])."""
    gate_up, inter, rows = _gate_up("geglu_fp8", gate_up)
    out = torch.empty((*gate_up.shape[:-1], inter), dtype=torch.float8_e4m3fn, device=gate_up.device)
    scale = torch.empty((rows, 1), dtype=torch.float32, device=gate_up.device)
    if rows > 0:
        _launch("geglu_fp8", gate_up.device, _load().bison_geglu_fp8, gate_up.data_ptr(), out.data_ptr(),
                scale.data_ptr(), inter, rows)
    return out, scale


def quant_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-row BF16 -> FP8 E4M3 quantization -> (out_fp8, scale [rows, 1] fp32)."""
    x = _rows_input("quant_fp8", x)
    dim = x.shape[-1]
    rows = x.numel() // dim
    out = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    scale = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    if rows > 0:
        _launch("quant_fp8", x.device, _load().bison_quant_fp8, x.data_ptr(), out.data_ptr(), scale.data_ptr(), dim,
                rows)
    return out, scale


def qk_norm_rope(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_heads: int,
    kv_heads: int,
    hd: int,
    *,
    has_v: bool,
    k_eq_v: bool,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused per-head QK-Norm + optional k_eq_v V-Norm + RoPE from fused QKV/QK output -> (q, k, v).

    qkv is [rows, (q_heads + kv_heads + (kv_heads if has_v)) * hd]; cos and sin are [rows, hd]."""
    name = "qk_norm_rope"
    qkv = _rows_input(name, qkv, min_dims=2)
    if qkv.dim() != 2:
        raise ValueError(f"{name}: qkv must be [rows, heads * head_dim], got shape {tuple(qkv.shape)}")
    if q_heads < 1 or kv_heads < 1 or hd < 2 or hd % 2:
        raise ValueError(f"{name}: needs at least one head of each kind and an even head size, got "
                         f"{q_heads} query heads, {kv_heads} key heads of size {hd}")
    if has_v and k_eq_v:
        raise ValueError(f"{name}: the values are either their own heads (has_v) or the keys (k_eq_v), not both")
    rows = qkv.shape[0]
    width = (q_heads + kv_heads + (kv_heads if has_v else 0)) * hd
    if qkv.shape[1] != width:
        raise ValueError(f"{name}: qkv has {qkv.shape[1]} columns, the head layout needs {width}")
    _vector(name, "q_norm_w", q_norm_w, qkv, hd, optional=False)
    _vector(name, "k_norm_w", k_norm_w, qkv, hd, optional=False)
    for what, t in (("cos", cos), ("sin", sin)):
        if not isinstance(t, torch.Tensor) or t.device != qkv.device or tuple(t.shape) != (rows, hd):
            raise ValueError(f"{name}: {what} must be [{rows}, {hd}] on {qkv.device}, got "
                             f"{tuple(getattr(t, 'shape', ()))} on {getattr(t, 'device', None)}")
    cos = cos.to(torch.bfloat16).contiguous()
    sin = sin.to(torch.bfloat16).contiguous()
    q_out = torch.empty((rows, q_heads, hd), dtype=torch.bfloat16, device=qkv.device)
    k_out = torch.empty((rows, kv_heads, hd), dtype=torch.bfloat16, device=qkv.device)
    v_out = torch.empty((rows, kv_heads, hd), dtype=torch.bfloat16, device=qkv.device)
    if rows > 0:
        _launch(name, qkv.device, _load().bison_qk_norm_rope, qkv.data_ptr(), q_norm_w.data_ptr(),
                k_norm_w.data_ptr(), cos.data_ptr(), sin.data_ptr(), q_out.data_ptr(), k_out.data_ptr(),
                v_out.data_ptr(), rows, q_heads, kv_heads, hd, int(has_v), int(k_eq_v), eps)
    return q_out, k_out, v_out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bison.kernels", description="Pre-compile or inspect bison CUDA kernels.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="Compile bison.cu into a target directory.")
    b.add_argument("--arch", default=DEFAULT_ARCH, help="Target GPU arch (default: sm_89 for L40S/4090)")
    b.add_argument("--out-dir", default=None, help="Output directory (default: $BISON_KERNEL_DIR or /cache/bison)")
    sub.add_parser("hash", help="Print the short sha256 hash of bison.cu.")
    args = ap.parse_args(argv)
    if args.cmd == "hash":
        print(kernel_hash())
        return 0
    out = compile_kernels(args.out_dir, args.arch)
    print(f"compiled {out} (arch={args.arch}, hash={kernel_hash()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
