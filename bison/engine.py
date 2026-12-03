"""StreamDecisionEngine: bison-1 (31B, Gemma 4, text and images) optimized for NVIDIA L40S (48 GB, sm_89) & RTX 4090.

bison-1's BF16 weights are 61 GiB. A decision is one forward sweep over the layers and never an autoregressive loop:
the prefill and every question branch go through layer i before layer i+1, so each layer's weights are needed once per
request, however many questions it has. Three weight backends follow from that (one WeightBackend each):

  FP8Backend, Format 3 (AWS g6e / L40S 48 GB, self-contained):
    `fp8_mix`  (~36.8 GiB)  Fused `qkv`/`qk` in exact BF16 (protects Q/K attention logits); `o`, fused `gate_up`,
                            and `down` in per-row FP8 E4M3 running natively on sm_89 FP8 Tensor Cores (~1.7x GEMM
                            speedup). Untouched BF16 token embedding & vision tower resident in VRAM.
    `fp8_fast` (~31.8 GiB)  All 4 fused decoder matrices in per-row FP8 E4M3 (~2.0x GEMM speedup, ~13 GiB free VRAM).
    Both use fused CUDA kernels (bison/kernels/bison.cu: rmsnorm_fp8, resid_rmsnorm, geglu_fp8, quant_fp8,
    qk_norm_rope) and Triton/LSE attention (bison/attn.py). On a 24 GB GPU, overflow FP8 layers stream from
    pinned host RAM automatically while executing bit-identical FP8 GPU math for local validation.

  CodebookBackend (`quant_dir` Format 2 `q5` or Format 3 `q8_exact`):
    Packed 5-bit (~18.3 GiB) or 8-bit (~32.9 GiB, ~42 dB SNR) Lloyd-Max codes expanded half a layer at a time into a
    BF16 scratch buffer.

  BF16StreamBackend (`quant_dir=None`):
    Released BF16 weights. As many layers as fit stay in VRAM; the rest stream from pinned host RAM on a 2nd stream.

The knobs that trade memory for speed are the fields of RUNTIME (an EngineRuntimeConfig).
"""
from __future__ import annotations

import bisect
import gc
import hashlib
import json
import logging
import math
import os
import sys
import threading
import time
import types
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from qev import media as mmedia
from qev import readout as ro
from qev.calibrate import Calibration
from qev.engine import BranchResult, DecisionEngine, EngineInfo
from qev.prompt import DEFAULT_STYLE, build_messages

from . import kernels as bison_kernels
from .checkpoint import FIELDS, OVERRIDES_KEY, VISION_FIELDS, VISION_PREFIX, Shards, decoder_prefix
from .vision_cache import VisionCache

try:
    from . import attn as _bison_attn
except Exception:  # no Triton and no torch attention ops to fall back on: the engine's own SDPA paths run
    _bison_attn = None

log = logging.getLogger("bison.engine")
GIB = 2**30
MIB = 2**20
PARTS = (("q", "k", "v", "o"), ("gate", "up", "down"))  # what a codebook layer expands together
VISION_MASKS = ("base", "causal")
PREFIX_MARK = "QEV_PREFIX_MARK"
FP8_PRESETS = ("fp8_mix", "fp8_fast")
RESIDENT_EMBED_VRAM = 38 * GIB  # cards from this size up keep the BF16 token embedding and a large vision cache


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    return default if raw is None or raw == "" else raw.strip().lower() not in ("0", "false", "no", "off")


@dataclass
class EngineRuntimeConfig:
    """Knobs of the sweep. They bound temporaries or pick a code path; none changes a result beyond rounding.

    The engine reads the module's RUNTIME instance at every use, so a field can be changed while the process
    runs (the parity checks shrink the chunk sizes to force every chunked path on a tiny model). The old
    module-level names (ELEMENTS, GROUP_BYTES, FULL_QUERY_ROWS, KERNEL_NORM, USE_FAST_ATTN, VISION_ELEMENTS)
    still read and write these fields."""

    elements: int = 2**25         # temporaries are built in row chunks of about this many elements
    group_bytes: int = 2**28      # cap on what one batch of suffixes materializes in a sliding layer
    full_query_rows: int = 4096   # prefix rows per full-attention call (4096 fits comfortably on L40S)
    kernel_norm: bool = True      # bfloat16 norms on the GPU run as one fused kernel (bison/kernels/bison.cu)
    fast_attn: bool = True        # FP8 layers attend with the Triton kernels of bison/attn.py
    vision_elements: int = 2**27  # the vision tower batches same-sized images up to this many MLP activations

    @classmethod
    def from_env(cls) -> "EngineRuntimeConfig":
        return cls(fast_attn=_env_flag("BISON_FAST_ATTN", True))


RUNTIME = EngineRuntimeConfig.from_env()
_LEGACY_KNOBS = {"ELEMENTS": "elements", "GROUP_BYTES": "group_bytes", "FULL_QUERY_ROWS": "full_query_rows",
                 "KERNEL_NORM": "kernel_norm", "USE_FAST_ATTN": "fast_attn", "VISION_ELEMENTS": "vision_elements"}


class Streamer:
    """Stages streamed layers from pinned host RAM onto the GPU ahead of use, on its own CUDA stream.

    A layer is one flat tensor (streamed BF16: copied into one of `n_slots` staging buffers allocated once) or a
    dict of tensors (FP8 layers: staged with their own allocations, at most `n_slots` layers at a time). Layers are
    used in ascending order, once per sweep, and the next ones are copied while the current one computes."""

    def __init__(self, host: dict, device: torch.device, n_slots: int = 2):
        self.host, self.order, self.device, self.n_slots = host, sorted(host), device, n_slots
        self.flat = all(torch.is_tensor(v) for v in host.values())
        self.slots: list[torch.Tensor] = []
        self.copy_stream = torch.cuda.Stream(device) if self.order and device.type == "cuda" else None
        if self.order and self.flat and self.copy_stream is not None:
            size = max(t.numel() for t in host.values())
            dtype = next(iter(host.values())).dtype
            self.slots = [torch.empty(size, dtype=dtype, device=device) for _ in range(n_slots)]
        self.reset()

    def reset(self) -> None:
        """Forget what is staged and start again from the first layer (also after a sweep that failed)."""
        if self.copy_stream is not None:
            torch.cuda.synchronize(self.device)
        self.free, self.staged, self.cursor = deque(range(self.n_slots)), {}, 0
        self._fill(None)

    def close(self) -> None:
        if self.copy_stream is not None:
            self.copy_stream.synchronize()
        self.staged = {}

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _fill(self, after) -> None:
        if self.copy_stream is None:
            return
        while self.free and self.order:
            i = self.order[self.cursor % len(self.order)]
            if i in self.staged:
                return
            self.cursor += 1
            s, src = self.free.popleft(), self.host[i]
            with torch.cuda.stream(self.copy_stream):
                if after is not None:
                    self.copy_stream.wait_event(after)
                if self.flat:
                    self.slots[s][: src.numel()].copy_(src, non_blocking=True)
                    payload = self.slots[s]
                else:
                    payload = {k: v.to(self.device, non_blocking=True) for k, v in src.items()}
                self.staged[i] = (s, payload, self.copy_stream.record_event())

    def acquire(self, i: int):
        """Layer i on the GPU: the staging buffer it was copied into, or its dict of tensors."""
        if self.copy_stream is None:  # no GPU: nothing is staged
            src = self.host[i]
            return src if self.flat else {k: v.to(self.device) for k, v in src.items()}
        _, payload, ready = self.staged[i]
        cur = torch.cuda.current_stream(self.device)
        cur.wait_event(ready)
        if not self.flat:
            for v in payload.values():
                v.record_stream(cur)  # allocated on the copy stream, used and freed on this one
        return payload

    def release(self, i: int) -> None:
        if i not in self.staged:
            return
        s, _, _ = self.staged.pop(i)
        done = torch.cuda.current_stream(self.device).record_event()
        self.free.append(s)
        self._fill(done)


def _spread(n_layers: int, r: int) -> set[int]:
    """r of n_layers layer indices, evenly spread, so resident and streamed layers alternate."""
    r = max(0, min(n_layers, r))
    return {i for i in range(n_layers) if (i + 1) * r // n_layers > i * r // n_layers}


class WeightBackend:
    """Where the decoder layers' weights live, and how layer i runs with them."""

    preset = "bf16"
    resident_layers = 0   # layers whose weights stay in VRAM
    resident_gib = 0.0
    streamed_gib = 0.0    # weights kept in pinned host RAM and copied in for every sweep

    def run_layer(self, model: "StreamModel", i: int, h: torch.Tensor, c: "_Ctx") -> torch.Tensor:
        raise NotImplementedError

    def reset(self) -> None:
        """Called after a sweep that raised, before the next one."""

    def close(self) -> None:
        """Called once, when the engine shuts down."""


def _fp8_linear(x_fp8: torch.Tensor, x_scale: torch.Tensor, w_fp8: torch.Tensor,
                w_scale: torch.Tensor) -> torch.Tensor:
    """Rowwise FP8 E4M3 GEMM via torch._scaled_mm(..., use_fast_accum=True) -> BF16 [M, N].

    PyTorch 2.8's sm_89 rowwise _scaled_mm requires M to be a multiple of 16 (K and N are already multiples of 256).
    Pads M to the next multiple of 16 only when needed (max 15 rows).
    """
    m = x_fp8.shape[0]
    w_t = w_fp8.t()  # column-major view [K, N]
    sb = w_scale.view(1, -1)
    rem = m & 15
    if rem == 0:
        return torch._scaled_mm(x_fp8, w_t, scale_a=x_scale, scale_b=sb,
                                out_dtype=torch.bfloat16, use_fast_accum=True)
    pad = 16 - rem
    xp = torch.empty((m + pad, x_fp8.shape[1]), dtype=torch.float8_e4m3fn, device=x_fp8.device)
    xp[:m].copy_(x_fp8)
    xp[m:].zero_()
    sp = torch.ones((m + pad, 1), dtype=torch.float32, device=x_scale.device)
    sp[:m].copy_(x_scale)
    out = torch._scaled_mm(xp, w_t, scale_a=sp, scale_b=sb, out_dtype=torch.bfloat16, use_fast_accum=True)
    return out[:m]


class FP8Backend(WeightBackend):
    """Format-3 pre-fused FP8 (`fp8_mix` or `fp8_fast`) decoder layers.

    On L40S (48 GB), all 60 layers reside 100% in VRAM. On smaller GPUs (e.g. 24 GB RTX 4090), overflow layers stay
    in pinned host RAM and stream ahead on a second CUDA stream so the exact same FP8 GPU math runs everywhere.
    """

    def __init__(self, quant_dir: str | Path, meta: dict, device: torch.device,
                 resident_layers: int | None = None, vram_reserve_gib: float = 5.0, n_slots: int = 2):
        from safetensors.torch import load_file

        d = Path(quant_dir)
        self.preset: str = meta["preset"]
        self.n_layers: int = int(meta["n_layers"])
        self.device = device
        self.bits = 8
        sizes = [(d / f"layer_{i:02d}.safetensors").stat().st_size for i in range(self.n_layers)]
        if resident_layers is None:
            free = torch.cuda.mem_get_info(device)[0] if device.type == "cuda" else None
            resident_layers = self.plan_resident(sizes, free, vram_reserve_gib, n_slots)
        resident_set = _spread(self.n_layers, resident_layers)

        self.gpu: dict[int, dict[str, torch.Tensor]] = {}
        host: dict[int, dict[str, torch.Tensor]] = {}
        res_bytes = host_bytes = 0
        for i in range(self.n_layers):
            fpath = str(d / f"layer_{i:02d}.safetensors")
            td = load_file(fpath, device=str(device) if i in resident_set else "cpu")
            for k, v in list(td.items()):
                if k.endswith(".scale") and v.dtype != torch.float32:
                    td[k] = v.float()
            nbytes = sum(t.numel() * t.element_size() for t in td.values())
            if i in resident_set:
                self.gpu[i] = td
                res_bytes += nbytes
            else:
                host[i] = {k: v.pin_memory() if device.type == "cuda" else v for k, v in td.items()}
                host_bytes += nbytes

        self.streamer = Streamer(host, device, n_slots=n_slots)
        self.resident_layers = len(self.gpu)
        self.resident_gib = res_bytes / GIB
        self.streamed_gib = host_bytes / GIB

    @staticmethod
    def plan_resident(sizes: list[int], free_bytes: int | None, vram_reserve_gib: float, n_slots: int = 2) -> int:
        """How many layers stay in VRAM, from the exact size of every layer file.

        All of them when their sum fits what is free minus the reserve (the L40S case): nothing is streamed, so
        no staging memory is set aside. Otherwise room for `n_slots` staged layers comes off the budget first and
        the largest evenly spread set that fits is resident."""
        n = len(sizes)
        if free_bytes is None:  # not a GPU
            return n
        budget = free_bytes - vram_reserve_gib * GIB
        if sum(sizes) <= budget:
            return n
        budget -= n_slots * max(sizes, default=0)
        for r in range(n - 1, 0, -1):
            if sum(sizes[i] for i in _spread(n, r)) <= budget:
                return r
        return 0

    def run_layer(self, model: "StreamModel", i: int, h: torch.Tensor, c: "_Ctx") -> torch.Tensor:
        if i in self.gpu:
            return model._layer_fp8(i, self.gpu[i], h, c)
        w = self.streamer.acquire(i)
        try:
            return model._layer_fp8(i, w, h, c)
        finally:
            del w
            self.streamer.release(i)

    def reset(self) -> None:
        self.streamer.reset()

    def close(self) -> None:
        self.streamer.close()


class CodebookBackend(WeightBackend):
    """Codebook layers resident in VRAM as packed codes (Format 2 `q5` or Format 3 `q8_exact`), expanded half a
    layer at a time into one BF16 scratch buffer."""

    def __init__(self, quant_dir: str | Path, layouts, device: torch.device, meta: dict | None = None):
        from safetensors.torch import load_file

        d = Path(quant_dir)
        meta = meta or json.loads((d / "quant.json").read_text())
        fmt = meta.get("format")
        if fmt not in (2, 3):
            raise ValueError(f"{quant_dir} has unsupported format {fmt}: rebuild with python -m bison.quant build")
        self.format = fmt
        self.preset = meta.get("preset") or f"q{meta['bits']}"
        self.bits, self.expand = meta["bits"], bison_kernels.dequant
        self.levels = torch.tensor(meta["levels"], dtype=torch.float32, device=device)
        self.layers = [load_file(str(d / f"layer_{i:02d}.safetensors"), device=str(device))
                       for i in range(len(layouts))]
        self.shapes = [{name: shape for name, _, shape in lay} for lay in layouts]
        self.slot = torch.empty(max(sum(math.prod(sh[name]) for name in part if name in sh)
                                    for sh in self.shapes for part in PARTS), dtype=torch.bfloat16, device=device)
        self.has_quant_embed = (d / "embed.safetensors").exists()
        extra_tensors = []
        if self.has_quant_embed:
            emb = load_file(str(d / "embed.safetensors"), device=str(device))
            self.vocab, self.hidden = meta["embed_shape"]
            self.emb_bits, self.emb_lut = meta["embed_bits"], emb["lut"]
            self.emb_levels = torch.tensor(meta["embed_levels"], dtype=torch.float32, device=device)
            self.emb_codes, self.emb_scale = emb["codes"].view(self.vocab, -1), emb["scale"].view(self.vocab, -1)
            extra_tensors.append(emb)
        else:
            self.vocab, self.hidden = meta["embed_shape"]
        self.resident_layers = len(self.layers)
        self.resident_gib = sum(t.numel() * t.element_size() for group in self.layers + extra_tensors
                                for t in group.values()) / GIB

    def weights(self, i: int, part: int) -> dict[str, torch.Tensor]:
        """The tensors of half a layer (PARTS[part]); the matrices are views of the scratch buffer, valid until
        the next call."""
        stored, shapes, off = self.layers[i], self.shapes[i], 0
        out = {name: t for name, t in stored.items() if "." not in name}
        for name in PARTS[part]:
            if name in shapes:
                view = self.slot[off: off + math.prod(shapes[name])]
                self.expand(stored[name + ".codes"], stored[name + ".scale"], stored[name + ".lut"], self.levels,
                            view, self.bits)
                out[name] = view.view(shapes[name])
                off += view.numel()
        return out

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        out = torch.empty((ids.shape[0], self.hidden), dtype=torch.bfloat16, device=ids.device)
        self.expand(self.emb_codes[ids].reshape(-1), self.emb_scale[ids].reshape(-1), self.emb_lut, self.emb_levels,
                    out, self.emb_bits)
        return out

    def run_layer(self, model: "StreamModel", i: int, h: torch.Tensor, c: "_Ctx") -> torch.Tensor:
        return model._layer(i, h, c, lambda part: self.weights(i, part))


class BF16StreamBackend(WeightBackend):
    """Released BF16 layers, one flat buffer each: as many as fit stay in VRAM, the rest are pinned in host RAM
    and copied into staging slots ahead of use."""

    def __init__(self, shards: Shards, prefix: str, layouts: list, dtype: torch.dtype, device: torch.device,
                 resident_layers: int | None = None, vram_reserve_gib: float = 5.0, n_slots: int = 2):
        self.layouts, self.device = layouts, device
        t0 = time.perf_counter()
        item = torch.empty((), dtype=dtype).element_size()
        numel = [sum(math.prod(shape) for _, _, shape in lay) for lay in layouts]
        n = len(layouts)
        if resident_layers is None:
            free = torch.cuda.mem_get_info(device)[0] if device.type == "cuda" else 0
            budget = free - vram_reserve_gib * GIB - n_slots * max(numel) * item
            resident_layers = max(0, min(n, int(budget // (sum(numel) / n * item))))
        resident = _spread(n, resident_layers)

        keys = dict(FIELDS)
        self.gpu: dict[int, dict[str, torch.Tensor]] = {}
        host: dict[int, torch.Tensor] = {}
        for i in range(n):
            if i in resident:
                buf = torch.empty(numel[i], dtype=dtype, device=device)
            else:
                buf = torch.empty(numel[i], dtype=dtype, pin_memory=device.type == "cuda")
            for name, off, _ in layouts[i]:
                t = shards.get(f"{prefix}layers.{i}.{keys[name]}")
                if t.dtype != dtype:
                    raise ValueError(f"layer {i} {name} is {t.dtype}, expected {dtype}")
                buf[off: off + t.numel()].copy_(t.reshape(-1))
                del t
            if i in resident:
                self.gpu[i] = self.views(buf, i)
            else:
                host[i] = buf
            if (i + 1) % 10 == 0:
                log.info("loaded %d/%d layers (%.0fs)", i + 1, n, time.perf_counter() - t0)
        self.streamer = Streamer(host, device, n_slots=n_slots)
        self.resident_layers = len(self.gpu)
        self.resident_gib = sum(numel[i] for i in resident) * item / GIB
        self.streamed_gib = sum(numel[i] for i in host) * item / GIB

    def views(self, buf: torch.Tensor, i: int) -> dict[str, torch.Tensor]:
        return {name: buf[off: off + math.prod(shape)].view(shape) for name, off, shape in self.layouts[i]}

    def run_layer(self, model: "StreamModel", i: int, h: torch.Tensor, c: "_Ctx") -> torch.Tensor:
        if i in self.gpu:
            w = self.gpu[i]
            return model._layer(i, h, c, lambda part: w)
        w = self.views(self.streamer.acquire(i), i)
        h = model._layer(i, h, c, lambda part: w)
        self.streamer.release(i)
        return h

    def reset(self) -> None:
        self.streamer.reset()

    def close(self) -> None:
        self.streamer.close()


def _rms(x: torch.Tensor, weight: torch.Tensor | None, eps: float, inplace: bool = False) -> torch.Tensor:
    if RUNTIME.kernel_norm and x.is_cuda and x.dtype == torch.bfloat16:
        return bison_kernels.rmsnorm(x, weight, eps, inplace)
    xf = x.float()
    y = xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + eps, -0.5)
    if weight is not None:
        y = y * weight.float()
    return y.type_as(x)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _rows(n_per_row: int) -> int:
    return max(1, RUNTIME.elements // n_per_row)


class VisionTower:
    """The Gemma 4 vision encoder with its projection into the decoder's embedding space (always untouched BF16)."""

    PREFIX = VISION_PREFIX

    def __init__(self, shards: Shards, config, device: torch.device, dtype: torch.dtype, resident: bool,
                 from_base: bool = False):
        from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionRotaryEmbedding

        vc = config.vision_config
        if vc.use_clipped_linears or vc.hidden_activation != "gelu_pytorch_tanh" or not vc.standardize:
            raise ValueError("clipped linears, other activations and unstandardized vision outputs are not implemented")
        if vc.num_key_value_heads != vc.num_attention_heads or vc.head_dim % 4:
            raise ValueError("the vision tower needs one KV head per head and a head size divisible by 4")
        self.device, self.dtype, self.eps = device, dtype, vc.rms_norm_eps
        self.heads, self.hd, self.hidden, self.width = vc.num_attention_heads, vc.head_dim, vc.hidden_size, \
            vc.intermediate_size
        self.n_layers, self.patch, self.kernel = vc.num_hidden_layers, vc.patch_size, vc.pooling_kernel_size
        self.rope = Gemma4VisionRotaryEmbedding(vc)

        if from_base:
            names = [("input_proj", "vision.input_proj"), ("std_bias", "vision.std_bias"),
                     ("std_scale", "vision.std_scale"), ("out_proj", "vision.out_proj")]
            names += [(f"{i}.{name}", f"vision.{i}.{name}")
                      for i in range(self.n_layers) for name, _ in VISION_FIELDS]
            table_key = "vision.position_embedding_table"
        else:
            names = [("input_proj", self.PREFIX + "patch_embedder.input_proj.weight"),
                     ("std_bias", self.PREFIX + "std_bias"), ("std_scale", self.PREFIX + "std_scale"),
                     ("out_proj", "model.embed_vision.embedding_projection.weight")]
            names += [(f"{i}.{name}", f"{self.PREFIX}encoder.layers.{i}.{key}")
                      for i in range(self.n_layers) for name, key in VISION_FIELDS]
            table_key = self.PREFIX + "patch_embedder.position_embedding_table"

        self.layout, off = [], 0
        for name, key in names:
            shape = shards.shape(key)
            self.layout.append((name, key, off, shape))
            off += math.prod(shape)
        self.host = torch.empty(off, dtype=dtype, pin_memory=device.type == "cuda" and not resident)
        for name, key, off, shape in self.layout:
            t = shards.get(key)
            if t.dtype != dtype:
                raise ValueError(f"vision tensor {key} is {t.dtype}, expected {dtype}")
            self.host[off: off + t.numel()].copy_(t.reshape(-1))
        self.table = shards.get(table_key)
        self.gib = self.host.numel() * self.host.element_size() / GIB
        self.gpu = None
        if resident:
            self.gpu, self.host = self.host.to(device), None

    def _layer(self, w: dict, i: int, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, n, _ = h.shape
        x = _rms(h, w[f"{i}.in_norm"], self.eps)

        def heads(name: str, rotate: bool) -> torch.Tensor:
            t = _rms(F.linear(x, w[f"{i}.{name}"]).view(bsz, n, self.heads, self.hd),
                     w.get(f"{i}.{name}_norm"), self.eps)
            if rotate:
                t = t.view(bsz, n, self.heads, 2, self.hd // 2)
                t = (t * cos + _rotate_half(t) * sin).view(bsz, n, self.heads, self.hd)
            return t.transpose(1, 2)

        a = F.scaled_dot_product_attention(heads("q", True), heads("k", True), heads("v", False), scale=1.0)
        a = F.linear(a.transpose(1, 2).reshape(bsz, n, self.heads * self.hd), w[f"{i}.o"])
        h = h + _rms(a, w[f"{i}.post_attn_norm"], self.eps)
        x = _rms(h, w[f"{i}.pre_ff_norm"], self.eps)
        m = F.gelu(F.linear(x, w[f"{i}.gate"]), approximate="tanh").mul_(F.linear(x, w[f"{i}.up"]))
        return h + _rms(F.linear(m, w[f"{i}.down"]), w[f"{i}.post_ff_norm"], self.eps)

    def _encode(self, w: dict, pixels: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        dev, k = self.device, self.kernel
        xs, ys = torch.arange(cols).repeat(rows), torch.arange(rows).repeat_interleave(cols)
        pos = (self.table[0][xs].to(self.dtype) + self.table[1][ys].to(self.dtype)).to(dev)
        h = F.linear((2 * (pixels.to(dev, torch.float32) - 0.5)).to(self.dtype), w["input_proj"]) + pos
        cos, sin = self.rope(h[:1], torch.stack((xs, ys), -1)[None].to(dev))
        cos, sin = (t[0].view(-1, 1, 2, self.hd // 2) for t in (cos, sin))
        for i in range(self.n_layers):
            h = self._layer(w, i, h, cos, sin)
        h = h.float().view(-1, rows // k, k, cols // k, k, self.hidden).mean((2, 4)).to(self.dtype)
        h = h.view(h.shape[0], -1, self.hidden).float() * self.hidden ** 0.5
        h = ((h - w["std_bias"].float()) * w["std_scale"].float()).to(self.dtype)
        return F.linear(_rms(h, None, self.eps), w["out_proj"])

    @torch.inference_mode()
    def __call__(self, images: list[tuple[torch.Tensor, int, int]]) -> list[torch.Tensor]:
        buf = self.gpu if self.gpu is not None else self.host.to(self.device, non_blocking=True)
        w = {name: buf[off: off + math.prod(shape)].view(shape) for name, _, off, shape in self.layout}
        out: list = [None] * len(images)
        sizes: dict[tuple[int, int], list[int]] = {}
        for j, (_, rows, cols) in enumerate(images):
            sizes.setdefault((rows, cols), []).append(j)
        for (rows, cols), idx in sizes.items():
            step = max(1, RUNTIME.vision_elements // (rows * cols * self.width))
            for a in range(0, len(idx), step):
                part = idx[a: a + step]
                feats = self._encode(w, torch.stack([images[j][0] for j in part]), rows, cols)
                for j, f in zip(part, feats):
                    out[j] = f
        return out


@dataclass
class _Ctx:
    """Token layout of one request. Rows [0, P) are the prefix, bounds[b] is the row range of suffix b."""

    P: int
    bounds: list[tuple[int, int]]
    rope: dict[bool, tuple[torch.Tensor, torch.Tensor]]  # sliding? -> (cos, sin), each [N, head_dim]
    groups: list[tuple]
    long: list[tuple[int, int]]
    runs: list[tuple[int, int]] = field(default_factory=list)
    block: torch.Tensor | None = None
    masks: dict = field(default_factory=dict)

    def reach(self, b: int) -> int:
        return max([b] + [e for s, e in self.runs if s < b < e])

    def vision(self, a: int, b: int) -> bool:
        return any(s < b and e > a for s, e in self.runs)


class StreamModel:
    """The Gemma 4 text decoder + vision tower over one WeightBackend: Format-3 FP8 (`fp8_mix`/`fp8_fast`), codebook
    (`q5`/`q8_exact`) or streamed BF16."""

    def __init__(self, model_dir: str, device: str = "cuda:0", resident_layers: int | None = None,
                 vram_reserve_gib: float = 5.0, n_slots: int = 2, quant_dir: str | None = None,
                 vision_mask: str = "base", vision_resident: bool | None = None):
        import transformers
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

        t0 = time.perf_counter()
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info(self.device)
            mine = torch.cuda.memory_reserved(self.device)
            torch.cuda.set_per_process_memory_fraction(max(0.05, min(1.0, (free + mine - GIB // 4) / total)),
                                                       self.device)

        # Detect self-contained Format-3 artifact (either passed as model_dir or quant_dir)
        qmeta = None
        if quant_dir is not None and (Path(quant_dir) / "quant.json").exists():
            qmeta = json.loads((Path(quant_dir) / "quant.json").read_text())
        elif (Path(model_dir) / "quant.json").exists():
            quant_dir = model_dir
            qmeta = json.loads((Path(model_dir) / "quant.json").read_text())
        self.self_contained = bool(qmeta and qmeta.get("format") == 3 and qmeta.get("self_contained"))
        cfg_dir = quant_dir if self.self_contained else model_dir

        config = transformers.AutoConfig.from_pretrained(cfg_dir, local_files_only=True)
        tc = config.get_text_config()
        if vision_mask not in VISION_MASKS:
            raise ValueError(f"vision_mask must be one of {VISION_MASKS}")
        self.vision_blocks = vision_mask == "base" and tc.use_bidirectional_attention == "vision"
        self.soft_ids = {i for i in (getattr(config, "image_token_id", None), getattr(config, "video_token_id", None))
                         if i is not None}
        if tc.hidden_size_per_layer_input or tc.enable_moe_block or tc.num_kv_shared_layers:
            raise ValueError("per-layer inputs, MoE blocks and shared-KV layers are not implemented")
        if tc.hidden_activation != "gelu_pytorch_tanh":
            raise ValueError(f"unsupported activation {tc.hidden_activation}")
        self.n_layers, self.eps, self.window = tc.num_hidden_layers, tc.rms_norm_eps, tc.sliding_window
        self.softcap = tc.final_logit_softcapping
        self.sliding = [t == "sliding_attention" for t in tc.layer_types[: self.n_layers]]
        if any(t not in ("sliding_attention", "full_attention") for t in tc.layer_types):
            raise ValueError(f"unsupported layer types {set(tc.layer_types)}")
        self.rope_module = Gemma4TextRotaryEmbedding(tc)

        self.embed: torch.Tensor | None = None       # the BF16 token embedding on the CPU, or
        self.embed_gpu: torch.Tensor | None = None   # in VRAM
        self._table_lock = threading.Lock()
        self.vision: VisionTower | None = None
        self.layouts: list[list[tuple[str, int, tuple[int, ...]]]] = []
        if self.self_contained:
            self._load_self_contained(quant_dir, qmeta, config, resident_layers, vram_reserve_gib, n_slots,
                                      vision_resident)
        else:
            self._load_released(model_dir, quant_dir, qmeta, config, resident_layers, vram_reserve_gib, n_slots,
                                vision_resident)
        self.max_heads = max(d[0] for d in self.dims)
        self.kv_bytes = max([d[1] * d[2] for d, sl in zip(self.dims, self.sliding) if sl] + [0]) \
            * self.final_norm.element_size()
        self.embed_scale = torch.tensor(self.hidden ** 0.5).to(self.dtype).to(self.device)
        self.load_s = time.perf_counter() - t0
        b = self.backend
        log.info("%s (%s): %d of %d layers resident (%.1f GiB), %.1f GiB streamed from host RAM, loaded in %.1fs",
                 type(b).__name__, b.preset, b.resident_layers, self.n_layers, b.resident_gib, b.streamed_gib,
                 self.load_s)

    def _load_self_contained(self, quant_dir, qmeta: dict, config, resident_layers, vram_reserve_gib: float,
                             n_slots: int, vision_resident) -> None:
        """A Format-3 artifact: base.safetensors (BF16 embedding, final norm, vision tower) plus its layers."""
        sh = self.shards = Shards(quant_dir)
        self.prefix = ""
        self.dims = [tuple(d) for d in qmeta["layer_dims"]]
        probe = sh.get("final_norm")
        self.dtype = probe.dtype
        self.final_norm = probe.to(self.device)
        self.hidden = int(qmeta["embed_shape"][1])

        # The vision tower first (1.0 GiB BF16, resident)
        if getattr(config, "vision_config", None) is not None and qmeta.get("has_vision"):
            keep = True if vision_resident is None else vision_resident
            self.vision = VisionTower(sh, config, self.device, self.dtype, keep, from_base=True)
            log.info("vision tower: %.2f GiB %s", self.vision.gib, "in VRAM" if keep else "in host RAM")

        # The untouched BF16 token embedding (2.6 GiB): in VRAM on a card of 38 GiB or more, else on the CPU
        emb_cpu = sh.get("embed_tokens")
        total_vram = torch.cuda.mem_get_info(self.device)[1] if self.device.type == "cuda" else 0
        if self.device.type == "cuda" and total_vram >= RESIDENT_EMBED_VRAM:
            self.embed_gpu = emb_cpu.to(self.device)
        else:
            self.embed = emb_cpu
        log.info("embed_tokens: %.2f GiB BF16 %s", emb_cpu.numel() * emb_cpu.element_size() / GIB,
                 "resident in VRAM" if self.embed_gpu is not None else "on the CPU (card under 38 GiB)")

        if qmeta["preset"] in FP8_PRESETS:
            self.backend = FP8Backend(quant_dir, qmeta, self.device, resident_layers=resident_layers,
                                      vram_reserve_gib=vram_reserve_gib, n_slots=n_slots)
            return
        for shapes_dict in qmeta["layer_layouts"]:  # Format-3 codebook (q8_exact)
            entries, off = [], 0
            for name, _ in FIELDS:
                if name in shapes_dict:
                    shape = tuple(shapes_dict[name])
                    entries.append((name, off, shape))
                    off += math.prod(shape)
            self.layouts.append(entries)
        self.backend = CodebookBackend(quant_dir, self.layouts, self.device, meta=qmeta)

    def _load_released(self, model_dir, quant_dir, qmeta, config, resident_layers, vram_reserve_gib: float,
                       n_slots: int, vision_resident) -> None:
        """The released BF16 checkpoint, served as it is or through a Format-2 codebook next to it."""
        sh = self.shards = Shards(model_dir)
        self.prefix = decoder_prefix(sh)
        self.dims = []
        for i in range(self.n_layers):
            entries, off = [], 0
            for name, key in FIELDS:
                full = f"{self.prefix}layers.{i}.{key}"
                if sh.has(full):
                    shape = sh.shape(full)
                    entries.append((name, off, shape))
                    off += math.prod(shape)
            self.layouts.append(entries)
            shapes = {name: shape for name, _, shape in entries}
            hd = shapes["q_norm"][0]
            self.dims.append((shapes["q"][0] // hd, shapes["k"][0] // hd, hd, "v" not in shapes))

        probe = sh.get(self.prefix + "norm.weight")
        self.dtype = probe.dtype
        self.final_norm = probe.to(self.device)
        if quant_dir is not None:
            if self.dtype != torch.bfloat16:
                raise ValueError("quantized layers expand to bfloat16 only")
            self.backend = CodebookBackend(quant_dir, self.layouts, self.device, meta=qmeta)
        else:
            self.backend = BF16StreamBackend(sh, self.prefix, self.layouts, self.dtype, self.device,
                                             resident_layers=resident_layers, vram_reserve_gib=vram_reserve_gib,
                                             n_slots=n_slots)
        if getattr(config, "vision_config", None) is not None and sh.has(VisionTower.PREFIX + "std_bias"):
            keep = self.quant is not None if vision_resident is None else vision_resident
            self.vision = VisionTower(sh, config, self.device, self.dtype, keep)
            log.info("vision tower: %.1f GiB %s", self.vision.gib,
                     "in VRAM" if keep else "in host RAM, on the GPU only while a request with images runs")
        if not (self.quant is not None and self.quant.has_quant_embed):
            self.embed = sh.get(self.prefix + "embed_tokens.weight")
        self.hidden = sh.shape(self.prefix + "embed_tokens.weight")[1]

    # The backend under its old names: what the engine and the checks ask about the weights.
    @property
    def fp8(self) -> FP8Backend | None:
        return self.backend if isinstance(self.backend, FP8Backend) else None

    @property
    def quant(self) -> CodebookBackend | None:
        return self.backend if isinstance(self.backend, CodebookBackend) else None

    @property
    def preset(self) -> str:
        return self.backend.preset

    @property
    def resident_gib(self) -> float:
        return self.backend.resident_gib

    @property
    def streamed_gib(self) -> float:
        return self.backend.streamed_gib

    def close(self) -> None:
        self.backend.close()

    def head_rows(self, ids: list[int]) -> torch.Tensor:
        if self.self_contained:
            key = "lm_head" if self.shards.has("lm_head") else "embed_tokens"
            if key == "embed_tokens" and self.embed_gpu is not None:
                return self.embed_gpu[torch.tensor(ids, device=self.device)].float()
            return self.shards.rows(key, ids).float().to(self.device)
        rows = self.shards.rows(self.prefix + "embed_tokens.weight", ids)
        if self.shards.has("lm_head.weight"):
            head = self.shards.rows("lm_head.weight", ids)
            if not torch.equal(head, rows):
                log.warning("lm_head rows differ from the embedding rows; using lm_head")
            rows = head
        return rows.float().to(self.device)

    def embed_table(self) -> torch.Tensor:
        with self._table_lock:
            if self.embed is None:
                key = "embed_tokens" if self.self_contained else (self.prefix + "embed_tokens.weight")
                self.embed = self.shards.get(key)
        return self.embed

    # ------------------------------------------------------------------ building blocks
    def _norm(self, x: torch.Tensor, weight: torch.Tensor | None, inplace: bool = False) -> torch.Tensor:
        if RUNTIME.kernel_norm and x.is_cuda and x.dtype == torch.bfloat16:
            return _rms(x, weight, self.eps, inplace)
        out = torch.empty_like(x)
        step = _rows(x[0].numel())
        for a in range(0, x.shape[0], step):
            out[a: a + step] = _rms(x[a: a + step], weight, self.eps)
        return out

    def _linear(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        out = torch.empty((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
        step = _rows(max(weight.shape))
        for a in range(0, x.shape[0], step):
            out[a: a + step] = F.linear(x[a: a + step], weight)
        return out

    def _mlp(self, x: torch.Tensor, w: dict) -> torch.Tensor:
        out = torch.empty_like(x)
        step = _rows(w["gate"].shape[0])
        for a in range(0, x.shape[0], step):
            xc = x[a: a + step]
            g = F.gelu(F.linear(xc, w["gate"]), approximate="tanh")
            out[a: a + step] = F.linear(g.mul_(F.linear(xc, w["up"])), w["down"])
        return out

    def _heads(self, x, weight, heads: int, hd: int, norm_w, rope, also_value: bool = False):
        cos, sin = rope
        out = torch.empty((x.shape[0], heads, hd), dtype=x.dtype, device=x.device)
        val = torch.empty_like(out) if also_value else None
        step = _rows(heads * hd)
        for a in range(0, x.shape[0], step):
            t = F.linear(x[a: a + step], weight).view(-1, heads, hd)
            if also_value:
                val[a: a + step] = _rms(t, None, self.eps)
            t = _rms(t, norm_w, self.eps, inplace=True)
            out[a: a + step] = t * cos[a: a + step, None] + _rotate_half(t) * sin[a: a + step, None]
        return out, val

    @staticmethod
    def _attend(q, k, v, mask=None):
        bsz, n, heads, hd = q.shape
        g = k.shape[2]
        r = heads // g
        qf = q.view(bsz, n, g, r, hd).permute(0, 2, 3, 1, 4).reshape(bsz * g, 1, r * n, hd)
        kf = k.permute(0, 2, 1, 3).reshape(bsz * g, 1, -1, hd)
        vf = v.permute(0, 2, 1, 3).reshape(bsz * g, 1, -1, hd)
        o = F.scaled_dot_product_attention(qf, kf, vf, attn_mask=mask, scale=1.0)
        return o.view(bsz, g, r, n, hd).permute(0, 3, 1, 2, 4).reshape(bsz, n, heads * hd)

    def _kv(self, w: dict, x: torch.Tensor, rope, dims):
        _, kv, hd, k_eq_v = dims
        k, v = self._heads(x, w["k"], kv, hd, w["k_norm"], rope, also_value=k_eq_v)
        if not k_eq_v:
            v = self._norm(self._linear(x, w["v"]).view(-1, kv, hd), None, inplace=True)
        return k, v

    def _queries(self, w: dict, x: torch.Tensor, rope, dims, a: int, b: int) -> torch.Tensor:
        """Q of rows [a, b) as [b - a, H, D], projected on demand so the whole Q never exists at once."""
        heads, _, hd, _ = dims
        return self._heads(x[a:b], w["q"], heads, hd, w["q_norm"], (rope[0][a:b], rope[1][a:b]))[0]

    # The two PyTorch attention loops. Both take `queries(a, b)` -> Q of rows [a, b) as [b - a, H, D] and
    # `store(a, b, o)` for their attention output [b - a, H * D], so the BF16 and codebook layers (Q projected per
    # block, output projected by `o`) and the FP8 layers (Q already there) share one implementation.
    def _full_reference(self, c: _Ctx, k: torch.Tensor, v: torch.Tensor, queries: Callable, store: Callable,
                        suffixes: bool = True) -> None:
        """Full attention: the prefix over itself in blocks of query rows, then each suffix over the prefix and
        itself."""
        kp, vp = k[None, : c.P], v[None, : c.P]
        step = RUNTIME.full_query_rows
        for a in range(0, c.P, step):
            b = min(c.P, a + step)
            store(a, b, self._attend(queries(a, b)[None], kp, vp)[0])
        if not suffixes:
            return
        for a, b in c.bounds:
            store(a, b, self._attend(queries(a, b)[None], torch.cat((kp, k[None, a:b]), 1),
                                     torch.cat((vp, v[None, a:b]), 1))[0])

    def _sliding_reference(self, c: _Ctx, k: torch.Tensor, v: torch.Tensor, heads: int, queries: Callable,
                           store: Callable) -> None:
        """Sliding-window attention: the prefix a window at a time, the short suffixes in padded groups, each long
        suffix a window at a time."""
        kv, hd = k.shape[1], k.shape[2]
        win, r = self.window, heads // kv
        for a in range(0, c.P, win):
            b, ka = min(c.P, a + win), max(0, a - (win - 1))
            kb = c.reach(b)
            q = queries(a, b)[None]
            if a == 0 and not c.vision(a, b):
                o = F.scaled_dot_product_attention(
                    q.transpose(1, 2), k[:b].transpose(0, 1).repeat_interleave(r, 0)[None],
                    v[:b].transpose(0, 1).repeat_interleave(r, 0)[None], is_causal=True, scale=1.0)
                o = o[0].transpose(0, 1).reshape(b, heads * hd)
            else:
                o = self._attend(q, k[None, ka:kb], v[None, ka:kb], self._window_mask(c, a, b, ka, kb, r))[0]
            store(a, b, o)
        tail = max(0, c.P - (win - 1))
        for g, (lo, hi, idx, flat, mask) in enumerate(c.groups):
            n = idx.shape[0]
            if ("group", g, r) not in c.masks:
                c.masks[("group", g, r)] = mask.repeat(r, 1)
            qs = queries(lo, hi)[idx - lo]
            ks = torch.cat((k[None, tail: c.P].expand(n, -1, -1, -1), k[idx]), dim=1)
            vs = torch.cat((v[None, tail: c.P].expand(n, -1, -1, -1), v[idx]), dim=1)
            store(lo, hi, self._attend(qs, ks, vs, c.masks[("group", g, r)]).reshape(-1, heads * hd)[flat])
        for a, b in c.long:
            for qa in range(a, b, win):
                qb, ka = min(b, qa + win), max(a, qa - (win - 1))
                pa = min(c.P, max(0, c.P + (qa - a) - (win - 1)))
                if ("long", qa, r) not in c.masks:
                    qpos = c.P + torch.arange(qa - a, qb - a, device=self.device)[:, None]
                    kpos = torch.cat((torch.arange(pa, c.P, device=self.device),
                                      c.P + torch.arange(ka - a, qb - a, device=self.device)))[None]
                    c.masks[("long", qa, r)] = ((kpos <= qpos) & (kpos > qpos - win)).repeat(r, 1)
                store(qa, qb, self._attend(queries(qa, qb)[None], torch.cat((k[pa: c.P], k[ka:qb]))[None],
                                           torch.cat((v[pa: c.P], v[ka:qb]))[None], c.masks[("long", qa, r)])[0])

    def _window_mask(self, c: _Ctx, a: int, b: int, ka: int, kb: int, r: int) -> torch.Tensor:
        plain = not c.vision(a, b)
        key = (b - a, kb - ka, a - ka, r) if plain else (a, r)
        if key not in c.masks:
            qi = torch.arange(a, b, device=self.device)[:, None]
            kj = torch.arange(ka, kb, device=self.device)[None]
            seen = kj <= qi
            if not plain:
                seen |= (c.block[ka:kb][None] == c.block[a:b][:, None]) & (c.block[a:b][:, None] >= 0)
            c.masks[key] = (seen & (kj > qi - self.window)).repeat(r, 1)
        return c.masks[key]

    @staticmethod
    def _fast_attn(q: torch.Tensor) -> bool:
        return RUNTIME.fast_attn and _bison_attn is not None and q.is_cuda and q.dtype == torch.bfloat16

    def _attend_full_qkv(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, c: _Ctx) -> torch.Tensor:
        """Full-attention over pre-computed Q [N, H, D], K, V [N, G, D] -> [N, H*D]."""
        out = torch.empty((q.shape[0], q.shape[1] * q.shape[2]), dtype=q.dtype, device=q.device)

        def store(a: int, b: int, o: torch.Tensor) -> None:
            out[a:b] = o

        fast = self._fast_attn(q) and bool(c.bounds)
        self._full_reference(c, k, v, lambda a, b: q[a:b], store, suffixes=not fast)
        if fast:
            lo, hi = c.bounds[0][0], c.bounds[-1][1]
            out[lo:hi] = _bison_attn.full_suffix_attn_lse(q, k[: c.P], v[: c.P], k, v, c.bounds, scale=1.0)
        return out

    def _attend_sliding_qkv(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, c: _Ctx) -> torch.Tensor:
        """Sliding-window attention over pre-computed Q [N, H, D], K, V [N, G, D] -> [N, H*D]."""
        heads, hd = q.shape[1], q.shape[2]
        out = torch.empty((q.shape[0], heads * hd), dtype=q.dtype, device=q.device)
        win = self.window

        if self._fast_attn(q):
            run_end = None
            if c.block is not None:
                if "run_end" not in c.masks:
                    c.masks["run_end"] = _bison_attn.vision_run_end(c.block)
                run_end = c.masks["run_end"]
            out[: c.P] = _bison_attn.sliding_prefix_attn(
                q[: c.P], k[: c.P], v[: c.P], window=win, block_ids=c.block, scale=1.0, run_end=run_end
            )
            if c.bounds:
                lo, hi = c.bounds[0][0], c.bounds[-1][1]
                tail = max(0, c.P - (win - 1))
                lens = [b - a for a, b in c.bounds]
                out[lo:hi] = _bison_attn.sliding_suffix_attn(
                    q[lo:hi], k[tail: c.P], v[tail: c.P], k[lo:hi], v[lo:hi], lens, window=win, scale=1.0
                )
            return out

        def store(a: int, b: int, o: torch.Tensor) -> None:
            out[a:b] = o

        self._sliding_reference(c, k, v, heads, lambda a, b: q[a:b], store)
        return out

    def _attend_projected(self, w: dict, x: torch.Tensor, c: _Ctx, dims, sliding: bool) -> torch.Tensor:
        """Attention of a BF16 or codebook layer, output projection included: x [N, hidden] -> [N, hidden]."""
        rope = c.rope[sliding]
        k, v = self._kv(w, x, rope, dims)
        out = torch.empty_like(x)

        def queries(a: int, b: int) -> torch.Tensor:
            return self._queries(w, x, rope, dims, a, b)

        def store(a: int, b: int, o: torch.Tensor) -> None:
            out[a:b] = F.linear(o, w["o"])

        if sliding:
            self._sliding_reference(c, k, v, dims[0], queries, store)
        else:
            self._full_reference(c, k, v, queries, store)
        return out

    def _layer_fp8(self, i: int, w: dict[str, torch.Tensor], h: torch.Tensor, c: _Ctx) -> torch.Tensor:
        """Ultra-fast fused sm_89 layer sweep for Format-3 FP8 (`fp8_mix` & `fp8_fast`)."""
        heads, kv, hd, k_eq_v = self.dims[i]
        is_sliding = self.sliding[i]
        cos, sin = c.rope[is_sliding]

        # 1. Input norm + fused QKV/QK projection
        if "qkv" in w:
            x = bison_kernels.rmsnorm(h, w["in_norm"], self.eps)
            qkv = F.linear(x, w["qkv"])
            del x
        else:
            x8, xs = bison_kernels.rmsnorm_fp8(h, w["in_norm"], self.eps)
            qkv = _fp8_linear(x8, xs, w["qkv.fp8"], w["qkv.scale"])
            del x8, xs

        # 2. Fused QK-Norm + optional k_eq_v V-Norm + RoPE (1 CUDA kernel!)
        q, k, v = bison_kernels.qk_norm_rope(
            qkv, w["q_norm"], w["k_norm"], cos, sin, heads, kv, hd,
            has_v=not k_eq_v, k_eq_v=k_eq_v, eps=self.eps,
        )
        del qkv

        # 3. Attention (Triton sliding-window / LSE-merged full attention)
        attn_out = self._attend_sliding_qkv(q, k, v, c) if is_sliding else self._attend_full_qkv(q, k, v, c)
        del q, k, v

        # 4. Output projection (FP8 Tensor Core GEMM)
        a8, a_s = bison_kernels.quant_fp8(attn_out)
        del attn_out
        o = _fp8_linear(a8, a_s, w["o.fp8"], w["o.scale"])
        del a8, a_s

        # 5. Fused residual add + post_attn_norm + pre_ff_norm + FP8 quant (1 CUDA kernel!)
        x8, xs = bison_kernels.resid_rmsnorm(
            h, o, w["post_attn_norm"], self.eps, next_weight=w["pre_ff_norm"], next_mode="fp8"
        )
        del o

        # 6. Fused gate+up FP8 GEMM -> fused GeGLU-FP8 -> down FP8 GEMM
        mlp_out = self._mlp_fp8(x8, xs, w)
        del x8, xs

        # 7. Fused residual add + post_ff_norm + layer_scalar (1 CUDA kernel!)
        bison_kernels.resid_rmsnorm(h, mlp_out, w["post_ff_norm"], self.eps, scalar=w["scalar"])
        del mlp_out
        return h

    def _mlp_fp8(self, x8: torch.Tensor, xs: torch.Tensor, w: dict[str, torch.Tensor]) -> torch.Tensor:
        """gate_up -> GeGLU -> down for FP8 rows x8 [N, hidden] with scales xs [N, 1] -> BF16 [N, hidden].

        The gate_up output is [rows, 2 * inter] BF16, 5.4 GiB for 65K rows of bison-1, so above
        elements // (2 * inter) rows it is built a chunk at a time (a multiple of 16 rows, which the FP8 GEMM
        takes without padding). A row's result does not depend on which chunk it is in."""
        n, width = x8.shape[0], w["gate_up.fp8"].shape[0]
        step = max(1, RUNTIME.elements // width)
        if n <= step:
            m8, ms = bison_kernels.geglu_fp8(_fp8_linear(x8, xs, w["gate_up.fp8"], w["gate_up.scale"]))
            return _fp8_linear(m8, ms, w["down.fp8"], w["down.scale"])
        if step >= 16:
            step -= step % 16
        out = torch.empty((n, w["down.fp8"].shape[0]), dtype=torch.bfloat16, device=x8.device)
        for a in range(0, n, step):
            gu = _fp8_linear(x8[a: a + step], xs[a: a + step], w["gate_up.fp8"], w["gate_up.scale"])
            m8, ms = bison_kernels.geglu_fp8(gu)
            del gu
            out[a: a + step] = _fp8_linear(m8, ms, w["down.fp8"], w["down.scale"])
            del m8, ms
        return out

    def _layer(self, i: int, h: torch.Tensor, c: _Ctx, weights: Callable[[int], dict]) -> torch.Tensor:
        """One BF16 or codebook layer. `weights(part)` gives the tensors of the attention half (0) and of the MLP
        half (1): a codebook layer expands one half at a time into the same scratch buffer."""
        w = weights(0)
        x = self._norm(h, w["in_norm"])
        a = self._attend_projected(w, x, c, self.dims[i], self.sliding[i])
        h.add_(self._norm(a, w["post_attn_norm"], inplace=True))
        del x, a
        w = weights(1)
        x = self._norm(h, w["pre_ff_norm"])
        h.add_(self._norm(self._mlp(x, w), w["post_ff_norm"], inplace=True))
        return h.mul_(w["scalar"])

    def _groups(self, P: int, bounds: list[tuple[int, int]]):
        dev, tail = self.device, min(P, self.window - 1)
        lens = [b - a for a, b in bounds]
        out, long, start = [], [], 0
        while start < len(lens):
            if lens[start] > self.window:
                long.append(bounds[start])
                start += 1
                continue
            end, width = start, 0
            while end < len(lens) and lens[end] <= self.window:
                wider = max(width, lens[end])
                cost = (end - start + 1) * (tail + wider) * (wider * self.max_heads * 2 + 4 * self.kv_bytes)
                if end > start and cost > RUNTIME.group_bytes:
                    break
                width, end = wider, end + 1
            t = torch.arange(width, device=dev)[None]
            n = torch.tensor(lens[start:end], device=dev)[:, None]
            first = torch.tensor([a for a, _ in bounds[start:end]], device=dev)[:, None]
            idx = first + torch.minimum(t, n - 1)
            flat = torch.tensor([j * width + i for j, m in enumerate(lens[start:end]) for i in range(m)], device=dev)
            kr = torch.arange(-tail, width, device=dev)[None]
            mask = (kr <= t.T) & (kr > t.T - self.window)
            out.append((bounds[start][0], bounds[end - 1][1], idx, flat, mask))
            start = end
        return out, long

    # ------------------------------------------------------------------ the sweep
    def soft_tokens(self, pixels: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        if self.vision is None:
            raise ValueError("this checkpoint has no vision tower")
        images = []
        for px, pos in zip(pixels, positions):
            n = int((pos[:, 0] >= 0).sum())
            cols, rows = int(pos[:n, 0].max()) + 1, int(pos[:n, 1].max()) + 1
            grid = torch.stack((torch.arange(cols).repeat(rows), torch.arange(rows).repeat_interleave(cols)), -1)
            if rows * cols != n or not torch.equal(pos[:n].cpu(), grid) or rows % self.vision.kernel \
                    or cols % self.vision.kernel:
                raise ValueError("patches must be a full row-major grid whose sides are multiples of the pooling kernel")
            images.append((px[:n], rows, cols))
        return torch.cat(self.vision(images))

    @torch.inference_mode()
    def forward(self, prefix_ids: list[int], suffixes: list[list[int]],
                soft: dict[int, torch.Tensor] | None = None) -> torch.Tensor:
        dev, P = self.device, len(prefix_ids)
        bounds, a = [], P
        for s in suffixes:
            bounds.append((a, a + len(s)))
            a += len(s)
        ids = torch.tensor(list(prefix_ids) + [t for s in suffixes for t in s], dtype=torch.long)
        pos = torch.cat([torch.arange(P)] + [torch.arange(P, P + len(s)) for s in suffixes]).to(dev)
        quant = self.quant
        if self.embed_gpu is not None:
            h = self.embed_gpu[ids.to(dev)].mul(self.embed_scale)
        elif quant is not None and quant.has_quant_embed:
            h = quant.embed(ids.to(dev)).mul_(self.embed_scale)
        else:
            h = self.embed[ids].to(dev) * self.embed_scale
        runs, block = [], None
        if self.soft_ids.intersection(prefix_ids) - set(soft or ()):
            raise ValueError("the prefix has image or video placeholders that no soft tokens were given for")
        if soft:
            if any(t in self.soft_ids for s in suffixes for t in s):
                raise ValueError("image and video placeholders belong in the prefix")
            for tok, feats in soft.items():
                rows = [i for i, t in enumerate(prefix_ids) if t == tok]
                if len(rows) != feats.shape[0]:
                    raise ValueError(f"{len(rows)} placeholders of token {tok} for {feats.shape[0]} soft tokens")
                h[torch.tensor(rows, device=dev)] = feats.to(h.dtype)
            soft = set(soft)
            if self.vision_blocks:
                for i, t in enumerate(prefix_ids):
                    if t in soft:
                        if runs and runs[-1][1] == i:
                            runs[-1] = (runs[-1][0], i + 1)
                        else:
                            runs.append((i, i + 1))
                block = torch.full((P,), -1, dtype=torch.long)
                for j, (s, e) in enumerate(runs):
                    block[s:e] = j
                block = block.to(dev)
        rope = {}
        for sliding in set(self.sliding):
            name = "sliding_attention" if sliding else "full_attention"
            cos, sin = self.rope_module(h[None, :1], pos[None], name)
            rope[sliding] = (cos[0], sin[0])
        c = _Ctx(P, bounds, rope, *self._groups(P, bounds), runs, block)
        backend = self.backend
        try:
            for i in range(self.n_layers):
                h = backend.run_layer(self, i, h, c)
        except BaseException:
            backend.reset()  # a layer may be staged half-way; the next sweep starts from layer 0 again
            raise
        last = torch.tensor([b - 1 for _, b in bounds], device=dev)
        return _rms(h[last], self.final_norm, self.eps)


@dataclass
class _Media:
    """The media of the request a thread is answering."""

    items: list[dict]
    loaded: tuple
    image_keys: list[bytes] = field(default_factory=list)
    layout: tuple | None = None
    inputs: dict | None = None
    cached_hits: int = 0


def _hash_image_item(item: dict, pil_img) -> bytes:
    """Fast deterministic SHA-256 key for an image item: the digest the caller already computed (`sha256`, hex,
    of the encoded image bytes: the server hashes while it decodes), else the base64 text, else the pixels."""
    given = item.get("sha256") if isinstance(item, dict) else None
    if isinstance(given, str) and len(given) == 64:
        return bytes.fromhex(given)
    data = item.get("data") if isinstance(item, dict) else None
    if isinstance(data, str) and data:
        payload = data.partition(",")[2] if data.startswith("data:") else data
        return hashlib.sha256(payload.encode("ascii", "ignore")).digest()
    h = hashlib.sha256()
    h.update(f"{pil_img.mode}:{pil_img.size[0]}x{pil_img.size[1]}:".encode())
    h.update(pil_img.tobytes())
    return h.digest()


class StreamDecisionEngine(DecisionEngine):
    """qev's decide() over a StreamModel. Drop-in for DecisionEngine wherever only decide() and info are used.

    decide() is safe to call from several threads: tokenizing and media loading run in the caller's thread, the
    sweep itself is serialized by a lock."""

    def __init__(self, model_path: str, device: str = "cuda:0", calibration: Calibration | None = None,
                 max_branch_tokens: int = 32768, max_request_tokens: int = 65536, resident_layers: int | None = None,
                 vram_reserve_gib: float = 5.0, style=DEFAULT_STYLE, template_kwargs: dict | None = None,
                 attention: str | None = None, token_mass: bool = False, quant_dir: str | None = None,
                 vision_mask: str = "base", media_root: str | None = None, allow_local_paths: bool = True,
                 vision_cache_mib: int | None = None, **_ignored) -> None:
        import transformers

        # Support loading directly from a self-contained Format-3 directory as either model_path or quant_dir
        cfg_dir = model_path
        if quant_dir is not None and (Path(quant_dir) / "quant.json").exists():
            qm = json.loads((Path(quant_dir) / "quant.json").read_text())
            if qm.get("format") == 3 and qm.get("self_contained"):
                cfg_dir = quant_dir
        elif (Path(model_path) / "quant.json").exists():
            qm = json.loads((Path(model_path) / "quant.json").read_text())
            if qm.get("format") == 3 and qm.get("self_contained"):
                quant_dir = model_path
                cfg_dir = model_path

        self.model_path, self.device, self.style = cfg_dir, torch.device(device), style
        self.max_branch_tokens, self.max_request_tokens = max_branch_tokens, max_request_tokens
        self.fork_token_budget = 0
        self._tls = threading.local()
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(cfg_dir, local_files_only=True)
        self.template_kwargs = template_kwargs or {}
        self.model_type = "gemma4"
        self.slot_ids = self._verify_slots()

        overrides = json.loads((Path(cfg_dir) / "config.json").read_text()).get(OVERRIDES_KEY) or {}
        masks = overrides.get("attention", {})
        declared = {"block_bidirectional": "noncausal", "causal": "causal"}.get(masks.get("full_attention", "causal"))
        if declared is None or masks.get("sliding_attention", "causal") != "causal":
            raise ValueError(f"unsupported attention overrides {masks}")
        if overrides.get("readout", "slot_lm") != "slot_lm":
            raise ValueError("only the slot_lm readout is implemented")
        self.readout = ro.Readout(ro.ReadoutConfig(attention=attention or declared))
        if not self.readout.config.noncausal:
            raise ValueError("the causal mask is not implemented in the streamed forward")

        cal = Path(cfg_dir) / "calibration.json"
        self.calibration = calibration or (Calibration.load(cal) if cal.exists() else Calibration())
        self.model = StreamModel(model_path, device, resident_layers, vram_reserve_gib, quant_dir=quant_dir,
                                 vision_mask=vision_mask)
        self.slot_rows = self.model.head_rows(self.slot_ids)
        self._lock = threading.Lock()
        self.media_root, self.allow_local_paths = media_root, allow_local_paths
        self._processor_lock = threading.Lock()
        self.processor = None
        if self.model.vision is not None:
            self.processor = transformers.AutoProcessor.from_pretrained(cfg_dir, local_files_only=True)

        # Vision soft-token LRU cache in VRAM: an explicit size, else BISON_VISION_CACHE_MIB, else by the card
        self.vram_total = torch.cuda.mem_get_info(self.device)[1] if self.device.type == "cuda" else 0
        if vision_cache_mib is None:
            env_mib = os.environ.get("BISON_VISION_CACHE_MIB", "").strip()
            vision_cache_mib = int(env_mib) if env_mib else (2048 if self.vram_total >= RESIDENT_EMBED_VRAM else 256)
        self.vision_cache = VisionCache(vision_cache_mib)

        self.token_mass = token_mass
        backend = self.model.backend
        weights_desc = (
            f"{backend.preset} (FP8 sm_89)" if self.model.fp8 is not None
            else (f"{self.model.quant.bits}-bit codes" if self.model.quant else "bf16")
        )
        self.info = EngineInfo(
            model_path=cfg_dir, model_type=self.model_type, dtype=str(self.model.dtype).removeprefix("torch."),
            device=str(self.device), fork_mode="batched", fork_max_abs_diff=None,
            transformers_version=transformers.__version__, torch_version=torch.__version__,
            extra={"attention": self.readout.config.attention, "readout": "slot_lm",
                   "calibration": self.calibration.source, "engine": "stream",
                   "preset": backend.preset, "weights": weights_desc,
                   "resident_layers": backend.resident_layers, "n_layers": self.model.n_layers,
                   "resident_gib": backend.resident_gib, "streamed_gib": backend.streamed_gib,
                   "vram_total_gib": self.vram_total / GIB, "template_kwargs": self.template_kwargs,
                   "multimodal": self.processor is not None, "vision_mask": vision_mask,
                   "fast_attn": self.fast_attn})

    @property
    def fast_attn(self) -> bool:
        """The FP8 layers attend with the Triton kernels, and none of them has fallen back to PyTorch. False for
        the BF16 and codebook backends, which always attend through SDPA."""
        return bool(self.model.fp8 is not None and RUNTIME.fast_attn and _bison_attn is not None
                    and self.device.type == "cuda" and _bison_attn.healthy())

    def runtime_status(self) -> dict:
        """What is being served right now, for /readyz and /api/info: read from the loaded model, not from the
        configuration that asked for it."""
        backend = self.model.backend
        return {
            "precision": backend.preset,
            "resident_layers": backend.resident_layers,
            "n_layers": self.model.n_layers,
            "resident_gib": round(backend.resident_gib, 3),
            "streamed_gib": round(backend.streamed_gib, 3),
            "fully_resident": backend.streamed_gib == 0 and backend.resident_layers == self.model.n_layers,
            "fast_attn": self.fast_attn,
            "vram_total_gib": round(self.vram_total / GIB, 2),
            "vision_cache": self.vision_cache.stats(),
        }

    def close(self) -> None:
        self.vision_cache.clear()
        self.model.close()

    @property
    def _memo(self):
        return getattr(self._tls, "memo", None)

    @_memo.setter
    def _memo(self, value) -> None:
        self._tls.memo = value

    # ------------------------------------------------------------------ decide
    def decide(self, request, debias: int = 1, debug: bool = False, media: list | None = None):
        """qev's decide(), plus `meta["question_tokens"]` and `meta["question_branches"]`: for every question id
        the suffix tokens of its branches and how many branches it took. `usage.input_tokens` is
        `meta["prefix_tokens"]` plus the sum of the former, so a caller that merged several requests over one
        state can bill each for its own questions."""
        items = mmedia.check_items(media if media is not None else getattr(request, "media", None))
        self._tls.branches = None
        try:
            if items:
                response, meta = self._decide_media(request, items, debias, debug)
            else:
                response, meta = super().decide(request, debias=debias, debug=debug)
            tokens: dict[str, int] = {}
            branches: dict[str, int] = {}
            for qid, n in getattr(self._tls, "branches", None) or ():
                tokens[qid] = tokens.get(qid, 0) + n
                branches[qid] = branches.get(qid, 0) + 1
            meta["question_tokens"], meta["question_branches"] = tokens, branches
            return response, meta
        finally:
            self._tls.media = self._memo = self._tls.branches = None

    def _decide_media(self, request, items: list[dict], debias: int, debug: bool):
        if self.processor is None:
            raise mmedia.MediaError("this checkpoint has no vision tower")
        t0 = time.perf_counter()
        try:
            loaded = mmedia.load(items, self.media_root, self.allow_local_paths)
        except mmedia.MediaError:
            raise
        except Exception as exc:
            raise mmedia.MediaError(f"could not load media: {type(exc).__name__}: {exc}") from exc
        load_s = time.perf_counter() - t0
        for n, frames in enumerate(loaded[1], 1):
            if len({f.size for f in frames}) > 1:
                raise mmedia.MediaError(f"the frames of video {n} must all have the same size")
        img_items = [it for it in items if it.get("type") == "image"]
        image_keys = [_hash_image_item(it, im) for it, im in zip(img_items, loaded[0])]
        self._tls.media = m = _Media(items, loaded, image_keys=image_keys)
        response, meta = super().decide(request, debias=debias, debug=debug)
        meta["media"] = {"images": len(loaded[0]), "videos": len(loaded[1]), "load_s": load_s,
                         "soft_tokens": sum(t in self.model.soft_ids for t in m.layout[1][0]),
                         "vision_cache_hits": m.cached_hits,
                         "vision_cache_misses": len(loaded[0]) - m.cached_hits}
        meta["timing"]["total_s"] += load_s
        return response, meta

    def _render_prompt(self, state, suffix: str) -> str:
        m = getattr(self._tls, "media", None)
        if m is None:
            return super()._render_prompt(state, suffix)
        return mmedia.render_prompt(self.processor, self.template_kwargs, build_messages(state, suffix, self.style),
                                    m.items)

    # ------------------------------------------------------------------ layout: every prompt tokenized once
    def _text_layout(self, state, rendered):
        """(prefix_ids, suffixes, spans) exactly as DecisionEngine._prefix_and_suffix_ids + _split compute them,
        from one batched tokenizer call instead of three passes over every prompt. Memoised for the (state,
        rendered) objects of the request this thread is answering."""
        m = self._memo
        if m is not None and m[0] is state and m[1] is rendered:
            return m[2]
        cfg = self.readout.config
        prompts = [self._render_prompt(state, r.suffix) for r in rendered]
        prefix_text = self._render_prompt(state, PREFIX_MARK)
        cut = prefix_text.index(PREFIX_MARK)
        enc = self.tokenizer(prompts + [prefix_text[:cut]], add_special_tokens=False,
                             return_offsets_mapping=cfg.needs_layout)
        full, prefix_ids = enc["input_ids"][:-1], enc["input_ids"][-1]
        n = len(prefix_ids)
        while n > 0 and not all(ids[:n] == prefix_ids[:n] for ids in full):
            n -= 1
        prefix_ids = prefix_ids[:n]
        suffixes = [ids[n:] for ids in full]
        if any(len(suffix) == 0 for suffix in suffixes):
            raise ValueError("a branch has an empty suffix; state block boundary mismatch")
        spans = [None] * len(rendered)
        if cfg.needs_layout:  # same arithmetic as qev.readout.token_layout
            spans = []
            for i, (r, prompt) in enumerate(zip(rendered, prompts)):
                offs = enc["offset_mapping"][i]
                ends = [e for _, e in offs]
                starts = [a for a, _ in offs]
                start = prompt.rindex(r.suffix)
                prefix = bisect.bisect_right(ends, start)
                sp = []
                for a, b in r.option_spans or []:
                    ta, tb = bisect.bisect_right(ends, start + a), bisect.bisect_left(starts, start + b)
                    if tb <= ta:
                        raise ValueError(f"option span {start + a}:{start + b} covers no token")
                    sp.append((ta, tb))
                if cfg.noncausal and prefix != n:
                    raise ValueError(f"prefix block ends at token {prefix} but the shared cache at {n}")
                if any(a < n for a, _ in sp):
                    raise ValueError("an option span starts inside the shared prefix")
                spans.append([(a - n, b - n) for a, b in sp])
        result = (prefix_ids, suffixes, spans)
        self._memo = (state, rendered, result)
        return result

    def _layout(self, state, rendered):
        """The token layout of the request: the text layout, with every media placeholder of the prefix expanded
        to its soft tokens."""
        m = getattr(self._tls, "media", None)
        if m is None:
            return self._text_layout(state, rendered)
        if m.layout is not None and m.layout[0] is rendered:
            return m.layout[1]
        plain, suffixes, spans = self._text_layout(state, rendered)
        if any(t in self.model.soft_ids for suffix in suffixes for t in suffix):
            raise mmedia.MediaError("media placeholders belong in the state, not in a question")
        images, videos, metas = m.loaded

        # Fast-path: if image-only request and ALL images are in VisionCache, skip HF image_processor completely!
        if images and not videos and len(m.image_keys) == len(images):
            cached = self.vision_cache.get_many(m.image_keys)
            if cached is not None:
                img_tok = self.processor.image_token_id
                boi_tok = getattr(self.processor, "boi_token_id", None)
                eoi_tok = getattr(self.processor, "eoi_token_id", None)
                if boi_tok is None:
                    cfg_obj = json.loads((Path(self.model_path) / "config.json").read_text())
                    boi_tok = cfg_obj.get("boi_token_id")
                    eoi_tok = cfg_obj.get("eoi_token_id")
                expanded = []
                ci = 0
                for tok in plain:
                    if tok == img_tok and ci < len(cached):
                        if boi_tok is not None:
                            expanded.append(boi_tok)
                        expanded.extend([img_tok] * cached[ci][1])
                        if eoi_tok is not None:
                            expanded.append(eoi_tok)
                        ci += 1
                    else:
                        expanded.append(tok)
                if ci == len(cached):
                    m.cached_hits = len(cached)
                    m.inputs = {"_cached_images": [c[0] for c in cached]}
                    m.layout = (rendered, (expanded, suffixes, spans))
                    return m.layout[1]

        kw = {"images": images} if images else {}
        if videos:
            kw.update(videos=videos, video_metadata=metas, videos_kwargs={"do_sample_frames": False})
        with self._processor_lock:
            out = self.processor(text=[self._render_prompt(state, rendered[0].suffix)], return_tensors="pt",
                                 add_special_tokens=False, **kw)
        ids = out["input_ids"][0].tolist()
        P = len(ids) - len(suffixes[0])
        head = min(4, next((i for i, t in enumerate(plain) if t in self.model.soft_ids), 0))
        if ids[P:] != suffixes[0] or ids[:head] != plain[:head]:
            raise RuntimeError("the expanded prompt does not match the text layout around its media")
        m.inputs = out
        m.layout = (rendered, (ids[:P], suffixes, spans))
        return m.layout[1]

    def _prefix_and_suffix_ids(self, state, rendered):
        prefix_ids, suffixes, _ = self._layout(state, rendered)
        return prefix_ids, suffixes

    def _split(self, state, rendered):
        return self._layout(state, rendered)

    def _soft(self) -> dict[int, torch.Tensor] | None:
        m = getattr(self._tls, "media", None)
        if m is None:
            return None
        proc, out, soft = self.processor, m.inputs, {}
        if "_cached_images" in out:
            soft[proc.image_token_id] = torch.cat(out["_cached_images"], dim=0)
            return soft
        if "pixel_values" in out:
            px, pos = out["pixel_values"], out["image_position_ids"]
            # Encode and populate VisionCache per image
            images = []
            for p_i, q_i in zip(px, pos):
                n = int((q_i[:, 0] >= 0).sum())
                cols, rows = int(q_i[:n, 0].max()) + 1, int(q_i[:n, 1].max()) + 1
                images.append((p_i[:n], rows, cols))
            feats_list = self.model.vision(images)
            for key, feat in zip(m.image_keys, feats_list):
                self.vision_cache.put(key, feat)
            soft[proc.image_token_id] = torch.cat(feats_list, dim=0)
        if "pixel_values_videos" in out:
            soft[proc.video_token_id] = self.model.soft_tokens(out["pixel_values_videos"], out["video_position_ids"])
        return soft

    def _capped(self, logits: torch.Tensor) -> torch.Tensor:
        cap = self.model.softcap
        return logits if cap is None else torch.tanh(logits / cap) * cap

    def _mass(self, x: torch.Tensor, slots: torch.Tensor, n_slots: list[int]) -> list[float]:
        x, parts = x.float().cpu(), []
        table = self.model.embed_table()
        for a in range(0, table.shape[0], 16384):
            parts.append(torch.logsumexp(self._capped(x @ table[a: a + 16384].float().T), -1))
        total = torch.logsumexp(torch.stack(parts, -1), -1)
        return [float((torch.logsumexp(slots[b, :n].cpu(), -1) - total[b]).exp()) for b, n in enumerate(n_slots)]

    def _sweep(self, prefix_ids, suffixes) -> torch.Tensor:
        """One forward. On CUDA out-of-memory: empty the vision cache, release PyTorch's cached blocks and try
        once more. The retry runs after the `except` block has ended, because while the exception is being handled
        its traceback keeps the failed sweep's frames, and so their tensors, alive: nothing would be freed."""
        try:
            return self.model.forward(prefix_ids, suffixes, self._soft())
        except torch.OutOfMemoryError:
            freed_mib = self.vision_cache.used_bytes / MIB
        log.warning("out of GPU memory during the sweep; cleared the vision cache (%.1f MiB) and retrying once",
                    freed_mib)
        self.vision_cache.clear()
        gc.collect()  # the failed sweep's frames can sit in a reference cycle with its exception
        torch.cuda.empty_cache()
        return self.model.forward(prefix_ids, suffixes, self._soft())

    def _run_batched(self, state, rendered):
        prefix_ids, suffixes, _ = self._split(state, rendered)
        with self._lock:
            x = self._sweep(prefix_ids, suffixes)
        slots = self._capped(x.float() @ self.slot_rows.T)
        mass = self._mass(x, slots, [r.n_slots for r in rendered]) if self.token_mass else [-1.0] * len(rendered)
        self._tls.branches = [(r.qid, len(suffix)) for r, suffix in zip(rendered, suffixes)]
        return [BranchResult(r.qid, r.kind, r.labels, r.descriptions, slots[b, : r.n_slots].tolist(), mass[b],
                             len(suffixes[b])) for b, r in enumerate(rendered)]

    def _run_sequential(self, state, rendered):
        """qev's decide() calls this from inside its handler for an out-of-memory sweep. There is no cheaper path
        to fall back to (_sweep has already retried with the caches freed), and a third sweep started inside that
        handler would run with the failed one's tensors still pinned by the traceback: the error is passed on."""
        exc = sys.exc_info()[1]
        if exc is not None:
            raise exc
        return self._run_batched(state, rendered)


class _EngineModule(types.ModuleType):
    """This module with the old knob names as live views of RUNTIME: `bison.engine.ELEMENTS = 2048` sets
    RUNTIME.elements, as scripts/check_bison_engine.py does to force the chunked paths."""


def _knob(field_name: str) -> property:
    return property(lambda self: getattr(RUNTIME, field_name),
                    lambda self, value: setattr(RUNTIME, field_name, value))


for _old, _new in _LEGACY_KNOBS.items():
    setattr(_EngineModule, _old, _knob(_new))
sys.modules[__name__].__class__ = _EngineModule
