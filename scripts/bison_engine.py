"""StreamDecisionEngine: bison-1 (31B, Gemma 4, text and images) on one 24 GB GPU.

bison-1's BF16 weights are 61 GiB, 2.5x the card. A decision is one forward sweep over the layers and never an
autoregressive loop: the prefill and every question branch go through layer i before layer i+1, so each layer's
weights are needed once per request, however many questions it has. Two ways to hold the weights follow from that:

  all on the GPU (quant_dir=...)   Every decoder matrix and the token embedding stay in VRAM as 5-bit codes
                    (scripts/bison_quant.py); the vision tower stays in VRAM as released. A CUDA kernel expands
                    half a layer at a time into a BF16 scratch buffer, so the matrix products are the usual BF16
                    ones. Nothing is read from host RAM while a request runs.
  streamed (quant_dir=None)        The released BF16 weights, nothing quantized. As many layers as fit stay in
                    VRAM; the others stay in pinned host RAM and each is copied into one of two GPU staging slots
                    on a second CUDA stream, just ahead of the layer that needs it. The vision tower is copied in
                    for the requests that carry images.

Prompts, answer slots, calibration and answer assembly are qev's (inherited through FastDecisionEngine). The forward
pass is written out here, because qev's engine and the transformers model both assume the whole model is on the GPU
in BF16 (scripts/check_bison_engine.py compares this forward with the transformers Gemma 4 modules):

  tokens     one flat list per request: the shared prefix, then each question suffix. No padding, no KV cache.
  attention  full-attention layers use the block-bidirectional mask the checkpoint declares
             (config.json: baseten_modeling_overrides): the prefix attends to the whole prefix, a suffix to the whole
             prefix and to itself. Sliding-window layers stay causal with the model's window.
  GQA        the query heads that share a KV head are folded into the query axis, so K and V are never repeated.
  norms      bfloat16 RMS norms run as one fused CUDA kernel (scripts/kernels/bison.cu), in float32 arithmetic.
  readout    final norm at each suffix's last token, fp32 dot products with the slot-letter rows of the LM head
             (always the released rows), then the model's logit soft-capping.

Images and video frames (qev's convention: `media` items the state refers to as <image:N> / <video:N>) sit in the
state, so they are part of the shared prefix. The vision tower's soft tokens replace the placeholder embeddings; in
the sliding-window layers an image's tokens also see the rest of their own image, as in the base model
(VISION_MASKS).
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

import bison_kernels
from fast_engine import FastDecisionEngine
from qev import media as mmedia
from qev import readout as ro
from qev.calibrate import Calibration
from qev.engine import BranchResult, EngineInfo
from qev.prompt import DEFAULT_STYLE

log = logging.getLogger("bison_engine")
GIB = 2**30
OVERRIDES_KEY = "baseten_modeling_overrides"
FIELDS = (("in_norm", "input_layernorm.weight"), ("q", "self_attn.q_proj.weight"), ("k", "self_attn.k_proj.weight"),
          ("v", "self_attn.v_proj.weight"), ("o", "self_attn.o_proj.weight"), ("q_norm", "self_attn.q_norm.weight"),
          ("k_norm", "self_attn.k_norm.weight"), ("post_attn_norm", "post_attention_layernorm.weight"),
          ("pre_ff_norm", "pre_feedforward_layernorm.weight"), ("gate", "mlp.gate_proj.weight"),
          ("up", "mlp.up_proj.weight"), ("down", "mlp.down_proj.weight"),
          ("post_ff_norm", "post_feedforward_layernorm.weight"), ("scalar", "layer_scalar"))
ELEMENTS = 2**25        # temporaries are built in row chunks of about this many elements
GROUP_BYTES = 2**28     # cap on what one batch of suffixes materializes in a sliding layer (bias, keys, values)
FULL_QUERY_ROWS = 2048  # prefix rows per full-attention call
PARTS = (("q", "k", "v", "o"), ("gate", "up", "down"))  # what a quantized layer expands together
KERNEL_NORM = True      # bfloat16 norms on the GPU run as one fused kernel (scripts/kernels/bison.cu), not 8 torch ops
VISION_FIELDS = tuple((name, key.replace("_proj.weight", "_proj.linear.weight")) for name, key in FIELDS[:-1])
VISION_ELEMENTS = 2**27  # the vision tower runs same-sized images in batches of about this many MLP activations
# How the sliding-window layers treat the soft tokens of one image (or video frame):
#   base    as Gemma 4 does: a soft token also attends to the later tokens of its own image
#   causal  strictly causal, like text
VISION_MASKS = ("base", "causal")


class Shards:
    """Tensors of a (possibly sharded) safetensors checkpoint, by name."""

    def __init__(self, model_dir: str | Path):
        from safetensors import safe_open

        d = Path(model_dir)
        index = d / "model.safetensors.index.json"
        if index.exists():
            self.where = json.loads(index.read_text())["weight_map"]
            self.files = {f: safe_open(str(d / f), framework="pt") for f in set(self.where.values())}
        else:
            f = safe_open(str(d / "model.safetensors"), framework="pt")
            self.files = {"model.safetensors": f}
            self.where = {k: "model.safetensors" for k in f.keys()}

    def has(self, name: str) -> bool:
        return name in self.where

    def get(self, name: str) -> torch.Tensor:
        return self.files[self.where[name]].get_tensor(name)

    def shape(self, name: str) -> tuple[int, ...]:
        return tuple(self.files[self.where[name]].get_slice(name).get_shape())

    def rows(self, name: str, ids: list[int]) -> torch.Tensor:
        """A few rows of a matrix, without reading the rest of it."""
        table = self.files[self.where[name]].get_slice(name)
        return torch.cat([table[i: i + 1] for i in ids])


class Streamer:
    """Copies streamed layers from pinned host buffers into GPU staging slots, ahead of use, on its own CUDA stream.

    The layers are staged in a cycle, so after a sweep the first streamed layers of the next request are already
    on their way. A slot is refilled only after the main stream has finished the layer that used it."""

    def __init__(self, host: dict[int, torch.Tensor], n_slots: int, device: torch.device):
        self.host, self.order, self.device = host, sorted(host), device
        self.slots, self.copy_stream = [], None
        if self.order:
            size = max(t.numel() for t in host.values())
            dtype = next(iter(host.values())).dtype
            self.slots = [torch.empty(size, dtype=dtype, device=device) for _ in range(n_slots)]
            self.copy_stream = torch.cuda.Stream(device)
        self.reset()

    def reset(self) -> None:
        """Restage from the first streamed layer. Waits for every stream first: after a failed sweep the main
        stream may still be reading a slot, and a fresh slot may be memory another kernel is still using."""
        if self.copy_stream is not None:
            torch.cuda.synchronize(self.device)
        self.free, self.staged, self.cursor = deque(range(len(self.slots))), {}, 0
        self._fill(None)

    def close(self) -> None:
        """Let the copies in flight finish before the slots and the pinned buffers can be freed."""
        if self.copy_stream is not None:
            self.copy_stream.synchronize()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _fill(self, after) -> None:
        while self.free and self.order:
            i = self.order[self.cursor % len(self.order)]
            if i in self.staged:  # fewer streamed layers than slots
                return
            self.cursor += 1
            s, src = self.free.popleft(), self.host[i]
            with torch.cuda.stream(self.copy_stream):
                if after is not None:
                    self.copy_stream.wait_event(after)
                self.slots[s][: src.numel()].copy_(src, non_blocking=True)
                self.staged[i] = (s, self.copy_stream.record_event())

    def acquire(self, i: int) -> torch.Tensor:
        s, ready = self.staged[i]
        torch.cuda.current_stream(self.device).wait_event(ready)
        return self.slots[s]

    def release(self, i: int) -> None:
        s, _ = self.staged.pop(i)
        done = torch.cuda.current_stream(self.device).record_event()
        self.free.append(s)
        self._fill(done)


class QuantLayers:
    """Every layer and the token embedding resident in VRAM as packed codes (scripts/bison_quant.py). A CUDA kernel
    expands half a layer at a time (the attention matrices, then the MLP's) into one BF16 scratch buffer, so the
    matrix products are the usual BF16 ones. Of the embedding it expands only the rows a request uses."""

    def __init__(self, quant_dir: str | Path, layouts, device: torch.device):
        from safetensors.torch import load_file

        d = Path(quant_dir)
        meta = json.loads((d / "quant.json").read_text())
        if meta.get("format") != 2:
            raise ValueError(f"{quant_dir} is in an older format: rebuild it with scripts/bison_quant.py build")
        self.bits, self.expand = meta["bits"], bison_kernels.dequant
        self.levels = torch.tensor(meta["levels"], dtype=torch.float32, device=device)
        self.layers = [load_file(str(d / f"layer_{i:02d}.safetensors"), device=str(device))
                       for i in range(len(layouts))]
        self.shapes = [{name: shape for name, _, shape in lay} for lay in layouts]
        self.slot = torch.empty(max(sum(math.prod(sh[name]) for name in part if name in sh)
                                    for sh in self.shapes for part in PARTS), dtype=torch.bfloat16, device=device)
        emb = load_file(str(d / "embed.safetensors"), device=str(device))
        self.vocab, self.hidden = meta["embed_shape"]
        self.emb_bits, self.emb_lut = meta["embed_bits"], emb["lut"]
        self.emb_levels = torch.tensor(meta["embed_levels"], dtype=torch.float32, device=device)
        self.emb_codes, self.emb_scale = emb["codes"].view(self.vocab, -1), emb["scale"].view(self.vocab, -1)
        self.gib = sum(t.numel() * t.element_size() for group in self.layers + [emb] for t in group.values()) / GIB

    def weights(self, i: int, part: int) -> dict[str, torch.Tensor]:
        """Layer i's norm weights and scalar, and the matrices of one part (0 attention, 1 MLP) expanded into the
        scratch buffer. The matrices are valid until the next call."""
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
        """BF16 embedding rows of the token ids (on the device): [len(ids), hidden]."""
        out = torch.empty((ids.shape[0], self.hidden), dtype=torch.bfloat16, device=ids.device)
        self.expand(self.emb_codes[ids].reshape(-1), self.emb_scale[ids].reshape(-1), self.emb_lut, self.emb_levels,
                    out, self.emb_bits)
        return out


def _rms(x: torch.Tensor, weight: torch.Tensor | None, eps: float, inplace: bool = False) -> torch.Tensor:
    """Gemma4RMSNorm: computed in float32, returned in x's dtype. `inplace` lets the result reuse x's memory."""
    if KERNEL_NORM and x.is_cuda and x.dtype == torch.bfloat16:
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
    return max(1, ELEMENTS // n_per_row)


class VisionTower:
    """The Gemma 4 vision encoder with its projection into the decoder's embedding space: patches of one image (or
    video frame) in, soft tokens out. Same arithmetic as transformers' Gemma4VisionModel + Gemma4MultimodalEmbedder
    for an unpadded image; padding patches never reach an output there, so they are dropped before the tower here.

    The weights are either resident in VRAM, or wait in one pinned host buffer and are copied to the GPU per call
    (when the VRAM is given to decoder layers instead)."""

    PREFIX = "model.vision_tower."

    def __init__(self, shards: Shards, config, device: torch.device, dtype: torch.dtype, resident: bool):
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
        names = [("input_proj", self.PREFIX + "patch_embedder.input_proj.weight"),
                 ("std_bias", self.PREFIX + "std_bias"), ("std_scale", self.PREFIX + "std_scale"),
                 ("out_proj", "model.embed_vision.embedding_projection.weight")]
        names += [(f"{i}.{name}", f"{self.PREFIX}encoder.layers.{i}.{key}")
                  for i in range(self.n_layers) for name, key in VISION_FIELDS]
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
        # [2, positions, hidden]: one row per patch column and one per patch row are gathered on the CPU
        self.table = shards.get(self.PREFIX + "patch_embedder.position_embedding_table")
        self.gib = self.host.numel() * self.host.element_size() / GIB
        self.gpu = None
        if resident:
            self.gpu, self.host = self.host.to(device), None

    def _layer(self, w: dict, i: int, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """h [B, N, hidden]; cos, sin [N, 1, 2, head_dim / 2]: the first half of a head rotates with the patch
        column, the second half with the patch row."""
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
        """pixels [B, rows * cols, 3 * patch**2] in [0, 1], patches in row-major order -> [B, tokens, decoder hidden]."""
        dev, k = self.device, self.kernel
        xs, ys = torch.arange(cols).repeat(rows), torch.arange(rows).repeat_interleave(cols)
        pos = (self.table[0][xs].to(self.dtype) + self.table[1][ys].to(self.dtype)).to(dev)
        h = F.linear((2 * (pixels.to(dev, torch.float32) - 0.5)).to(self.dtype), w["input_proj"]) + pos
        cos, sin = self.rope(h[:1], torch.stack((xs, ys), -1)[None].to(dev))
        cos, sin = (t[0].view(-1, 1, 2, self.hd // 2) for t in (cos, sin))
        for i in range(self.n_layers):
            h = self._layer(w, i, h, cos, sin)
        # Average each kernel x kernel square of patches, scale and standardize in float32, as the reference does
        # (it rounds the average to the working dtype first).
        h = h.float().view(-1, rows // k, k, cols // k, k, self.hidden).mean((2, 4)).to(self.dtype)
        h = h.view(h.shape[0], -1, self.hidden).float() * self.hidden ** 0.5
        h = ((h - w["std_bias"].float()) * w["std_scale"].float()).to(self.dtype)
        return F.linear(_rms(h, None, self.eps), w["out_proj"])

    @torch.inference_mode()
    def __call__(self, images: list[tuple[torch.Tensor, int, int]]) -> list[torch.Tensor]:
        """Soft tokens [tokens, decoder hidden] of each (patches [rows * cols, pixels], rows, cols)."""
        buf = self.gpu if self.gpu is not None else self.host.to(self.device, non_blocking=True)
        w = {name: buf[off: off + math.prod(shape)].view(shape) for name, _, off, shape in self.layout}
        out: list = [None] * len(images)
        sizes: dict[tuple[int, int], list[int]] = {}
        for j, (_, rows, cols) in enumerate(images):
            sizes.setdefault((rows, cols), []).append(j)
        for (rows, cols), idx in sizes.items():  # images of one size (the frames of a video) share a batch
            step = max(1, VISION_ELEMENTS // (rows * cols * self.width))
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
    groups: list[tuple]  # padded suffix batches for the sliding layers: (lo, hi, row index, real positions, mask)
    long: list[tuple[int, int]]  # suffixes longer than the window: attended in window-sized steps instead
    runs: list[tuple[int, int]] = field(default_factory=list)  # prefix row ranges that are one image's soft tokens
    block: torch.Tensor | None = None  # [P]: index of the run a prefix row is in, -1 for text
    masks: dict = field(default_factory=dict)

    def reach(self, b: int) -> int:
        """Last key row + 1 that prefix queries before row b may need in a sliding layer."""
        return max([b] + [e for s, e in self.runs if s < b < e])

    def vision(self, a: int, b: int) -> bool:
        return any(s < b and e > a for s, e in self.runs)


class StreamModel:
    """The Gemma 4 text decoder of a checkpoint, run layer by layer with streamed weights."""

    def __init__(self, model_dir: str, device: str = "cuda:0", resident_layers: int | None = None,
                 vram_reserve_gib: float = 5.0, n_slots: int = 2, quant_dir: str | None = None,
                 vision_mask: str = "base", vision_resident: bool | None = None):
        import transformers
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

        t0 = time.perf_counter()
        self.device = torch.device(device)
        if self.device.type == "cuda":
            # Under WDDM an overflow does not fail, it spills into system RAM and runs 10-100x slower. Cap the
            # allocator at what is free now, so an overflow raises OutOfMemoryError instead.
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info(self.device)
            mine = torch.cuda.memory_reserved(self.device)
            torch.cuda.set_per_process_memory_fraction(max(0.05, min(1.0, (free + mine - GIB // 4) / total)),
                                                       self.device)
        config = transformers.AutoConfig.from_pretrained(model_dir, local_files_only=True)
        tc = config.get_text_config()
        if vision_mask not in VISION_MASKS:
            raise ValueError(f"vision_mask must be one of {VISION_MASKS}")
        # The base model lets an image's soft tokens see their whole image in the sliding layers only when its
        # config says so; otherwise they are causal like text.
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

        sh = self.shards = Shards(model_dir)
        self.prefix = next(p for p in ("model.language_model.", "model.") if sh.has(p + "norm.weight"))
        self.layouts: list[list[tuple[str, int, tuple[int, ...]]]] = []  # per layer: (field, offset, shape)
        numel, self.dims = [], []  # per layer: elements, and (heads, kv heads, head dim, value = key projection)
        for i in range(self.n_layers):
            entries, off = [], 0
            for name, key in FIELDS:
                full = f"{self.prefix}layers.{i}.{key}"
                if sh.has(full):  # the full-attention layers of a k_eq_v model have no v_proj
                    shape = sh.shape(full)
                    entries.append((name, off, shape))
                    off += math.prod(shape)
            self.layouts.append(entries)
            numel.append(off)
            shapes = {name: shape for name, _, shape in entries}
            hd = shapes["q_norm"][0]
            self.dims.append((shapes["q"][0] // hd, shapes["k"][0] // hd, hd, "v" not in shapes))
        self.max_heads = max(d[0] for d in self.dims)

        probe = sh.get(self.prefix + "norm.weight")
        self.dtype, item = probe.dtype, probe.element_size()
        self.kv_bytes = max([d[1] * d[2] for d, sl in zip(self.dims, self.sliding) if sl] + [0]) * item
        self.final_norm = probe.to(self.device)
        self.quant = None
        if quant_dir is not None:  # every layer resident as packed codes: nothing is streamed
            if self.dtype != torch.bfloat16:
                raise ValueError("quantized layers expand to bfloat16 only")
            resident_layers = 0
        if resident_layers is None:
            free = torch.cuda.mem_get_info(self.device)[0] if self.device.type == "cuda" else 0
            budget = free - vram_reserve_gib * GIB - n_slots * max(numel) * item
            resident_layers = max(0, min(self.n_layers, int(budget // (sum(numel) / self.n_layers * item))))
        r = min(self.n_layers, resident_layers)
        resident = {i for i in range(self.n_layers) if (i + 1) * r // self.n_layers > i * r // self.n_layers}

        self.gpu: dict[int, dict[str, torch.Tensor]] = {}
        host: dict[int, torch.Tensor] = {}
        keys = dict(FIELDS)
        if quant_dir is not None:
            self.quant = QuantLayers(quant_dir, self.layouts, self.device)
            log.info("%d layers resident as %d-bit codes (%.1f GiB), loaded in %.0fs", self.n_layers,
                     self.quant.bits, self.quant.gib, time.perf_counter() - t0)
        for i in range(0 if self.quant is None else self.n_layers, self.n_layers):
            if i in resident:
                buf = torch.empty(numel[i], dtype=self.dtype, device=self.device)
            else:
                buf = torch.empty(numel[i], dtype=self.dtype, pin_memory=self.device.type == "cuda")
            for name, off, _ in self.layouts[i]:
                t = sh.get(f"{self.prefix}layers.{i}.{keys[name]}")
                if t.dtype != self.dtype:
                    raise ValueError(f"layer {i} {name} is {t.dtype}, expected {self.dtype}")
                buf[off: off + t.numel()].copy_(t.reshape(-1))
                del t
            if i in resident:
                self.gpu[i] = self._views(buf, i)
            else:
                host[i] = buf
            if (i + 1) % 10 == 0:
                log.info("loaded %d/%d layers (%.0fs)", i + 1, self.n_layers, time.perf_counter() - t0)
        self.streamer = Streamer(host, n_slots, self.device)
        self.vision = None
        if getattr(config, "vision_config", None) is not None and sh.has(VisionTower.PREFIX + "std_bias"):
            # On codes everything lives in VRAM. Streaming, the VRAM goes to decoder layers and the tower is copied
            # in for the requests that need it.
            keep = self.quant is not None if vision_resident is None else vision_resident
            self.vision = VisionTower(sh, config, self.device, self.dtype, keep)
            log.info("vision tower: %.1f GiB %s", self.vision.gib,
                     "in VRAM" if keep else "in host RAM, on the GPU only while a request with images runs")
        # Streaming: the table stays on the CPU and a request's rows are gathered there. On codes: it is in VRAM.
        self.embed = None if self.quant is not None else sh.get(self.prefix + "embed_tokens.weight")
        self._table_lock = threading.Lock()
        self.hidden = sh.shape(self.prefix + "embed_tokens.weight")[1]
        self.embed_scale = torch.tensor(self.hidden ** 0.5).to(self.dtype).to(self.device)
        self.resident_gib = self.quant.gib if self.quant else sum(numel[i] for i in resident) * item / GIB
        self.streamed_gib = sum(numel[i] for i in host) * item / GIB
        self.load_s = time.perf_counter() - t0
        if self.quant is None:
            log.info("%d layers: %d resident (%.1f GiB), %d streamed (%.1f GiB), loaded in %.0fs", self.n_layers,
                     len(resident), self.resident_gib, len(host), self.streamed_gib, self.load_s)

    def _views(self, buf: torch.Tensor, i: int) -> dict[str, torch.Tensor]:
        return {name: buf[off: off + math.prod(shape)].view(shape) for name, off, shape in self.layouts[i]}

    def head_rows(self, ids: list[int]) -> torch.Tensor:
        """fp32 rows of the LM head (tied to the input embedding) for the given token ids, on the device. Always
        the released weights, also when the decoder runs on codes."""
        rows = self.shards.rows(self.prefix + "embed_tokens.weight", ids)
        if self.shards.has("lm_head.weight"):
            head = self.shards.rows("lm_head.weight", ids)
            if not torch.equal(head, rows):
                log.warning("lm_head rows differ from the embedding rows; using lm_head")
            rows = head
        return rows.float().to(self.device)

    def embed_table(self) -> torch.Tensor:
        """The released embedding table on the CPU (on codes: loaded on first use, for diagnostics only)."""
        with self._table_lock:
            if self.embed is None:
                self.embed = self.shards.get(self.prefix + "embed_tokens.weight")
        return self.embed

    # ------------------------------------------------------------------ building blocks
    def _norm(self, x: torch.Tensor, weight: torch.Tensor | None, inplace: bool = False) -> torch.Tensor:
        if KERNEL_NORM and x.is_cuda and x.dtype == torch.bfloat16:  # one pass, no temporaries: nothing to chunk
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
        """rope(norm(x @ weight.T)) as [N, heads, hd]. With also_value, the unscaled norm of the same projection
        too: the value states of a k_eq_v layer."""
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
        """Attention of q [B, n, H, hd] over k, v [B, K, G, hd] -> [B, n, H*hd]; mask [R*n, K] with R = H // G.

        The R query heads that share a KV head are folded into the query axis (attention is independent per query
        row), so K and V are never repeated per head. torch's own enable_gqa path falls back to the math kernel,
        which materializes the full score matrix (10 GiB at 8K tokens, head_dim 512)."""
        bsz, n, heads, hd = q.shape
        g = k.shape[2]
        r = heads // g
        qf = q.view(bsz, n, g, r, hd).permute(0, 2, 3, 1, 4).reshape(bsz * g, 1, r * n, hd)
        kf = k.permute(0, 2, 1, 3).reshape(bsz * g, 1, -1, hd)
        vf = v.permute(0, 2, 1, 3).reshape(bsz * g, 1, -1, hd)
        o = F.scaled_dot_product_attention(qf, kf, vf, attn_mask=mask, scale=1.0)
        return o.view(bsz, g, r, n, hd).permute(0, 3, 1, 2, 4).reshape(bsz, n, heads * hd)

    def _kv(self, w: dict, x: torch.Tensor, rope, dims):
        """Key and value states of every row: [N, kv heads, head_dim] each."""
        _, kv, hd, k_eq_v = dims
        k, v = self._heads(x, w["k"], kv, hd, w["k_norm"], rope, also_value=k_eq_v)
        if not k_eq_v:
            v = self._norm(self._linear(x, w["v"]).view(-1, kv, hd), None, inplace=True)
        return k, v

    def _queries(self, w: dict, x: torch.Tensor, rope, dims, a: int, b: int) -> torch.Tensor:
        """Query states of rows [a, b): [1, b - a, heads, head_dim]. Built per call, so no [N, heads, head_dim]
        tensor is ever held (600 MiB at 18K tokens in a full-attention layer)."""
        heads, _, hd, _ = dims
        return self._heads(x[a:b], w["q"], heads, hd, w["q_norm"], (rope[0][a:b], rope[1][a:b]))[0][None]

    def _attend_full(self, w: dict, x: torch.Tensor, c: _Ctx, dims) -> torch.Tensor:
        """Attention output after o_proj, [N, hidden]."""
        rope = c.rope[False]
        k, v = self._kv(w, x, rope, dims)
        out = torch.empty_like(x)
        kp, vp = k[None, : c.P], v[None, : c.P]
        for a in range(0, c.P, FULL_QUERY_ROWS):  # block 0: the prefix sees the whole prefix
            b = min(c.P, a + FULL_QUERY_ROWS)
            out[a:b] = F.linear(self._attend(self._queries(w, x, rope, dims, a, b), kp, vp)[0], w["o"])
        for a, b in c.bounds:  # block 1: a suffix sees the whole prefix and itself
            o = self._attend(self._queries(w, x, rope, dims, a, b), torch.cat((kp, k[None, a:b]), 1),
                             torch.cat((vp, v[None, a:b]), 1))
            out[a:b] = F.linear(o[0], w["o"])
        return out

    def _window_mask(self, c: _Ctx, a: int, b: int, ka: int, kb: int, r: int) -> torch.Tensor:
        """[r * (b - a), kb - ka] mask of prefix queries [a, b) over keys [ka, kb), tiled for r folded heads: the
        causal sliding window, and for a soft token also the later tokens of its own image (transformers:
        AND(window, OR(causal, same image)), where the window only bounds how far back a query sees)."""
        plain = not c.vision(a, b)
        key = (b - a, kb - ka, a - ka, r) if plain else (a, r)  # text-only chunks of one shape share a mask
        if key not in c.masks:
            qi = torch.arange(a, b, device=self.device)[:, None]
            kj = torch.arange(ka, kb, device=self.device)[None]
            seen = kj <= qi
            if not plain:
                seen |= (c.block[ka:kb][None] == c.block[a:b][:, None]) & (c.block[a:b][:, None] >= 0)
            c.masks[key] = (seen & (kj > qi - self.window)).repeat(r, 1)
        return c.masks[key]

    def _attend_sliding(self, w: dict, x: torch.Tensor, c: _Ctx, dims) -> torch.Tensor:
        """Attention output after o_proj, [N, hidden]."""
        heads, kv, hd, _ = dims
        rope = c.rope[True]
        k, v = self._kv(w, x, rope, dims)
        out = torch.empty_like(x)
        win, r = self.window, heads // kv
        for a in range(0, c.P, win):  # prefix: queries [a, b) see keys [ka, kb) through the window
            b, ka = min(c.P, a + win), max(0, a - (win - 1))
            kb = c.reach(b)  # past b only when an image's soft tokens straddle b
            q = self._queries(w, x, rope, dims, a, b)
            if a == 0 and not c.vision(a, b):  # the window does not bind yet: plain causal attention, which has
                o = F.scaled_dot_product_attention(  # a faster kernel
                    q.transpose(1, 2), k[:b].transpose(0, 1).repeat_interleave(r, 0)[None],
                    v[:b].transpose(0, 1).repeat_interleave(r, 0)[None], is_causal=True, scale=1.0)
                o = o[0].transpose(0, 1).reshape(b, heads * hd)
            else:
                o = self._attend(q, k[None, ka:kb], v[None, ka:kb], self._window_mask(c, a, b, ka, kb, r))[0]
            out[a:b] = F.linear(o, w["o"])
        tail = max(0, c.P - (win - 1))
        for g, (lo, hi, idx, flat, mask) in enumerate(c.groups):  # suffixes, right-padded: each sees the prefix
            n = idx.shape[0]                                       # tail and its own past
            if ("group", g, r) not in c.masks:
                c.masks[("group", g, r)] = mask.repeat(r, 1)
            q = self._queries(w, x, rope, dims, lo, hi)[0][idx - lo]
            ks = torch.cat((k[None, tail: c.P].expand(n, -1, -1, -1), k[idx]), dim=1)
            vs = torch.cat((v[None, tail: c.P].expand(n, -1, -1, -1), v[idx]), dim=1)
            o = self._attend(q, ks, vs, c.masks[("group", g, r)]).reshape(-1, heads * hd)
            out[lo:hi] = F.linear(o[flat], w["o"])
        for a, b in c.long:  # a suffix longer than the window: in steps, like the prefix
            for qa in range(a, b, win):
                qb, ka = min(b, qa + win), max(a, qa - (win - 1))
                pa = min(c.P, max(0, c.P + (qa - a) - (win - 1)))  # prefix rows still inside this step's window
                if ("long", qa, r) not in c.masks:
                    qpos = c.P + torch.arange(qa - a, qb - a, device=self.device)[:, None]
                    kpos = torch.cat((torch.arange(pa, c.P, device=self.device),
                                      c.P + torch.arange(ka - a, qb - a, device=self.device)))[None]
                    c.masks[("long", qa, r)] = ((kpos <= qpos) & (kpos > qpos - win)).repeat(r, 1)
                o = self._attend(self._queries(w, x, rope, dims, qa, qb), torch.cat((k[pa: c.P], k[ka:qb]))[None],
                                 torch.cat((v[pa: c.P], v[ka:qb]))[None], c.masks[("long", qa, r)])[0]
                out[qa:qb] = F.linear(o, w["o"])
        return out

    def _layer(self, i: int, w: dict | None, h: torch.Tensor, c: _Ctx) -> torch.Tensor:
        """One decoder layer, updating h in place. w=None: the layer is expanded from codes, one half at a time."""
        if w is None:
            w = self.quant.weights(i, 0)
        x = self._norm(h, w["in_norm"])
        a = (self._attend_sliding if self.sliding[i] else self._attend_full)(w, x, c, self.dims[i])
        h.add_(self._norm(a, w["post_attn_norm"], inplace=True))
        del x, a
        if self.quant is not None:
            w = self.quant.weights(i, 1)
        x = self._norm(h, w["pre_ff_norm"])
        h.add_(self._norm(self._mlp(x, w), w["post_ff_norm"], inplace=True))
        return h.mul_(w["scalar"])

    def _groups(self, P: int, bounds: list[tuple[int, int]]):
        """Right-padded batches of suffixes for the sliding layers, sized so one call's temporaries stay small, and
        the suffixes that are longer than the window (they are not batched)."""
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
                # A batch materializes the attention bias, and each suffix's own copy of the keys and values it
                # sees (the prefix tail and itself), twice over: concatenated, then laid out per KV head.
                cost = (end - start + 1) * (tail + wider) * (wider * self.max_heads * 2 + 4 * self.kv_bytes)
                if end > start and cost > GROUP_BYTES:
                    break
                width, end = wider, end + 1
            t = torch.arange(width, device=dev)[None]
            n = torch.tensor(lens[start:end], device=dev)[:, None]
            first = torch.tensor([a for a, _ in bounds[start:end]], device=dev)[:, None]
            idx = first + torch.minimum(t, n - 1)  # padding repeats a suffix's last token
            # Positions of the real tokens in the flattened [suffixes, width] grid: in order, they are exactly the
            # rows [lo, hi). Built from Python ints, so the forward never waits on the GPU for a shape.
            flat = torch.tensor([j * width + i for j, m in enumerate(lens[start:end]) for i in range(m)], device=dev)
            kr = torch.arange(-tail, width, device=dev)[None]  # key positions relative to the suffix start
            mask = (kr <= t.T) & (kr > t.T - self.window)
            out.append((bounds[start][0], bounds[end - 1][1], idx, flat, mask))
            start = end
        return out, long

    # ------------------------------------------------------------------ the sweep
    def soft_tokens(self, pixels: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Soft tokens of a batch of images or video frames as the transformers processor lays them out: pixels
        [images, max patches, 3 * patch**2] in [0, 1], positions [images, max patches, 2] as (column, row) with -1
        for padding. Returns [all tokens, hidden], image after image."""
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
        """Final normed hidden state at the last token of every suffix: [len(suffixes), hidden]. `soft` maps a
        placeholder token id (image, video) to the soft tokens that replace its rows of the prefix, in order."""
        dev, P = self.device, len(prefix_ids)
        bounds, a = [], P
        for s in suffixes:
            bounds.append((a, a + len(s)))
            a += len(s)
        ids = torch.tensor(list(prefix_ids) + [t for s in suffixes for t in s], dtype=torch.long)
        pos = torch.cat([torch.arange(P)] + [torch.arange(P, P + len(s)) for s in suffixes]).to(dev)
        if self.quant is not None:
            h = self.quant.embed(ids.to(dev)).mul_(self.embed_scale)
        else:
            h = self.embed[ids].to(dev) * self.embed_scale
        runs, block = [], None
        if self.soft_ids.intersection(prefix_ids) - set(soft or ()):
            raise ValueError("the prefix has image or video placeholders that no soft tokens were given for")
        if soft:
            if any(t in self.soft_ids for s in suffixes for t in s):
                raise ValueError("image and video placeholders belong in the prefix")
            for tok, feats in soft.items():  # soft tokens are not scaled like text embeddings
                rows = [i for i, t in enumerate(prefix_ids) if t == tok]
                if len(rows) != feats.shape[0]:
                    raise ValueError(f"{len(rows)} placeholders of token {tok} for {feats.shape[0]} soft tokens")
                h[torch.tensor(rows, device=dev)] = feats.to(h.dtype)
            soft = set(soft)  # the features are in h now: do not keep them alive through the sweep
            if self.vision_blocks:  # one run of consecutive placeholders is one image or one video frame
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
        try:
            for i in range(self.n_layers):
                if i in self.gpu:
                    h = self._layer(i, self.gpu[i], h, c)
                elif self.quant is not None:
                    h = self._layer(i, None, h, c)
                else:
                    h = self._layer(i, self._views(self.streamer.acquire(i), i), h, c)
                    self.streamer.release(i)
        except BaseException:
            self.streamer.reset()
            raise
        last = torch.tensor([b - 1 for _, b in bounds], device=dev)
        return _rms(h[last], self.final_norm, self.eps)


@dataclass
class _Media:
    """The media of the request a thread is answering."""

    items: list[dict]
    loaded: tuple  # (images, videos, video metadata), as qev.media.load returns them
    layout: tuple | None = None  # (rendered, (prefix ids, suffixes, spans)) once the placeholders are expanded
    inputs: dict | None = None  # the processor's pixel and patch-position tensors


class StreamDecisionEngine(FastDecisionEngine):
    """qev's decide() over a StreamModel. Drop-in for DecisionEngine wherever only decide() and info are used.

    A request may carry `media` the way qev's multimodal engine takes it (qev/media.py): a list of
    {"type": "image", "path" | "url" | "data" | "image": ...} and {"type": "video", "frames": [...], "fps": ...}
    items that the state refers to as <image:N> / <video:N>, once each and in order."""

    def __init__(self, model_path: str, device: str = "cuda:0", calibration: Calibration | None = None,
                 max_branch_tokens: int = 32768, max_request_tokens: int = 65536, resident_layers: int | None = None,
                 vram_reserve_gib: float = 5.0, style=DEFAULT_STYLE, template_kwargs: dict | None = None,
                 attention: str | None = None, token_mass: bool = False, quant_dir: str | None = None,
                 vision_mask: str = "base", media_root: str | None = None, allow_local_paths: bool = True,
                 **_ignored) -> None:
        import transformers

        # No super().__init__(): it would load the whole model onto the GPU.
        self.model_path, self.device, self.style = model_path, torch.device(device), style
        self.max_branch_tokens, self.max_request_tokens = max_branch_tokens, max_request_tokens
        self.fork_token_budget = 0
        self._tls = threading.local()  # per thread: .media (the request's _Media) and .memo (its token layout)
        self.tokenize_once, self._memo = True, None
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.template_kwargs = template_kwargs or {}
        self.model_type = "gemma4"
        self.slot_ids = self._verify_slots()

        overrides = json.loads((Path(model_path) / "config.json").read_text()).get(OVERRIDES_KEY) or {}
        masks = overrides.get("attention", {})
        declared = {"block_bidirectional": "noncausal", "causal": "causal"}.get(masks.get("full_attention", "causal"))
        if declared is None or masks.get("sliding_attention", "causal") != "causal":
            raise ValueError(f"unsupported attention overrides {masks}")
        if overrides.get("readout", "slot_lm") != "slot_lm":
            raise ValueError("only the slot_lm readout is implemented")
        self.readout = ro.Readout(ro.ReadoutConfig(attention=attention or declared))
        if not self.readout.config.noncausal:
            raise ValueError("the causal mask is not implemented in the streamed forward")

        cal = Path(model_path) / "calibration.json"
        self.calibration = calibration or (Calibration.load(cal) if cal.exists() else Calibration())
        self.model = StreamModel(model_path, device, resident_layers, vram_reserve_gib, quant_dir=quant_dir,
                                 vision_mask=vision_mask)
        self.slot_rows = self.model.head_rows(self.slot_ids)
        self._lock = threading.Lock()  # the staging slots are shared state: one sweep at a time
        self.media_root, self.allow_local_paths = media_root, allow_local_paths
        self._processor_lock = threading.Lock()  # the processor sets padding on its tokenizer: one call at a time
        self.processor = None
        if self.model.vision is not None:  # resizes and patches images, and expands their placeholders
            self.processor = transformers.AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.token_mass = token_mass
        self.info = EngineInfo(
            model_path=model_path, model_type=self.model_type, dtype=str(self.model.dtype).removeprefix("torch."),
            device=str(self.device), fork_mode="batched", fork_max_abs_diff=None,
            transformers_version=transformers.__version__, torch_version=torch.__version__,
            extra={"attention": self.readout.config.attention, "readout": "slot_lm",
                   "calibration": self.calibration.source, "engine": "stream",
                   "weights": f"{self.model.quant.bits}-bit codes" if self.model.quant else "bf16",
                   "resident_layers": len(self.model.gpu), "resident_gib": self.model.resident_gib,
                   "streamed_gib": self.model.streamed_gib, "template_kwargs": self.template_kwargs,
                   "multimodal": self.processor is not None, "vision_mask": vision_mask})

    @property
    def _memo(self):  # FastDecisionEngine's layout memo, kept per thread: requests may overlap outside the sweep
        return getattr(self._tls, "memo", None)

    @_memo.setter
    def _memo(self, value) -> None:
        self._tls.memo = value

    # ------------------------------------------------------------------ images and video frames
    def decide(self, request, debias: int = 1, debug: bool = False, media: list | None = None):
        """Answer a request whose state may reference `media` (the request's own `media` field, or the argument)."""
        items = mmedia.check_items(media if media is not None else getattr(request, "media", None))
        if not items:
            try:
                return super().decide(request, debias=debias, debug=debug)
            finally:
                self._memo = None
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
        self._tls.media = m = _Media(items, loaded)
        try:
            response, meta = super().decide(request, debias=debias, debug=debug)
        finally:
            self._tls.media = self._memo = None
        meta["media"] = {"images": len(loaded[0]), "videos": len(loaded[1]), "load_s": load_s,
                         "soft_tokens": sum(t in self.model.soft_ids for t in m.layout[1][0])}
        meta["timing"]["total_s"] += load_s
        return response, meta

    def _render_prompt(self, state, suffix: str) -> str:
        m = getattr(self._tls, "media", None)
        if m is None:
            return super()._render_prompt(state, suffix)
        from qev.prompt import build_messages

        return mmedia.render_prompt(self.processor, self.template_kwargs, build_messages(state, suffix, self.style),
                                    m.items)

    def _layout(self, state, rendered):
        """With media: the text layout first, every image or video still one placeholder token. Then the processor
        expands the placeholders of the first branch's prompt and builds the pixel tensors; that prompt must end
        with the branch's own suffix, so the expanded prefix is exact by construction."""
        m = getattr(self._tls, "media", None)
        if m is None:
            return super()._layout(state, rendered)
        if m.layout is not None and m.layout[0] is rendered:
            return m.layout[1]
        plain, suffixes, spans = super()._layout(state, rendered)
        if any(t in self.model.soft_ids for s in suffixes for t in s):
            raise mmedia.MediaError("media placeholders belong in the state, not in a question")
        images, videos, metas = m.loaded
        kw = {"images": images} if images else {}
        if videos:  # the frames are the caller's: none are dropped or resampled
            kw.update(videos=videos, video_metadata=metas, videos_kwargs={"do_sample_frames": False})
        with self._processor_lock:
            out = self.processor(text=[self._render_prompt(state, rendered[0].suffix)], return_tensors="pt",
                                 add_special_tokens=False, **kw)
        ids = out["input_ids"][0].tolist()
        P = len(ids) - len(suffixes[0])
        # The suffix must match exactly. Of the prefix only the head is compared (no doubled special tokens): the
        # text right before a video may tokenize differently once the video's first timestamp follows it.
        head = min(4, next((i for i, t in enumerate(plain) if t in self.model.soft_ids), 0))
        if ids[P:] != suffixes[0] or ids[:head] != plain[:head]:
            raise RuntimeError("the expanded prompt does not match the text layout around its media")
        m.inputs = out
        m.layout = (rendered, (ids[:P], suffixes, spans))
        return m.layout[1]

    def _soft(self) -> dict[int, torch.Tensor] | None:
        """Soft tokens of this thread's media, by placeholder token id. Call with the sweep lock held."""
        m = getattr(self._tls, "media", None)
        if m is None:
            return None
        proc, out, soft = self.processor, m.inputs, {}
        if "pixel_values" in out:
            soft[proc.image_token_id] = self.model.soft_tokens(out["pixel_values"], out["image_position_ids"])
        if "pixel_values_videos" in out:
            soft[proc.video_token_id] = self.model.soft_tokens(out["pixel_values_videos"], out["video_position_ids"])
        return soft

    def _capped(self, logits: torch.Tensor) -> torch.Tensor:
        cap = self.model.softcap
        return logits if cap is None else torch.tanh(logits / cap) * cap

    def _mass(self, x: torch.Tensor, slots: torch.Tensor, n_slots: list[int]) -> list[float]:
        """Probability mass on each branch's slot letters, from the full vocabulary (CPU; a diagnostic)."""
        x, parts = x.float().cpu(), []
        table = self.model.embed_table()
        for a in range(0, table.shape[0], 16384):
            parts.append(torch.logsumexp(self._capped(x @ table[a: a + 16384].float().T), -1))
        total = torch.logsumexp(torch.stack(parts, -1), -1)
        return [float((torch.logsumexp(slots[b, :n].cpu(), -1) - total[b]).exp()) for b, n in enumerate(n_slots)]

    def _run_batched(self, state, rendered):
        prefix_ids, suffixes, _ = self._split(state, rendered)
        with self._lock:
            x = self.model.forward(prefix_ids, suffixes, self._soft())
        slots = self._capped(x.float() @ self.slot_rows.T)
        mass = self._mass(x, slots, [r.n_slots for r in rendered]) if self.token_mass else [-1.0] * len(rendered)
        return [BranchResult(r.qid, r.kind, r.labels, r.descriptions, slots[b, : r.n_slots].tolist(), mass[b],
                             len(suffixes[b])) for b, r in enumerate(rendered)]

    _run_sequential = _run_batched
