"""Weight quantization for bison-1's all-on-GPU path (scripts/bison_engine.py, quant_dir=...).

Format, per weight matrix (flat, row-major; every matrix has a multiple of 64 inputs per row):
  codes   `bits` bits per weight, an index into one shared table of 2**bits levels. 8 codes pack into `bits` bytes,
          little-endian: code j of a unit sits at bits [j*bits, (j+1)*bits).
  scale   one byte per group of 64 consecutive weights, an index into the matrix's own table of 256 scales (`lut`),
          which is log-spaced over the range of that matrix's group scales (at most 8 octaves).
  weight  = bfloat16(level[code] * lut[scale]), computed in float32.
That is bits + 0.125 bits per weight. The levels are a 1-D Lloyd-Max codebook fitted to the model's own weights after
dividing each group by its scale; each group's scale is the least-squares fit to its codes, then snapped to the table.

The decoder's matrices and the token embedding are stored this way (the embedding with its own level table; a
request expands only the rows of its tokens). Norm weights and layer scalars are copied unchanged.

At run time the codes stay in VRAM and a CUDA kernel (scripts/kernels/bison.cu) expands half a layer at a time into a
BF16 scratch buffer, so the matrix products are the same BF16 cuBLAS calls as for the released weights.

    python scripts/bison_quant.py study [--layer 30]         # SNR of a few formats on one layer's matrices
    python scripts/bison_quant.py build --bits 5 [--out DIR] # quantize the decoder into DIR (default <model>-q<bits>)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

FORMAT = 2
GROUP = 64
SCALE_OCTAVES = 8.0  # groups more than this far below a matrix's largest scale share its smallest table entry
MODEL = os.environ.get("BISON_MODEL", "/models/bison-1")
MATRICES = ("q", "k", "v", "o", "gate", "up", "down")  # FIELDS names of bison_engine that are quantized


def fit_levels(x: torch.Tensor, bits: int, iters: int = 60) -> torch.Tensor:
    """Symmetric Lloyd-Max levels (2**bits of them, ascending) for the 1-D sample x."""
    half = 2 ** (bits - 1)
    a = x.abs().float().flatten()
    a = a[torch.randperm(a.numel(), device=a.device)[: 4_000_000]].sort().values
    lv = torch.quantile(a[:: max(1, a.numel() // 100_000)], (torch.arange(half, device=a.device) + 0.5) / half)
    for _ in range(iters):
        edges = (lv[1:] + lv[:-1]) / 2
        idx = torch.bucketize(a, edges)
        sums = torch.zeros(half, device=a.device).index_add_(0, idx, a)
        cnt = torch.zeros(half, device=a.device).index_add_(0, idx, torch.ones_like(a))
        lv = torch.where(cnt > 0, sums / cnt.clamp(min=1), lv)
    return torch.cat((-lv.flip(0), lv))


def _codes(x: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    return torch.bucketize(x, (levels[1:] + levels[:-1]) / 2)


def encode(w: torch.Tensor, levels: torch.Tensor, refine: int = 2, rows: int = 2**17):
    """codes [n_groups, GROUP] (uint8), scale codes [n_groups] (uint8) and the scale table [256] (float32)."""
    groups = w.reshape(-1, GROUP)
    codes = torch.empty(groups.shape, dtype=torch.uint8, device=w.device)
    fit = torch.empty(groups.shape[0], dtype=torch.float32, device=w.device)
    for a in range(0, groups.shape[0], rows):  # in slices, to keep the temporaries small
        g = groups[a: a + rows].float()
        s = g.pow(2).mean(1, keepdim=True).sqrt().clamp(min=1e-30)
        for _ in range(refine):
            lv = levels[_codes(g / s, levels)]
            s = ((g * lv).sum(1, keepdim=True) / lv.pow(2).sum(1, keepdim=True).clamp(min=1e-30)).clamp(min=1e-30)
        fit[a: a + rows] = s[:, 0]
    log = fit.log2()
    hi = float(log.max())
    lo = max(float(log.min()), hi - SCALE_OCTAVES)
    step = max((hi - lo) / 255, 1e-9)
    lut = torch.exp2(lo + step * torch.arange(256, device=w.device, dtype=torch.float32))
    scale = ((log - lo) / step).round().clamp(0, 255).to(torch.uint8)
    for a in range(0, groups.shape[0], rows):
        codes[a: a + rows] = _codes(groups[a: a + rows].float() / lut[scale[a: a + rows].long()][:, None], levels)
    return codes, scale, lut


def pack(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """codes [..., 8k] (uint8, < 2**bits) -> bytes [..., bits * k] (uint8)."""
    units = codes.reshape(-1, 8)
    out = torch.empty((units.shape[0], bits), dtype=torch.uint8, device=codes.device)
    for a in range(0, units.shape[0], 2**22):  # in slices: the 64-bit temporaries are 8x the codes
        c = units[a: a + 2**22].to(torch.int64)
        word = sum(c[:, j] << (bits * j) for j in range(8))
        out[a: a + 2**22] = torch.stack([(word >> (8 * b)) & 255 for b in range(bits)], 1).to(torch.uint8)
    return out.reshape(-1)


def unpack(packed: torch.Tensor, bits: int) -> torch.Tensor:
    p = packed.reshape(-1, bits).to(torch.int64)
    word = sum(p[:, b] << (8 * b) for b in range(bits))
    return torch.stack([(word >> (bits * j)) & (2 ** bits - 1) for j in range(8)], 1).reshape(-1)


def decode(packed: torch.Tensor, scale: torch.Tensor, lut: torch.Tensor, levels: torch.Tensor, bits: int) -> torch.Tensor:
    """The reference for the CUDA kernel: flat bfloat16 weights."""
    lv = levels.float()[unpack(packed, bits)].reshape(-1, GROUP)
    return (lv * lut.float()[scale.long()][:, None]).to(torch.bfloat16).reshape(-1)


def snr_db(w: torch.Tensor, w_hat: torch.Tensor) -> float:
    w, w_hat = w.float().flatten(), w_hat.float().flatten()
    return float(10 * torch.log10(w.pow(2).sum() / (w - w_hat).pow(2).sum()))


def _layer_matrices(shards, prefix: str, i: int):
    from bison_engine import FIELDS

    for name, key in FIELDS:
        full = f"{prefix}layers.{i}.{key}"
        if name in MATRICES and shards.has(full):
            yield name, shards.get(full)


def _normalized(w: torch.Tensor, every: int = 97) -> torch.Tensor:
    g = w.float().reshape(-1, GROUP)[:: every]
    return (g / g.pow(2).mean(1, keepdim=True).sqrt().clamp(min=1e-12)).flatten()


def _sample(shards, prefix: str, layers, device) -> torch.Tensor:
    """Group-normalized weights from a few layers, to fit the level table on."""
    return torch.cat([_normalized(w.to(device)) for i in layers for _, w in _layer_matrices(shards, prefix, i)])


def _open(model_dir: str):
    from bison_engine import Shards

    sh = Shards(model_dir)
    prefix = next(p for p in ("model.language_model.", "model.") if sh.has(p + "norm.weight"))
    n_layers = 0
    while sh.has(f"{prefix}layers.{n_layers}.input_layernorm.weight"):
        n_layers += 1
    return sh, prefix, n_layers


def study(model_dir: str, layer: int, device) -> None:
    sh, prefix, n_layers = _open(model_dir)
    sample = _sample(sh, prefix, (2, layer, n_layers - 3), device)
    tables = {b: fit_levels(sample, b) for b in (4, 5, 6)}
    print("5-bit levels (positive half):", [round(v, 3) for v in tables[5][16:].tolist()])
    for name, w in _layer_matrices(sh, prefix, layer):
        w = w.to(device)
        row = w.float()
        s8 = row.abs().amax(1, keepdim=True) / 127
        line = [f"int8/row {snr_db(w, (row / s8).round().clamp(-127, 127) * s8):5.1f}"]
        for b, lv in tables.items():
            codes, s, lut = encode(w, lv)
            packed = pack(codes, b)
            assert torch.equal(unpack(packed, b), codes.flatten().long())
            line.append(f"{b}-bit {snr_db(w, decode(packed, s, lut, lv, b)):5.1f}")
        print(f"layer {layer} {name:5} {tuple(w.shape)}: SNR dB  " + "  ".join(line), flush=True)


def _quantize(w: torch.Tensor, levels: torch.Tensor, bits: int, rows: int = 2**20):
    """(packed codes, scale codes, scale table) on the CPU, and the squared error and energy of the matrix."""
    codes, scale, lut = encode(w, levels)
    packed = pack(codes, bits)
    err = sig = 0.0
    flat, step = w.reshape(-1), rows * GROUP
    for a in range(0, flat.numel(), step):  # in slices: the embedding is 1.4 billion weights
        ref = flat[a: a + step].float()
        hat = decode(packed[a // 8 * bits: (a + step) // 8 * bits], scale[a // GROUP: (a + step) // GROUP], lut,
                     levels, bits)
        err, sig = err + float((ref - hat.float()).pow(2).sum()), sig + float(ref.pow(2).sum())
    return packed.cpu(), scale.cpu(), lut.cpu(), err, sig


def build(model_dir: str, bits: int, out: Path, device, embed_bits: int | None = None) -> dict:
    """Quantize every decoder matrix and the token embedding; a layer's norm weights and scalar are kept as they are."""
    from safetensors.torch import save_file

    from bison_engine import FIELDS

    sh, prefix, n_layers = _open(model_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    levels = fit_levels(_sample(sh, prefix, range(0, n_layers, 5), device), bits)  # both layer types
    noise = signal = 0.0
    for i in range(n_layers):
        tensors = {}
        for name, key in FIELDS:
            full = f"{prefix}layers.{i}.{key}"
            if not sh.has(full):
                continue
            w = sh.get(full)
            if name not in MATRICES:
                tensors[name] = w
                continue
            tensors[name + ".codes"], tensors[name + ".scale"], tensors[name + ".lut"], err, sig = _quantize(
                w.to(device), levels, bits)
            noise, signal = noise + err, signal + sig
        save_file(tensors, str(out / f"layer_{i:02d}.safetensors"))
        if (i + 1) % 10 == 0:
            print(f"quantized {i + 1}/{n_layers} layers ({time.perf_counter() - t0:.0f}s)", flush=True)

    embed_bits = embed_bits or bits
    emb = sh.get(prefix + "embed_tokens.weight")
    if emb.shape[1] % GROUP:
        raise ValueError("the embedding width must be a multiple of 64")
    emb_levels = fit_levels(_normalized(emb[:: 7].to(device), every=11), embed_bits)
    packed, scale, lut, err, sig = _quantize(emb.to(device), emb_levels, embed_bits)
    save_file({"codes": packed, "scale": scale, "lut": lut}, str(out / "embed.safetensors"))

    rev = Path(model_dir) / "REVISION"
    meta = {"format": FORMAT, "bits": bits, "group": GROUP, "levels": levels.tolist(), "source": str(model_dir),
            "revision": rev.read_text().strip() if rev.exists() else None,
            "snr_db": 10 * torch.log10(torch.tensor(signal / noise)).item(), "n_layers": n_layers,
            "embed_bits": embed_bits, "embed_levels": emb_levels.tolist(), "embed_shape": list(emb.shape),
            "embed_snr_db": 10 * torch.log10(torch.tensor(sig / err)).item()}
    (out / "quant.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}: {bits}-bit, weight SNR {meta['snr_db']:.1f} dB; embedding {embed_bits}-bit, "
          f"{meta['embed_snr_db']:.1f} dB; {time.perf_counter() - t0:.0f}s")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("study", "build"))
    ap.add_argument("--layer", type=int, default=30)
    ap.add_argument("--bits", type=int, default=5)
    ap.add_argument("--embed-bits", type=int, help="bits per embedding weight (default: --bits)")
    ap.add_argument("--out")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    dev = torch.device(args.device)
    if args.command == "study":
        study(MODEL, args.layer, dev)
    else:
        build(MODEL, args.bits, Path(args.out or f"{MODEL}-q{args.bits}"), dev, args.embed_bits)
