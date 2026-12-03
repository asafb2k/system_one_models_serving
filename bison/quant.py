"""Weight quantization and self-contained artifact builder for bison-1 (bison.engine).

Supports two artifact formats:
  Format 2 (legacy 24 GB RTX 4090):
    Packed `bits`-bit Lloyd-Max codebook (default 5-bit) for decoder + embedding; reads config/vision/norm from BF16 dir.

  Format 3 (self-contained AWS g6e / L40S 48 GB):
    Self-contained directory requiring ZERO BF16 download on serving nodes:
      - `quant.json`: metadata, preset, per-layer shapes & dims
      - `layer_00.safetensors .. layer_59.safetensors`: pre-fused matrices (`qkv`/`qk`, `o`, `gate_up`, `down`)
      - `base.safetensors`: untouched BF16 `embed_tokens`, `final_norm`, and `vision.*` tower tensors
      - config, tokenizer, processor, calibration files copied from source
      - `MANIFEST.json` (file sizes + sha256) and `.READY`, written last by the `build` command through
        bison.manifest (the same schema the artifact manager checks)

    Presets:
      fp8_mix   (default for L40S, ~36.8 GiB): fused `qkv`/`qk` in exact BF16; `o`, fused `gate_up`, `down` in per-row
                FP8 E4M3 (native sm_89 FP8 Tensor Cores, ~1.7x GEMM speedup, protects Q/K attention logits).
      fp8_fast  (~31.8 GiB): all 4 fused decoder matrices (`qkv`/`qk`, `o`, `gate_up`, `down`) in per-row FP8 E4M3
                (native sm_89 FP8 Tensor Cores, ~2.0x GEMM speedup, ~13 GiB free VRAM on L40S).
      q8_exact  (~32.9 GiB): 8-bit Lloyd-Max codebook (~42 dB SNR, BF16 compute) + untouched BF16 embedding & vision.

Usage (python -m bison.quant, or the scripts/bison_quant.py shim):
    python -m bison.quant study [--layer 30]
    python -m bison.quant build --preset fp8_mix [--out /models/bison-1-fp8-mix]
    python -m bison.quant build --preset fp8_fast [--out /models/bison-1-fp8-fast]
    python -m bison.quant build --preset q8_exact [--out /models/bison-1-q8-exact]
    python -m bison.quant build --bits 5 [--out /models/bison-1-q5]   # legacy format 2

`build` takes --artifact-id (default: the name of --out without a `.partial` suffix), --source-rev and --no-sha256;
the artifact manager passes all three, so the manifest names the artifact and not its staging directory.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch

from . import manifest as mf

FORMAT = 2
FORMAT_SELF_CONTAINED = 3
GROUP = 64
SCALE_OCTAVES = 8.0
MODEL = os.environ.get("BISON_MODEL", "/models/bison-1")
MATRICES = ("q", "k", "v", "o", "gate", "up", "down")
PRESETS = ("fp8_mix", "fp8_fast", "q8_exact")
SMALL_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
    "preprocessor_config.json",
    "processor_config.json",
    "image_processor_config.json",
    "video_preprocessor_config.json",
    "calibration.json",
    "readout.json",
    "REVISION",
)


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
    for a in range(0, groups.shape[0], rows):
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
    for a in range(0, units.shape[0], 2**22):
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


def quantize_fp8_rowwise(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Quantize a 2-D matrix [out, in] to per-row FP8 E4M3 + FP32 scale [out].

    Returns (w_fp8_uint8_or_fp8 [out, in] on CPU, scale [out] fp32 on CPU, squared_error, signal_energy).
    """
    wf = w.float()
    scale = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 448.0  # [out, 1]
    wq = (wf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    w_hat = wq.float() * scale
    err = float((wf - w_hat).pow(2).sum().item())
    sig = float(wf.pow(2).sum().item())
    return wq.cpu(), scale.squeeze(1).contiguous().cpu(), err, sig


def snr_db(w: torch.Tensor, w_hat: torch.Tensor) -> float:
    w, w_hat = w.float().flatten(), w_hat.float().flatten()
    return float(10 * torch.log10(w.pow(2).sum() / (w - w_hat).pow(2).sum().clamp(min=1e-30)))


def _layer_matrices(shards, prefix: str, i: int):
    from .checkpoint import FIELDS

    for name, key in FIELDS:
        full = f"{prefix}layers.{i}.{key}"
        if name in MATRICES and shards.has(full):
            yield name, shards.get(full)


def _normalized(w: torch.Tensor, every: int = 97) -> torch.Tensor:
    g = w.float().reshape(-1, GROUP)[:: every]
    return (g / g.pow(2).mean(1, keepdim=True).sqrt().clamp(min=1e-12)).flatten()


def _sample(shards, prefix: str, layers, device) -> torch.Tensor:
    return torch.cat([_normalized(w.to(device)) for i in layers for _, w in _layer_matrices(shards, prefix, i)])


def _open(model_dir: str):
    from .checkpoint import Shards, decoder_prefix

    sh = Shards(model_dir)
    prefix = decoder_prefix(sh)
    n_layers = 0
    while sh.has(f"{prefix}layers.{n_layers}.input_layernorm.weight"):
        n_layers += 1
    return sh, prefix, n_layers


def seal(out: Path, precision: str, *, artifact_id: str | None = None, source_rev: str | None = None,
         compute_sha256: bool = True) -> dict:
    """Write MANIFEST.json and .READY for a finished build (bison.manifest owns both files). The id defaults to
    the directory name without a `.partial` suffix, the source revision to the one quant.json recorded."""
    out = Path(out)
    if source_rev is None:
        source_rev = json.loads((out / "quant.json").read_text()).get("revision")
    manifest = mf.seal(out, artifact_id=artifact_id or mf.default_artifact_id(out), precision=precision,
                       source_rev=source_rev, compute_sha256=compute_sha256)
    try:
        os.chmod(out, out.stat().st_mode | 0o555)
        for p in out.iterdir():
            if p.is_file():
                os.chmod(p, p.stat().st_mode | 0o444)
    except OSError:
        pass
    return manifest


def study(model_dir: str, layer: int, device) -> None:
    sh, prefix, n_layers = _open(model_dir)
    sample = _sample(sh, prefix, (2, layer, n_layers - 3), device)
    tables = {b: fit_levels(sample, b) for b in (4, 5, 6, 8)}
    print("5-bit levels (positive half):", [round(v, 3) for v in tables[5][16:].tolist()])
    for name, w in _layer_matrices(sh, prefix, layer):
        w = w.to(device)
        row = w.float()
        s8 = row.abs().amax(1, keepdim=True).clamp(min=1e-12) / 127
        fp8_s = row.abs().amax(1, keepdim=True).clamp(min=1e-12) / 448.0
        fp8_hat = (row / fp8_s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * fp8_s
        line = [
            f"fp8/row {snr_db(w, fp8_hat):5.1f}",
            f"int8/row {snr_db(w, (row / s8).round().clamp(-127, 127) * s8):5.1f}",
        ]
        for b, lv in tables.items():
            codes, s, lut = encode(w, lv)
            packed = pack(codes, b)
            line.append(f"{b}-bit {snr_db(w, decode(packed, s, lut, lv, b)):5.1f}")
        print(f"layer {layer} {name:5} {tuple(w.shape)}: SNR dB  " + "  ".join(line), flush=True)


def _quantize(w: torch.Tensor, levels: torch.Tensor, bits: int, rows: int = 2**20):
    codes, scale, lut = encode(w, levels)
    packed = pack(codes, bits)
    err = sig = 0.0
    flat, step = w.reshape(-1), rows * GROUP
    for a in range(0, flat.numel(), step):
        ref = flat[a: a + step].float()
        hat = decode(packed[a // 8 * bits: (a + step) // 8 * bits], scale[a // GROUP: (a + step) // GROUP], lut,
                     levels, bits)
        err, sig = err + float((ref - hat.float()).pow(2).sum()), sig + float(ref.pow(2).sum())
    return packed.cpu(), scale.cpu(), lut.cpu(), err, sig


def _save_base_tensors(sh, prefix: str, out: Path) -> dict:
    """Save untouched BF16 embed_tokens, final_norm, optional lm_head, and vision tower into base.safetensors."""
    from safetensors.torch import save_file

    from .checkpoint import VISION_FIELDS, VISION_PREFIX

    base: dict[str, torch.Tensor] = {}
    emb = sh.get(prefix + "embed_tokens.weight")
    base["embed_tokens"] = emb
    base["final_norm"] = sh.get(prefix + "norm.weight")
    if sh.has("lm_head.weight"):
        head = sh.get("lm_head.weight")
        if not torch.equal(head, emb):
            base["lm_head"] = head
    has_vision = sh.has(VISION_PREFIX + "std_bias")
    if has_vision:
        base["vision.input_proj"] = sh.get(VISION_PREFIX + "patch_embedder.input_proj.weight")
        base["vision.std_bias"] = sh.get(VISION_PREFIX + "std_bias")
        base["vision.std_scale"] = sh.get(VISION_PREFIX + "std_scale")
        base["vision.out_proj"] = sh.get("model.embed_vision.embedding_projection.weight")
        base["vision.position_embedding_table"] = sh.get(
            VISION_PREFIX + "patch_embedder.position_embedding_table"
        )
        i = 0
        while sh.has(f"{VISION_PREFIX}encoder.layers.{i}.input_layernorm.weight"):
            for name, key in VISION_FIELDS:
                full = f"{VISION_PREFIX}encoder.layers.{i}.{key}"
                if sh.has(full):
                    base[f"vision.{i}.{name}"] = sh.get(full)
            i += 1
    save_file(base, str(out / "base.safetensors"))
    return {"embed_shape": list(emb.shape), "has_vision": has_vision}


def _copy_small_files(model_dir: Path, out: Path) -> None:
    for fname in SMALL_FILES:
        src = model_dir / fname
        if src.exists():
            shutil.copy2(src, out / fname)


def build_self_contained(model_dir: str, preset: str, out: Path, device) -> dict:
    """Build a self-contained Format-3 artifact for AWS g6e (L40S 48 GB). Writes every file except MANIFEST.json
    and .READY: call `seal` when the directory is complete (the `build` command does)."""
    from safetensors.torch import save_file

    from .checkpoint import FIELDS

    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {PRESETS}, got {preset!r}")

    src_dir = Path(model_dir)
    sh, prefix, n_layers = _open(model_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    _copy_small_files(src_dir, out)
    base_info = _save_base_tensors(sh, prefix, out)
    print(f"wrote base.safetensors (BF16 embed + vision={base_info['has_vision']}, {time.perf_counter() - t0:.1f}s)",
          flush=True)

    levels = None
    if preset == "q8_exact":
        levels = fit_levels(_sample(sh, prefix, range(0, n_layers, 5), device), 8)

    noise = signal = 0.0
    layer_dims = []
    layer_layouts = []
    for i in range(n_layers):
        tensors: dict[str, torch.Tensor] = {}
        raw: dict[str, torch.Tensor] = {}
        shapes: dict[str, list[int]] = {}
        for name, key in FIELDS:
            full = f"{prefix}layers.{i}.{key}"
            if not sh.has(full):
                continue
            w = sh.get(full)
            shapes[name] = list(w.shape)
            if name not in MATRICES:
                tensors[name] = w
            else:
                raw[name] = w

        hd = shapes["q_norm"][0]
        q_heads = shapes["q"][0] // hd
        kv_heads = shapes["k"][0] // hd
        k_eq_v = "v" not in raw
        layer_dims.append([q_heads, kv_heads, hd, k_eq_v])

        if preset in ("fp8_mix", "fp8_fast"):
            # Pre-fuse QKV (or QK for k_eq_v full layers) and Gate+Up (split-half layout)
            qkv_w = torch.cat([raw["q"], raw["k"]] if k_eq_v else [raw["q"], raw["k"], raw["v"]], dim=0)
            gate_up_w = torch.cat([raw["gate"], raw["up"]], dim=0)
            o_w = raw["o"]
            down_w = raw["down"]
            del raw

            # QKV: BF16 in fp8_mix, FP8 in fp8_fast
            if preset == "fp8_mix":
                tensors["qkv"] = qkv_w
            else:
                wq, sc, err, sig = quantize_fp8_rowwise(qkv_w.to(device))
                tensors["qkv.fp8"], tensors["qkv.scale"] = wq, sc
                noise, signal = noise + err, signal + sig

            for fname, mat in (("o", o_w), ("gate_up", gate_up_w), ("down", down_w)):
                wq, sc, err, sig = quantize_fp8_rowwise(mat.to(device))
                tensors[fname + ".fp8"], tensors[fname + ".scale"] = wq, sc
                noise, signal = noise + err, signal + sig

            layer_layouts.append({k: list(v.shape) for k, v in tensors.items()})
        else:
            # q8_exact: 8-bit Lloyd-Max codes per matrix
            for name, w in raw.items():
                tensors[name + ".codes"], tensors[name + ".scale"], tensors[name + ".lut"], err, sig = _quantize(
                    w.to(device), levels, 8
                )
                noise, signal = noise + err, signal + sig
            del raw
            layer_layouts.append(shapes)

        save_file(tensors, str(out / f"layer_{i:02d}.safetensors"))
        if (i + 1) % 10 == 0 or i + 1 == n_layers:
            print(f"[{preset}] built {i + 1}/{n_layers} layers ({time.perf_counter() - t0:.1f}s)", flush=True)

    rev = src_dir / "REVISION"
    snr = float(10 * torch.log10(torch.tensor(signal / max(noise, 1e-30))).item()) if signal > 0 else 99.0
    meta = {
        "format": FORMAT_SELF_CONTAINED,
        "preset": preset,
        "bits": 8,
        "group": GROUP if preset == "q8_exact" else None,
        "levels": levels.tolist() if levels is not None else None,
        "source": str(model_dir),
        "revision": rev.read_text().strip() if rev.exists() else None,
        "snr_db": round(snr, 2),
        "n_layers": n_layers,
        "layer_dims": layer_dims,
        "layer_layouts": layer_layouts,
        "embed_shape": base_info["embed_shape"],
        "has_vision": base_info["has_vision"],
        "self_contained": True,
    }
    (out / "quant.json").write_text(json.dumps(meta, indent=2) + "\n")
    gib = sum(p.stat().st_size for p in out.iterdir() if p.is_file()) / (2**30)
    print(f"wrote self-contained artifact {out}: preset={preset}, SNR={meta['snr_db']:.1f} dB, "
          f"total={gib:.2f} GiB ({time.perf_counter() - t0:.1f}s)", flush=True)
    return meta


def build(model_dir: str, bits: int, out: Path, device, embed_bits: int | None = None) -> dict:
    """Legacy Format-2 builder (for 24 GB RTX 4090 5-bit codes). Like build_self_contained it leaves MANIFEST.json
    and .READY to `seal`."""
    from safetensors.torch import save_file

    from .checkpoint import FIELDS

    sh, prefix, n_layers = _open(model_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    levels = fit_levels(_sample(sh, prefix, range(0, n_layers, 5), device), bits)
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


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="bison.quant", description="bison-1 quantizer and artifact builder")
    ap.add_argument("command", choices=("study", "build"))
    ap.add_argument("--model", default=MODEL, help="Source BF16 checkpoint dir")
    ap.add_argument("--layer", type=int, default=30)
    ap.add_argument("--preset", choices=PRESETS, default=None,
                    help="Build self-contained Format-3 artifact (fp8_mix, fp8_fast, q8_exact)")
    ap.add_argument("--bits", type=int, default=5, help="Legacy Format-2 codebook bits (ignored if --preset is set)")
    ap.add_argument("--embed-bits", type=int, help="Legacy Format-2 bits per embedding weight (default: --bits)")
    ap.add_argument("--artifact-id", default=None,
                    help="Id written to MANIFEST.json and .READY (default: the name of --out without `.partial`)")
    ap.add_argument("--source-rev", default=None,
                    help="Source revision written to MANIFEST.json and .READY (default: the source's REVISION file)")
    ap.add_argument("--no-sha256", action="store_true", help="Skip sha256 in MANIFEST.json for faster local builds")
    ap.add_argument("--out")
    ap.add_argument("--device", default="cuda:0")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dev = torch.device(args.device)
    if args.command == "study":
        study(args.model, args.layer, dev)
        return 0
    if args.preset:
        out = Path(args.out or f"{args.model}-{args.preset.replace('_', '-')}")
        build_self_contained(args.model, args.preset, out, dev)
        precision = args.preset
    else:
        out = Path(args.out or f"{args.model}-q{args.bits}")
        build(args.model, args.bits, out, dev, args.embed_bits)
        precision = f"q{args.bits}"
    manifest = seal(out, precision, artifact_id=args.artifact_id, source_rev=args.source_rev,
                    compute_sha256=not args.no_sha256)
    print(f"sealed {out}: artifact_id={manifest['artifact_id']} precision={precision} "
          f"source_rev={manifest['source_rev'] or '-'} sha256={manifest['sha256']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
