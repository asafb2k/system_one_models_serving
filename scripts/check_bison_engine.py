"""Check scripts/bison_engine.py against the transformers Gemma 4 modules.

    python scripts/check_bison_engine.py                 # tiny random model, seconds, no weights needed
    python scripts/check_bison_engine.py --real hf       # real weights through transformers (slow: accelerate offload)
    python scripts/check_bison_engine.py --real stream   # the same prompts through the streamed engine, then compare
    python scripts/check_bison_engine.py --real vision   # the real vision tower: engine vs transformers, seconds

The reference is one cache-free transformers forward per question over prefix + suffix, with explicit masks: block-
bidirectional on the full-attention layers, causal sliding window on the others. That is the training layout.

tiny   A random Gemma 4 decoder with bison-1's structure (sliding and full-attention layers, k_eq_v, per-layer head
       sizes, both RoPE types) and a 16-token window. In float32 the streamed forward must match to rounding, with
       all layers resident, with most layers streamed, and with every chunk loop forced to iterate. The bfloat16
       numbers are printed next to transformers' own bfloat16 error, for information. The quantized path (5-bit
       codes expanded by the CUDA kernel) must equal, bit for bit, the same weights decoded in PyTorch.
       Then the same decoder with a random vision tower: images of three sizes (padded as the processor pads them)
       and a two-frame video in the prefix, at its start, at its end and across window boundaries. The soft tokens
       and the final hidden states must match transformers' multimodal forward in float32, with transformers' own
       sliding mask for images (an image's tokens see their whole image) and with the strictly causal one.
real   Final hidden states and slot logits of a few real prompts on the real weights, written to runs/check_bison/.
       `vision`: the soft tokens of two pictures from the real vision tower. In float32 the engine must match
       transformers to rounding. In bfloat16 (how it runs) both are printed against float32, for information: the
       tower amplifies bfloat16 rounding, in transformers as much as here.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import threading
from pathlib import Path

import torch
import transformers
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.gemma4.modeling_gemma4 import create_masks_for_vision_model, get_block_sequence_ids_for_mask

import bison_engine as be

MODEL = os.environ.get("BISON_MODEL", "/models/bison-1")
OUT = Path("runs/check_bison")


def masks(config, n: int, prefix: int, dtype, device, soft: torch.Tensor | None = None):
    """transformers' masks for one row of n tokens whose first `prefix` tokens are block 0, checked against the
    definition this repo implements. `soft` [n] marks soft tokens (1 image, 2 video): the sliding mask is then the
    one transformers builds for images."""
    i, j = torch.arange(n, device=device)[:, None], torch.arange(n, device=device)[None]
    block = (torch.arange(n, device=device) >= prefix).long()
    kw = dict(config=config, inputs_embeds=torch.empty((1, n, 1), dtype=dtype, device=device), attention_mask=None,
              past_key_values=None, position_ids=torch.arange(n, device=device)[None])
    full = create_causal_mask(**kw, block_sequence_ids=block[None])
    want = {"full": (j <= i) | (block[:, None] == block[None]), "slide": (j <= i) & (j > i - config.sliding_window)}
    if soft is None:
        slide = create_sliding_window_causal_mask(**kw)
    else:
        image = get_block_sequence_ids_for_mask(soft[None], device)
        slide = create_masks_for_vision_model(**kw, block_sequence_ids=image)["sliding_attention"]
        same = (image[0][:, None] == image[0][None]) & (image[0][:, None] >= 0)
        want["slide"] = ((j <= i) | same) & (j > i - config.sliding_window)
    for name, got in (("full", full), ("slide", slide)):
        seen = (j <= i) if got is None else (got[0, 0] if got.dtype == torch.bool else got[0, 0] == 0)
        if not torch.equal(seen, want[name]):
            raise AssertionError(f"transformers' {name} mask differs from the block / window definition")
    return {"full_attention": full, "sliding_attention": slide}


@torch.inference_mode()
def reference(decoder, config, prefix: list[int], suffixes: list[list[int]], device) -> torch.Tensor:
    out = []
    for suf in suffixes:
        ids = torch.tensor([prefix + suf], device=device)
        m = masks(config, ids.shape[1], len(prefix), decoder.dtype, device)
        out.append(decoder(input_ids=ids, attention_mask=m).last_hidden_state[0, -1].float().cpu())
    return torch.stack(out)


def tiny_config():
    n = 12
    types = (["sliding_attention"] * 2 + ["full_attention"]) * (n // 3)
    return transformers.Gemma4TextConfig(
        vocab_size=512, hidden_size=64, intermediate_size=192, num_hidden_layers=n, num_attention_heads=8,
        num_key_value_heads=4, head_dim=16, layer_types=types, sliding_window=16, attention_k_eq_v=True,
        per_layer_config={f"{i:02d}": {"head_dim": 32, "num_key_value_heads": 2}
                          for i, t in enumerate(types) if t == "full_attention"},
        rope_parameters={"full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1e6,
                                            "rope_type": "proportional"},
                         "sliding_attention": {"rope_theta": 1e4, "rope_type": "default"}},
        hidden_size_per_layer_input=0, num_kv_shared_layers=0, enable_moe_block=False,
        use_bidirectional_attention="vision", final_logit_softcapping=30.0, max_position_embeddings=4096,
        hidden_activation="gelu_pytorch_tanh", pad_token_id=0, bos_token_id=2, eos_token_id=1)


def tiny(device) -> None:
    torch.manual_seed(0)
    config = tiny_config()
    model = transformers.Gemma4ForCausalLM(config).eval()
    with torch.no_grad():  # the default init leaves every norm weight and layer scalar at 1: make them matter
        for name, p in list(model.named_parameters()) + list(model.named_buffers()):
            if name.endswith("norm.weight") or name.endswith("layer_scalar"):
                p.mul_(1 + 0.2 * torch.randn_like(p))
            elif name.endswith("proj.weight"):
                p.mul_(4)  # sharper attention and larger activations than the 0.02 init gives
    g = torch.Generator().manual_seed(1)
    cases = [(5, [7, 3]), (40, [9, 30, 4, 4, 17]), (16, [1]), (97, [33, 2, 50])]
    cases = [(torch.randint(3, 512, (p,), generator=g).tolist(),
              [torch.randint(3, 512, (s,), generator=g).tolist() for s in sufs]) for p, sufs in cases]
    worst, exact = {}, None
    for dtype in (torch.float32, torch.bfloat16):
        model.to(dtype)
        with tempfile.TemporaryDirectory() as d:
            model.save_pretrained(d)
            ref_model = transformers.Gemma4ForCausalLM.from_pretrained(d, dtype=dtype).to(device).eval()
            refs = [reference(ref_model.model, config, p, s, device) for p, s in cases]
            if exact is None:
                exact = refs  # float32: bfloat16 runs are scored against it, next to transformers' own bfloat16
            else:
                worst[("bfloat16", "transformers")] = max(
                    ((r - e).abs().max() / e.abs().max()).item() for r, e in zip(refs, exact))
                refs = exact
            for label, resident, small in (("resident", 12, False), ("streamed", 3, False), ("chunked", 3, True)):
                saved = be.ELEMENTS, be.FULL_QUERY_ROWS, be.GROUP_BYTES
                if small:  # force every chunk loop to take several steps
                    be.ELEMENTS, be.FULL_QUERY_ROWS, be.GROUP_BYTES = 2048, 7, 20_000
                try:
                    sm = be.StreamModel(d, str(device), resident_layers=resident)
                    for sweep in range(2):  # twice: the second sweep starts from prestaged slots
                        for (p, s), ref in zip(cases, refs):
                            diff = (sm.forward(p, s).float().cpu() - ref).abs().max().item()
                            key = (str(dtype).removeprefix("torch."), label)
                            worst[key] = max(worst.get(key, 0.0), diff / ref.abs().max().item())
                finally:
                    be.ELEMENTS, be.FULL_QUERY_ROWS, be.GROUP_BYTES = saved
                del sm
            if dtype == torch.bfloat16:
                quantized(d, cases, device)
    for (dtype, label), v in worst.items():
        print(f"tiny {dtype:9} {label:9} max |diff| / max |ref| = {v:.2e}")
    # bfloat16 lines are informational: a random model amplifies rounding until transformers' own bfloat16 forward
    # is far from its float32 one. `--real` compares bfloat16 on the real weights.
    bad = {k: v for k, v in worst.items() if k[0] == "float32" and v > 2e-4}
    if bad:
        raise SystemExit(f"FAILED: {bad}")
    print("tiny: OK")


def tiny_vision(device) -> None:
    torch.manual_seed(2)
    image_id, video_id, patch, kernel = 509, 510, 4, 3
    vision = transformers.Gemma4VisionConfig(
        hidden_size=32, intermediate_size=80, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=4,
        head_dim=8, patch_size=patch, pooling_kernel_size=kernel, position_embedding_size=64, standardize=True,
        rope_parameters={"rope_theta": 100.0, "rope_type": "axial"})
    config = transformers.Gemma4Config(text_config=tiny_config(), vision_config=vision, audio_config=None,
                                       image_token_id=image_id, video_token_id=video_id, audio_token_id=511,
                                       boi_token_id=507, eoi_token_id=508)
    model = transformers.Gemma4ForConditionalGeneration(config).eval()
    with torch.no_grad():
        for name, p in list(model.named_parameters()) + list(model.named_buffers()):
            if name.endswith("norm.weight") or name.endswith("layer_scalar") or name.endswith("std_scale"):
                p.copy_(1 + 0.2 * torch.randn_like(p))
            elif name.endswith("std_bias"):
                p.copy_(0.5 * torch.randn_like(p))
            elif name.endswith("position_embedding_table"):
                p.copy_(0.3 * torch.randn_like(p))
            elif name.endswith("proj.weight") or name.endswith("proj.linear.weight"):
                p.mul_(4)
    g = torch.Generator().manual_seed(3)

    def text(n):
        return torch.randint(3, 500, (n,), generator=g).tolist()

    def grid(rows, cols):
        pos = torch.stack((torch.arange(cols).repeat(rows), torch.arange(rows).repeat_interleave(cols)), -1)
        return torch.rand((rows * cols, 3 * patch * patch), generator=g), pos

    def padded(items):  # as the processor returns them: zero patches and (-1, -1) positions up to the largest
        n = max(p.shape[0] for p, _ in items)
        px = torch.stack([torch.nn.functional.pad(p, (0, 0, 0, n - p.shape[0])) for p, _ in items])
        pos = torch.stack([torch.nn.functional.pad(q, (0, 0, 0, n - q.shape[0]), value=-1) for _, q in items])
        return px, pos

    def soft(n, tok=image_id):
        return [tok] * n

    a, b, c, f = grid(6, 9), grid(12, 12), grid(9, 18), [grid(6, 9), grid(6, 9)]  # 6, 16, 18 and 2 x 6 soft tokens
    cases = [  # (prefix ids, suffix ids, images, video frames)
        (text(5) + soft(6) + text(3), [text(7), text(3)], [a], None),
        (text(10) + soft(16) + text(2) + soft(18) + text(20), [text(9), text(30), text(4)], [b, c], None),
        (soft(18) + text(3), [text(5)], [c], None),  # an image longer than the window, at the very start
        (text(4) + soft(6), [text(3), text(8)], [a], None),  # an image at the very end of the prefix
        (text(3) + soft(6, video_id) + text(2) + soft(6, video_id) + text(4) + soft(16) + text(1), [text(6), text(2)],
         [b], f),
    ]
    worst = {}
    for dtype in (torch.float32, torch.bfloat16):
        model.to(dtype)
        name = str(dtype).removeprefix("torch.")
        with tempfile.TemporaryDirectory() as d:
            model.save_pretrained(d)
            ref_model = transformers.Gemma4ForConditionalGeneration.from_pretrained(d, dtype=dtype).to(device).eval()
            for mask in be.VISION_MASKS:
                refs = []
                with torch.inference_mode():
                    for prefix, suffixes, images, frames in cases:
                        kw, rows = {}, []
                        if images:
                            px, pos = padded(images)
                            kw.update(pixel_values=px.to(device), image_position_ids=pos.to(device))
                        if frames:  # this transformers forward drops num_frames_per_video: encode outside it
                            px, pos = padded(frames)
                            enc = {"video": ref_model.model.get_video_features(
                                px.to(device), pos.to(device), torch.tensor([len(frames)]), return_dict=True)}
                            if images:
                                enc["image"] = ref_model.model.get_image_features(
                                    kw.pop("pixel_values"), kw.pop("image_position_ids"), return_dict=True)
                            kw = {"mm_encoder_outputs": enc}
                        for suf in suffixes:
                            ids = torch.tensor([prefix + suf], device=device)
                            kind = (ids[0] == image_id).long() + 2 * (ids[0] == video_id).long()
                            m = masks(config.text_config, ids.shape[1], len(prefix), dtype, device,
                                      kind if mask == "base" else None)
                            rows.append(ref_model.model(input_ids=ids, attention_mask=m, **kw)
                                        .last_hidden_state[0, -1].float().cpu())
                        refs.append(torch.stack(rows))
                for label, resident, small in (("resident", 12, False), ("chunked", 3, True)):
                    saved = be.ELEMENTS, be.FULL_QUERY_ROWS, be.GROUP_BYTES, be.VISION_ELEMENTS
                    if small:
                        be.ELEMENTS, be.FULL_QUERY_ROWS, be.GROUP_BYTES, be.VISION_ELEMENTS = 2048, 7, 20_000, 1
                    try:
                        sm = be.StreamModel(d, str(device), resident_layers=resident, vision_mask=mask)
                        for (prefix, suffixes, images, frames), ref in zip(cases, refs):
                            feats = {}
                            if images:
                                feats[image_id] = sm.soft_tokens(*padded(images))
                                want = torch.cat(ref_model.model.get_image_features(
                                    *(t.to(device) for t in padded(images)), return_dict=True).pooler_output)
                                key = (name, "soft tokens", label)
                                worst[key] = max(worst.get(key, 0.0), ((feats[image_id] - want).abs().max()
                                                                       / want.abs().max()).item())
                            if frames:
                                feats[video_id] = sm.soft_tokens(*padded(frames))
                            diff = (sm.forward(prefix, suffixes, feats).float().cpu() - ref).abs().max().item()
                            key = (name, f"mask {mask}", label)
                            worst[key] = max(worst.get(key, 0.0), diff / ref.abs().max().item())
                    finally:
                        be.ELEMENTS, be.FULL_QUERY_ROWS, be.GROUP_BYTES, be.VISION_ELEMENTS = saved
                    del sm
                if mask == "base":  # the two masks must give different numbers, or the test cannot tell them apart
                    base = refs
                elif all(torch.equal(x, y) for x, y in zip(base, refs)):
                    raise SystemExit("FAILED: the image mask changes nothing in the reference")
    for (dtype, what, label), v in worst.items():
        print(f"tiny vision {dtype:9} {what:11} {label:9} max |diff| / max |ref| = {v:.2e}")
    bad = {k: v for k, v in worst.items() if k[0] == "float32" and v > 2e-4}
    if bad:
        raise SystemExit(f"FAILED: {bad}")
    print("tiny vision: OK")


def quantized(model_dir: str, cases, device) -> None:
    """The CUDA expansion kernel end to end: the engine on packed 5-bit codes must give, bit for bit, what it gives
    on a checkpoint that holds the same weights already decoded by the PyTorch reference (bison_quant.decode)."""
    import shutil

    from safetensors.torch import load_file, save_file

    import bison_quant as bq

    qdir = Path(model_dir) / "q5"
    meta = bq.build(model_dir, 5, qdir, device)
    levels = torch.tensor(meta["levels"])
    state = load_file(str(Path(model_dir) / "model.safetensors"))
    keys = dict(be.FIELDS)
    for i in range(meta["n_layers"]):
        layer = load_file(str(qdir / f"layer_{i:02d}.safetensors"))
        for name in bq.MATRICES:
            if name + ".codes" in layer:
                key = f"model.layers.{i}.{keys[name]}"
                state[key] = bq.decode(layer[name + ".codes"], layer[name + ".scale"], layer[name + ".lut"], levels,
                                       5).view(state[key].shape)
    emb = load_file(str(qdir / "embed.safetensors"))
    key = "model.embed_tokens.weight"
    state[key] = bq.decode(emb["codes"], emb["scale"], emb["lut"], torch.tensor(meta["embed_levels"]),
                           meta["embed_bits"]).view(state[key].shape)
    with tempfile.TemporaryDirectory() as decoded:
        save_file(state, str(Path(decoded) / "model.safetensors"))
        shutil.copy(Path(model_dir) / "config.json", decoded)
        want = be.StreamModel(decoded, str(device), resident_layers=meta["n_layers"])
        got = be.StreamModel(model_dir, str(device), quant_dir=str(qdir))
        for prefix, suffixes in cases:
            if not torch.equal(want.forward(prefix, suffixes), got.forward(prefix, suffixes)):
                raise SystemExit("FAILED: the kernel path differs from the decoded-weights reference")
    print(f"tiny quantized: kernel path is bit-identical to the reference decode (weight SNR {meta['snr_db']:.1f} dB)")


def norm_kernel(device) -> None:
    """The fused RMS-norm kernel against the PyTorch arithmetic it replaces: the same float32 formula, so results
    may differ only where the last float32 bit decides a bfloat16 rounding."""
    g = torch.Generator().manual_seed(5)
    worst = changed = total = 0
    for shape, weighted in (((7, 64), True), ((1000, 5376), True), ((333, 16, 256), True), ((90, 4, 512), False),
                            ((3, 50, 1152), False), ((2, 5, 16, 72), True)):
        x = (torch.randn(shape, generator=g) * torch.rand((*shape[:-1], 1), generator=g) * 40).to(device,
                                                                                                    torch.bfloat16)
        w = (1 + 0.3 * torch.randn(shape[-1], generator=g)).to(device, torch.bfloat16) if weighted else None
        be.KERNEL_NORM = False
        want = be._rms(x, w, 1e-6)
        be.KERNEL_NORM = True
        got = be._rms(x, w, 1e-6)
        again = be._rms(x.clone(), w, 1e-6, inplace=True)
        if not torch.equal(got, again):
            raise SystemExit("FAILED: the norm kernel gives different results in place")
        ulp = (got.view(torch.int16).int() - want.view(torch.int16).int()).abs()
        worst, changed, total = max(worst, int(ulp.max())), changed + int((ulp > 0).sum()), total + ulp.numel()
    print(f"norm kernel: {changed} of {total} values differ from PyTorch, by at most {worst} bfloat16 step(s)")
    if worst > 1 or changed > total // 1000:
        raise SystemExit("FAILED: the norm kernel is not the PyTorch norm to rounding")


def real_prompts(engine_cls=None):
    """A few real requests, tokenized exactly as the engine does: (name, prefix ids, suffix ids per question)."""
    from bench_engines import NEEDLE, NEEDLE_Q, SUPPORT, SUPPORT_Q, TICKET_Q, TICKETS, Filler
    from qev.prompt import render_question
    from qev.schema import SystemOneRequest

    eng = be.StreamDecisionEngine.__new__(be.StreamDecisionEngine)  # tokenizer-only use of the layout code
    eng.model_path, eng.style, eng.template_kwargs = MODEL, be.DEFAULT_STYLE, {}
    eng.tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    eng._tls = threading.local()
    eng.tokenize_once, eng._memo = True, None
    eng.readout = be.ro.Readout(be.ro.ReadoutConfig(attention="noncausal"))
    slot_ids = eng._verify_slots()
    filler = Filler(eng.tokenizer, seed=3)
    reqs = [("support-0", {"state": SUPPORT[0][0], "questions": SUPPORT_Q}),
            ("support-2", {"state": SUPPORT[2][0], "questions": SUPPORT_Q}),
            ("ticket", {"state": {"ticket": TICKETS[0][0], "customer": {"plan": "Pro"}}, "questions": TICKET_Q}),
            ("needle-1500", {"state": filler.text(1500, NEEDLE, 0.5), "questions": NEEDLE_Q}),
            ("needle-3000", {"state": filler.text(3000, NEEDLE, 0.2), "questions": NEEDLE_Q})]
    out = []
    for name, req in reqs:
        r = SystemOneRequest(**req)
        rendered = [render_question(k, q) for k, q in r.questions.items()]
        prefix, suffixes, _ = eng._layout(r.state, rendered)
        out.append((name, prefix, suffixes, [x.n_slots for x in rendered]))
    return out, slot_ids


def real(which: str, device) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    prompts, slot_ids = real_prompts()
    if which == "hf":
        model = transformers.AutoModelForImageTextToText.from_pretrained(
            MODEL, dtype=torch.bfloat16, local_files_only=True, device_map="auto",
            max_memory={0: os.environ.get("HF_GPU_MEM", "17GiB"), "cpu": "46GiB"})
        model.eval()
        decoder, config = model.model.language_model, model.config.get_text_config()
        rows = model.get_output_embeddings().weight[slot_ids].float().cpu()
        hidden = {name: reference(decoder, config, p, s, device) for name, p, s, _ in prompts}
    else:
        eng = be.StreamDecisionEngine(MODEL, str(device))
        rows = eng.slot_rows.cpu()
        hidden = {name: eng.model.forward(p, s).float().cpu() for name, p, s, _ in prompts}
    torch.save({"hidden": hidden, "rows": rows}, OUT / f"{which}.pt")
    print(f"wrote {OUT / (which + '.pt')}")
    if not all((OUT / f"{w}.pt").exists() for w in ("hf", "stream")):
        return
    a, b = torch.load(OUT / "hf.pt"), torch.load(OUT / "stream.pt")
    cap = 30.0
    report = {"slot_rows_equal": bool(torch.equal(a["rows"], b["rows"]))}
    for name, _, _, n_slots in prompts:
        la = torch.tanh(a["hidden"][name] @ a["rows"].T / cap) * cap
        lb = torch.tanh(b["hidden"][name] @ b["rows"].T / cap) * cap
        dp = max((torch.softmax(la[i, :n], -1) - torch.softmax(lb[i, :n], -1)).abs().max().item()
                 for i, n in enumerate(n_slots))
        report[name] = {"max_abs_dp": round(dp, 5),
                        "hidden_rel_diff": round(((a["hidden"][name] - b["hidden"][name]).abs().max()
                                                  / a["hidden"][name].abs().max()).item(), 5),
                        "p_first_hf": [round(x, 4) for x in torch.softmax(la[0, : n_slots[0]], -1).tolist()],
                        "p_first_stream": [round(x, 4) for x in torch.softmax(lb[0, : n_slots[0]], -1).tolist()]}
    print(json.dumps(report, indent=2))
    (OUT / "compare.json").write_text(json.dumps(report, indent=2))


@torch.inference_mode()
def real_vision(device) -> None:
    from transformers.models.gemma4.modeling_gemma4 import Gemma4MultimodalEmbedder, Gemma4VisionModel

    from bison_vision_probe import invoice_request, shape_request

    import random

    config = transformers.AutoConfig.from_pretrained(MODEL, local_files_only=True)
    sh = be.Shards(MODEL)
    tower = Gemma4VisionModel(config.vision_config)
    tower.load_state_dict({k.removeprefix(be.VisionTower.PREFIX): sh.get(k) for k in sh.where
                           if k.startswith(be.VisionTower.PREFIX)})
    embedder = Gemma4MultimodalEmbedder(config.vision_config, config.get_text_config())
    embedder.load_state_dict({"embedding_projection.weight": sh.get("model.embed_vision.embedding_projection.weight")})
    processor = transformers.AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    rng = random.Random(1)
    images = [shape_request(rng)[1][0]["image"], invoice_request(rng)[1][0]["image"]]
    batch = processor.image_processor(images, return_tensors="pt")
    px, pos = batch["pixel_values"], batch["image_position_ids"]
    ref = {}
    for dtype in (torch.float32, torch.bfloat16):
        tower.to(device, dtype).eval()
        embedder.to(device, dtype).eval()
        ref[dtype] = embedder(tower(pixel_values=px.to(device), pixel_position_ids=pos.to(device)).last_hidden_state)
    sm = be.StreamModel.__new__(be.StreamModel)  # only the tower is needed
    sm.vision = tw = be.VisionTower(sh, config, device, torch.bfloat16, resident=True)
    got = {torch.bfloat16: sm.soft_tokens(px, pos)}
    tw.gpu, tw.dtype = tw.gpu.float(), torch.float32  # the same weights, computed in float32
    got[torch.float32] = sm.soft_tokens(px, pos)
    exact = ref[torch.float32]

    def rel(x):
        return round(((x.float() - exact).abs().max() / exact.abs().max()).item(), 6)

    def cos(x):
        c = torch.nn.functional.cosine_similarity(x.float(), exact, dim=-1)
        return {"mean": round(c.mean().item(), 4), "min": round(c.min().item(), 4)}

    report = {"soft_tokens": list(exact.shape), "patches_per_image": [int((q[:, 0] >= 0).sum()) for q in pos],
              "float32_engine_vs_transformers_max_rel_diff": rel(got[torch.float32]),
              "bfloat16_vs_float32": {"engine_max_rel_diff": rel(got[torch.bfloat16]),
                                      "transformers_max_rel_diff": rel(ref[torch.bfloat16]),
                                      "engine_cosine": cos(got[torch.bfloat16]),
                                      "transformers_cosine": cos(ref[torch.bfloat16])}}
    print(json.dumps(report, indent=2))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "vision.json").write_text(json.dumps(report, indent=2))
    if report["float32_engine_vs_transformers_max_rel_diff"] > 1e-3:
        raise SystemExit("FAILED: the engine's vision tower differs from transformers' in float32")
    print("real vision: OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", choices=("hf", "stream", "vision"))
    args = ap.parse_args()
    dev = torch.device("cuda:0")
    if args.real == "vision":
        real_vision(dev)
    elif args.real:
        real(args.real, dev)
    else:
        norm_kernel(dev)
        tiny(dev)
        tiny_vision(dev)
