"""Image and video probes for bison-1 on the streamed engine: synthetic pictures whose answers are known.

    docker compose run --rm bison python scripts/bison_vision_probe.py                        # 5-bit weights
    docker compose run --rm bison python scripts/bison_vision_probe.py --exact                # released BF16 weights
    docker compose run --rm bison python scripts/bison_vision_probe.py --vision-mask causal   # see bison.engine.VISION_MASKS
    docker compose run --rm bison python scripts/bison_vision_probe.py --compare exact_base q5_base

Each run writes runs/bison_vision/<weights>_<mask>.json: every answer with its label and probabilities, and the
latency of a few request shapes. The pictures are drawn here (coloured shapes, an invoice card, pairs of pictures,
a square moving across four frames), so the labels are exact and nothing has to be downloaded.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import time
from pathlib import Path

import _bison_path  # noqa: F401  (puts the repository root on sys.path)
from bison.pictures import (COLORS, KINDS, invoice_request, pair_request, scene, shape_request,  # noqa: F401
                            video_request)

MODEL = os.environ.get("BISON_MODEL", "/models/bison-1")
OUT = Path("runs/bison_vision")


def probes(seed: int = 7):
    rng = random.Random(seed)
    out = [(f"shapes-{i}", *shape_request(rng)) for i in range(24)]
    out += [(f"invoice-{i}", *invoice_request(rng)) for i in range(12)]
    out += [(f"pair-{i}", *pair_request(rng)) for i in range(8)]
    out += [(f"video-{i}", *video_request(rng)) for i in range(6)]
    return out


def latency_requests():
    """A few request shapes: (name, request, media)."""
    rng = random.Random(11)
    scenes = [scene(rng, 3)[0] for _ in range(4)]
    qs = {f"q{i}": {"type": "noul", "instructions": f"Is there a {c} {k} in the image?"}
          for i, (k, c) in enumerate([(k, c) for k in KINDS for c in COLORS][:8])}
    one = [{"type": "image", "image": scenes[0]}]
    four = [{"type": "image", "image": s} for s in scenes]
    return [("1 image x 1 question", {"state": {"picture": "<image:1>"}, "questions": {"q0": qs["q0"]}}, one),
            ("1 image x 8 questions", {"state": {"picture": "<image:1>"}, "questions": qs}, one),
            ("4 images x 8 questions", {"state": {"pictures": "<image:1> <image:2> <image:3> <image:4>"},
                                        "questions": qs}, four)]


def run(args) -> None:
    import torch
    from qev.schema import SystemOneRequest

    from bison_engine import StreamDecisionEngine

    if args.preset:
        qdir = f"{MODEL}-{args.preset.replace('_', '-')}"
        name = f"{args.preset}_{args.vision_mask}"
    else:
        qdir = None if args.exact else MODEL + "-q5"
        name = f"{'exact' if args.exact else 'q5'}_{args.vision_mask}"
    engine = StreamDecisionEngine(MODEL, quant_dir=qdir,
                                  vision_mask=args.vision_mask, token_mass=args.token_mass)
    answers = []
    for pid, request, media, labels in probes():
        resp, meta = engine.decide(SystemOneRequest(**request), media=media, debug=args.token_mass)
        for qid, label in labels.items():
            a = resp.answers[qid]
            if a.type == "noul":
                pred, probs = a.noul > 0.5, [a.noul, 1 - a.noul]
            else:
                pred, probs = a.choice, [a.probabilities[k] for k in request["questions"][qid]["criteria"]]
            row = {"probe": pid, "question": qid, "label": label, "pred": pred, "probs": probs}
            if args.token_mass:
                row["slot_mass"] = meta["diagnostics"][qid]["allowed_token_mass"]
            answers.append(row)
    latency = []
    for label, request, media in latency_requests():
        times, meta = [], None
        for _ in range(4):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _, meta = engine.decide(SystemOneRequest(**request), media=media)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
        latency.append({"request": label, "ms": round(statistics.median(times[1:]), 1),
                        "prefix_tokens": meta["prefix_tokens"], "soft_tokens": meta["media"]["soft_tokens"],
                        "load_ms": round(meta["media"]["load_s"] * 1000, 1)})
    result = {"variant": name, "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
              "answers": answers, "latency": latency}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(result, indent=1))
    report(result)


def report(result: dict) -> None:
    rows = result["answers"]
    print(f"{result['variant']}: peak VRAM {result['peak_vram_gib']} GiB")
    for kind in ("shapes", "invoice", "pair", "video", ""):
        part = [r for r in rows if r["probe"].startswith(kind)]
        right = sum(r["pred"] == r["label"] for r in part)
        print(f"  {kind or 'all':8} {right}/{len(part)} correct ({100 * right / len(part):.1f}%)")
    for q in sorted({r["question"] for r in rows}):
        part = [r for r in rows if r["question"] == q]
        print(f"    {q:10} {sum(r['pred'] == r['label'] for r in part)}/{len(part)}")
    if "slot_mass" in rows[0]:
        print(f"  mean probability mass on the answer letters: {statistics.mean(r['slot_mass'] for r in rows):.3f}")
    for row in result["latency"]:
        print(f"  {row['request']:24} {row['ms']:8.1f} ms  ({row['prefix_tokens']} prefix tokens, "
              f"{row['soft_tokens']} from images; image loading {row['load_ms']} ms)")


def compare(a: str, b: str) -> None:
    ra, rb = (json.loads((OUT / f"{n}.json").read_text()) for n in (a, b))
    report(ra)
    report(rb)
    pairs = list(zip(ra["answers"], rb["answers"]))
    assert all(x["probe"] == y["probe"] and x["question"] == y["question"] for x, y in pairs)
    dp = [max(abs(p - q) for p, q in zip(x["probs"], y["probs"])) for x, y in pairs]
    flips = [(x, y) for x, y in pairs if x["pred"] != y["pred"]]
    margin = [sorted(x["probs"])[-1] - sorted(x["probs"])[-2] for x, _ in flips]
    print(f"{a} vs {b}: same top answer on {len(pairs) - len(flips)}/{len(pairs)} "
          f"({100 * (1 - len(flips) / len(pairs)):.1f}%), mean |dp| {statistics.mean(dp):.4f}, max |dp| {max(dp):.4f}"
          + (f", largest margin of a changed answer in {a}: {max(margin):.3f}" if flips else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact", action="store_true", help="stream the released BF16 weights instead of 5-bit codes")
    ap.add_argument("--preset", choices=("fp8_mix", "fp8_fast", "q8_exact"), default=None,
                    help="evaluate a Format-3 L40S preset artifact")
    ap.add_argument("--vision-mask", default="base", choices=("base", "causal"))
    ap.add_argument("--token-mass", action="store_true", help="also record the probability mass on the answer letters")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="compare two result files by variant name")
    args = ap.parse_args()
    compare(*args.compare) if args.compare else run(args)
