"""Image and video probes for bison-1 on the streamed engine: synthetic pictures whose answers are known.

    docker compose run --rm bison python scripts/bison_vision_probe.py                        # 5-bit weights
    docker compose run --rm bison python scripts/bison_vision_probe.py --exact                # released BF16 weights
    docker compose run --rm bison python scripts/bison_vision_probe.py --vision-mask causal   # see bison_engine.VISION_MASKS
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

from PIL import Image, ImageDraw, ImageFont

MODEL = os.environ.get("BISON_MODEL", "/models/bison-1")
OUT = Path("runs/bison_vision")
COLORS = {"red": (215, 40, 40), "green": (40, 160, 70), "blue": (40, 85, 220), "yellow": (240, 205, 40),
          "black": (25, 25, 25)}
KINDS = ("circle", "square", "triangle")
COUNTS = ("one", "two", "three", "four", "five")


def draw_shape(d: ImageDraw.ImageDraw, kind: str, color: str, x: int, y: int, s: int) -> None:
    box = [x, y, x + s, y + s]
    if kind == "circle":
        d.ellipse(box, fill=COLORS[color])
    elif kind == "square":
        d.rectangle(box, fill=COLORS[color])
    else:
        d.polygon([(x + s // 2, y), (x, y + s), (x + s, y + s)], fill=COLORS[color])


def scene(rng: random.Random, n: int, size=(640, 480)):
    """A canvas with n shapes that do not touch: (image, [(kind, color, x), ...])."""
    img = Image.new("RGB", size, (245, 245, 240))
    d, placed, shapes = ImageDraw.Draw(img), [], []
    while len(shapes) < n:
        s = rng.randint(70, 120)
        x, y = rng.randint(10, size[0] - s - 10), rng.randint(10, size[1] - s - 10)
        if any(x < px + ps + 25 and px < x + s + 25 and y < py + ps + 25 and py < y + s + 25 for px, py, ps in placed):
            continue
        kind, color = rng.choice(KINDS), rng.choice(list(COLORS))
        if (kind, color) in [(k, c) for k, c, _ in shapes]:
            continue
        draw_shape(d, kind, color, x, y, s)
        placed.append((x, y, s))
        shapes.append((kind, color, x))
    return img, shapes


def shape_request(rng: random.Random):
    n = rng.randint(1, 5)
    img, shapes = scene(rng, n)
    present = rng.random() < 0.5
    kind, color = rng.choice(shapes)[:2] if present else rng.choice(
        [(k, c) for k in KINDS for c in COLORS if (k, c) not in [(a, b) for a, b, _ in shapes]])
    questions = {"present": {"type": "noul", "instructions": f"Is there a {color} {kind} in the image?"},
                 "count": {"type": "choice", "instructions": "How many shapes are in the image?",
                           "criteria": {c: f"{c} shape" + ("s" if c != "one" else "") for c in COUNTS}}}
    labels = {"present": present, "count": COUNTS[n - 1]}
    single = [k for k in KINDS if sum(s[0] == k for s in shapes) == 1]
    if single:
        k = rng.choice(single)
        questions["color"] = {"type": "choice", "instructions": f"What color is the {k}?",
                              "criteria": {c: f"the {k} is {c}" for c in COLORS}}
        labels["color"] = next(s[1] for s in shapes if s[0] == k)
    xs = sorted(shapes, key=lambda s: s[2])
    if len(xs) > 1 and xs[1][2] - xs[0][2] > 40 and len({s[0] for s in shapes}) == len(shapes):
        questions["leftmost"] = {"type": "choice", "instructions": "Which shape is furthest to the left?",
                                 "criteria": {k: f"a {k}" for k in KINDS}}
        labels["leftmost"] = xs[0][0]
    return {"state": {"picture": "<image:1>"}, "questions": questions}, [{"type": "image", "image": img}], labels


def invoice_request(rng: random.Random):
    number = rng.randint(1000, 9999)
    amount = rng.choice([rng.randint(120, 990), rng.randint(1010, 9800)]) + rng.randint(0, 99) / 100
    status = rng.choice(("PAID", "OVERDUE", "PENDING"))
    name = rng.choice(("Dana Whitfield", "Omar Haddad", "Lena Sorensen", "Priya Raman"))
    img = Image.new("RGB", (720, 420), "white")
    d, font = ImageDraw.Draw(img), ImageFont.load_default(size=34)
    for i, line in enumerate((f"INVOICE #{number}", f"Customer: {name}", f"Total due: ${amount:,.2f}",
                              f"Status: {status}", "Payment terms: 30 days")):
        d.text((40, 40 + 68 * i), line, fill=(20, 20, 20), font=font)
    numbers = [number] + rng.sample([number + 1, number - 10, number + 100, int(str(number)[::-1]) or 1], 3)
    numbers = list(dict.fromkeys(numbers))
    rng.shuffle(numbers)
    questions = {"status": {"type": "choice", "instructions": "What is the status of the invoice?",
                            "criteria": {"paid": "the invoice is paid", "overdue": "the invoice is overdue",
                                         "pending": "payment is pending"}},
                 "large": {"type": "noul", "instructions": "Is the total due above $1,000?"},
                 "number": {"type": "choice", "instructions": "What is the invoice number?",
                            "criteria": {str(x): f"invoice {x}" for x in numbers}}}
    labels = {"status": status.lower(), "large": amount > 1000, "number": str(number)}
    state = {"document": "<image:1>", "note": "Scanned from the customer's upload."}
    return {"state": state, "questions": questions}, [{"type": "image", "image": img}], labels


def pair_request(rng: random.Random):
    def one(kind, color):
        img = Image.new("RGB", (400, 400), (245, 245, 240))
        draw_shape(ImageDraw.Draw(img), kind, color, 110, 110, 180)
        return img

    a = (rng.choice(KINDS), rng.choice(list(COLORS)))
    same = rng.random() < 0.5
    b = (a[0] if same else rng.choice([k for k in KINDS if k != a[0]]), rng.choice([c for c in COLORS if c != a[1]]))
    target = rng.choice((0, 1))
    color = (a, b)[target][1]
    questions = {"same": {"type": "noul", "instructions": "Do the two pictures show the same kind of shape?"},
                 "which": {"type": "choice", "instructions": f"Which picture shows the {color} shape?",
                           "criteria": {"first": "the first picture", "second": "the second picture"}}}
    state = "First picture: <image:1>\nSecond picture: <image:2>"
    media = [{"type": "image", "image": one(*a)}, {"type": "image", "image": one(*b)}]
    return {"state": state, "questions": questions}, media, {"same": same, "which": ("first", "second")[target]}


def video_request(rng: random.Random):
    right = rng.random() < 0.5
    color = rng.choice(list(COLORS))
    xs = [30, 150, 270, 390] if right else [390, 270, 150, 30]
    frames = []
    for x in xs:
        img = Image.new("RGB", (512, 288), (245, 245, 240))
        draw_shape(ImageDraw.Draw(img), "square", color, x, 100, 90)
        frames.append(img)
    questions = {"direction": {"type": "choice", "instructions": "Which way does the square move during the clip?",
                               "criteria": {"right": "from the left side to the right side",
                                            "left": "from the right side to the left side"}}}
    return ({"state": {"clip": "<video:1>"}, "questions": questions},
            [{"type": "video", "frames": frames, "fps": 1.0}], {"direction": "right" if right else "left"})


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

    name = f"{'exact' if args.exact else 'q5'}_{args.vision_mask}"
    engine = StreamDecisionEngine(MODEL, quant_dir=None if args.exact else MODEL + "-q5",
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
    ap.add_argument("--vision-mask", default="base", choices=("base", "causal"))
    ap.add_argument("--token-mass", action="store_true", help="also record the probability mass on the answer letters")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="compare two result files by variant name")
    args = ap.parse_args()
    compare(*args.compare) if args.compare else run(args)
