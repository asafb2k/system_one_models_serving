"""Synthetic pictures with known answers: coloured shapes, an invoice card, pairs of pictures and a short video.

Drawn here, so the labels are exact and nothing has to be downloaded. Used by the dashboard's picture examples
(bison.server.examples) and by the vision probe (scripts/bison_vision_probe.py). Each `*_request(rng)` returns
(request, media, labels): a System One request, its media with PIL images under `image`, and the expected answers.
"""
from __future__ import annotations

import random

from PIL import Image, ImageDraw, ImageFont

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
