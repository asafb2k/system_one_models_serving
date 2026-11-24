"""bison-1 on one 24 GB GPU: load the engine, answer the model card's example request, print timings.

    docker compose run --rm bison python scripts/bison_quickstart.py                 # everything in VRAM (5-bit)
    docker compose run --rm bison python scripts/bison_quickstart.py --image demo    # the same, about a picture
    docker compose run --rm bison python scripts/bison_quickstart.py --image /work/photo.jpg --ask "Is it a cat?"
    docker compose run --rm bison python scripts/bison_quickstart.py --exact         # released BF16 weights, streamed

The 5-bit weights are built once with `python scripts/bison_quant.py build --bits 5` (a few minutes on the GPU).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time

import torch
from qev.schema import SystemOneRequest

from bison_engine import StreamDecisionEngine

MODEL = os.environ.get("BISON_MODEL", "/models/bison-1")
REQUEST = {
    "state": "I was charged twice this month, please refund one of them.",
    "questions": {
        "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
        "team": {"type": "choice", "instructions": "Which team should handle this?",
                 "criteria": {"billing": "Charges, refunds, invoices", "technical": "App or site faults",
                              "fraud": "Suspected unauthorised use"}},
        "urgency": {"type": "score", "instructions": "How urgent is this?",
                    "criteria": ["Can wait", "Today", "Blocking the customer now"]},
    },
}


def image_request(path: str, ask: str | None):
    """A request about one picture: (request, media). `demo` draws an invoice."""
    if path == "demo":
        import random

        from bison_vision_probe import invoice_request

        request, media, labels = invoice_request(random.Random(4))
        print("demo picture: an invoice card; expected answers", labels)
        return request, media
    question = {"answer": {"type": "noul", "instructions": ask or "Is there a person in the picture?"}}
    return {"state": {"picture": "<image:1>"}, "questions": question}, [{"type": "image", "path": path}]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact", action="store_true", help="stream the released BF16 weights instead of 5-bit codes")
    ap.add_argument("--image", help="ask about a picture: a file path, or `demo` for a generated invoice")
    ap.add_argument("--ask", help="with --image PATH: the yes/no question to ask about it")
    args = ap.parse_args()
    media = None
    if args.image:
        REQUEST, media = image_request(args.image, args.ask)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    t0 = time.perf_counter()
    engine = StreamDecisionEngine(MODEL, quant_dir=None if args.exact else MODEL + "-q5")
    print(f"loaded in {time.perf_counter() - t0:.0f} s, {torch.cuda.memory_allocated() / 2**30:.1f} GiB of VRAM")
    for i in range(3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        resp, meta = engine.decide(SystemOneRequest(**REQUEST), media=media)
        torch.cuda.synchronize()
        print(f"request {i + 1}: {(time.perf_counter() - t0) * 1000:.0f} ms")
    print(json.dumps({k: a.model_dump(exclude_none=True) for k, a in resp.answers.items()}, indent=2))
    rss = next(int(line.split()[1]) for line in open("/proc/self/status") if line.startswith("VmRSS")) / 2**20
    print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, host RAM of this process {rss:.1f} GiB")
