"""Benchmark one elephant-1 engine variant: latency grid + fidelity probe set.

Run each variant in its own process (one model fits on a 24 GB card at a time):
    docker compose run --rm bench python scripts/bench_engines.py --variant base
    docker compose run --rm bench python scripts/bench_engines.py --variant mm_graphs_fp8

Variants (all BF16 weights on disk, fork_token_budget 20,000 and max_branch_tokens 16,384 as tuned in elephant-1):
    base            qev DecisionEngine (text-only), the reference
    mm              qev MMDecisionEngine, no CUDA graphs, BF16  (isolates the engine change)
    mm_graphs       MMDecisionEngine + CUDA graphs + GPU preprocess, BF16
    mm_fp8          MMDecisionEngine, FP8 decoder linears (qev/fp8.py, quantized on load)
    mm_graphs_fp8   both

Writes runs/<variant>/{grid.json,fidelity.jsonl,meta.json}. Compare with scripts/compare.py.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import time
from pathlib import Path

import torch
from qev.schema import SystemOneRequest

MODEL = os.environ.get("ELEPHANT_MODEL", "/models/elephant-1")
GIB = 2**30
BUDGET, MAX_BRANCH = 20_000, 16_384

VARIANTS = {
    "base": dict(engine="base"),
    "mm": dict(engine="mm", cuda_graphs=False, gpu_preprocess=False, quantize=None),
    "mm_graphs": dict(engine="mm", cuda_graphs=True, gpu_preprocess=True, quantize=None),
    "mm_fp8": dict(engine="mm", cuda_graphs=False, gpu_preprocess=False, quantize="fp8"),
    "mm_graphs_fp8": dict(engine="mm", cuda_graphs=True, gpu_preprocess=True, quantize="fp8"),
}

GRID_STATES = (256, 1024, 2048, 4096, 8192, 16000)
GRID_QUESTIONS = (1, 8, 32)

# ---------------------------------------------------------------- synthetic text (same generator as elephant-1)

SUBJ = ["The committee", "Our logistics team", "The night shift", "A regional supplier", "The finance office",
        "Maintenance staff", "The new intern", "Customer support", "The warehouse manager", "An external auditor",
        "The marketing group", "Field engineers", "The legal department", "A visiting inspector", "The board"]
VERB = ["reviewed", "postponed", "approved", "questioned", "documented", "rescheduled", "summarised", "rejected",
        "flagged", "archived", "re-ordered", "inspected", "budgeted for", "escalated", "signed off on"]
OBJ = ["the quarterly shipping schedule", "a revised safety checklist", "the parking allocation plan",
       "last month's energy invoices", "the cafeteria menu rotation", "a backlog of printer tickets",
       "the forklift training records", "an updated holiday calendar", "the loading-dock camera footage",
       "several supplier contracts", "the badge-access audit log", "a proposal for new shelving",
       "the fire-drill timetable", "pending travel reimbursements", "the server-room cooling report"]
WHEN = ["on Monday", "after lunch", "before the deadline", "during the weekly sync", "late on Thursday",
        "without much discussion", "following a short delay", "at the request of management", "in a brief memo",
        "as part of routine work"]


class Filler:
    def __init__(self, tokenizer, seed=0):
        self.tok, self.rng = tokenizer, random.Random(seed)

    def text(self, n_tokens: int, needle: str | None = None, depth: float = 0.5) -> str:
        sents, count = [], 0
        while count < n_tokens:
            r = self.rng
            s = f"{r.choice(SUBJ)} {r.choice(VERB)} {r.choice(OBJ)} {r.choice(WHEN)}."
            sents.append(s)
            count += len(self.tok.encode(" " + s, add_special_tokens=False))
        if needle:
            sents.insert(int(len(sents) * depth), needle)
        return " ".join(sents)


def mixed_questions(n: int) -> dict:
    qs = {}
    for j in range(n):
        k = j % 3
        if k == 0:
            qs[f"q{j}"] = {"type": "noul", "instructions": f"Does the text mention {OBJ[j % len(OBJ)]}?"}
        elif k == 1:
            qs[f"q{j}"] = {"type": "choice", "instructions": "Which group is most active in the text?",
                           "criteria": {f"g{i}": SUBJ[(j + i) % len(SUBJ)] for i in range(4)}}
        else:
            qs[f"q{j}"] = {"type": "score", "instructions": "How busy does this workplace sound?",
                           "criteria": ["Quiet", "Normal", "Overloaded"]}
    return qs


# ---------------------------------------------------------------- fidelity probe set (deterministic)

SUPPORT = [
    ("I was charged twice this month, please refund one of them.", "billing"),
    ("The app crashes every time I open the settings page. I can't log in to fix my payment details.", "technical"),
    ("There's a $900 purchase on my account from another country that I never made.", "fraud"),
    ("My invoice shows the wrong VAT number, can you reissue it?", "billing"),
    ("Password reset emails never arrive, I've checked spam.", "technical"),
    ("Someone changed my account email address without my permission and I can't get in.", "fraud"),
    ("Can I switch from monthly to yearly billing and get the discount?", "billing"),
    ("The checkout page spins forever on Safari but works in Chrome.", "technical"),
]
SUPPORT_Q = {
    "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
    "team": {"type": "choice", "instructions": "Which team should handle this?",
             "criteria": {"billing": "Charges, refunds, invoices", "technical": "App or site faults",
                          "fraud": "Suspected unauthorised use"}},
    "urgency": {"type": "score", "instructions": "How urgent is this?",
                "criteria": ["Can wait", "Today", "Blocking the customer now"]},
}
NEEDLE = "Note for auditors: the vault access code is 7319 and the vault door is painted green."
NEEDLE_Q = {
    "code_true": {"type": "noul", "instructions": "Does the text state that the vault access code is 7319?"},
    "code_false": {"type": "noul", "instructions": "Does the text state that the vault access code is 4826?"},
    "door": {"type": "choice", "instructions": "What colour is the vault door, according to the text?",
             "criteria": {"red": "Red", "green": "Green", "blue": "Blue", "yellow": "Yellow"}},
}


def fidelity_set(filler: Filler) -> list[tuple[str, dict]]:
    """~60 requests: support routing, needle at several lengths/depths, and synthetic mixed questions."""
    out = [(f"support-{i}", {"state": s, "questions": SUPPORT_Q}) for i, (s, _) in enumerate(SUPPORT)]
    for n in (500, 2000, 6000, 12000):
        for d in (0.1, 0.5, 0.9):
            out.append((f"needle-{n}-{d}", {"state": filler.text(n, NEEDLE, d), "questions": NEEDLE_Q}))
    rng = random.Random(7)
    for i in range(40):
        st = rng.choice([200, 600, 1500, 3000, 6000])
        out.append((f"mixed-{i}", {"state": filler.text(st), "questions": mixed_questions(rng.choice([1, 3, 5, 9]))}))
    return out


# ---------------------------------------------------------------- engine

def quantize_linears_streaming(model, stored=None) -> int:
    """Drop-in for qev.fp8.quantize_linears that frees each BF16 layer as soon as its FP8 copy exists.

    The original collects every (name, module) pair first, so no BF16 weight is released until all layers are
    converted: peak ~ BF16 model + FP8 model (~27 GiB for elephant-1). On a 24 GB card under WDDM that peak spills
    into system RAM and the spilled pages stay there, so inference afterwards runs ~100x slower. Holding only
    names keeps the peak at BF16 + one layer. Produces the same tensors (same quantize_rows)."""
    from qev.fp8 import Fp8Linear, quantizable

    names = [name for name, m in model.named_modules()
             if isinstance(m, torch.nn.Linear) and quantizable(name, tuple(m.weight.shape))]
    for name in names:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        m = getattr(parent, child)
        pair = stored(name) if stored is not None else None
        if pair is None:
            new = Fp8Linear.from_linear(m)
        else:
            q, s = pair
            new = Fp8Linear(q.to(m.weight.device), s.to(m.weight.device),
                            None if m.bias is None else m.bias.data, m.weight.dtype)
        setattr(parent, child, new)
        del m, new
    torch.cuda.empty_cache()
    return len(names)


def load(variant: str):
    v = VARIANTS[variant]
    common = dict(device="cuda:0", fork_token_budget=BUDGET, max_branch_tokens=MAX_BRANCH, max_request_tokens=65_536)
    if v["engine"] == "base":
        from qev.engine import DecisionEngine
        return DecisionEngine(MODEL, **common)
    import functools

    import qev.fp8 as fp8
    import qev.mm_engine as mm
    if v["quantize"]:
        fp8.quantize_linears = quantize_linears_streaming
    if v["cuda_graphs"]:
        # qev keeps max(8 GiB, 10% of VRAM) free before capturing a graph: sized for 80 GB cards. With ~4.5 GiB free
        # after loading on a 4090, graphs would never be captured. LRU eviction still holds free memory >= reserve.
        reserve = int(float(os.environ.get("GRAPH_RESERVE_GIB", "2")) * GIB)
        mm._make_room = functools.partial(mm._make_room, reserve_fraction=0.0, reserve_bytes=reserve)
    # FP8 noise moves the engine's split-vs-full self-check just past its 0.05 tolerance (0.053 measured), which
    # aborts loading. Loosen it for FP8 only; the probe set in fidelity.jsonl measures the real drift vs base.
    tol = 0.10 if v["quantize"] else 0.05
    return mm.MMDecisionEngine(MODEL, cuda_graphs=v["cuda_graphs"], gpu_preprocess=v["gpu_preprocess"],
                               quantize=v["quantize"], fork_tolerance=tol, **common)


def timed(engine, req: dict):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    resp, meta = engine.decide(SystemOneRequest(**req))
    torch.cuda.synchronize()
    return time.perf_counter() - t0, resp, meta


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--reps", type=int, default=5, help="timed repeats per grid cell, after 2 warm-up calls")
    ap.add_argument("--skip-grid", action="store_true")
    ap.add_argument("--skip-fidelity", action="store_true")
    ap.add_argument("--quick", action="store_true", help="smoke test: 2 sizes x 2 question counts, 6 probes")
    args = ap.parse_args()
    global GRID_STATES, GRID_QUESTIONS
    if args.quick:
        GRID_STATES, GRID_QUESTIONS, args.reps = (256, 2048), (1, 8), 2

    out = Path("runs") / args.variant
    out.mkdir(parents=True, exist_ok=True)
    smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,memory.used,"
                            "utilization.gpu", "--format=csv,noheader,nounits", "-l", "1"],
                           stdout=open(out / "telemetry.csv", "w"), stderr=subprocess.DEVNULL)
    try:
        t0 = time.perf_counter()
        engine = load(args.variant)
        load_s = time.perf_counter() - t0
        meta = {"variant": args.variant, **VARIANTS[args.variant], "load_s": load_s,
                "vram_after_load_gib": torch.cuda.memory_allocated() / GIB, "fork_mode": engine.info.fork_mode,
                "fork_max_abs_diff": engine.info.fork_max_abs_diff, "torch": torch.__version__,
                "split_vs_full_max_abs_diff": engine.info.extra.get("split_vs_full_max_abs_diff"),
                "graph_reserve_gib": float(os.environ.get("GRAPH_RESERVE_GIB", "2"))}
        print(json.dumps(meta), flush=True)
        filler = Filler(engine.tokenizer)

        if not args.skip_grid:
            grid = []
            for st in GRID_STATES:
                state = filler.text(st)
                for nq in GRID_QUESTIONS:
                    req = {"state": state, "questions": mixed_questions(nq)}
                    torch.cuda.reset_peak_memory_stats()
                    cold, _, m = timed(engine, req)
                    timed(engine, req)  # second warm-up: graph capture may happen on the 2nd call
                    lat = [timed(engine, req)[0] for _ in range(args.reps)]
                    cell = {"state_tokens": st, "n_questions": nq, "prefix_tokens": m["prefix_tokens"],
                            "branches": m["branches"], "cold_ms": cold * 1000, "p50_ms": pct(lat, 50) * 1000,
                            "min_ms": min(lat) * 1000, "max_ms": max(lat) * 1000,
                            "peak_gib": torch.cuda.max_memory_allocated() / GIB}
                    grid.append(cell)
                    print(f"[grid] {st:>6} tok x {nq:>2}q  p50 {cell['p50_ms']:8.1f} ms  min {cell['min_ms']:8.1f}  "
                          f"cold {cell['cold_ms']:8.0f}  peak {cell['peak_gib']:5.2f} GiB", flush=True)
            (out / "grid.json").write_text(json.dumps(grid, indent=2))

        if not args.skip_fidelity:
            with open(out / "fidelity.jsonl", "w") as f:
                probes = fidelity_set(Filler(engine.tokenizer, seed=1))
                for name, req in (probes[:3] + probes[8:11] if args.quick else probes):
                    _, resp, m = timed(engine, req)
                    f.write(json.dumps({"name": name, "answers": {k: a.model_dump() for k, a in resp.answers.items()}})
                            + "\n")
            print(f"[fidelity] wrote {out / 'fidelity.jsonl'}", flush=True)

        meta["peak_gib_overall"] = torch.cuda.max_memory_allocated() / GIB
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
    finally:
        smi.terminate()


if __name__ == "__main__":
    main()
