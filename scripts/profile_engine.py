"""Where does a request's time go? torch.profiler over warm requests, kernels bucketed by kind.

    docker compose run --rm bench python scripts/profile_engine.py [--variant fast] [--cells 256x1,2048x8,16000x1]

Per cell: wall time, total GPU kernel time, and GPU time by bucket (GEMM, attention, GatedDeltaNet/Triton,
elementwise/norm/other). wall - GPU busy time approximates launch and Python overhead (the GPU sitting idle).
Writes runs/profile_<variant>/<cell>.txt (top kernels) and summary.json.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from qev.schema import SystemOneRequest
from torch.profiler import ProfilerActivity, profile

from bench_engines import Filler, load, mixed_questions

BUCKETS = [  # first match wins: attention before gemm, since cutlass attention kernels are named fmha_cutlass*
    ("attention", re.compile(r"flash|fmha|attention|efficient_attention|softmax", re.I)),
    ("gemm", re.compile(r"gemm|cutlass|sm\d+_xmma|cublas|ampere_|ada_|s16816|s1688|_mm_|matmul", re.I)),
    ("gdn_triton", re.compile(r"chunk|delta|fused_recurrent|cumsum|conv1d|l2norm|triton|solve_tril|kkt|wy_", re.I)),
]


def bucket(name: str) -> str:
    for b, rx in BUCKETS:
        if rx.search(name):
            return b
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="fast")
    ap.add_argument("--cells", default="256x1,2048x1,2048x8,8192x32,16000x1")
    args = ap.parse_args()
    out = Path("runs") / f"profile_{args.variant}"
    out.mkdir(parents=True, exist_ok=True)
    engine = load(args.variant)
    filler = Filler(engine.tokenizer)
    summary = {}
    for cell in args.cells.split(","):
        st, nq = map(int, cell.split("x"))
        req = SystemOneRequest(**{"state": filler.text(st), "questions": mixed_questions(nq)})
        for _ in range(3):
            engine.decide(req)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            t0 = time.perf_counter()
            _, meta = engine.decide(req)
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
        by = {}
        kernels = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
        for e in kernels:
            b = bucket(e.name)
            by[b] = by.get(b, 0.0) + e.device_time / 1000  # us -> ms
        gpu = sum(by.values())
        row = {"wall_ms": wall * 1000, "gpu_kernel_ms": gpu, "idle_ms": wall * 1000 - gpu, "kernels": len(kernels),
               "render_ms": meta["timing"]["render_s"] * 1000, **{f"{k}_ms": v for k, v in sorted(by.items())}}
        summary[cell] = row
        print(f"[profile] {cell:>9}  " + "  ".join(f"{k} {v:8.1f}" if isinstance(v, float) else f"{k} {v}"
                                                   for k, v in row.items()), flush=True)
        (out / f"{cell}.txt").write_text(prof.key_averages().table(sort_by="cuda_time_total", row_limit=40))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
