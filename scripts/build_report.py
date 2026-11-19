"""Build docs/engine-results.html (charts, same look as elephant-1's docs/stress-results.html) from runs/.

    python scripts/build_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

from compare import accuracy, fidelity, load_fid

RUNS = Path("runs")
STATES = (256, 1024, 2048, 4096, 8192, 16000)
STEPS = [("stock engine", "base"), ("+ slot head", "fast_head"), ("+ maskless prefill", "fast_prefill"),
         ("+ tokenize once", "fast_tok"), ("+ single pass", "fast"), ("+ budget 60K", "fast_b60k")]
BUDGETS = [("20K", "fast"), ("40K", "fast_b40k"), ("60K", "fast_b60k"), ("80K", "fast_b80k"),
           ("120K", "fast_b120k"), ("160K", "fast_b160k")]
FID = [("base_seq", "Noise floor: stock engine, sequential branches"), ("fast_head", "Fast: slot head only"),
       ("fast", "Fast: fixes 1–4"), ("fast_b60k", "Fast: fixes 1–5 (served)"),
       ("base_causal", "Ablation: stock engine, causal mask")]


def grid(v):
    p = RUNS / v / "grid.json"
    return {(c["state_tokens"], c["n_questions"]): c for c in json.loads(p.read_text())} if p.exists() else {}


def main():
    g = {v: grid(v) for v in {v for _, v in STEPS + BUDGETS} | {"base"}}
    before, after = g["base"], g["fast_b60k"]
    data = {
        "lines": {str(q): {"stock": [[s, round(before[s, q]["p50_ms"]), round(before[s, q]["peak_gib"], 1),
                                      before[s, q]["prefix_tokens"]] for s in STATES],
                           "fast": [[s, round(after[s, q]["p50_ms"]), round(after[s, q]["peak_gib"], 1),
                                     after[s, q]["prefix_tokens"]] for s in STATES]}
                  for q in (1, 8, 32)},
        "heat": [{"st": s, "nq": q, "prefix": before[s, q]["prefix_tokens"], "before": round(before[s, q]["p50_ms"]),
                  "after": round(after[s, q]["p50_ms"])} for s in STATES for q in (1, 8, 32)],
        "steps": [{"cell": label, "vals": [[name, round(g[v][key]["p50_ms"])] for name, v in STEPS]}
                  for label, key in (("256 tokens × 1 question", (256, 1)), ("8K tokens × 32 questions", (8192, 32)),
                                     ("16K tokens × 32 questions", (16000, 32)))],
        "budget": [{"b": b, **{f"{k}": {"ms": round(g[v][(s, 32)]["p50_ms"]), "peak": round(g[v][(s, 32)]["peak_gib"], 1)}
                               for k, s in (("k8", 8192), ("k16", 16000))}} for b, v in BUDGETS if g[v]],
    }
    base_fid = load_fid("base")
    acc = accuracy(base_fid)
    fid = [{"name": "Stock engine (reference)", "mean": None, "max": None, "top1": None, "flips": None,
            "acc": acc[0], "n": acc[1]}]
    for v, name in FID:
        f, a = fidelity(base_fid, load_fid(v)), accuracy(load_fid(v))
        fid.append({"name": name, "mean": f["mean_dp"], "max": f["max_dp"], "top1": f["top1_agree"],
                    "flips": f["confident_flips"], "answers": f["answers"], "acc": a[0], "n": a[1]})
    data["fid"] = fid
    tpl = Path("scripts/report_template.html").read_text(encoding="utf-8")
    out = Path("docs/engine-results.html")
    out.parent.mkdir(exist_ok=True)
    out.write_text(tpl.replace("__DATA__", json.dumps(data)), encoding="utf-8", newline="\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
