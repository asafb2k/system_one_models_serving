"""Compare engine variants against the base engine: speed (grid p50) and fidelity (answer probabilities).

    python scripts/compare.py [--base base] [variant ...]     # default: every runs/* that has results

Fidelity, per variant vs base, over the shared probe set:
    max / mean |dp|      absolute difference of every reported probability (noul P(yes), choice and score options)
    top-1 agreement      same choice / same score argmax / same side of 0.5 for noul
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

RUNS = Path("runs")


def probs(ans: dict) -> dict[str, float]:
    if ans["type"] == "noul":
        return {"yes": ans["noul"]}
    return dict(ans["probabilities"])


def top(ans: dict):
    if ans["type"] == "noul":
        return ans["noul"] > 0.5
    p = ans["probabilities"]
    return max(p, key=p.get)


def load_fid(v):
    p = RUNS / v / "fidelity.jsonl"
    return {r["name"]: r["answers"] for r in map(json.loads, p.open())} if p.exists() else None


def fidelity(base: dict, other: dict) -> dict:
    diffs, agree, total, worst = [], 0, 0, (0.0, "")
    for name, qs in base.items():
        if name not in other:  # e.g. a --quick run with a subset of the probes
            continue
        for qid, a in qs.items():
            b = other[name][qid]
            pa, pb = probs(a), probs(b)
            for k in pa:
                d = abs(pa[k] - pb[k])
                diffs.append(d)
                if d > worst[0]:
                    worst = (d, f"{name}/{qid}/{k}")
            total += 1
            agree += top(a) == top(b)
    if not diffs:
        return None
    return {"max_dp": max(diffs), "mean_dp": sum(diffs) / len(diffs), "top1_agree": agree / total,
            "answers": total, "worst": worst[1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="base")
    ap.add_argument("variants", nargs="*")
    args = ap.parse_args()
    variants = args.variants or sorted(p.name for p in RUNS.iterdir() if (p / "meta.json").exists())

    grids = {v: {(c["state_tokens"], c["n_questions"]): c for c in json.loads((RUNS / v / "grid.json").read_text())}
             for v in variants if (RUNS / v / "grid.json").exists()}
    metas = {v: json.loads((RUNS / v / "meta.json").read_text()) for v in variants}
    base_fid = load_fid(args.base)

    print(f"{'variant':15} {'load s':>7} {'VRAM GiB':>9} {'peak GiB':>9}  fidelity vs {args.base}")
    summary = {}
    for v in variants:
        m = metas[v]
        f = fidelity(base_fid, load_fid(v)) if base_fid and load_fid(v) and v != args.base else None
        fs = (f"max|dp| {f['max_dp']:.4f}  mean|dp| {f['mean_dp']:.5f}  top-1 agree {f['top1_agree']:.1%} "
              f"of {f['answers']} (worst {f['worst']})") if f else "-"
        print(f"{v:15} {m['load_s']:7.1f} {m['vram_after_load_gib']:9.2f} {m.get('peak_gib_overall', 0):9.2f}  {fs}")
        summary[v] = {"meta": m, "fidelity": f}

    if args.base in grids:
        cells = sorted(grids[args.base])
        names = [v for v in variants if v in grids]
        print(f"\np50 latency, ms (speed-up vs {args.base})")
        print(f"{'cell':>12} " + " ".join(f"{v:>20}" for v in names))
        for c in cells:
            b = grids[args.base][c]["p50_ms"]
            row = []
            for v in names:
                x = grids[v].get(c)
                row.append(f"{x['p50_ms']:9.1f} ({b / x['p50_ms']:4.2f}x)" if x else f"{'-':>20}")
            print(f"{c[0]:>6}x{c[1]:<2}q  " + " ".join(f"{r:>20}" for r in row))
        summary["grid"] = {v: [{**grids[v][c]} for c in cells if c in grids[v]] for v in names}
    Path("runs/compare.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
