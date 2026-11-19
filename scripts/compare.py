"""Compare engine variants against the base engine: speed (grid p50), fidelity (answer probabilities) and accuracy.

    python scripts/compare.py [--base base] [--pair a:b ...] [variant ...]   # default: every runs/* with results

Fidelity, per variant vs base, over the probes both ran:
    max / mean |dp|      absolute difference of every reported probability (noul P(yes), choice and score options)
    top-1 agreement      same choice / same score argmax / same side of 0.5 for noul
    confident flips      answers whose top-1 changed although base's margin was > 0.3 (margin: top-1 minus top-2,
                         or |2p - 1| for noul)
    mean |dp| by family  support / needle / mixed (synthetic filler) / ticket (realistic, labelled)
Accuracy: share of labelled answers (ticket team/refund/cancel, support team, needle facts) that match the label.
Read every variant's numbers against `base_seq`, the noise floor (same engine, different batch shapes).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

RUNS = Path("runs")
CONFIDENT = 0.3


def probs(ans: dict) -> dict[str, float]:
    if ans["type"] == "noul":
        return {"yes": ans["noul"]}
    return dict(ans["probabilities"])


def top(ans: dict):
    if ans["type"] == "noul":
        return ans["noul"] > 0.5
    p = ans["probabilities"]
    return max(p, key=p.get)


def margin(ans: dict) -> float:
    if ans["type"] == "noul":
        return abs(2 * ans["noul"] - 1)
    v = sorted(ans["probabilities"].values(), reverse=True)
    return v[0] - (v[1] if len(v) > 1 else 0.0)


def load_fid(v):
    p = RUNS / v / "fidelity.jsonl"
    return {r["name"]: r for r in map(json.loads, p.open())} if p.exists() else None


def fidelity(base: dict, other: dict) -> dict | None:
    diffs, fam, agree, total, flips, worst = [], defaultdict(list), 0, 0, 0, (0.0, "")
    for name, rec in base.items():
        if name not in other:  # e.g. a --quick run, or an older run without the newer probes
            continue
        for qid, a in rec["answers"].items():
            b = other[name]["answers"][qid]
            pa, pb = probs(a), probs(b)
            for k in pa:
                d = abs(pa[k] - pb[k])
                diffs.append(d)
                fam[name.split("-")[0]].append(d)
                if d > worst[0]:
                    worst = (d, f"{name}/{qid}/{k}")
            total += 1
            same = top(a) == top(b)
            agree += same
            flips += (not same) and margin(a) > CONFIDENT
    if not diffs:
        return None
    return {"max_dp": max(diffs), "mean_dp": sum(diffs) / len(diffs), "top1_agree": agree / total,
            "confident_flips": flips, "answers": total, "worst": worst[1],
            "family_mean_dp": {f: sum(x) / len(x) for f, x in sorted(fam.items())}}


def accuracy(fid: dict) -> tuple[float, int] | None:
    hit = n = 0
    for rec in fid.values():
        for qid, label in (rec.get("labels") or {}).items():
            n += 1
            hit += top(rec["answers"][qid]) == label
    return (hit / n, n) if n else None


def fmt_fid(f: dict | None) -> str:
    if not f:
        return "-"
    fam = " ".join(f"{k} {v:.4f}" for k, v in f["family_mean_dp"].items())
    return (f"max|dp| {f['max_dp']:.4f}  mean|dp| {f['mean_dp']:.5f}  top-1 {f['top1_agree']:.1%} of {f['answers']}  "
            f"confident flips {f['confident_flips']}  [{fam}]  worst {f['worst']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="base")
    ap.add_argument("--pair", action="append", default=[], help="extra fidelity comparison a:b (b measured against a)")
    ap.add_argument("variants", nargs="*")
    args = ap.parse_args()
    variants = args.variants or sorted(p.name for p in RUNS.iterdir() if (p / "meta.json").exists())

    grids = {v: {(c["state_tokens"], c["n_questions"]): c for c in json.loads((RUNS / v / "grid.json").read_text())}
             for v in variants if (RUNS / v / "grid.json").exists()}
    metas = {v: json.loads((RUNS / v / "meta.json").read_text()) for v in variants}
    fids = {v: load_fid(v) for v in variants}
    base_fid = fids.get(args.base) or load_fid(args.base)

    print(f"{'variant':15} {'load s':>7} {'VRAM GiB':>9} {'peak GiB':>9} {'accuracy':>14}  fidelity vs {args.base}")
    summary = {}
    for v in variants:
        m = metas[v]
        f = fidelity(base_fid, fids[v]) if base_fid and fids[v] and v != args.base else None
        acc = accuracy(fids[v]) if fids[v] else None
        accs = f"{acc[0]:6.1%} of {acc[1]:3}" if acc else "-"
        print(f"{v:15} {m['load_s']:7.1f} {m['vram_after_load_gib']:9.2f} {m.get('peak_gib_overall', 0):9.2f} "
              f"{accs:>14}  {fmt_fid(f)}")
        summary[v] = {"meta": m, "fidelity": f, "accuracy": acc}

    for pair in args.pair:
        a, b = pair.split(":")
        fa, fb = load_fid(a), load_fid(b)
        f = fidelity(fa, fb) if fa and fb else None
        print(f"\n{b} vs {a}: {fmt_fid(f)}")
        summary[f"pair:{pair}"] = f

    if args.base in grids:
        cells = sorted(grids[args.base])
        names = [v for v in variants if v in grids]
        print(f"\np50 latency, ms (speed-up vs {args.base})")
        print(f"{'cell':>12} " + " ".join(f"{v:>18}" for v in names))
        for c in cells:
            b = grids[args.base][c]["p50_ms"]
            row = []
            for v in names:
                x = grids[v].get(c)
                row.append(f"{x['p50_ms']:8.1f} ({b / x['p50_ms']:4.2f}x)" if x else f"{'-':>18}")
            print(f"{c[0]:>6}x{c[1]:<2}q  " + " ".join(f"{r:>18}" for r in row))
        print("\ncold (first-call) ms")
        for c in cells:
            print(f"{c[0]:>6}x{c[1]:<2}q  " + " ".join(
                f"{grids[v][c]['cold_ms']:18.0f}" if c in grids[v] else f"{'-':>18}" for v in names))
        summary["grid"] = {v: [{**grids[v][c]} for c in cells if c in grids[v]] for v in names}
    Path("runs/compare.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
