"""CPU-only check of fix 3 (tokenize once): FastDecisionEngine._layout must return exactly what the stock
DecisionEngine._prefix_and_suffix_ids + _split return, for every fidelity probe and grid request. Also times both.

    docker compose run --rm bench python scripts/check_layout.py
"""
from __future__ import annotations

import time

import transformers
from qev import readout as ro
from qev.engine import DecisionEngine
from qev.prompt import DEFAULT_STYLE, render_question
from qev.schema import SystemOneRequest

from bench_engines import GRID_QUESTIONS, GRID_STATES, MODEL, Filler, fidelity_set, mixed_questions
from fast_engine import FastDecisionEngine


def shell(cls, tok, rcfg):
    """An engine object with only the tokenizer-side state (no model)."""
    e = object.__new__(cls)
    e.tokenizer, e.style, e.readout = tok, DEFAULT_STYLE, ro.Readout(rcfg)
    e.template_kwargs = {"enable_thinking": False}
    e.tokenize_once, e._memo = True, None
    return e


def main():
    tok = transformers.AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    rcfg = ro.ReadoutConfig.load(MODEL)
    stock, fast = shell(DecisionEngine, tok, rcfg), shell(FastDecisionEngine, tok, rcfg)
    reqs = [(n, r) for n, r, _ in fidelity_set(Filler(tok, seed=1))]
    filler = Filler(tok)
    reqs += [(f"grid-{st}x{nq}", {"state": filler.text(st), "questions": mixed_questions(nq)})
             for st in GRID_STATES for nq in GRID_QUESTIONS]
    t_stock = t_fast = 0.0
    for name, raw in reqs:
        req = SystemOneRequest(**raw)
        rendered = [render_question(k, q, style=DEFAULT_STYLE) for k, q in req.questions.items()]
        t0 = time.perf_counter()
        a = DecisionEngine._prefix_and_suffix_ids(stock, req.state, rendered)  # decide()
        b = DecisionEngine._split(stock, req.state, rendered)                  # _run_batched()
        t1 = time.perf_counter()
        fast._memo = None
        c = fast._prefix_and_suffix_ids(req.state, rendered)
        d = fast._split(req.state, rendered)
        t2 = time.perf_counter()
        assert a == c and b == d, f"layout mismatch on {name}"
        t_stock += t1 - t0
        t_fast += t2 - t1
        if name.startswith("grid-16000") or name.startswith("grid-8192"):
            print(f"{name:16} prefix {len(a[0]):6} tok  stock {1000 * (t1 - t0):7.1f} ms  fast {1000 * (t2 - t1):7.1f} ms")
    print(f"identical on {len(reqs)} requests; total tokenize time stock {t_stock:.2f} s, fast {t_fast:.2f} s")


if __name__ == "__main__":
    main()
