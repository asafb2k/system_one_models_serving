# elephant-1-perf

Inference speed-ups for [elephant-1](https://huggingface.co/baselabs/elephant-1) (9B decision model) on an RTX 4090. Each one is measured for speed **and** for how much it changes answer probabilities.

Builds on the [`elephant-1`](C:/Users/USER/elephant-1) repo. That repo provides the runtime image (`elephant-1:local`), the weights volume (`elephant1-models`), and the tuned settings this repo starts from: `fork_token_budget=20000`, `max_branch_tokens=16384`.

## Why

The tuned baseline does ~6,500 input tokens/s. That is ~60–65% of the 4090's BF16 tensor peak, so long inputs have limited headroom. Short requests are the opposite: 256 tokens take ~120 ms for ~10 ms of math, so they are bound by launch and Python overhead.

| Step | Target | Status |
|---|---|---|
| 1. qev's own options: `MMDecisionEngine` CUDA graphs, FP8 decoder linears | short-request overhead; long-input FLOPs | in progress |
| 2. TensorRT / TensorRT-LLM | both, if step 1 leaves a big gap | not started; needs a custom attention mask, prefix fork, and slot readout |

## Variants

| Variant | Engine | CUDA graphs | Weights |
|---|---|---|---|
| `base` | `DecisionEngine` (reference) | – | BF16 |
| `mm` | `MMDecisionEngine` | off | BF16 |
| `mm_graphs` | `MMDecisionEngine` | on (+ GPU preprocess) | BF16 |
| `mm_fp8` | `MMDecisionEngine` | off | FP8 linears (quantized on load) |
| `mm_graphs_fp8` | `MMDecisionEngine` | on | FP8 |

## Run

```bash
bash scripts/run_all.sh                     # every variant, then compare (~20-30 min)
bash scripts/run_all.sh base mm_graphs      # a subset
docker compose run --rm bench python scripts/compare.py
```

Each variant writes `runs/<variant>/`: `grid.json` holds latency for 6 sizes × 1/8/32 questions, `fidelity.jsonl` holds answers for ~60 fixed probe requests, and `meta.json` and `telemetry.csv` hold load info and GPU telemetry. `compare.py` reports p50 speed-up per cell, plus the max/mean probability shift and top-1 agreement against `base`.
