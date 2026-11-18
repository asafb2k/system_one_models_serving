# elephant-1-perf

Inference speed-ups for [elephant-1](https://huggingface.co/baselabs/elephant-1) (9B decision model) on an RTX 4090. Each one is measured for speed **and** for how much it changes answer probabilities.

Builds on the [`elephant-1`](C:/Users/USER/elephant-1) repo. That repo provides the runtime image (`elephant-1:local`), the weights volume (`elephant1-models`), and the tuned settings this repo starts from: `fork_token_budget=20000`, `max_branch_tokens=16384`.

## Why

The tuned baseline does ~6,500 input tokens/s. That is ~60–65% of the 4090's BF16 tensor peak, so long inputs have limited headroom. Short requests are the opposite: 256 tokens take ~120 ms for ~10 ms of math, so they are bound by launch and Python overhead.

| Step | Target | Status |
|---|---|---|
| 1. qev's own options: `MMDecisionEngine` CUDA graphs, FP8 decoder linears | short-request overhead; long-input FLOPs | done: no valid speed-up (see Results) |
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

## Results: step 1 (2026-11-18)

p50 latency, warm, `fork_token_budget=20000`. Fidelity is measured over 238 answers from 60 probes, against `base`.

| | base | mm | mm_fp8 |
|---|---|---|---|
| 256 tok × 1q | 111 ms | 52 ms (2.1×) | 88 ms (1.3×) |
| 2K × 8q | 389 ms | 340 ms (1.14×) | 573 ms (0.68×) |
| 8K × 32q | 2.74 s | 2.05 s (1.34×) | 3.16 s (0.87×) |
| 16K × 1q | 2.51 s | 2.02 s (1.24×) | 3.23 s (0.78×) |
| VRAM after load | 18.6 GiB | 19.4 GiB | **13.0 GiB** |
| top-1 agreement vs base | – | 94.1% | 92.9% |
| mean / max \|Δp\| vs base | – | 0.057 / 0.52 | 0.059 / 0.48 |

**`MMDecisionEngine` serves elephant-1 with the wrong attention mask.** The checkpoint declares `attention='noncausal'`: block-bidirectional attention in the full-attention layers, resolved by `qev.readout.ReadoutConfig`. `DecisionEngine` applies it through `Readout.attach` and `_blocks`; `MMDecisionEngine` never does and runs causal attention. That shifts calibrated probabilities. On clear support tickets the shift reaches 0.25 (urgency "blocking now" 0.71 → 0.46), and top-1 agreement on those tickets is 91.7%. Needle facts still agree, so long-range recall is intact. Its 1.1–2.1× speed-up is therefore not a usable result. Some of the speed likely comes from the causal mask itself, which allows faster attention kernels.

**FP8 is a memory win, not a speed win, on a 4090.** Against the same engine, FP8 barely moves answers (mean |Δp| 0.005–0.012, no flip on any answer with a margin >0.3) and frees 6.4 GiB. It is still 25–35% slower: per-token activation quantization plus row-scaled `_scaled_mm` costs more than the FP8 tensor cores save at these sizes.

**CUDA graphs do not fit at BF16.** With 19.4 GiB of weights, the free memory left cannot hold graph pools. Every capture fails and falls back, which made `mm_graphs` slower than `mm`. With FP8, capture hung at 100% utilization; not pursued further.

Two fixes were needed just to run qev's FP8 and graph paths on 24 GB (in `bench_engines.py`):
- **FP8 loader:** quantize layer by layer. The stock loader peaks at BF16 + FP8 ≈ 27 GiB, and the spill made inference ~100× slower.
- **Graph reserve:** make the free-memory reserve configurable. Stock is max(8 GiB, 10% of VRAM).
