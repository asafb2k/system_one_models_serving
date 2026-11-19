# elephant-1-perf

Inference speed-ups for [elephant-1](https://huggingface.co/baselabs/elephant-1) (9B decision model) on an RTX 4090. Each one is measured for speed **and** for how much it changes answer probabilities.

Builds on the [`elephant-1`](C:/Users/USER/elephant-1) repo. That repo provides the runtime image (`elephant-1:local`), the weights volume (`elephant1-models`), and the tuned settings this repo starts from: `fork_token_budget=20000`, `max_branch_tokens=16384`.

## Why

The tuned baseline does ~6,500 input tokens/s. That is ~60–65% of the 4090's BF16 tensor peak, so long inputs have limited headroom. Short requests carry ~75 ms of fixed overhead on top of ~35 ms of math for 256 tokens. (Step 1 said "~10 ms of math", which was wrong; see step 2.)

| Step | Target | Status |
|---|---|---|
| 1. qev's own options: `MMDecisionEngine` CUDA graphs, FP8 decoder linears | short-request overhead; long-input FLOPs | done: no valid speed-up (see Results: step 1) |
| 2. Engine fixes from the Fable 5.2 review (`scripts/fast_engine.py`) | waste in the stock engine | done: 1.1–2.2× faster, −3.8 GiB, answers within noise (see Results: step 2) |
| 3. TensorRT / TensorRT-LLM | GEMM efficiency | dropped: GEMMs are ~60–70% of GPU time and already near 60–65% of peak, so the ceiling is <1.5×, for a full rewrite |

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
bash scripts/run_all.sh base fast_b60k      # reference and recommended engine, then compare (~15 min)
bash scripts/run_all.sh                     # step 1 variants
docker compose run --rm bench python scripts/compare.py --pair base_causal:mm
docker compose run --rm bench python scripts/check_layout.py      # CPU: fix 3 gives identical token ids and spans
docker compose run --rm bench python scripts/profile_engine.py --variant fast_b60k
docker compose run --rm bench python scripts/bench_engines.py --variant fast --set single_pass_max_tokens=0 \
    --states 1024,2048 --questions 1 --skip-fidelity --out sp_off   # one-off sweeps
```

Step 2 variants: `base_seq` (noise floor), `base_causal` (mask ablation), and `fast_head`, `fast_prefill`, `fast_tok`, `fast` (fixes 1–4, cumulative). Then `fast_b40k`, `fast_b60k` and `fast_b80k` (fix 5, fork budget).

Each variant writes `runs/<variant>/`: `grid.json` holds latency for 6 sizes × 1/8/32 questions, `fidelity.jsonl` holds answers (and labels) for 116 fixed probe requests, and `meta.json` and `telemetry.csv` hold load info and GPU telemetry. `compare.py` reports p50 speed-up per cell, plus the max/mean probability shift and top-1 agreement against `base`.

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

## Results: step 2 (2026-11-19)

Fable 5.2 reviewed step 1 and the plan. Its main point: the grid shows the model is GEMM-bound at every size, so CUDA graphs, FlexAttention, FP8 and TensorRT have little to win. The stock `DecisionEngine` instead wastes time and memory in a few places, which can be fixed while keeping answers exact or within BF16 noise. `scripts/fast_engine.py` subclasses `DecisionEngine` with one switch per fix:

1. **Slot-row head.** The stock engine clones the full 248,320 × 4,096 LM head to fp32 (3.8 GiB) to score ≤256 slot letters. Keep only the slot rows in fp32.
2. **Maskless prefill.** In the prefill every prefix token is in block 0, so the block mask is all-True. Stock still builds a dense [P, P] mask, so SDPA falls back to the mem-efficient kernel and repeats K/V from 4 to 16 heads. Pass no mask with `is_causal=False`: flash attention with GQA.
3. **Tokenize once.** Stock tokenizes every full prompt three times per request. Render and tokenize each prompt once, in one batched call.
4. **Single pass.** One question and ≤2,048 tokens: one cache-free forward over prefix + suffix with the same block mask (the training layout), instead of prefill + fork + branch.
5. **Fork budget 60K.** Fix 1's memory allows 3× the stock 20K budget, so 16K-token prefixes fork 3 branches per chunk instead of 1.
6. **Persistent kernel cache.** `compose.yaml` mounts `elephant1-kernel-cache` as `TRITON_CACHE_DIR`. fla's Triton autotune results (cached by default) used to vanish with every `--rm` container.
7. **Server off the event loop** (in the `elephant-1` repo, `scripts/serve.py`): `decide()` runs in a worker thread behind a lock.

### Fidelity

116 probes, 526 answers. New since step 1:
- 48 realistic, labelled support tickets (customer record plus 0, 20 or 120 past interactions, six questions each);
- labels on the needle and support probes;
- `base_seq`, a noise floor: the same stock engine with sequential instead of batched branches, so only BF16 kernel shapes change.

| vs `base` | mean \|Δp\| | max \|Δp\| | top-1 agreement | confident flips (base margin >0.3) | label accuracy (182) |
|---|---|---|---|---|---|
| `base` | – | – | – | – | 98.4% |
| `base_seq` (noise floor) | 0.0011 | 0.011 | 99.8% | 0 | 98.4% |
| `fast_head` (fix 1) | 0 | 0 | 100% | 0 | 98.4% |
| `fast` (fixes 1–4) | 0.0011 | 0.015 | 100% | 0 | 98.4% |
| `fast_b60k` (fixes 1–5) | 0.0012 | 0.020 | 100% | 0 | 98.4% |
| `base_causal` (ablation) | 0.044 | 0.52 | 91.4% | 12 | 97.3% |

Fix 1 is bit-identical. Fixes 2–5 move probabilities by as much as the stock engine moves when only its batch shapes change.

### Speed

p50, warm, ms. The variants are cumulative: each column adds one fix.

| cell | base | +head | +prefill | +tokenize | +single pass | +budget 60K | total |
|---|---|---|---|---|---|---|---|
| 256 × 1q | 108.9 | 97.2 | 101.0 | 101.1 | **50.5** | 49–61 | **2.2×** |
| 1K × 1q | 203.3 | 181.0 | 179.3 | 174.8 | **129.2** | 129.2 | **1.57×** |
| 2K × 8q | 388.0 | 378.1 | 373.0 | **326.5** | 327.1 | 328.7 | 1.18× |
| 2K × 32q | 849.4 | 833.1 | 802.3 | **632.6** | 625.3 | 596.3 | 1.42× |
| 8K × 1q | 1,186 | 1,177 | **1,118** | 1,080 | 1,081 | 1,079 | 1.10× |
| 8K × 32q | 2,746 | 2,637 | 2,540 | **1,899** | 1,930 | **1,556** | **1.76×** |
| 16K × 1q | 2,510 | 2,504 | **2,217** | 2,154 | 2,158 | 2,170 | 1.16× |
| 16K × 8q | 3,205 | 3,180 | 3,076 | 2,534 | 2,609 | **2,343** | 1.37× |
| 16K × 32q | 5,604 | 5,380 | 5,220 | **4,118** | 3,840 | **3,063** | **1.83×** |
| VRAM after load | 18.6 GiB | **14.8** | 14.8 | 14.8 | 14.8 | 14.8 (peak 18.0) | −3.8 GiB |

- **Tokenize once** is the biggest single fix for many questions. Tokenizing a 16K × 32q request took 1.38 s and now takes 0.16 s. `scripts/check_layout.py` measures this and asserts identical ids and spans on all 126 requests.
- **Single pass** halves short requests. In the `sp_on`/`sp_off` sweep it wins up to the 1,850-token state (210 vs 257 ms). Above 2,048 tokens the dense block mask makes the split path faster, hence the threshold.
- **Budget:** 80K adds only ~4% over 60K (16K × 32q 2,953 ms) at a peak of 18.5 GiB. **120K and 160K spill under WDDM**: 16K × 32q takes 22 s and 45 s. 60K keeps ~2 GiB of margin.
- **Kernel cache:** with a warm cache (`base_warm`), first calls cost the same as p50 in every cell. Before, they cost 5.9 s (4K × 1q) and 8.1 s (16K × 1q).
- **Mask ablation settles the step 1 question.** `MMDecisionEngine` matches `base_causal` within noise (mean |Δp| 0.0013, 0 confident flips), so it is the stock engine with causal attention. The noncausal mask itself costs only 4–22%, most at 16K. MM's 2× on short requests came from its single forward and slot-only scoring, which fixes 1 and 4 now provide with the correct mask. After the fixes, `fast` beats `mm` in every multi-question cell. `mm` still leads only on long single-question requests (16K × 1q: 2,020 vs 2,158 ms), which is the remaining cost of the mask.

### Profile (`scripts/profile_engine.py`, torch.profiler, one warm request)

| | 256 × 1q base → fast | 8K × 32q base → fast | 16K × 1q base → fast |
|---|---|---|---|
| wall (under profiler) | 158 → 76 ms | 3,136 → 1,599 ms | 2,544 → 2,150 ms |
| GPU idle (launch, Python, tokenizer) | 86 → 34 ms | 1,400 → 160 ms | 149 → 55 ms |
| attention kernels | <1 ms | – | 496 (mem-efficient, dense mask) → 220 ms (flash) |
| GEMM | – | – | 1,311 → 1,312 ms |
| other (norms, gates, elementwise, copies) | – | – | 506 → 480 ms |
| GatedDeltaNet (fla Triton) | – | – | 83 → 83 ms |

The rest of the time is GEMM (~60–70% of GPU time), elementwise and norm kernels (~20%), and then attention. GDN is <5%. The "fast" profile was taken with the 80K budget. A later re-profile was discarded because another process (a vLLM container) took the GPU mid-run.

### Next candidates (not started)

- **`torch.compile` of the decoder layers**, to fuse the ~20% "other" (RMSNorm, gates, SiLU, casts). Risk: compile time and a recompile per shape.
- **Shared-prefix attention without per-row KV copies.** Branches would attend to one prefix K/V instead of `repeat_interleave`d copies (512 MB per branch at 16K), so chunks could grow without spilling.
- **Exact prefix cache across requests** (same state, new questions) and **micro-batching of short requests** in the server. Both depend on the workload; measure with real traffic first.
