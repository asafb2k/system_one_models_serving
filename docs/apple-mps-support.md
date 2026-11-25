# Running bison-1 on an Apple GPU (MPS): feasibility

Written 2026-11-25. Status: **research only. Nothing here has run on a Mac, and no engine code was changed.**

The question was whether `scripts/bison_engine.py` can serve bison-1 on an Apple-silicon Mac with 48 GB of shared memory, through PyTorch's Metal backend (MPS).

## Answer

It is feasible and 48 GB is enough for the 5-bit build (`bison_q5`). It is not supported today: the engine needs one new Metal kernel and a native macOS install, and none of it can be tested from the Windows PC this repo is developed on. Expect it to be roughly ten times slower than the RTX 4090; that figure is an estimate, not a measurement.

Each claim below is marked as one of:

- **Measured**: run on the RTX 4090 in this repo.
- **Documented**: stated by the linked source, not checked here.
- **Estimate**: my judgement, with nothing run to back it.

## Does it fit in 48 GB?

| Build | Size | Fits 48 GB? |
|---|---|---|
| `bison_q5`: 5-bit codes, all in GPU memory | 20.1 GiB after load, 21.2 GiB peak at 16K tokens × 32 questions (measured on the 4090) | Yes |
| `bison`: released BF16 weights | 61 GiB (measured) | No |

- **The streamed mode does not help on a Mac.** On the 4090 it keeps 43 layers in host RAM and copies them in per request. A Mac has one memory pool for the CPU and the GPU, so there is no second place to keep them.
- **The usable share of the 48 GB is unverified.** As far as I know, macOS lets one process use only part of the shared memory for the GPU, and PyTorch has its own cap (`PYTORCH_MPS_HIGH_WATERMARK_RATIO`). 21 GiB should be well inside both, but this has to be read off the machine.

## What blocks it today

The engine takes a `device` argument, but two things in it are CUDA-only.

| Part | Where | Needed on a Mac? | What to do |
|---|---|---|---|
| 5-bit expansion kernel | `scripts/kernels/bison.cu` (`dequant_kernel`), called from `QuantLayers` in `scripts/bison_engine.py` | Yes, the 5-bit build cannot run without it | Write a Metal version |
| Fused RMS norm kernel | `scripts/kernels/bison.cu` (`rmsnorm_kernel`), called from `_rms` | No | The PyTorch fallback in `_rms` already runs on any device; on the 4090 the kernel was worth 10–12% of a request |
| Kernel build | `scripts/bison_kernels.py` compiles with `nvcc` at import | – | Import it only on CUDA |
| Streamed mode | `Streamer` uses `torch.cuda.Stream` and events | No | Unused: the released weights do not fit |
| Memory guard | `torch.cuda.mem_get_info`, already behind `if self.device.type == "cuda"` | Optional | Add an MPS equivalent or leave it off |
| Memory figures on the page | `scripts/bison_ui.py` reads `torch.cuda.memory_allocated` | Yes, or the page fails | Use `torch.mps.current_allocated_memory()` on MPS |

### The expansion kernel is the one real piece of work

For every request the kernel turns each layer's packed codes back into BF16 weights: `weight = bfloat16(level[code] * scale)`, 29.3 billion weights for the whole decoder.

| Way to expand the whole decoder once (on the 4090) | Time | |
|---|---|---|
| CUDA kernel | 0.075 s | measured |
| Plain PyTorch operations (`bison_quant.decode`, bit-identical output) | 4.1 s | measured |

- **Plain PyTorch is 55× slower on the 4090** and it would be added to every request, including the 0.3 s ones. On a Mac GPU I expect it to be several times slower still (estimate), so it is a correctness reference and not a way to serve.
- **PyTorch can run a custom Metal kernel.** `torch.mps.compile_shader` compiles Metal Shading Language source and runs it on MPS tensors (documented, [PyTorch docs](https://docs.pytorch.org/docs/stable/generated/torch.mps.compile_shader.html)). The torch 2.8.0 in this repo's image has the function. The kernel is short: one thread reads 5 bytes (8 codes) and writes 8 weights.
- **How the kernel was measured.** 16.7 million random codes, best of 5 runs, scaled to the decoder's 29,286,727,680 weights, in the running `bison-ui` container.

## What is unverified until it runs on a Mac

- **BF16 arithmetic.** The engine computes in BF16 and refuses any other type for the 5-bit build. MPS supports BF16 from macOS 14 (documented, [Hugging Face](https://huggingface.co/docs/transformers/main/perf_train_special.md)). The one error report found, "BFloat16 is not supported on MPS" ([PyTorch issue 141864](https://github.com/pytorch/pytorch/issues/141864)), is from an Intel Mac with an AMD GPU and was closed as not planned, so it says nothing about Apple silicon. Support for the type is still not the same as support for every operation. Each one the engine uses has to be tried: matrix products, attention with masks, RoPE, indexing with 64-bit integers.
- **BF16 speed.** Supported does not mean fast. If BF16 matrix products are slow on MPS, the alternative is FP16, which has a smaller range, and as far as I know Gemma models can overflow it. That would need its own correctness check.
- **Loading.** The 5-bit files are loaded with safetensors straight onto the device. Whether that works for `mps` was not checked.
- **The vision tower** runs as released, in the same engine. Not checked on MPS.

## Speed

**Estimate: roughly ten times slower than the 4090.** The basis is only the general gap between Apple GPUs and this card. Nothing was run, and the figure depends on the chip: Macs with 48 GB come with different GPUs.

| Request | RTX 4090 (measured, `bison_q5`) | 48 GB Mac (estimate) |
|---|---|---|
| 256 tokens, 1 question | 0.27 s | 2–3 s |
| 1 picture, 1 question | 0.5 s | about 5 s |
| 2K tokens, 1 question | 1.1 s | about 10 s |
| 16K tokens, 1 question | 9.8 s | minutes |

Matrix products are 47–66% of a request on the 4090 (measured, see the README), so one matrix-product benchmark on the Mac would replace most of this estimate with a number.

## Two routes

| | Port this engine to PyTorch on MPS | Rewrite the forward pass in MLX |
|---|---|---|
| Work | One Metal kernel, device handling, a native install | The whole forward pass, the prompt layout and the weight conversion |
| Quality | Same 5-bit weights, so the measured quality carries over if the arithmetic matches | Different quantization format, so quality has to be measured again |
| Speed | See the estimate above | Probably faster, as far as I know: [MLX](https://github.com/ml-explore/mlx) multiplies quantized weights directly, with no expansion step. Not measured |
| Correctness checks | `scripts/check_bison_engine.py` can be reused | New checks needed |

**Recommendation: port this engine.** It keeps the 5-bit build and the checks, and the quality figures in the README stay valid. Consider MLX only if the port turns out too slow.

## Running it natively

Docker on macOS cannot reach the GPU, so the Mac needs a plain Python install instead of this repo's images.

- **The qev runtime has no remote.** The engine reuses qev's prompts, slots and answer assembly. Today they come from a local-only `elephant-1` repo that is copied into the image, so that code has to be made installable on the Mac first.
- **Python packages.** PyTorch for macOS, `transformers==5.22.2` (the version pinned in `Dockerfile.bison`), safetensors.
- **The 5-bit build.** Built on the 4090 with `scripts/bison_quant.py build --bits 5` (18 GiB) and copied over. The files are plain safetensors and are not tied to CUDA.

## Plan, if it goes ahead

1. Run one BF16 matrix-product benchmark on the Mac. This decides whether the speed is acceptable before any porting.
2. Write the Metal expansion kernel and check it bit for bit against `bison_quant.decode`.
3. Make the engine and the playground run with `device="mps"` (the table above).
4. Run `scripts/check_bison_engine.py` and the text and image probes, and compare the answers with the 4090's.
5. Measure the latency grid and replace the estimates in this document.

Estimate: one to two days with a Mac at hand. Without one, the code could be written blind, but it should not be called supported until it has run.

## If the goal is only to use bison-1 from a Mac

That works today without any of this: the playground and the API are plain HTTP, and `scripts/bison_public.ps1` publishes them from the 4090 machine (README, "From outside").

## Sources

- [torch.mps.compile_shader, PyTorch documentation](https://docs.pytorch.org/docs/stable/generated/torch.mps.compile_shader.html)
- [Apple silicon training guide, Hugging Face Transformers](https://huggingface.co/docs/transformers/main/perf_train_special.md)
- [PyTorch issue 141864, a BF16 error report on MPS from an Intel Mac](https://github.com/pytorch/pytorch/issues/141864)
- [Accelerated PyTorch training on Mac, Apple](https://developer.apple.com/metal/pytorch/)
- [MLX, Apple's array framework](https://github.com/ml-explore/mlx)
