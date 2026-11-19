"""FastDecisionEngine: qev's DecisionEngine with the engine fixes from the Fable 5.2 review (README, step 2).

Each fix can be switched off on its own, so the benchmark can attribute the gain fix by fix:

  slot_head         The stock engine clones the whole 248,320 x 4,096 LM head to fp32 (3.8 GiB) to score at most
                    256 slot letters. Keep only the slot rows in fp32 and drop the full head. Slot logits are the
                    same fp32 dot products. Not computed any more: `allowed_token_mass` (debug-only diagnostic,
                    reported as -1).
  maskless_prefill  In the prefill every prefix token is in block 0, so the block-bidirectional mask is all-True.
                    The stock path still materializes a dense [P, P] boolean mask, which forces SDPA off the flash
                    kernel and repeats K/V from 4 to 16 heads. Attend with no mask and is_causal=False instead:
                    the same attention, computed by a different kernel (BF16 rounding only).
  tokenize_once     The stock engine tokenizes every full prompt three times per request (decide, _split, and
                    token_layout). Render and tokenize each prompt once, in one batched call (the Rust tokenizer
                    runs the batch in parallel), and reuse the result. Token ids and spans are identical.
  single_pass_max_tokens
                    A request with one question and at most this many tokens runs as one cache-free forward over
                    prefix + suffix with the same block mask, instead of prefill + branch: the training layout.
                    0 disables it.
"""
from __future__ import annotations

import bisect
import logging

import torch
from qev import readout as ro
from qev.engine import BranchResult, DecisionEngine

log = logging.getLogger("fast_engine")
PREFIX_MARK = "QEV_PREFIX_MARK"


class SlotHead(torch.nn.Module):
    """The LM head restricted to the answer-slot rows. Output column j is slot j (self.slot_ids[j])."""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)

    def forward(self, x):
        return torch.nn.functional.linear(x.to(self.weight.dtype), self.weight)


class FastDecisionEngine(DecisionEngine):
    def __init__(self, model_path: str, *, slot_head: bool = True, maskless_prefill: bool = True,
                 tokenize_once: bool = True, single_pass_max_tokens: int = 2048, **kw):
        self.slot_head = slot_head
        self.maskless_prefill = maskless_prefill
        self.tokenize_once = tokenize_once
        self.single_pass_max_tokens = single_pass_max_tokens
        self._memo = None
        super().__init__(model_path, **kw)
        self.info.extra.update(slot_head=isinstance(self.model.lm_head, SlotHead), maskless_prefill=maskless_prefill,
                               tokenize_once=tokenize_once, single_pass_max_tokens=single_pass_max_tokens)

    # ------------------------------------------------------------------ fix 1: slot-row head
    def _upcast_head(self, head_dtype) -> None:
        if not self.slot_head or ro.ReadoutConfig.load(self.model_path).head:
            return super()._upcast_head(head_dtype)  # a learned readout head initialises from the full LM head
        ids = self._verify_slots()
        head = self.model.get_output_embeddings()
        rows = head.weight.detach()[ids].to(head_dtype).clone()
        if getattr(head, "bias", None) is not None:
            raise ValueError("slot head does not support an LM head with bias")
        self.model.lm_head = SlotHead(rows)
        del head
        torch.cuda.empty_cache()
        log.info("slot head: %d fp32 rows replace the full LM head", len(ids))

    def _readout(self, vocab_logits, n_slots: int):
        if not isinstance(self.model.lm_head, SlotHead):
            return super()._readout(vocab_logits, n_slots)
        return vocab_logits[:n_slots].float().tolist(), -1.0  # allowed mass needs the full vocabulary

    # ------------------------------------------------------------------ fix 3: tokenize once
    def _layout(self, state, rendered):
        """(prefix_ids, suffixes, spans) exactly as DecisionEngine._prefix_and_suffix_ids + _split compute them, from
        one batched tokenizer call. Memoised for the (state, rendered) objects of the current request."""
        m = self._memo
        if m is not None and m[0] is state and m[1] is rendered:
            return m[2]
        cfg = self.readout.config
        prompts = [self._render_prompt(state, r.suffix) for r in rendered]
        prefix_text = self._render_prompt(state, PREFIX_MARK)
        cut = prefix_text.index(PREFIX_MARK)
        enc = self.tokenizer(prompts + [prefix_text[:cut]], add_special_tokens=False,
                             return_offsets_mapping=cfg.needs_layout)
        full, prefix_ids = enc["input_ids"][:-1], enc["input_ids"][-1]
        n = len(prefix_ids)
        while n > 0 and not all(ids[:n] == prefix_ids[:n] for ids in full):
            n -= 1
        prefix_ids = prefix_ids[:n]
        suffixes = [ids[n:] for ids in full]
        if any(len(s) == 0 for s in suffixes):
            raise ValueError("a branch has an empty suffix; state block boundary mismatch")
        spans = [None] * len(rendered)
        if cfg.needs_layout:  # same arithmetic as qev.readout.token_layout
            spans = []
            for i, (r, prompt) in enumerate(zip(rendered, prompts)):
                offs = enc["offset_mapping"][i]
                ends = [e for _, e in offs]
                starts = [s for s, _ in offs]
                start = prompt.rindex(r.suffix)
                prefix = bisect.bisect_right(ends, start)
                sp = []
                for a, b in r.option_spans or []:
                    ta, tb = bisect.bisect_right(ends, start + a), bisect.bisect_left(starts, start + b)
                    if tb <= ta:
                        raise ValueError(f"option span {start + a}:{start + b} covers no token")
                    sp.append((ta, tb))
                if cfg.noncausal and prefix != n:
                    raise ValueError(f"prefix block ends at token {prefix} but the shared cache at {n}")
                if any(a < n for a, _ in sp):
                    raise ValueError("an option span starts inside the shared prefix")
                spans.append([(a - n, b - n) for a, b in sp])
        result = (prefix_ids, suffixes, spans)
        self._memo = (state, rendered, result)
        return result

    def _prefix_and_suffix_ids(self, state, rendered):
        if not self.tokenize_once:
            return super()._prefix_and_suffix_ids(state, rendered)
        prefix_ids, suffixes, _ = self._layout(state, rendered)
        return prefix_ids, suffixes

    def _split(self, state, rendered):
        return self._layout(state, rendered) if self.tokenize_once else super()._split(state, rendered)

    # ------------------------------------------------------------------ fix 2: maskless prefill
    def _prefill(self, prefix_ids):
        dev, P = self.device, len(prefix_ids)
        ids = torch.tensor([prefix_ids], device=dev)
        if self.maskless_prefill and self.readout.config.noncausal:
            # A dict skips mask construction in Qwen3_5TextModel; is_causal=False reaches sdpa_attention_forward.
            out = self.model(input_ids=ids, attention_mask={"full_attention": None, "linear_attention": None},
                             is_causal=False, use_cache=True, return_dict=True, logits_to_keep=1)
        else:
            with self._blocks([P], [P], P):
                out = self.model(input_ids=ids, attention_mask=torch.ones((1, P), dtype=torch.long, device=dev),
                                 use_cache=True, return_dict=True, logits_to_keep=1)
        return out.past_key_values

    # ------------------------------------------------------------------ fix 4: single pass for short requests
    def _single_pass(self, prefix_ids, suf, r, sp) -> BranchResult:
        dev, P = self.device, len(prefix_ids)
        L = P + len(suf)
        with self._blocks([P], [L], L):
            o = self.model(input_ids=torch.tensor([prefix_ids + suf], device=dev),
                           attention_mask=torch.ones((1, L), dtype=torch.long, device=dev),
                           use_cache=False, return_dict=True, logits_to_keep=1)
        hidden = self.readout.capture.pop()[:, P:] if self.readout.capture else None
        logits, mass = self._scores(o, hidden, 0, -1, len(suf) - 1, r.n_slots, sp)
        return BranchResult(r.qid, r.kind, r.labels, r.descriptions, logits, mass, len(suf))

    # ------------------------------------------------------------------ the two run paths, with the fixes wired in
    def _run_sequential(self, state, rendered):
        prefix_ids, suffixes, spans = self._split(state, rendered)
        dev, P = self.device, len(prefix_ids)
        import copy
        with torch.inference_mode():
            base = self._prefill(prefix_ids)
            results = []
            for r, suf, sp in zip(rendered, suffixes, spans):
                cache = copy.deepcopy(base)
                with self._blocks([P], [P + len(suf)], P + len(suf)):
                    o = self.model(input_ids=torch.tensor([suf], device=dev),
                                   attention_mask=torch.ones((1, P + len(suf)), dtype=torch.long, device=dev),
                                   past_key_values=cache, use_cache=True, return_dict=True, logits_to_keep=1)
                hidden = self.readout.capture.pop() if self.readout.capture else None
                logits, mass = self._scores(o, hidden, 0, -1, len(suf) - 1, r.n_slots, sp)
                results.append(BranchResult(r.qid, r.kind, r.labels, r.descriptions, logits, mass, len(suf)))
                del o, cache
            del base
        return results

    def _run_batched(self, state, rendered):
        prefix_ids, suffixes, spans = self._split(state, rendered)
        P = len(prefix_ids)
        if len(rendered) == 1 and P + len(suffixes[0]) <= self.single_pass_max_tokens:
            with torch.inference_mode():
                return [self._single_pass(prefix_ids, suffixes[0], rendered[0], spans[0])]
        chunk = max(1, min(len(rendered), self.fork_token_budget // max(P, 1)))
        results = [None] * len(rendered)
        with torch.inference_mode():
            base = self._prefill(prefix_ids)
            start = 0
            while start < len(rendered):
                idx = list(range(start, min(start + chunk, len(rendered))))
                try:
                    self._run_chunk(base, P, idx, rendered, suffixes, results, spans)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if chunk == 1:
                        del base
                        raise
                    chunk = max(1, chunk // 2)
                    log.warning("batched branches out of memory at prefix %d tokens; retrying with chunk %d", P, chunk)
                    continue
                start += len(idx)
            del base
        return results
