"""Attention for bison-1's decoder layers (Gemma 4) without masks, padding or per-suffix copies of the prefix.

A request is one prefix of P rows and any number of suffixes that each continue it. States are [rows, heads,
head_dim] and grouped-query: query head h reads KV head h // (H // G). Three entry points:

  sliding_prefix_attn   prefix rows of a sliding-window layer: causal inside the window, and a soft token also
                        sees the later tokens of its own image or video frame
  sliding_suffix_attn   every suffix of a sliding-window layer: the prefix tail and its own past
  full_suffix_attn_lse  every suffix of a full-attention layer: the whole prefix and all of itself

All three run one Triton kernel, once per call: an online softmax in float32 (as in FlashAttention) over only
the key blocks a block of queries can see, reading K and V where they lie. Query rows are packed densely, so
suffixes of any lengths cost what their rows cost. What the kernel does not cover (CPU, float32, a head_dim that
is not a power of two, no Triton, a failed compile) takes an exact PyTorch path with the same result; for full
attention on a GPU that path splits the softmax at the prefix and merges the two parts by their log-sum-exps,
which also never copies the prefix. A kernel variant that failed to compile is remembered (`status()` lists it)
and goes straight to the PyTorch path from then on, instead of paying for a failed compile on every call.

Measured on an RTX 4090 in bfloat16 against the engine's SDPA calls, with an 8192-row prefix and 32 suffixes of
64 rows: sliding prefix 8.8 -> 2.7 ms, sliding suffixes 4.4 -> 0.8 ms, full-attention suffixes 32.3 -> 11.9 ms.
Outputs match a float64 reference as closely as SDPA's do (half a unit in the last place of the dtype).
"""
from __future__ import annotations

import threading
import warnings

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except Exception:  # no Triton: every call takes the PyTorch path
    triton = None

REF_ROWS = 1024  # query rows per call of the PyTorch path

# (BLOCK_M queries, BLOCK_N keys, warps, split) to try in order for a head_dim. The tiles of a program sit in
# shared memory, and an RTX 4090 (sm_89) has 99 KiB of it per SM; `split` = 2 handles head_dim in two halves,
# which halves what a key block needs and lets larger tiles fit. Timed on that card; a config that does not fit
# a smaller card is skipped at the first call.
_CONFIGS = {
    512: ((32, 64, 8, 2), (32, 32, 4, 2), (16, 16, 4, 1)),
    256: ((32, 32, 4, 1), (16, 16, 4, 1)),
}
_DEFAULT_CONFIGS = ((64, 64, 4, 1), (32, 32, 4, 1), (16, 16, 4, 1))
META_ENTRIES = 64                # row tables kept (one per distinct suffix layout and device)
_state = threading.Lock()        # guards the four tables below: requests of several threads share them
_chosen: dict[tuple, int] = {}   # kernel variant -> index of the first config that compiled
_failed: dict[tuple, str] = {}   # kernel variant -> why it cannot run here; never retried
_meta: dict[tuple, torch.Tensor] = {}
_warned: set[str] = set()


class KernelUnavailable(RuntimeError):
    """This kernel variant failed to compile earlier in this process."""


def _warn(what: str, err: Exception) -> None:
    with _state:
        if what in _warned:
            return
        _warned.add(what)
    warnings.warn(f"bison.attn: {what} failed ({type(err).__name__}: {err}); using the PyTorch path")


def status() -> dict:
    """What the Triton path can do in this process: whether Triton imported, which kernel variants compiled and
    which failed for good."""
    with _state:
        return {"triton": triton is not None, "compiled": len(_chosen),
                "failed": {repr(k): v for k, v in _failed.items()}}


def healthy() -> bool:
    """Triton is there and no kernel variant has fallen back to the PyTorch path."""
    with _state:
        return triton is not None and not _failed


# ---------------------------------------------------------------------------------------------- the kernel
if triton is not None:
    @triton.jit
    def _step(q0, q1, KP, VP, kv_offs, vis, m_i, l_i, acc0, acc1, qk_scale, DD: tl.constexpr, SPLIT: tl.constexpr):
        """One block of keys folded into the online softmax state (m_i, l_i, acc). Every load is of a valid
        row (the callers clamp), so none is masked: `vis` alone decides what counts."""
        k = tl.load(KP + kv_offs)
        s = tl.dot(q0, tl.trans(k))
        if SPLIT == 2:
            k = tl.load(KP + kv_offs + DD)
            s = tl.dot(q1, tl.trans(k), s)
        s = tl.where(vis, s * qk_scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.math.exp2(s - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        p = p.to(k.dtype)
        v = tl.load(VP + kv_offs)
        acc0 = tl.dot(p, v, acc0 * alpha[:, None])
        if SPLIT == 2:
            v = tl.load(VP + kv_offs + DD)
            acc1 = tl.dot(p, v, acc1 * alpha[:, None])
        return m_new, l_i, acc0, acc1

    @triton.jit
    def _attn_kernel(Q, K, V, KT, VT, O, ROW, BLK, REND, S, TL, window, scale,
                     H: tl.constexpr, G: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                     SPLIT: tl.constexpr, CAUSAL: tl.constexpr, HAS_TAIL: tl.constexpr, HAS_BLOCKS: tl.constexpr):
        """One program: BM consecutive query rows (of one sequence or of several), one query head.

        ROW[row] = (key row in K, V of the first row of this query's sequence, the query's offset in its
        sequence, the sequence length). KT, VT [TL, G, D] are the rows before every sequence (the prefix tail).
        CAUSAL: a query at offset i sees keys (i - window, i] of its sequence and tail keys nearer than
        `window`; with HAS_BLOCKS also the keys of its run (BLK >= 0), which ends at REND. Not CAUSAL: every
        tail key and every key of its sequence."""
        DD: tl.constexpr = D // SPLIT
        h = tl.program_id(1)
        g = h // (H // G)
        f = tl.program_id(0) * BM + tl.arange(0, BM)
        q_ok = f < S
        ka = tl.load(ROW + 3 * f, mask=q_ok, other=0)
        qi = tl.load(ROW + 3 * f + 1, mask=q_ok, other=0)
        ln = tl.load(ROW + 3 * f + 2, mask=q_ok, other=0)  # 0 for the rows past S: they see nothing
        offs_d = tl.arange(0, DD)
        q_offs = f.to(tl.int64)[:, None] * (H * D) + h * D + offs_d[None, :]
        # Rows past the end are read as the last row instead of masked (a masked load is slower), and then
        # never seen (keys) or never stored (queries).
        q_in = tl.minimum(f, S - 1).to(tl.int64)[:, None] * (H * D) + h * D + offs_d[None, :]
        q0 = tl.load(Q + q_in)
        q1 = q0
        if SPLIT == 2:
            q1 = tl.load(Q + q_in + DD)
        qk_scale = scale * 1.4426950408889634  # scores in log2 units: exp2 is the cheaper instruction
        m_i = tl.full([BM], -1e30, tl.float32)  # finite, so a row with no key yet stays free of NaN
        l_i = tl.zeros([BM], tl.float32)
        acc0 = tl.zeros([BM, DD], tl.float32)
        acc1 = acc0

        if HAS_TAIL:
            if CAUSAL:  # the block's earliest offset sees the furthest back
                t_lo = tl.maximum(TL - window + 1 + tl.min(tl.where(q_ok, qi, 1 << 30), 0), 0)
            else:
                t_lo = 0
            for start in range(t_lo, TL, BN):
                kj = start + tl.arange(0, BN)
                k_ok = kj < TL
                kv_offs = tl.minimum(kj, TL - 1).to(tl.int64)[:, None] * (G * D) + g * D + offs_d[None, :]
                vis = k_ok[None, :] & q_ok[:, None]
                if CAUSAL:
                    vis = vis & ((kj[None, :] - TL) > (qi[:, None] - window))
                m_i, l_i, acc0, acc1 = _step(q0, q1, KT, VT, kv_offs, vis, m_i, l_i, acc0, acc1, qk_scale, DD, SPLIT)

        # Key rows [x_lo, x_hi) hold every key of a sequence that a query of this block can see.
        if CAUSAL:
            x_lo = tl.min(tl.where(q_ok, ka + tl.maximum(qi - window + 1, 0), 1 << 30), 0)
            x_hi = tl.max(tl.where(q_ok, ka + qi + 1, 0), 0)
            if HAS_BLOCKS:
                qb = tl.load(BLK + f, mask=q_ok, other=-1)
                x_hi = tl.maximum(x_hi, tl.max(tl.load(REND + f, mask=q_ok, other=0), 0))
        else:
            x_lo = tl.min(tl.where(q_ok, ka, 1 << 30), 0)
            x_hi = tl.max(tl.where(q_ok, ka + ln, 0), 0)
        for start in range(x_lo, x_hi, BN):
            x = start + tl.arange(0, BN)
            k_ok = x < x_hi
            kv_offs = tl.minimum(x, x_hi - 1).to(tl.int64)[:, None] * (G * D) + g * D + offs_d[None, :]
            j = x[None, :] - ka[:, None]  # the key's offset in the query's sequence
            vis = (j >= 0) & (j < ln[:, None]) & k_ok[None, :]
            if CAUSAL:
                seen = j <= qi[:, None]
                if HAS_BLOCKS:
                    kb = tl.load(BLK + x, mask=k_ok, other=-1)
                    seen = seen | ((kb[None, :] == qb[:, None]) & (qb[:, None] >= 0))
                vis = vis & seen & (j > (qi[:, None] - window))
            m_i, l_i, acc0, acc1 = _step(q0, q1, K, V, kv_offs, vis, m_i, l_i, acc0, acc1, qk_scale, DD, SPLIT)

        tl.store(O + q_offs, (acc0 / l_i[:, None]).to(O.dtype.element_ty), mask=q_ok[:, None])
        if SPLIT == 2:
            tl.store(O + q_offs + DD, (acc1 / l_i[:, None]).to(O.dtype.element_ty), mask=q_ok[:, None])


def _kernel_ok(q: torch.Tensor) -> bool:
    d = q.shape[-1]
    return (triton is not None and q.is_cuda and q.dtype in (torch.bfloat16, torch.float16)
            and 16 <= d <= 512 and d & (d - 1) == 0)


def _rows(seqs: tuple, device) -> torch.Tensor:
    """ROW of the kernel, [rows, 3] int32, for sequences (first key row, length) laid end to end on the query
    axis. Built on the CPU from Python ints and kept, so a call never waits on the GPU for a shape."""
    key = (seqs, device)
    with _state:
        row = _meta.get(key)
        if row is not None:
            _meta[key] = _meta.pop(key)  # most recently used last
            return row
    first = torch.tensor([a for a, _ in seqs], dtype=torch.int32)
    lens = torch.tensor([n for _, n in seqs], dtype=torch.int32)
    start = torch.cumsum(lens, 0, dtype=torch.int32) - lens
    offset = torch.arange(int(lens.sum()), dtype=torch.int32) - torch.repeat_interleave(start, lens)
    row = torch.stack((torch.repeat_interleave(first, lens), offset, torch.repeat_interleave(lens, lens)), 1)
    row = row.contiguous().to(device)
    with _state:
        while len(_meta) >= META_ENTRIES:
            _meta.pop(next(iter(_meta)))
        _meta[key] = row
    return row


def _launch(q, k, v, kt, vt, seqs: tuple, window: int, scale: float, causal: bool,
            blk=None, rend=None) -> torch.Tensor:
    """Run the kernel -> [rows, H * D]. The queries q [rows, H, D] are the sequences `seqs` = ((first key row
    in k, length), ...) end to end, and kt, vt is the tail before every sequence. Raises if no configuration
    compiles, and KernelUnavailable at once if this variant already failed to: a compile is not retried per call.
    Running out of GPU memory is not a kernel failure and is raised as it is."""
    rows, heads, d = q.shape
    groups = k.shape[1]
    tail = 0 if kt is None else kt.shape[0]
    blocks = blk is not None
    variant = (q.device.index, d, q.dtype, heads, groups, causal, tail > 0, blocks)
    with _state:
        why, first = _failed.get(variant), _chosen.get(variant, 0)
    if why is not None:
        raise KernelUnavailable(why)
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()  # no copies for the engine's tensors and slices
    kt, vt = (k, v) if not tail else (kt.contiguous(), vt.contiguous())
    row = _rows(seqs, q.device)
    blk, rend = (blk.int().contiguous(), rend.int().contiguous()) if blocks else (row, row)
    out = torch.empty_like(q)
    configs = _CONFIGS.get(d, _DEFAULT_CONFIGS)
    try:
        # Triton launches on the current device; the tensors decide which one that has to be.
        with torch.cuda.device(q.device):
            for n in range(first, len(configs)):
                bm, bn, warps, split = configs[n]
                try:
                    _attn_kernel[(triton.cdiv(rows, bm), heads)](
                        q, k, v, kt, vt, out, row, blk, rend, rows, tail, window, scale, H=heads, G=groups, D=d,
                        BM=bm, BN=bn, SPLIT=split, CAUSAL=causal, HAS_TAIL=tail > 0, HAS_BLOCKS=blocks,
                        num_warps=warps, num_stages=1)
                except triton.runtime.errors.OutOfResources:  # the tiles do not fit this card's shared memory
                    if n + 1 == len(configs):
                        raise
                    continue
                with _state:
                    _chosen[variant] = n
                break
    except torch.OutOfMemoryError:
        raise
    except Exception as err:
        with _state:
            _failed[variant] = f"{type(err).__name__}: {err}"
        raise
    return out.view(rows, heads * d)


def _check(q, k, v) -> None:
    if q.dim() != 3 or k.dim() != 3 or k.shape != v.shape or q.shape[2] != k.shape[2] or q.shape[1] % k.shape[1]:
        raise ValueError(f"expected q [rows, H, D] and k, v [rows, G, D] with H a multiple of G; got "
                         f"{tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}")
    if not (q.dtype == k.dtype == v.dtype) or not (q.device == k.device == v.device):
        raise ValueError("q, k and v must share one dtype and one device")


# ------------------------------------------------------------------------------------------ PyTorch paths
def _sdpa(q, k, v, mask, scale: float) -> torch.Tensor:
    """Exact attention of q [n, H, D] over k, v [m, G, D] -> [n, H * D]; mask [n, m], True = seen. The H // G
    query heads of a KV head are folded into the query axis, so K and V are never repeated."""
    n, heads, d = q.shape
    g = k.shape[1]
    r = heads // g
    qf = q.reshape(n, g, r, d).permute(1, 2, 0, 3).reshape(g, 1, r * n, d)
    o = F.scaled_dot_product_attention(qf, k.transpose(0, 1)[:, None], v.transpose(0, 1)[:, None],
                                       attn_mask=None if mask is None else mask.repeat(r, 1), scale=scale)
    return o.view(g, r, n, d).permute(2, 0, 1, 3).reshape(n, heads * d)


def _prefix_ref(q, k, v, window: int, block_ids, run_end, scale: float) -> torch.Tensor:
    rows, dev = q.shape[0], q.device
    out = q.new_empty((rows, q.shape[1] * q.shape[2]))
    step = min(window, REF_ROWS)
    for a in range(0, rows, step):
        b, ka = min(rows, a + step), max(0, a - (window - 1))
        kb = b if block_ids is None else max(b, int(run_end[a:b].max()))
        qi = torch.arange(a, b, device=dev)[:, None]
        kj = torch.arange(ka, kb, device=dev)[None]
        seen = kj <= qi
        if block_ids is not None:
            seen |= (block_ids[ka:kb][None] == block_ids[a:b][:, None]) & (block_ids[a:b][:, None] >= 0)
        out[a:b] = _sdpa(q[a:b], k[ka:kb], v[ka:kb], seen & (kj > qi - window), scale)
    return out


def _suffix_ref(q, kt, vt, ks, vs, lens, window: int, scale: float) -> torch.Tensor:
    dev, tail = q.device, kt.shape[0]
    out = q.new_empty((q.shape[0], q.shape[1] * q.shape[2]))
    step, s = min(window, REF_ROWS), 0
    for n in lens:
        for qa in range(0, n, step):
            qb, ka = min(n, qa + step), max(0, qa - (window - 1))
            ta = min(tail, max(0, tail + qa - (window - 1)))  # tail rows still inside this step's window
            qpos = torch.arange(qa, qb, device=dev)[:, None]
            kpos = torch.cat((torch.arange(ta - tail, 0, device=dev), torch.arange(ka, qb, device=dev)))[None]
            out[s + qa: s + qb] = _sdpa(q[s + qa: s + qb], torch.cat((kt[ta:], ks[s + ka: s + qb])),
                                        torch.cat((vt[ta:], vs[s + ka: s + qb])),
                                        (kpos <= qpos) & (kpos > qpos - window), scale)
        s += n
    return out


def _full_ref(q, kp, vp, k_all, v_all, bounds, scale: float) -> torch.Tensor:
    """One SDPA call per suffix over a copy of (prefix + suffix) keys and values."""
    out = q.new_empty((q.shape[0], q.shape[1] * q.shape[2]))
    s = 0
    for a, b in bounds:
        for qa in range(0, b - a, REF_ROWS):
            qb = min(b - a, qa + REF_ROWS)
            out[s + qa: s + qb] = _sdpa(q[s + qa: s + qb], torch.cat((kp, k_all[a:b])),
                                        torch.cat((vp, v_all[a:b])), None, scale)
        s += b - a
    return out


def _prefix_lse(q: torch.Tensor, kp: torch.Tensor, vp: torch.Tensor, scale: float):
    """Attention of q [S, H, D] over the prefix kp, vp [P, G, D] with torch's memory-efficient kernel, which
    also returns the log-sum-exp of each row's scores: (out [S, H, D], lse [S, H] in float32)."""
    rows, heads, d = q.shape
    g = kp.shape[1]
    r = heads // g
    qf = q.reshape(rows, g, r, d).permute(1, 2, 0, 3).reshape(g, 1, r * rows, d)
    o, lse = torch.ops.aten._scaled_dot_product_efficient_attention(
        qf, kp.transpose(0, 1)[:, None], vp.transpose(0, 1)[:, None], None, True, 0.0, False, scale=scale)[:2]
    if o.shape != qf.shape or lse.dim() != 3 or lse.shape[-1] < r * rows:
        raise RuntimeError(f"unexpected shapes from the efficient kernel: {tuple(o.shape)}, {tuple(lse.shape)}")
    out = o.view(g, r, rows, d).permute(2, 0, 1, 3).reshape(rows, heads, d)
    # The kernel pads the log-sum-exp to a multiple of 32 query rows.
    return out, lse[:, 0, : r * rows].reshape(g, r, rows).permute(2, 0, 1).reshape(rows, heads).float()


def _full_lse(q, kp, vp, k_all, v_all, bounds, scale: float) -> torch.Tensor:
    """Full attention of the suffixes with the softmax split at the prefix. softmax over (prefix + own rows) is
    the two partial attentions weighted by exp of their log-sum-exps, so all rows attend the prefix in one call
    and each suffix attends itself in float32; the prefix is never copied. Each part is rounded to q's dtype
    before the merge, so the result can differ from one softmax by one unit in the last place, not half."""
    rows, heads, d = q.shape
    r = heads // k_all.shape[1]
    out_p, lse_p = _prefix_lse(q, kp, vp, scale)
    out = q.new_empty((rows, heads * d))
    s = 0
    for a, b in bounds:
        n = b - a
        for qa in range(0, n, REF_ROWS):
            qb = min(n, qa + REF_ROWS)
            sl = slice(s + qa, s + qb)
            # scores [rows, G, r, n] in float32: a suffix is short next to the prefix
            sc = torch.einsum("qgrd,kgd->qgrk", q[sl].float().view(qb - qa, -1, r, d), k_all[a:b].float()) * scale
            own = torch.einsum("qgrk,kgd->qgrd", torch.softmax(sc, -1), v_all[a:b].float())
            w = torch.sigmoid(lse_p[sl].view(qb - qa, -1, r) - torch.logsumexp(sc, -1))[..., None]  # prefix share
            out[sl] = (own + w * (out_p[sl].float().view(qb - qa, -1, r, d) - own)).reshape(qb - qa, -1).to(q.dtype)
        s += n
    return out


# ------------------------------------------------------------------------------------------------ the API
def vision_run_end(block_ids: torch.Tensor) -> torch.Tensor:
    """run_end [P] int32 for block_ids [P]: one past the last row that shares row i's block id, or i + 1 for a
    text row (id < 0). It is how far ahead a row can see. Never waits on the GPU; a request can compute it once
    and pass it to every sliding layer."""
    ids = block_ids.reshape(-1).long()
    n = ids.shape[0]
    pos = torch.arange(n, device=ids.device)
    if not n:
        return pos.int()
    order = torch.argsort(ids, stable=True)  # rows of one id side by side, in position order
    sid = ids[order]
    last = torch.ones(n, dtype=torch.bool, device=ids.device)
    last[:-1] = sid[1:] != sid[:-1]
    nearest = torch.flip(torch.cummin(torch.flip(torch.where(last, pos, n), (0,)), 0).values, (0,))
    end = torch.empty_like(pos)
    end[order] = order[nearest] + 1
    return torch.where(ids >= 0, end, pos + 1).int()


def sliding_prefix_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int = 1024,
                        block_ids: torch.Tensor | None = None, scale: float = 1.0,
                        run_end: torch.Tensor | None = None) -> torch.Tensor:
    """Sliding-window attention of the prefix: q [P, H, D] over k, v [P, G, D] -> [P, H * D].

    Row i sees rows (i - window, i]. With block_ids [P] (-1 for text, a run's index for the soft tokens of one
    image or video frame) a soft token also sees the later rows of its own run: the mask is
    ((j <= i) | (block[j] == block[i] >= 0)) & (j > i - window). run_end is vision_run_end(block_ids); pass it
    to skip recomputing it per layer."""
    _check(q, k, v)
    rows = q.shape[0]
    if block_ids is not None:
        if block_ids.shape != (rows,):
            raise ValueError(f"block_ids must be [{rows}], got {tuple(block_ids.shape)}")
        if run_end is None:
            run_end = vision_run_end(block_ids)
    if _kernel_ok(q) and rows:
        try:
            return _launch(q, k, v, None, None, ((0, rows),), window, scale, True, block_ids, run_end)
        except torch.OutOfMemoryError:  # not a kernel failure: the PyTorch path would need more
            raise
        except KernelUnavailable:
            pass
        except Exception as err:  # noqa: BLE001 - a kernel failure must leave the request served
            _warn("the sliding prefix kernel", err)
    return _prefix_ref(q, k, v, window, block_ids, run_end, scale)


def sliding_suffix_attn(q_suf: torch.Tensor, k_tail: torch.Tensor, v_tail: torch.Tensor, k_suf: torch.Tensor,
                        v_suf: torch.Tensor, lens: list[int], window: int = 1024,
                        scale: float = 1.0) -> torch.Tensor:
    """Sliding-window attention of every suffix, in one launch: -> [S, H * D] for S = sum(lens).

    q_suf [S, H, D] and k_suf, v_suf [S, G, D] hold the suffixes end to end, suffix b being lens[b] rows.
    k_tail, v_tail [T, G, D] are the last T rows of the prefix (the whole prefix works too; only its last
    window - 1 rows are read). Row i of a suffix sees its own rows (i - window, i] and the tail rows nearer than
    `window`, whatever its length. Nothing is padded or copied: in an engine that holds k [N, G, D] with the
    prefix first, sliding_suffix_attn(q[P:], k[t:P], v[t:P], k[P:], v[P:], lens) reads k and v in place."""
    _check(q_suf, k_suf, v_suf)
    _check(q_suf, k_tail, v_tail)
    rows = q_suf.shape[0]
    if sum(lens) != rows or k_suf.shape[0] != rows or min(lens, default=0) < 0:
        raise ValueError(f"lens must be non-negative and sum to the {rows} suffix rows of q_suf and k_suf")
    if _kernel_ok(q_suf) and rows:
        try:
            seqs, s = [], 0
            for n in lens:
                seqs.append((s, n))
                s += n
            return _launch(q_suf, k_suf, v_suf, k_tail, v_tail, tuple(seqs), window, scale, True)
        except torch.OutOfMemoryError:  # not a kernel failure: the PyTorch path would need more
            raise
        except KernelUnavailable:
            pass
        except Exception as err:  # noqa: BLE001 - a kernel failure must leave the request served
            _warn("the sliding suffix kernel", err)
    return _suffix_ref(q_suf, k_tail, v_tail, k_suf, v_suf, lens, window, scale)


def full_suffix_attn_lse(q_all: torch.Tensor, kp: torch.Tensor, vp: torch.Tensor, k_all: torch.Tensor,
                         v_all: torch.Tensor, bounds: list[tuple[int, int]], scale: float = 1.0) -> torch.Tensor:
    """Full attention of every suffix: each sees the whole prefix and all of itself -> [S, H * D].

    kp, vp [P, G, D] are the prefix; k_all, v_all [N, G, D] hold every row, suffix b being rows
    bounds[b] = (a, b) (best in ascending order, as the engine lays them out). q_all is [S, H, D], the suffix
    queries in the order of bounds (S = sum of b - a), or [N, H, D] with the same rows as k_all.

    The prefix is never copied per suffix. The kernel runs one softmax per row over the prefix and then the
    row's own suffix, in one launch for all suffixes. Where it cannot run on a GPU, _full_lse splits the softmax
    at the prefix and merges by log-sum-exp (slower than the kernel and one more rounding); elsewhere, and for
    float32, each suffix takes one exact SDPA call."""
    _check(q_all, k_all, v_all)
    _check(q_all, kp, vp)
    rows = sum(b - a for a, b in bounds)
    if any(not 0 <= a <= b <= k_all.shape[0] for a, b in bounds):
        raise ValueError("bounds must be row ranges of k_all")
    if q_all.shape[0] not in (rows, k_all.shape[0]):
        raise ValueError(f"q_all must hold the {rows} suffix rows or the {k_all.shape[0]} rows of k_all")
    if not rows:  # no suffix, or only empty ones: nothing to index bounds for
        return q_all.new_empty((0, q_all.shape[1] * q_all.shape[2]))
    if q_all.shape[0] != rows:
        first, last = bounds[0][0], bounds[-1][1]
        whole = last - first == rows and all(x[1] == y[0] for x, y in zip(bounds, bounds[1:]))
        q_all = q_all[first:last] if whole else torch.cat([q_all[a:b] for a, b in bounds])
    if _kernel_ok(q_all):
        try:
            return _launch(q_all, k_all, v_all, kp, vp, tuple((a, b - a) for a, b in bounds), 0, scale, False)
        except torch.OutOfMemoryError:  # not a kernel failure: the PyTorch path would need more
            raise
        except KernelUnavailable:
            pass
        except Exception as err:  # noqa: BLE001 - a kernel failure must leave the request served
            _warn("the full attention kernel", err)
    if q_all.is_cuda and q_all.dtype in (torch.bfloat16, torch.float16) and kp.shape[0]:
        try:
            return _full_lse(q_all, kp, vp, k_all, v_all, bounds, scale)
        except Exception as err:  # noqa: BLE001
            _warn("the efficient attention kernel with log-sum-exp", err)
    return _full_ref(q_all, kp, vp, k_all, v_all, bounds, scale)
