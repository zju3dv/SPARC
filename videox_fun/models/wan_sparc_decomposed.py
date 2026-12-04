"""Exact inference kernel of the SPARC mask: FlashAttention over its dense sub-patterns plus a gather kernel for the
correspondences.

When local_radius covers whole frames (or is disabled), every rule of the mask except the correspondences attends a
contiguous key range of the raster-order sequence:

* history frame i -> the tokens of frame i;
* the visible target queries of frame f -> the target frames [f - local_frames, f + local_frames];
* invisible target queries -> every token.

The queries are packed by group as [history | invisible | visible by frame], and one FlashAttention varlen call scores
every group against its key range of the unpacked K / V. With seqused_k, segment b reads keys
[cu_seqlens_k[b], cu_seqlens_k[b] + seqused_k[b]), so the overlapping windows need no copy. A Triton kernel then folds the
(<= K) corresponding history keys of every visible query, with history_bias, into the FlashAttention result through its
log-sum-exp. The work is the number of (query, key) pairs of the mask, while flex-attention computes whole 128 x 128 blocks
and evaluates mask_mod element by element in the partial ones.

FlashAttention-3 (Hopper, top-level flash_attn_interface) is used when importable, else FlashAttention-2;
SPARC_FLASH_VERSION=2 forces FlashAttention-2.

There is no backward: training keeps the flex-attention path.
"""

import os
from dataclasses import dataclass, field

import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634

try:
    import flash_attn_interface as _flash_attn_3
except ImportError:
    _flash_attn_3 = None


def flash_version() -> int:
    return 3 if _flash_attn_3 is not None and os.environ.get("SPARC_FLASH_VERSION", "3") != "2" else 2


def _flash_varlen(q, k, v, cu_q, k_starts, k_lens, max_q, max_k, scale):
    """Segment b: queries [cu_q[b], cu_q[b + 1]) x keys [k_starts[b], k_starts[b] + k_lens[b]) -> (out, lse [N, total_q])."""
    if flash_version() == 3:
        out, lse = _flash_attn_3._flash_attn_forward(
            q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=k_starts, seqused_k=k_lens, max_seqlen_q=max_q,
            max_seqlen_k=max_k, softmax_scale=scale,
        )[:2]
    else:
        from flash_attn import flash_attn_interface

        out, lse = flash_attn_interface._flash_attn_varlen_forward(
            q, k, v, cu_q, k_starts, max_q, max_k, dropout_p=0.0, softmax_scale=scale, causal=False, seqused_k=k_lens,
        )[:2]
    if lse.shape != (q.shape[1], q.shape[0]):
        raise RuntimeError(f"Unexpected FlashAttention lse shape {tuple(lse.shape)} for queries {tuple(q.shape)}.")
    return out, lse


def supports_decomposed(config, h: int, w: int) -> bool:
    """True when every target-local window is either disabled or whole frames."""
    return config.local_radius < 0 or config.local_radius >= max(h, w) - 1


@dataclass
class SPARCDecomposedPlan:
    """Query packing, FlashAttention segments and correspondence lists of one latent_correspondence."""

    num_tokens: int
    order: torch.Tensor          # [num_tokens] original token of every packed query
    inverse: torch.Tensor        # [num_tokens] packed position of every original token
    q_lens: list
    k_starts: list
    k_lens: list
    visible_start: int           # packed position of the first visible query
    corr_index: torch.Tensor     # [N_visible, KC] int32 history tokens, valid entries first
    corr_count: torch.Tensor     # [N_visible] int32
    history_bias: float
    has_base: bool               # visible queries also have a FlashAttention part (target-local window)
    _segments: dict = field(default_factory=dict)

    def segments(self, batch: int, seq_len: int, device):
        key = (batch, seq_len)
        if key not in self._segments:
            q_lens = torch.tensor(self.q_lens * batch, dtype=torch.int32)
            k_starts = torch.tensor(
                [start + b * seq_len for b in range(batch) for start in self.k_starts] + [batch * seq_len],
                dtype=torch.int32,
            )
            cu_q = torch.cat([q_lens.new_zeros(1), q_lens.cumsum(0, dtype=torch.int32)])
            k_lens = torch.tensor(self.k_lens * batch, dtype=torch.int32)
            self._segments[key] = (
                cu_q.to(device), k_starts.to(device), k_lens.to(device), max(self.q_lens), max(max(self.k_lens), 1)
            )
        return self._segments[key]


@torch.no_grad()
def build_decomposed_plan(latent_correspondence, num_history: int, seq_len: int, device, config):
    """-> (plan, stats) for a sequence of seq_len >= num_tokens tokens (padding tokens get a zero output)."""
    corr = latent_correspondence.to(device=device, dtype=torch.long)
    num_target, h, w = corr.shape[:3]
    hw = h * w
    num_history_tokens, num_target_tokens = num_history * hw, num_target * hw
    num_tokens = num_history_tokens + num_target_tokens
    if seq_len < num_tokens:
        raise ValueError(f"seq_len {seq_len} < {num_tokens} history + target tokens.")
    frame, x, y = corr.unbind(-1)
    valid = frame >= 0
    bad = valid & ((frame >= num_history) | (x < 0) | (x >= w) | (y < 0) | (y >= h))
    if bad.any():
        raise ValueError(f"{int(bad.sum())} correspondences fall outside {num_history} history frames x {(h, w)} tokens.")

    # Unique history tokens of every target token, valid entries first (the boolean table of the flex path, as lists).
    r = config.history_radius
    keys = torch.cat([
        torch.where(valid, frame * hw + (y + dy).clamp(0, h - 1) * w + (x + dx).clamp(0, w - 1), -1)
        for dy in range(-r, r + 1) for dx in range(-r, r + 1)
    ], dim=-1).view(num_target_tokens, -1)
    keys = keys.sort(dim=-1, descending=True).values
    duplicate = torch.zeros_like(keys, dtype=torch.bool)
    duplicate[:, 1:] = keys[:, 1:] == keys[:, :-1]
    keys = keys.masked_fill(duplicate, -1).sort(dim=-1, descending=True).values
    count = (keys >= 0).sum(dim=-1)
    visible = count > 0

    # Packed order: history (raster) | invisible target (raster) | visible target (raster = frame by frame).
    target_order = torch.argsort(visible.to(torch.int32), stable=True) + num_history_tokens
    order = torch.cat([torch.arange(num_history_tokens, device=device), target_order])
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(num_tokens, device=device)

    visible_per_frame = visible.view(num_target, hw).sum(dim=1).tolist()
    num_visible = sum(visible_per_frame)
    num_invisible = num_target_tokens - num_visible
    q_lens, k_starts, k_lens = [], [], []

    def segment(q_len, k_start, k_len):
        q_lens.append(q_len)
        k_starts.append(k_start)
        k_lens.append(k_len)

    for i in range(num_history):
        segment(hw, i * hw, hw)
    if num_invisible:
        segment(num_invisible, 0, num_tokens)
    has_base = config.local_radius >= 0
    t = config.local_frames
    if has_base:
        for f, n in enumerate(visible_per_frame):
            if n:
                first, last = max(0, f - t), min(num_target - 1, f + t)
                segment(n, num_history_tokens + first * hw, (last - first + 1) * hw)
    elif num_visible:
        # Zero keys: FlashAttention leaves these rows to the correspondence kernel.
        segment(num_visible, 0, 0)

    kc = max(int(count.max()), 1)
    corr_index = keys[visible][:, :kc].to(torch.int32).contiguous()
    corr_count = count[visible].to(torch.int32).contiguous()
    plan = SPARCDecomposedPlan(
        num_tokens=num_tokens, order=order, inverse=inverse, q_lens=q_lens, k_starts=k_starts, k_lens=k_lens,
        visible_start=num_history_tokens + num_invisible, corr_index=corr_index, corr_count=corr_count,
        history_bias=float(config.history_bias), has_base=has_base,
    )

    history_keys = corr_count.float()
    local_pairs = float(sum(q * k for q, k in zip(q_lens, k_lens))) - num_history * hw * hw - num_invisible * num_tokens
    pairs = num_history * hw * hw + num_invisible * num_tokens + local_pairs + float(history_keys.sum())
    density = pairs / float(num_tokens) ** 2
    stats = {
        "seq_len": seq_len,
        "history_frames": num_history,
        "target_frames": num_target,
        "tokens_per_frame": hw,
        "mask_config": config,
        "kernel": "decomposed",
        "visible_target_ratio": num_visible / num_target_tokens,
        "history_keys_per_visible_query": float(history_keys.mean()) if num_visible else 0.0,
        "keys_per_visible_query": (local_pairs + float(history_keys.sum())) / num_visible if num_visible else 0.0,
        "attention_density": density,
        # The decomposed kernel only computes the mask's (query, key) pairs: report their sparsity in the block fields.
        "block_sparsity": 100.0 * (1.0 - density),
        "partial_block_ratio": 0.0,
        "full_block_ratio": density,
        "num_segments": len(q_lens),
        "max_history_keys": kc,
    }
    return plan, stats


@triton.jit
def _gather_rows_kernel(X, IDX, OUT, row_elems, rows_in, rows_out, BLOCK: tl.constexpr):
    row, chunk = tl.program_id(0), tl.program_id(1)
    source = (row // rows_out) * rows_in + tl.load(IDX + row % rows_out)
    offsets = chunk * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < row_elems
    values = tl.load(X + source.to(tl.int64) * row_elems + offsets, mask=mask)
    tl.store(OUT + row.to(tl.int64) * row_elems + offsets, values, mask=mask)


def gather_tokens(x, index, block: int = 512):
    """x[:, index] for a contiguous [B, S, ...] x (torch's index_select runs at ~1 / 6 of the copy bandwidth here)."""
    x = x.contiguous()
    b, s = x.shape[:2]
    out = x.new_empty(b, index.numel(), *x.shape[2:])
    row_elems = x[0, 0].numel()
    _gather_rows_kernel[(b * index.numel(), triton.cdiv(row_elems, block))](
        x, index, out, row_elems, s, index.numel(), BLOCK=block,
    )
    return out


@triton.jit
def _correspondence_kernel(
    Q, K, V, O, LSE, IDX, CNT,
    n_visible, row0, rows_per_batch, keys_per_batch, lse_stride_h, lse_stride_t,
    stride_qt, stride_qh, stride_kt, stride_kh, stride_idx,
    scale_log2, bias_log2,
    HAS_BASE: tl.constexpr, BLOCK_Q: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    """Folds the correspondence keys of BLOCK_Q visible queries x 1 head into O (online softmax in base 2)."""
    pid_q, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rows = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    in_range = rows < n_visible
    packed = batch * rows_per_batch + row0 + rows
    dims = tl.arange(0, HEAD_DIM)
    q_ptrs = Q + packed[:, None] * stride_qt + head * stride_qh + dims[None, :]
    o_ptrs = O + packed[:, None] * stride_qt + head * stride_qh + dims[None, :]
    q = tl.load(q_ptrs, mask=in_range[:, None], other=0.0).to(tl.float32)
    if HAS_BASE:
        # The FlashAttention result acts as one key with logit lse and value o.
        m_i = tl.load(LSE + head * lse_stride_h + packed * lse_stride_t, mask=in_range, other=0.0) * 1.4426950408889634
        acc = tl.load(o_ptrs, mask=in_range[:, None], other=0.0).to(tl.float32)
        l_i = tl.full([BLOCK_Q], 1.0, tl.float32)
    else:
        m_i = tl.full([BLOCK_Q], float("-inf"), tl.float32)
        acc = tl.zeros([BLOCK_Q, HEAD_DIM], tl.float32)
        l_i = tl.zeros([BLOCK_Q], tl.float32)
    count = tl.load(CNT + rows, mask=in_range, other=0)
    for j in range(0, tl.max(count, axis=0)):
        valid = j < count
        key = batch * keys_per_batch + tl.load(IDX + rows * stride_idx + j, mask=valid, other=0)
        kv_offsets = key[:, None] * stride_kt + head * stride_kh + dims[None, :]
        k = tl.load(K + kv_offsets, mask=valid[:, None], other=0.0).to(tl.float32)
        s = tl.where(valid, tl.sum(q * k, axis=1) * scale_log2 + bias_log2, float("-inf"))
        m_new = tl.maximum(m_i, s)
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe)
        v = tl.load(V + kv_offsets, mask=valid[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha[:, None] + p[:, None] * v
        l_i = l_i * alpha + p
        m_i = m_new
    out = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]
    tl.store(o_ptrs, out.to(O.dtype.element_ty), mask=in_range[:, None])


def decomposed_attention(q, k, v, plan: SPARCDecomposedPlan, block_q: int = 32):
    """q, k, v: [B, S, N, D] fp16 / bf16 over the (padded) sequence of the plan -> [B, S, N, D]."""
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
        raise RuntimeError("The decomposed SPARC kernel is inference only; training uses flex-attention.")
    b, s, n, d = q.shape
    num_tokens = plan.num_tokens
    packed_q = gather_tokens(q, plan.order).view(b * num_tokens, n, d)
    k_flat, v_flat = k.reshape(b * s, n, d), v.reshape(b * s, n, d)
    cu_q, k_starts, k_lens, max_q, max_k = plan.segments(b, s, q.device)
    out, lse = _flash_varlen(packed_q, k_flat, v_flat, cu_q, k_starts, k_lens, max_q, max_k, d ** -0.5)
    num_visible = plan.corr_index.shape[0]
    if num_visible:
        grid = (triton.cdiv(num_visible, block_q), n, b)
        _correspondence_kernel[grid](
            packed_q, k_flat, v_flat, out, lse, plan.corr_index, plan.corr_count,
            num_visible, plan.visible_start, num_tokens, s, lse.stride(0), lse.stride(1),
            out.stride(0), out.stride(1), k_flat.stride(0), k_flat.stride(1), plan.corr_index.stride(0),
            d ** -0.5 * _LOG2E, plan.history_bias * _LOG2E,
            HAS_BASE=plan.has_base, BLOCK_Q=block_q, HEAD_DIM=d, num_warps=4,
        )
    out = gather_tokens(out.view(b, num_tokens, n, d), plan.inverse)
    if s > num_tokens:
        out = torch.cat([out, out.new_zeros(b, s - num_tokens, n, d)], dim=1)
    return out
