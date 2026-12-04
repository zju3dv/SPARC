"""SPARC self-attention for WanTransformer3DModel: per-frame RoPE indices + a correspondence-guided sparse mask.

The DiT sequence is `[history frames, target frames]` flattened as (frame, height, width):

* a history query attends only to the tokens of its own frame (intra-frame attention);
* a visible target query (its latent_correspondence has at least one valid entry) attends only to the
  history tokens it corresponds to;
* an invisible target query attends to every token of the sequence (full attention).

SPARCMaskConfig widens the visible rule; the defaults are the confirmed setting history_radius 0, local_radius 999,
local_frames 2, history_bias 4 (local_radius -1 and history_bias 0 give the pattern above):

* history_radius r: each correspondence also covers the (2r + 1) x (2r + 1) history tokens around it;
* local_radius r >= 0 / local_frames t: a visible query additionally attends to the target tokens within
  (2r + 1) x (2r + 1) of its own position in the target frames within +-t of its own (itself included);
  r >= max(H, W) covers whole frames and t >= N_target every target frame.

The target -> history relation is a dense boolean table [N_target_tokens, N_history_tokens] that the flex-attention
mask_mod indexes directly, so every (query, key) pair costs one lookup instead of a scan over the K candidates.

Flex-attention skips or fully computes whole 128 x 128 (query, key) blocks and only evaluates mask_mod inside the
partial ones. In raster order every query block mixes visible and invisible target tokens, so almost every block is
partial. With reorder_tokens the attention runs on the sequence [history | invisible target | visible target]
(each part in raster order, padding last) and the output is permuted back, which turns the invisible rows into full
blocks and the visible rows into mostly empty ones without changing the mask. Windows smaller than a block (e.g. a
9 x 9 window in every target frame) stay mostly partial whatever the order.

Without gradients (inference, validation) and when the target-local window is whole frames or disabled, the same mask
runs on the exact decomposed kernel of wan_sparc_decomposed instead (FlashAttention varlen over the dense sub-patterns +
a gather kernel for the correspondences), which only computes the mask's (query, key) pairs;
SPARCMaskConfig(inference_kernel="flex") keeps flex-attention there too.

Under Ulysses sequence parallelism the all-to-all before attention trades the sequence split for a head split, so every
rank scores the whole sequence with num_heads / sp_size heads and can use the same head-agnostic block mask.

SPARCMaskConfig(full_attention=True) replaces the mask by flash attention over the whole sequence (the default Wan
self-attention) while keeping frame_rope_indices, as the dense baseline of the sparse mask.
With full_attention_bias b the dense attention keeps every (query, key) pair but adds the logit bias b to the
correspondences of the visible target queries (flex-attention over the full sequence, score_mod only): the soft
counterpart of the mask, where the correspondence is a preference instead of a restriction.
"""

import math
import types
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.amp as amp

from .attention_utils import attention as wan_attention
from .wan_transformer3d import WanRMSNorm
from .wan_sparc_decomposed import (SPARCDecomposedPlan, build_decomposed_plan,
                                   decomposed_attention, supports_decomposed)

_FLEX_CACHE = {}


def compiled_flex_attention():
    # The eager flex_attention materialises the full score matrix, which does not fit for ~42k tokens.
    if "flex_attention" not in _FLEX_CACHE:
        from torch.nn.attention.flex_attention import flex_attention

        _FLEX_CACHE["flex_attention"] = torch.compile(flex_attention, dynamic=False)
    return _FLEX_CACHE["flex_attention"]


@amp.autocast('cuda', enabled=False)
@torch.compiler.disable()
def rope_apply_frame_indices(x, grid_sizes, freqs, frame_rope_indices, sp_size=1, sp_rank=0):
    """Wan 3D RoPE whose temporal position of latent frame i is frame_rope_indices[i] instead of i.

    Args:
        x: [B, S, N, D]; under Ulysses the sp_rank-th chunk of the padded global sequence.
        grid_sizes: [B, 3] global (F, H, W) token grid.
        freqs: [M, D / 2] complex RoPE table of the transformer.
        frame_rope_indices: [F] long.
    """
    dtype = x.dtype
    s, n, c = x.size(1), x.size(2), x.size(3) // 2
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    frame_rope_indices = frame_rope_indices.to(device=freqs[0].device, dtype=torch.long)

    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        if frame_rope_indices.numel() != f:
            raise ValueError(f"frame_rope_indices has {frame_rope_indices.numel()} entries for {f} latent frames.")
        seq_len = f * h * w
        freqs_i = torch.cat([
            freqs[0][frame_rope_indices].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ], dim=-1).reshape(seq_len, 1, -1)
        total = s * sp_size
        if total < seq_len:
            raise ValueError(f"{total} tokens cannot hold the {seq_len} tokens of grid {(f, h, w)}.")
        # Padding tokens get the identity rotation.
        freqs_i = torch.cat([freqs_i, freqs_i.new_ones(total - seq_len, 1, freqs_i.size(-1))])
        freqs_i = freqs_i[sp_rank * s:(sp_rank + 1) * s]

        x_i = torch.view_as_complex(x[i].to(torch.float32).reshape(s, n, -1, 2))
        output.append(torch.view_as_real(x_i * freqs_i).flatten(2))
    return torch.stack(output).to(dtype)


@torch.no_grad()
def rope_tables(grid_size, freqs, frame_rope_indices, s, sp_size=1, sp_rank=0):
    """(cos, sin) [s, 1, D / 2] fp32 of rope_apply_frame_indices for one (F, H, W) grid and the sp_rank-th chunk."""
    f, h, w = grid_size
    if s * sp_size < f * h * w:
        raise ValueError(f"{s * sp_size} tokens cannot hold the {f * h * w} tokens of grid {(f, h, w)}.")
    c = freqs.size(1)
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    frame_rope_indices = frame_rope_indices.to(device=freqs[0].device, dtype=torch.long)
    table = torch.cat([
        freqs[0][frame_rope_indices].view(f, 1, 1, -1).expand(f, h, w, -1),
        freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
    ], dim=-1).reshape(f * h * w, -1)
    table = torch.cat([table, table.new_ones(s * sp_size - f * h * w, table.size(-1))])[sp_rank * s:(sp_rank + 1) * s]
    return table.real.float().unsqueeze(1).contiguous(), table.imag.float().unsqueeze(1).contiguous()


def apply_rope(x, cos, sin):
    """rope_apply_frame_indices with precomputed tables: x [B, S, N, D] as (real, imag) pairs, cos / sin [S, 1, D / 2]."""
    dtype = x.dtype
    x = x.float().unflatten(-1, (-1, 2))
    x0, x1 = x[..., 0], x[..., 1]
    return torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1).flatten(3).to(dtype)


def _rms_norm_rope(x, weight, eps: float, cos, sin, num_heads: int):
    """WanRMSNorm (over all heads) followed by apply_rope; x [B, S, N * D]."""
    y = (x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)).type_as(x) * weight
    return apply_rope(y.unflatten(-1, (num_heads, -1)), cos, sin)


def compiled_rms_norm_rope():
    if "rms_norm_rope" not in _FLEX_CACHE:
        _FLEX_CACHE["rms_norm_rope"] = torch.compile(_rms_norm_rope, dynamic=False)
    return _FLEX_CACHE["rms_norm_rope"]


@dataclass(frozen=True)
class SPARCMaskConfig:
    history_radius: int = 0 # * 如果设置为 r=1，每个 correspondence 不再对应单个历史 token，而是对应其周围的 3 x 3 邻域。-> Must 0
    # ! 一个 Visible Token 可以同时访问: |fi-fj| <= t, |xi-xj| <= r, |yi-yj| <= r
    local_radius: int = 999 # * -1: 禁用 Target Local Attention; 999: 整帧
    local_frames: int = 2
    reorder_tokens: bool = True
    # * logit bias added to the (corresponding) history keys of visible queries; e^bias multiplies their softmax weight
    history_bias: float = 4.0
    # * default Wan self-attention: every token attends to every token (history included), still with frame_rope_indices;
    # * the correspondences and every rule above are ignored
    full_attention: bool = False
    # * full attention + a logit bias on the correspondences of the visible target queries (nothing is masked out);
    # * only with full_attention, and it runs on flex-attention instead of flash attention
    full_attention_bias: float = 0.0
    # * kernel of the mask without gradients: "decomposed" (exact, used when the target window is whole frames or
    # * disabled, else flex) or "flex"; training always uses flex
    inference_kernel: str = "decomposed"

    def __post_init__(self):
        if self.history_radius < 0 or self.local_frames < 0:
            raise ValueError(f"history_radius and local_frames must be >= 0, got {self}.")
        if self.inference_kernel not in ("decomposed", "flex"):
            raise ValueError(f"inference_kernel must be 'decomposed' or 'flex', got {self.inference_kernel!r}.")
        if self.history_bias and not self.reorder_tokens and not self.full_attention:
            raise ValueError("history_bias locates the visible queries by position and needs reorder_tokens.")
        if self.full_attention_bias and not self.full_attention:
            raise ValueError("full_attention_bias is the dense counterpart of history_bias and needs full_attention.")
        if self.full_attention_bias < 0:
            raise ValueError(f"full_attention_bias must be > 0, got {self.full_attention_bias}.")

    def describe(self) -> str:
        if self.full_attention:
            return f"full_wan_bias{self.full_attention_bias:g}" if self.full_attention_bias else "full_wan"
        target = "none" if self.local_radius < 0 else f"r{self.local_radius}_t{self.local_frames}"
        bias = f"_bias{self.history_bias:g}" if self.history_bias else ""
        return f"history_r{self.history_radius}_target_{target}{bias}"


class _PermuteTokens(torch.autograd.Function):
    """x[:, order] whose backward gathers with the inverse permutation instead of scatter-adding."""

    @staticmethod
    def forward(ctx, x, order, inverse):
        ctx.save_for_backward(inverse)
        return x[:, order]

    @staticmethod
    def backward(ctx, grad):
        (inverse,) = ctx.saved_tensors
        return grad[:, inverse], None, None


class SPARCMaskBuilder:
    """Block-mask factory for one token layout.

    The lookup tables and the mask_mod closure are created once and refilled in place for every new correspondence,
    so the compiled create_block_mask / flex_attention always see the same function and buffers and never recompile
    when the correspondence changes from sample to sample (training).
    """

    def __init__(
        self, num_history: int, num_target: int, h: int, w: int, seq_len: int, device,
        config: SPARCMaskConfig = SPARCMaskConfig(),
    ):
        self.num_history, self.num_target, self.h, self.w = num_history, num_target, h, w
        self.seq_len, self.device, self.config = seq_len, device, config
        hw = h * w
        num_history_tokens = num_history * hw
        num_target_tokens = num_target * hw
        num_tokens = self.num_tokens = num_history_tokens + num_target_tokens
        if seq_len < num_tokens:
            raise ValueError(f"seq_len {seq_len} < {num_tokens} history + target tokens.")
        self.table = torch.zeros(num_target_tokens, num_history_tokens, dtype=torch.bool, device=device)
        self.visible = torch.zeros(num_target_tokens, dtype=torch.bool, device=device)
        # Dense attention with a correspondence bias scores a copy of the history keys appended to the sequence.
        self.duplicate_history = num_history_tokens if (config.full_attention and config.full_attention_bias) else 0
        self.kv_len = seq_len + self.duplicate_history
        # order[i] = original index of the token at attention position i; inverse is its inverse permutation.
        self.order = torch.arange(seq_len, device=device)
        self.inverse = torch.arange(seq_len, device=device)
        table, visible, order = self.table, self.visible, self.order
        local_radius, local_frames = config.local_radius, config.local_frames

        # torch 2.5 inductor fails to lower torch.where over boolean branches inside a mask_mod, so the cases are
        # combined with plain boolean algebra. The rules below take original token indices.
        def sparc_mask(batch_index, head_index, q_index, kv_index):
            '''
            * History: -> History, Intra-Frame Attention
            * Target Visible → Corresponding History：Geometry Attention
            * Target Invisible → All History：Full Attention
            '''
            q_is_history = q_index < num_history_tokens
            q_target = (q_index - num_history_tokens).clamp(0, num_target_tokens - 1)
            kv_history = kv_index.clamp(0, num_history_tokens - 1)
            q_is_visible = ~q_is_history & (q_index < num_tokens) & visible[q_target]
            history_rule = q_is_history & (q_index // hw == kv_index // hw)
            visible_rule = q_is_visible & (kv_index < num_history_tokens) & table[q_target, kv_history]
            full_rule = ~q_is_history & ~q_is_visible & (kv_index < num_tokens)
            return history_rule | visible_rule | full_rule

        def sparc_local_mask(batch_index, head_index, q_index, kv_index):
            kv_target = (kv_index - num_history_tokens).clamp(0, num_target_tokens - 1)
            q_target = (q_index - num_history_tokens).clamp(0, num_target_tokens - 1)
            q_is_visible = (q_index >= num_history_tokens) & (q_index < num_tokens) & visible[q_target]
            df = q_target // hw - kv_target // hw
            dy = (q_target % hw) // w - (kv_target % hw) // w
            dx = q_target % w - kv_target % w
            local_rule = (
                q_is_visible & (kv_index >= num_history_tokens) & (kv_index < num_tokens)
                & (df <= local_frames) & (df >= -local_frames)
                & (dy <= local_radius) & (dy >= -local_radius)
                & (dx <= local_radius) & (dx >= -local_radius)
            )
            return sparc_mask(batch_index, head_index, q_index, kv_index) | local_rule

        def dense_mask(batch_index, head_index, q_index, kv_index):
            """Dense attention over the sequence; only the padding keys are masked out."""
            return kv_index < num_tokens

        def dense_bias_mask(batch_index, head_index, q_index, kv_index):
            """Dense attention, plus the duplicated history keys [seq_len, seq_len + N_history) of the correspondences
            of the visible target queries, which carry the bias (score_mod)."""
            history_copy = (kv_index - seq_len).clamp(0, num_history_tokens - 1)
            q_target = (q_index - num_history_tokens).clamp(0, num_target_tokens - 1)
            q_is_target = (q_index >= num_history_tokens) & (q_index < num_tokens)
            return (kv_index < num_tokens) | (
                (kv_index >= seq_len) & q_is_target & table[q_target, history_copy]
            )

        rule = (dense_bias_mask if self.duplicate_history else dense_mask) if config.full_attention else \
            sparc_local_mask if local_radius >= 0 else sparc_mask
        # Dense attention gains nothing from grouping the visible queries, and its bias reads the correspondence table
        # at the original token indices.
        self.reorder = config.reorder_tokens and not config.full_attention
        if self.reorder:
            def reordered_mask(batch_index, head_index, q_index, kv_index):
                q_index = order[q_index.clamp(0, seq_len - 1)]
                kv_index = order[kv_index.clamp(0, seq_len - 1)]
                return rule(batch_index, head_index, q_index, kv_index)

            self.mask_mod = reordered_mask
        else:
            self.mask_mod = rule

        # After reordering the visible queries occupy attention positions [visible_bounds[0], visible_bounds[1]), and the
        # only history keys they can see are their correspondences, so the bias needs no table lookup.
        self.visible_bounds = torch.zeros(2, dtype=torch.long, device=device)
        self.score_mod = None
        if self.duplicate_history:
            # A correspondence is scored twice, as a plain key and as a copy: e^s + e^(s + bonus) = e^(s + bias).
            bonus = math.log(math.expm1(float(config.full_attention_bias)))

            def duplicate_bonus_mod(score, batch_index, head_index, q_index, kv_index):
                return score + (kv_index >= seq_len).to(score.dtype) * bonus

            self.score_mod = duplicate_bonus_mod
        elif config.history_bias and not config.full_attention:
            bias, bounds = float(config.history_bias), self.visible_bounds

            def history_bias_mod(score, batch_index, head_index, q_index, kv_index):
                boost = (q_index >= bounds[0]) & (q_index < bounds[1]) & (kv_index < num_history_tokens)
                return score + boost.to(score.dtype) * bias

            self.score_mod = history_bias_mod

    @torch.no_grad()
    def __call__(self, latent_correspondence):
        from torch.nn.attention.flex_attention import create_block_mask

        h, w, hw = self.h, self.w, self.h * self.w
        corr = latent_correspondence.to(device=self.device, dtype=torch.long)
        frame, x, y = corr.unbind(-1)
        valid = frame >= 0
        bad = valid & ((frame >= self.num_history) | (x < 0) | (x >= w) | (y < 0) | (y >= h))
        if bad.any():
            raise ValueError(
                f"{int(bad.sum())} correspondences fall outside {self.num_history} history frames x {(h, w)} tokens."
            )
        query = torch.arange(self.num_target * hw, device=self.device).view(self.num_target, h, w, 1).expand_as(frame)
        query, frame, x, y = query[valid], frame[valid], x[valid], y[valid]
        self.table.zero_()
        r = self.config.history_radius
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                yy, xx = (y + dy).clamp(0, h - 1), (x + dx).clamp(0, w - 1)
                self.table[query, frame * hw + yy * w + xx] = True
        torch.any(self.table, dim=1, out=self.visible)
        if self.reorder:
            num_history_tokens = self.num_history * hw
            target = slice(num_history_tokens, num_history_tokens + self.visible.numel())
            self.order[target] = torch.argsort(self.visible.to(torch.int32), stable=True) + num_history_tokens
            self.inverse[self.order] = torch.arange(self.seq_len, device=self.device)
            self.visible_bounds[1] = target.stop
            self.visible_bounds[0] = target.stop - self.visible.sum()

        block_mask = create_block_mask(
            self.mask_mod, B=None, H=None, Q_LEN=self.seq_len, KV_LEN=self.kv_len, device=self.device, _compile=True
        )
        visible = self.visible
        history_keys = self.table[visible].sum(dim=1).float()
        num_blocks = block_mask.kv_num_blocks.shape[-1] * -(-self.kv_len // block_mask.BLOCK_SIZE[1])
        full_blocks = 0 if block_mask.full_kv_num_blocks is None else int(block_mask.full_kv_num_blocks.sum())
        stats = {
            "seq_len": self.seq_len,
            "history_frames": self.num_history,
            "target_frames": self.num_target,
            "tokens_per_frame": hw,
            "mask_config": self.config,
            "visible_target_ratio": float(visible.float().mean()),
            "history_keys_per_visible_query": float(history_keys.mean()) if visible.any() else 0.0,
            # Dense attention reads every token; there the correspondences only carry the logit bias.
            "keys_per_visible_query": float(self.num_tokens) if self.config.full_attention else
                                      float((history_keys + self._local_keys()[visible]).mean()) if visible.any() else 0.0,
            "block_sparsity": float(block_mask.sparsity()),
            "partial_block_ratio": int(block_mask.kv_num_blocks.sum()) / num_blocks,
            "full_block_ratio": full_blocks / num_blocks,
        }
        return block_mask, stats

    def duplicated_history(self) -> int:
        """Number of leading tokens whose keys / values are appended to the sequence (0 without the dense bias)."""
        return self.duplicate_history

    def token_order(self):
        """(order, inverse) for the attention inputs / output, or None when the tokens keep their raster order."""
        return (self.order, self.inverse) if self.reorder else None

    def _local_keys(self):
        """[N_target_tokens] number of target keys inside each query's local window."""
        r, t = self.config.local_radius, self.config.local_frames
        if r < 0:
            return torch.zeros(self.num_target * self.h * self.w, device=self.device)

        def span(n, radius):
            i = torch.arange(n, device=self.device)
            return ((i + radius).clamp(max=n - 1) - (i - radius).clamp(min=0) + 1).float()

        f, yy, xx = span(self.num_target, t), span(self.h, r), span(self.w, r)
        return (f.view(-1, 1, 1) * yy.view(1, -1, 1) * xx.view(1, 1, -1)).flatten()


_MASK_BUILDERS = {}


def build_sparc_block_mask(
    latent_correspondence, num_history: int, seq_len: int, device, config: SPARCMaskConfig = SPARCMaskConfig()
):
    """Flex-attention BlockMask of the SPARC pattern over a (possibly padded) sequence of seq_len tokens.

    The returned mask reads the builder's shared tables, so it is only valid until the next call with the same layout.

    Args:
        latent_correspondence: [N_target, H, W, K, 3] int (history frame, history token x, history token y) on the
            DiT token grid, -1 where a candidate slot is empty.
        num_history: number of leading history latent frames.
    Returns:
        (block_mask, stats, token_order, score_mod, duplicate_history): the mask is over attention positions,
        token_order = (order, inverse) maps them to the original tokens (None without reorder_tokens), score_mod adds
        history_bias (None without it) and duplicate_history > 0 asks for the history keys / values to be appended to
        the sequence (the dense correspondence bias).
    """
    if latent_correspondence.ndim != 5 or latent_correspondence.shape[-1] != 3:
        raise ValueError(
            f"latent_correspondence must be [N_target, H, W, K, 3], got {tuple(latent_correspondence.shape)}."
        )
    num_target, h, w = latent_correspondence.shape[:3]
    key = (num_history, num_target, h, w, seq_len, str(device), config)
    if key not in _MASK_BUILDERS:
        _MASK_BUILDERS[key] = SPARCMaskBuilder(num_history, num_target, h, w, seq_len, device, config)
    builder = _MASK_BUILDERS[key]
    block_mask, stats = builder(latent_correspondence)
    return block_mask, stats, builder.token_order(), builder.score_mod, builder.duplicated_history()


@dataclass
class SPARCAttentionState:
    """Per-call inputs shared by every patched self-attention layer; set by WanSPARCPipeline."""

    enabled: bool = False
    num_history: int = 0
    latent_correspondence: Optional[torch.Tensor] = None
    frame_rope_indices: Optional[torch.Tensor] = None
    mask_config: SPARCMaskConfig = field(default_factory=SPARCMaskConfig)
    stats: dict = field(default_factory=dict)
    _block_masks: dict = field(default_factory=dict)
    _rope_tables: dict = field(default_factory=dict)

    def set_inputs(self, latent_correspondence, frame_rope_indices, num_history: int):
        self.latent_correspondence = latent_correspondence
        self.frame_rope_indices = frame_rope_indices
        self.num_history = num_history
        self._block_masks = {}
        self._rope_tables = {}
        self.stats = {}
        self.enabled = True

    def clear(self):
        self.enabled = False
        self.latent_correspondence = None
        self.frame_rope_indices = None
        self._block_masks = {}
        self._rope_tables = {}

    @torch.compiler.disable()
    def rope(self, grid_sizes, freqs, s: int, sp_size: int = 1, sp_rank: int = 0):
        """Cached rope_tables of the current frame_rope_indices, or None when the batch mixes token grids."""
        grids = [tuple(g) for g in grid_sizes.tolist()]
        if any(g != grids[0] for g in grids):
            return None
        key = (grids[0], s, sp_size, sp_rank, str(freqs.device))
        if key not in self._rope_tables:
            if self.frame_rope_indices.numel() != grids[0][0]:
                raise ValueError(
                    f"frame_rope_indices has {self.frame_rope_indices.numel()} entries for {grids[0][0]} latent frames."
                )
            self._rope_tables[key] = rope_tables(grids[0], freqs, self.frame_rope_indices, s, sp_size, sp_rank)
        return self._rope_tables[key]

    def block_mask(self, seq_len: int, device):
        """Builds the mask of the current inputs; None for full attention, the plan for the decomposed kernel."""
        mask = self._mask(seq_len, device)
        return mask[0] if isinstance(mask, tuple) else mask

    def _mask(self, seq_len: int, device):
        """The kernel follows the grad mode of each call; both kernels of the current inputs stay cached, so DMD
        training can mix no-grad (decomposed) and grad (flex) forwards of the same sample."""
        num_target, h, w = self.latent_correspondence.shape[:3]
        decomposed = (
            not torch.is_grad_enabled() and self.mask_config.inference_kernel == "decomposed"
            and not self.mask_config.full_attention and supports_decomposed(self.mask_config, h, w)
        )
        key = (seq_len, str(device), decomposed)
        if key not in self._block_masks:
            if self.mask_config.full_attention and not self.mask_config.full_attention_bias: # ! original wan self-attention
                self.stats = {
                    "seq_len": seq_len, "history_frames": self.num_history, "target_frames": num_target,
                    "tokens_per_frame": h * w, "mask_config": self.mask_config, "visible_target_ratio": 0.0,
                    "history_keys_per_visible_query": float(self.num_history * h * w),
                    "keys_per_visible_query": float((self.num_history + num_target) * h * w),
                    "block_sparsity": 0.0, "partial_block_ratio": 0.0, "full_block_ratio": 1.0,
                }
                self._block_masks[key] = None
            elif decomposed:
                plan, self.stats = build_decomposed_plan(
                    self.latent_correspondence, self.num_history, seq_len, device, self.mask_config
                )
                self._block_masks[key] = plan
            else:
                block_mask, self.stats, token_order, score_mod, duplicate_history = build_sparc_block_mask(
                    self.latent_correspondence, self.num_history, seq_len, device, self.mask_config
                )
                self._block_masks[key] = (block_mask, token_order, score_mod, duplicate_history)
        return self._block_masks[key]


def _flex(q, k, v, mask):
    """[B, S, N, D] in and out; mask = (block_mask, token_order, score_mod, duplicate_history) from
    SPARCAttentionState._mask.

    Like the dense Wan attention (flash-attention), it computes in bf16 when given fp32, e.g. fp32 latents at inference.
    """
    block_mask, token_order, score_mod, duplicate_history = mask
    out_dtype = q.dtype
    if out_dtype not in (torch.float16, torch.bfloat16):
        q, k, v = q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16)
    if token_order is not None:
        order, inverse = token_order
        q, k, v = (_PermuteTokens.apply(t, order, inverse) for t in (q, k, v))
    if duplicate_history:
        # The copies carry the correspondence bias; their gradients flow back into the history keys / values.
        k, v = (torch.cat([t, t[:, :duplicate_history]], dim=1) for t in (k, v))
    out = compiled_flex_attention()(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), score_mod=score_mod, block_mask=block_mask
    ).transpose(1, 2)
    if token_order is not None:
        out = _PermuteTokens.apply(out, inverse, order)
    return out.to(out_dtype)


def _sparse_attention(q, k, v, mask):
    """[B, S, N, D] in and out; mask from SPARCAttentionState._mask (a flex tuple or a decomposed plan)."""
    if isinstance(mask, SPARCDecomposedPlan):
        out_dtype = q.dtype
        if out_dtype not in (torch.float16, torch.bfloat16):
            q, k, v = q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16)
        return decomposed_attention(q, k, v, mask).to(out_dtype)
    return _flex(q, k, v, mask)


def _rotated_qk(attn, x, state, grid_sizes, freqs, sp_size: int = 1, sp_rank: int = 0):
    """Normalised and rotated queries / keys [B, S, N, D] of x (the sp_rank-th chunk under Ulysses).

    Without gradients the RoPE tables are built once per set_inputs and RMSNorm + RoPE run as one compiled kernel;
    with gradients (training) it is the original rope_apply_frame_indices.
    """
    b, s, n, d = *x.shape[:2], attn.num_heads, attn.head_dim
    q, k = attn.q(x), attn.k(x)
    tables = None if torch.is_grad_enabled() else state.rope(grid_sizes, freqs, s, sp_size, sp_rank)
    if tables is None:
        q = rope_apply_frame_indices(attn.norm_q(q).view(b, s, n, d), grid_sizes, freqs, state.frame_rope_indices,
                                     sp_size, sp_rank)
        k = rope_apply_frame_indices(attn.norm_k(k).view(b, s, n, d), grid_sizes, freqs, state.frame_rope_indices,
                                     sp_size, sp_rank)
    elif isinstance(attn.norm_q, WanRMSNorm) and isinstance(attn.norm_k, WanRMSNorm):
        fused = compiled_rms_norm_rope()
        q = fused(q, attn.norm_q.weight, attn.norm_q.eps, *tables, n)
        k = fused(k, attn.norm_k.weight, attn.norm_k.eps, *tables, n)
    else:
        q = apply_rope(attn.norm_q(q).view(b, s, n, d), *tables)
        k = apply_rope(attn.norm_k(k).view(b, s, n, d), *tables)
    return q, k


@torch.compiler.disable()
def _attend(state, q, k, v, seq_lens, window_size, sp_size: int = 1):
    """Self-attention core of the patched layers, kept out of torch.compile graphs; [B, S(_local), N, D] in and out."""
    if sp_size > 1:
        q, k, v = (_scatter_heads_gather_seq(t, sp_size) for t in (q, k, v))
    mask = state._mask(q.shape[1], q.device)
    if mask is None: # ! full attention without a correspondence bias: the default Wan self-attention
        out = wan_attention(q, k, v=v, k_lens=seq_lens, window_size=window_size)
    else:
        out = _sparse_attention(q, k, v, mask)
    return _scatter_seq_gather_heads(out, sp_size) if sp_size > 1 else out


def sparc_self_attn_forward(self, x, seq_lens, grid_sizes, freqs, dtype=torch.bfloat16, t=0):
    state = self.sparc_state
    if not state.enabled:
        return self.dense_self_attn_forward(x, seq_lens, grid_sizes, freqs, dtype, t=t)

    b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
    q, k = _rotated_qk(self, x, state, grid_sizes, freqs)
    v = self.v(x).view(b, s, n, d)
    out = _attend(state, q.to(dtype), k.to(dtype), v.to(dtype), seq_lens, self.window_size)
    return self.o(out.flatten(2))


# * Ulysses sequence parallelism

def _sp_process_group():
    from ..dist import get_sp_group

    coordinator = get_sp_group()
    for attribute in ("device_group", "group"):
        candidate = getattr(coordinator, attribute, None)
        if isinstance(candidate, torch.distributed.ProcessGroup):
            return candidate
    raise RuntimeError(f"Cannot find the ProcessGroup of the sequence-parallel group {type(coordinator).__name__}.")


def _all_to_all(tensor):
    """Exchange equal slices of dim 0 across the sequence-parallel group."""
    tensor = tensor.contiguous()
    output = torch.empty_like(tensor)
    torch.distributed.all_to_all_single(output, tensor, group=_sp_process_group())
    return output


def _scatter_heads_gather_seq(x, sp_size: int):
    """[B, S_local, N, D] -> [B, S_global, N / sp, D]; rank i owns the i-th contiguous sequence chunk."""
    b, s_local, n, d = x.shape
    x = x.view(b, s_local, sp_size, n // sp_size, d).permute(2, 0, 1, 3, 4)
    x = _all_to_all(x)
    return x.permute(1, 0, 2, 3, 4).reshape(b, sp_size * s_local, n // sp_size, d)


def _scatter_seq_gather_heads(x, sp_size: int):
    """[B, S_global, N / sp, D] -> [B, S_local, N, D], the inverse of _scatter_heads_gather_seq."""
    b, s_global, n_local, d = x.shape
    x = x.view(b, sp_size, s_global // sp_size, n_local, d).permute(1, 0, 2, 3, 4)
    x = _all_to_all(x)
    return x.permute(1, 2, 0, 3, 4).reshape(b, s_global // sp_size, sp_size * n_local, d)


def sparc_usp_self_attn_forward(self, x, seq_lens, grid_sizes, freqs, dtype=torch.bfloat16, t=0):
    """Inference only: all_to_all_single has no backward."""
    state = self.sparc_state
    if not state.enabled:
        return self.dense_self_attn_forward(x, seq_lens, grid_sizes, freqs, dtype, t=t)

    from ..dist import get_sequence_parallel_rank, get_sequence_parallel_world_size

    sp_size, sp_rank = get_sequence_parallel_world_size(), get_sequence_parallel_rank()
    b, s_local, n, d = *x.shape[:2], self.num_heads, self.head_dim
    if n % sp_size != 0:
        raise ValueError(f"Ulysses cannot split {n} attention heads across {sp_size} ranks.")

    q, k = _rotated_qk(self, x, state, grid_sizes, freqs, sp_size, sp_rank)
    v = self.v(x).view(b, s_local, n, d)
    out = _attend(state, q.to(dtype), k.to(dtype), v.to(dtype), seq_lens, self.window_size, sp_size)
    return self.o(out.flatten(2))


def enable_sparc_attention(transformer) -> SPARCAttentionState:
    """Patch every self-attention layer of transformer; call after transformer.enable_multi_gpus_inference()."""
    forward = sparc_usp_self_attn_forward if getattr(transformer, "sp_world_size", 1) > 1 else sparc_self_attn_forward
    state = SPARCAttentionState()
    for block in transformer.blocks:
        attn = block.self_attn
        if not hasattr(attn, "dense_self_attn_forward"):
            attn.dense_self_attn_forward = attn.forward
        attn.sparc_state = state
        attn.forward = types.MethodType(forward, attn)
    transformer.sparc_state = state
    return state


def compile_transformer_blocks(transformer):
    """Inference: torch.compile every block in place (state_dict keys unchanged) to fuse the norms, modulation and
    residual arithmetic around the GEMMs; the self-attention core (_attend) stays eager. Call after
    enable_sparc_attention."""
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
    for block in transformer.blocks:
        block.compile(dynamic=False)
