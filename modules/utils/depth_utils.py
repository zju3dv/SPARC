from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def remove_edge_floaters(
    depth: np.ndarray | torch.Tensor,
    tau: float = 0.05,
    return_mask: bool = False,
):
    """Zero out the depth pixels behind a depth jump: some 8-neighbour is nearer by more than tau in log depth.

    The flying pixels interpolated across a discontinuity and the first pixel of its far side go, while the near side
    stays, so thin structures (branches, poles) and silhouettes survive. Slanted surfaces such as far ground stay as
    long as their per-pixel log-depth step is below tau. Invalid neighbours (depth <= 0, e.g. a masked sky) are ignored.

    Args:
        depth: [H, W] or [N, H, W], numpy array or torch tensor (any device).
        return_mask: also return the boolean kept mask.

    Returns:
        Filtered depth (float32, same container type and shape as the input), optionally with the mask.
    """
    is_numpy = not isinstance(depth, torch.Tensor)
    d = torch.from_numpy(np.asarray(depth, dtype=np.float32)) if is_numpy else depth.float()
    if d.ndim not in (2, 3):
        raise ValueError(f"depth must be [H, W] or [N, H, W], got {tuple(d.shape)}")

    x = d.reshape(-1, 1, *d.shape[-2:])
    valid = torch.isfinite(x) & (x > 0)
    log_depth = torch.log(torch.where(valid, x, torch.ones_like(x)))
    # 3 x 3 minimum over the valid pixels (the centre itself never exceeds tau)
    nearest = -F.max_pool2d(torch.where(valid, -log_depth, torch.full_like(x, -torch.inf)), 3, stride=1, padding=1)
    mask = (valid & (log_depth - nearest <= tau)).reshape(d.shape)
    filtered = torch.where(mask, d, torch.zeros_like(d))

    if is_numpy:
        filtered, mask = filtered.numpy(), mask.numpy()
    return (filtered, mask) if return_mask else filtered
