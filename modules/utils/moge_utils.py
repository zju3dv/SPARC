from __future__ import annotations

import os

import matplotlib
import numpy as np
import torch


def load_moge_model(path: str, device):
    """MoGe-2 from a checkpoint file or a directory holding model.pt."""
    from moge.model.v2 import MoGeModel

    if os.path.isdir(path):
        path = os.path.join(path, "model.pt")
    return MoGeModel.from_pretrained(path).to(device).eval()


def to_numpy(value) -> np.ndarray:
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def ensure_2d(array, name: str) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got {array.shape}")
    return array


def ensure_hwc_normal(normal) -> np.ndarray:
    normal = np.asarray(normal, dtype=np.float32)
    if normal.ndim == 3 and normal.shape[0] == 3 and normal.shape[-1] != 3:
        normal = np.transpose(normal, (1, 2, 0))
    return normal


def encode_depth_to_rgb(depth, depth_mask, colormap: str = "Spectral") -> np.ndarray:
    """[H, W] depth -> [H, W, 3] uint8, min-max normalized over the masked depth (outside the mask counts as 0)."""
    depth = np.nan_to_num(ensure_2d(depth, "depth"), nan=0.0, posinf=0.0, neginf=0.0) * depth_mask
    depth_min, depth_max = np.min(depth), np.max(depth)
    normalized = (depth - depth_min) / (depth_max - depth_min) if depth_max - depth_min > 1e-6 else np.zeros_like(depth)
    return np.clip(matplotlib.colormaps[colormap](normalized)[:, :, :3] * 255.0, 0.0, 255.0).astype(np.uint8)


def encode_normal_to_rgb(normal) -> np.ndarray:
    normal = np.nan_to_num(ensure_hwc_normal(normal), nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip((-normal + 1.0) * 0.5 * 255.0, 0.0, 255.0).astype(np.uint8)
