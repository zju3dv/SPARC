"""Local meshes, target visibility and the history-to-target token correspondence shared by every chunk.

A condition frame's depth becomes a local mesh (one vertex per valid pixel); its front-facing faces rasterized into the
target views give the visible target pixels, and the face hit at each target token center gives that token's source
token in the condition frame. The DiT reads the correspondence grouped per target latent frame.
"""

from __future__ import annotations

import numpy as np
import torch

from modules.utils.depth_utils import remove_edge_floaters
from modules.utils.mesh_utils import as_homogeneous44, depth_frame_to_mesh, rasterize_mesh_to_views

DEPTH_FILTER_TAU = 0.05


def relative_motion(w2c_a: np.ndarray, w2c_b: np.ndarray) -> tuple[float, float]:
    """Relative rotation (degrees) and camera-center distance between two W2C poses."""
    rel_rot = w2c_b[:3, :3] @ w2c_a[:3, :3].T
    angle = np.degrees(np.arccos(np.clip((np.trace(rel_rot) - 1.0) / 2.0, -1.0, 1.0)))
    center_a = -w2c_a[:3, :3].T @ w2c_a[:3, 3]
    center_b = -w2c_b[:3, :3].T @ w2c_b[:3, 3]
    return float(angle), float(np.linalg.norm(center_b - center_a))


def token_intrinsics(intrinsics: np.ndarray, factor: int) -> np.ndarray:
    """fx, fy, cx, cy for the latent grid: token j is centered on full-res pixel coordinate factor * j + (factor - 1) / 2."""
    k = np.asarray(intrinsics, dtype=np.float32).copy()
    k[..., :2] /= factor
    k[..., 2:] = (k[..., 2:] - (factor - 1) / 2.0) / factor
    return k


def build_frame_mesh(depth: np.ndarray, intrinsics: np.ndarray, extrinsics: np.ndarray, image=None):
    """Local mesh of one depth frame. The edge floaters behind depth jumps are dropped first (remove_edge_floaters: the
    near side of a jump, thin structures included, stays); depth_frame_to_mesh's own triangle depth-jump test applies."""
    valid = remove_edge_floaters(depth, DEPTH_FILTER_TAU, return_mask=True)[1]
    return depth_frame_to_mesh(depth, intrinsics, extrinsics, image=image, valid_mask=valid)


@torch.no_grad()
def front_facing_visibility(mesh, intrinsics, extrinsics, image_hw, device) -> torch.Tensor:
    """[T, H, W] bool: target pixels hit by a face of this local mesh that faces the target camera.

    Each mesh is judged on its own (its z-buffer handles self-occlusion); there is no depth test across meshes, since the
    meshes come from separate DA3 runs whose depth of the same surface can differ by more than any useful tolerance.
    """
    if mesh is None:
        return torch.zeros((len(extrinsics), *image_hw), dtype=torch.bool, device=device)
    return rasterize_mesh_to_views(mesh, intrinsics, extrinsics, *image_hw, device=device, return_torch=True)["mask"]


def face_source_tokens(mesh, intrinsics: np.ndarray, extrinsics: np.ndarray, factor: int, token_hw, device) -> torch.Tensor:
    """[F, 2] (x, y) source token of every face: the token containing the projection of its centroid.

    Faces are about one pixel wide, so a token covers ~2 * factor^2 of them; rasterizing the source view at token
    resolution would sample only one face per token, so the face -> token table is built analytically instead.
    """
    verts = torch.as_tensor(np.asarray(mesh.vertices), dtype=torch.float32, device=device)
    faces = torch.as_tensor(np.asarray(mesh.faces), dtype=torch.long, device=device)
    w2c = torch.as_tensor(as_homogeneous44(extrinsics), device=device)
    fx, fy, cx, cy = (float(v) for v in intrinsics)

    centers = verts[faces].mean(dim=1) @ w2c[:3, :3].T + w2c[:3, 3]
    z = centers[:, 2].clamp(min=1e-6)
    u = fx * centers[:, 0] / z + cx
    v = fy * centers[:, 1] / z + cy
    tx = torch.floor((u + 0.5) / factor).clamp(0, token_hw[1] - 1)
    ty = torch.floor((v + 0.5) / factor).clamp(0, token_hw[0] - 1)
    return torch.stack([tx, ty], dim=-1).int()


def condition_warp_correspondence(
    mesh,
    condition_idx: int,
    source_intrinsics: np.ndarray,
    source_extrinsics: np.ndarray,
    target_intrinsics: np.ndarray,
    target_extrinsics: np.ndarray,
    target_visible: torch.Tensor | None,
    image_hw: tuple[int, int],
    factor: int,
    device: str,
) -> torch.Tensor:
    """[T, H/f, W/f, 3] int32 (condition_idx, source token x, source token y), -1 where the target token has no source.

    Each target token takes the front-facing face rasterized at its center; target_visible ([T, H, W] full-res)
    additionally drops tokens whose center pixel is not visible.
    """
    token_hw = (image_hw[0] // factor, image_hw[1] // factor)
    corres = torch.full((len(target_extrinsics), *token_hw, 3), -1, dtype=torch.int32, device=device)
    if mesh is None:
        return corres

    face_tokens = face_source_tokens(mesh, source_intrinsics, source_extrinsics, factor, token_hw, device)
    raster = rasterize_mesh_to_views(
        mesh, token_intrinsics(target_intrinsics, factor), target_extrinsics, *token_hw, device=device, return_torch=True
    )
    face_id = raster["face_id"]
    valid = face_id >= 0
    if target_visible is not None:
        valid &= target_visible[:, factor // 2::factor, factor // 2::factor][:, :token_hw[0], :token_hw[1]]

    src = face_tokens[face_id[valid].long()]
    corres[valid] = torch.cat([torch.full_like(src[:, :1], condition_idx), src], dim=-1)
    return corres


def group_warp_correspondence(condition_warp_corres: np.ndarray, temporal_factor: int) -> np.ndarray:
    """[N_condition, T, h, w, 3] -> [T / tf, h, w, tf * N_condition, 3]; slot = local_frame * N_condition + condition."""
    num_cond, num_frames, token_h, token_w = condition_warp_corres.shape[:4]
    if num_frames % temporal_factor:
        raise ValueError(f"{num_frames} target frames is not a multiple of the temporal factor {temporal_factor}")
    return np.ascontiguousarray(
        condition_warp_corres.reshape(num_cond, num_frames // temporal_factor, temporal_factor, token_h, token_w, 3)
        .transpose(1, 3, 4, 2, 0, 5)
        .reshape(num_frames // temporal_factor, token_h, token_w, temporal_factor * num_cond, 3)
    )


def frame_rope_indices(num_condition: int, num_last: int, num_target_latents: int) -> torch.Tensor:
    """Temporal RoPE positions of the DiT frames (as trained): far condition frames share 0, the last num_last condition
    frames are 1..num_last, the target latents follow."""
    return torch.cat([
        torch.zeros(num_condition - num_last, dtype=torch.long),
        torch.arange(1, num_last + 1, dtype=torch.long),
        torch.arange(num_last + 1, num_last + 1 + num_target_latents, dtype=torch.long),
    ])


def summarize_warp_correspondence(warp_corres: np.ndarray) -> str:
    sources = (warp_corres[..., 0] >= 0).sum(axis=-1)
    return f"latent token coverage {(sources > 0).mean():.1%}, sources per latent token {sources.mean():.2f}"


def summarize_counts(counts: np.ndarray) -> str:
    return (
        f"mean {counts.mean():.2f} | unseen {(counts == 0).mean():.1%} | <2 {(counts < 2).mean():.1%} "
        f"| worst-frame unseen {(counts == 0).reshape(len(counts), -1).mean(axis=1).max():.1%}"
    )
