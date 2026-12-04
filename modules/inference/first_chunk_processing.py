"""First chunk of SPARC roaming inference: the input image is the only history frame.

* MoGe-2 on the input image -> depth / sky mask / normal; the sky gets depth 0, so it builds no mesh and stays an
  invisible region of every target view
* frame 0 local mesh -> target visibility + warp correspondence; the correspondence is computed once and repeated for
  the num_condition identical condition frames (condition local index 0 .. num_condition - 1)
* the MoGe depth only builds this chunk's correspondence; the history depth comes from Depth Anything 3 (frame 0 is
  re-estimated together with the keyframes of chunk 0 in chunk 1). Only its median depth ("scene_scale") is kept, to
  normalize the camera translations of chunk 0's keyframes
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from modules.inference.correspondence import (build_frame_mesh, condition_warp_correspondence, frame_rope_indices,
                                              front_facing_visibility, group_warp_correspondence,
                                              summarize_warp_correspondence)
from modules.inference.visualization import save_condition_geometry
from modules.utils.moge_utils import encode_depth_to_rgb, encode_normal_to_rgb, ensure_2d, ensure_hwc_normal, to_numpy


@torch.no_grad()
def estimate_moge_geometry(moge_model, image: np.ndarray, device: str, resolution_level: int = 9,
                           use_fp16: bool = True) -> dict:
    """[H, W, 3] uint8 -> depth [H, W] (0 on the sky), sky_mask [H, W] bool, normal [H, W, 3] | None."""
    pixels = torch.tensor(image / 255.0, dtype=torch.float32, device=device).permute(2, 0, 1)
    with torch.inference_mode():
        output = moge_model.infer(pixels, resolution_level=resolution_level, use_fp16=use_fp16)

    # The MoGe-2 mask marks the valid (non-sky) pixels.
    depth = ensure_2d(to_numpy(output["depth"]), "depth").astype(np.float32)
    valid = ensure_2d(to_numpy(output["mask"]), "mask").astype(bool) & np.isfinite(depth) & (depth > 0)
    if not valid.any():
        raise RuntimeError("MoGe found no valid depth in the input image")
    normal = ensure_hwc_normal(to_numpy(output["normal"])) if output.get("normal") is not None else None
    return {"depth": np.where(valid, depth, 0.0).astype(np.float32), "sky_mask": ~valid, "normal": normal}


def save_moge_visualization(out_dir: Path, image: np.ndarray, geometry: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(out_dir / "image.png")
    Image.fromarray(geometry["sky_mask"].astype(np.uint8) * 255).save(out_dir / "sky_mask.png")
    Image.fromarray(encode_depth_to_rgb(geometry["depth"], geometry["depth"] > 0)).save(out_dir / "depth.png")
    if geometry["normal"] is not None:
        Image.fromarray(encode_normal_to_rgb(geometry["normal"])).save(out_dir / "normal.png")


def build_first_chunk_inputs(
    image: np.ndarray,
    intrinsics: np.ndarray,
    extrinsics: np.ndarray,
    target_frames: list[int],
    moge_model,
    device: str = "cuda",
    num_condition: int = 9,
    num_last: int = 4,
    downsample_factor: int = 16,
    temporal_factor: int = 4,
    vis_dir: Path | None = None,
) -> dict:
    """Condition = [frame 0] x num_condition, target = target_frames.

    Args:
        image: [H, W, 3] uint8 input image (frame 0).
        intrinsics: [N, 4] fx, fy, cx, cy of the full trajectory, in the image pixel grid.
        extrinsics: [N, 4, 4] OpenCV W2C of the full trajectory.
        vis_dir: receives the MoGe outputs (moge/) and the condition mesh / depth (conditions/), None: no visualization.
    """
    started = time.time()
    if len(target_frames) % temporal_factor:
        raise ValueError(f"{len(target_frames)} target frames is not a multiple of the temporal factor {temporal_factor}")

    geometry = estimate_moge_geometry(moge_model, image, device)
    depth = geometry["depth"]
    if vis_dir is not None:
        save_moge_visualization(Path(vis_dir) / "moge", image, geometry)
        save_condition_geometry(Path(vis_dir) / "conditions", 0, image, depth, intrinsics[0], extrinsics[0])

    mesh = build_frame_mesh(depth, intrinsics[0], extrinsics[0])
    k_target, e_target = intrinsics[target_frames], extrinsics[target_frames]
    vis = front_facing_visibility(mesh, k_target, e_target, depth.shape, device)
    corres = condition_warp_correspondence(
        mesh, 0, intrinsics[0], extrinsics[0], k_target, e_target, vis, depth.shape, downsample_factor, device,
    ).cpu().numpy()  # [T, h, w, 3]

    condition_warp_corres = np.repeat(corres[None], num_condition, axis=0)
    condition_warp_corres[..., 0] = np.where(
        corres[None, ..., 0] >= 0, np.arange(num_condition, dtype=np.int32)[:, None, None, None], -1
    )
    warp_corres = group_warp_correspondence(condition_warp_corres, temporal_factor)
    scene_scale = float(np.median(depth[depth > 0]))
    print(f"[chunk 0] MoGe sky {geometry['sky_mask'].mean():.1%}, scene scale (median depth) {scene_scale:.3f} | "
          f"{summarize_warp_correspondence(warp_corres)} ({time.time() - started:.1f}s)", flush=True)

    return {
        "condition_frame_indices": np.zeros(num_condition, dtype=np.int64),
        "generation_frame_indices": np.asarray(target_frames, dtype=np.int64),
        "warp_corres": warp_corres,
        "frame_rope_indices": frame_rope_indices(num_condition, num_last, len(target_frames) // temporal_factor),
        "scene_scale": scene_scale,
        # visualization only: the condition rows are identical, one is enough
        "condition_warp_corres": condition_warp_corres[:1],
        "condition_depths": depth[None],
        "visibility_counts": None,
    }
