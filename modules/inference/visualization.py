"""Videos and the optional (--save_vis) diagnostics of SPARC roaming inference."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import imageio
import numpy as np
import torch
from PIL import Image

from modules.inference.correspondence import DEPTH_FILTER_TAU, build_frame_mesh
from modules.utils.depth_utils import remove_edge_floaters
from modules.utils.mesh_utils import rasterize_mesh_to_views
from modules.utils.moge_utils import encode_depth_to_rgb

FONT = (cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)


def write_video(frames, path: Path, fps: float) -> None:
    imageio.mimwrite(str(path), list(frames), fps=fps, quality=8, macro_block_size=1)


def grid(panels: list[np.ndarray], cols: int) -> np.ndarray:
    """Row-major grid of equally sized panels, padded with black."""
    rows = -(-len(panels) // cols)
    panels = panels + [np.zeros_like(panels[0])] * (rows * cols - len(panels))
    return np.concatenate([np.concatenate(panels[r * cols:(r + 1) * cols], axis=1) for r in range(rows)], axis=0)


def save_condition_geometry(out_dir: Path, local_index: int, image: np.ndarray, depth: np.ndarray,
                            intrinsics, extrinsics) -> None:
    """out_dir/condition_{local_index}.ply (its local mesh, vertex colors from image) + .png ([image | depth]); the depth
    panel shows the depth the mesh is built from (after remove_edge_floaters, removed pixels black)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    shown = remove_edge_floaters(depth, DEPTH_FILTER_TAU)
    valid = np.isfinite(shown) & (shown > 0)
    depth_rgb = encode_depth_to_rgb(shown, valid)
    depth_rgb[~valid] = 0
    Image.fromarray(np.concatenate([image, depth_rgb], axis=1)).save(out_dir / f"condition_{local_index}.png")
    mesh = build_frame_mesh(depth, intrinsics, extrinsics, image=image)
    if mesh is not None:
        mesh.export(out_dir / f"condition_{local_index}.ply")


def draw_warp_corres_frames(condition_warp_corres: np.ndarray, condition_images: np.ndarray, target_images: np.ndarray,
                            condition_frame_indices, target_frame_indices, factor: int, frame_interval: int = 10,
                            points_per_frame: int = 128, seed: int = 0) -> list[tuple[int, np.ndarray]]:
    """One image per frame_interval-th target frame: a [condition | target] row per condition with matched tokens linked."""
    num_conditions, num_targets = condition_warp_corres.shape[:2]
    width = target_images.shape[2]
    rng = np.random.default_rng(seed)
    line_width, radius = max(1, round(2 * width / 768)), max(2, round(2 * width / 384))
    frames = []
    for t in range(0, num_targets, max(frame_interval, 1)):
        rows = []
        for c in range(num_conditions):
            row = np.concatenate([condition_images[c], target_images[t]], axis=1).copy()
            corr = condition_warp_corres[c, t]
            ty, tx = np.nonzero(corr[..., 0] >= 0)
            num_valid = len(tx)
            if num_valid:
                pick = rng.choice(num_valid, size=min(points_per_frame, num_valid), replace=False)
                ty, tx = ty[pick], tx[pick]
                for x0, y0, x1, y1 in zip(corr[ty, tx, 1], corr[ty, tx, 2], tx, ty):
                    color = tuple(int(v) for v in rng.integers(32, 256, size=3))
                    p0 = (int(x0 * factor + factor // 2), int(y0 * factor + factor // 2))
                    p1 = (int(x1 * factor + factor // 2) + width, int(y1 * factor + factor // 2))
                    cv2.line(row, p0, p1, color, line_width, cv2.LINE_AA)
                    for p in (p0, p1):
                        cv2.circle(row, p, radius, color, -1, cv2.LINE_AA)
                        cv2.circle(row, p, radius, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(row, f"condition {c} (frame {int(condition_frame_indices[c])}) -> target frame "
                        f"{int(target_frame_indices[t])} | {num_valid} tokens", (10, 26), *FONT)
            rows.append(row)
        frames.append((t, rows))
    return frames


def save_warp_corres_images(condition_warp_corres: np.ndarray, condition_images: np.ndarray, target_images: np.ndarray,
                            condition_frame_indices, target_frame_indices, out_dir: Path, factor: int,
                            grid_cols: int = 3) -> None:
    """out_dir/frame_{t:02d}.png every 10th target frame: the [condition | target] rows in a grid_cols-wide grid."""
    out_dir.mkdir(parents=True, exist_ok=True)
    num_conditions = len(condition_warp_corres)
    for t, rows in draw_warp_corres_frames(condition_warp_corres, condition_images[:num_conditions], target_images,
                                           condition_frame_indices, target_frame_indices, factor):
        Image.fromarray(grid(rows, min(grid_cols, num_conditions))).save(out_dir / f"frame_{t:02d}.png")


def count_palette(max_count: int) -> np.ndarray:
    """[max_count + 1, 3] RGB; 0 is dark gray, 1..max_count follow turbo."""
    max_count = max(int(max_count), 1)
    ramp = np.linspace(30, 255, max_count, dtype=np.float32).astype(np.uint8).reshape(-1, 1)
    palette = np.zeros((max_count + 1, 3), dtype=np.uint8)
    palette[1:] = cv2.applyColorMap(ramp, cv2.COLORMAP_TURBO)[:, 0, ::-1]
    palette[0] = (20, 20, 20)
    return palette


def render_count_frames(counts: np.ndarray, frames: np.ndarray, frame_indices, max_count: int,
                        gap: int = 8, legend_height: int = 44) -> list[np.ndarray]:
    """[target frame | how many condition frames see each pixel] with a 0..max_count legend below."""
    palette = count_palette(max_count)
    height, width = frames.shape[1:3]
    legend = np.full((legend_height, width * 2 + gap, 3), 32, dtype=np.uint8)
    slot = legend.shape[1] / len(palette)
    for count in range(len(palette)):
        x0, x1 = int(round(count * slot)), int(round((count + 1) * slot))
        legend[6:legend_height - 16, x0 + 2:x1 - 2] = palette[count]
        cv2.putText(legend, str(count), (x0 + max((x1 - x0) // 2 - 4, 2), legend_height - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
    rendered = []
    for local, frame_counts in enumerate(counts):
        overlay = np.uint8(np.clip(0.4 * frames[local].astype(np.float32) + 0.6 * palette[np.clip(frame_counts, 0, max_count)], 0, 255))
        canvas = np.full((height, width * 2 + gap, 3), 32, dtype=np.uint8)
        canvas[:, :width], canvas[:, width + gap:] = frames[local], overlay
        cv2.putText(canvas, f"frame {int(frame_indices[local])} | unseen {float((frame_counts == 0).mean()):.1%} "
                    f"| <2 {float((frame_counts < 2).mean()):.1%} | mean {float(frame_counts.mean()):.2f}", (10, 26), *FONT)
        rendered.append(np.concatenate([canvas, legend], axis=0))
    return rendered


def render_geo_filter_frames(stats: dict, frames: np.ndarray, frame_indices, factor: int) -> list[np.ndarray]:
    """[target frame | overlay]: red = some correspondences dropped (brighter: larger share), black = none left."""
    before, after = stats["count_before"].astype(np.float32), stats["count_after"].astype(np.float32)
    dropped = (before - after) / np.maximum(before, 1)
    emptied = (before > 0) & (after == 0)
    rendered = []
    for local, frame in enumerate(frames):
        share = dropped[local].repeat(factor, 0).repeat(factor, 1)[..., None]
        overlay = frame.astype(np.float32) * (1 - 0.7 * (share > 0)) + np.array([255.0, 0, 0]) * (0.3 + 0.4 * share) * (share > 0)
        overlay[emptied[local].repeat(factor, 0).repeat(factor, 1)] = 0
        canvas = np.ascontiguousarray(np.concatenate([frame, np.clip(overlay, 0, 255).astype(np.uint8)], axis=1))
        cv2.putText(canvas, f"frame {int(frame_indices[local])} | dropped {int((before[local] - after[local]).sum())} / "
                    f"{int(before[local].sum())} correspondences | emptied tokens {int(emptied[local].sum())}", (10, 26), *FONT)
        rendered.append(canvas)
    return rendered


@torch.no_grad()
def render_condition_warp_frames(condition_images: np.ndarray, condition_depths: np.ndarray,
                                 condition_intrinsics: np.ndarray, condition_extrinsics: np.ndarray,
                                 target_intrinsics: np.ndarray, target_extrinsics: np.ndarray, generated: np.ndarray,
                                 condition_frames, target_frames, device: str, grid_cols: int = 5) -> np.ndarray:
    """[T, rows * H, cols * W, 3] uint8: the local mesh of every condition (vertex colors from its image) rasterized into
    every target view (front-facing faces only, black elsewhere), the generated frames as the last panel."""
    num, (height, width) = len(condition_depths), generated.shape[1:3]
    with ThreadPoolExecutor(max_workers=max(num, 1)) as pool:
        meshes = list(pool.map(lambda n: build_frame_mesh(condition_depths[n], condition_intrinsics[n],
                                                          condition_extrinsics[n], image=condition_images[n]), range(num)))
    cols = min(grid_cols, num + 1)
    rows = -(-(num + 1) // cols)
    origins = [(p // cols * height, p % cols * width) for p in range(num + 1)]

    canvas = np.zeros((len(generated), rows * height, cols * width, 3), dtype=np.uint8)
    y, x = origins[num]
    canvas[:, y:y + height, x:x + width] = generated
    coverage = np.zeros((num, len(generated)))
    for n, mesh in enumerate(meshes):
        if mesh is None:
            continue
        raster = rasterize_mesh_to_views(mesh, target_intrinsics, target_extrinsics, height, width, device=device,
                                         return_color=True, return_torch=True)
        y, x = origins[n]
        canvas[:, y:y + height, x:x + width] = (raster["color"] * 255).round().clamp(0, 255).byte().cpu().numpy()
        coverage[n] = raster["mask"].flatten(1).float().mean(dim=1).cpu().numpy()
        del raster

    for t, frame in enumerate(canvas):
        for n in range(num):
            y, x = origins[n]
            cv2.putText(frame, f"condition {n} (frame {int(condition_frames[n])}) -> frame {int(target_frames[t])} | "
                        f"covered {coverage[n, t]:.1%}", (x + 10, y + 26), *FONT)
        y, x = origins[num]
        cv2.putText(frame, f"generated frame {int(target_frames[t])}", (x + 10, y + 26), *FONT)
    return canvas
