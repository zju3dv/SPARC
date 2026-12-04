"""Subsequent chunks of SPARC roaming inference: history condition frames selected from a keyframe history bank.

1. history bank: the only history frames with depth, and the only source of condition frames. After every generated
   chunk, its motion keyframes (rotation / normalized translation walk over every keyframe_stride-th new frame,
   thresholds relaxed until at least min_keyframes) plus its last num_last frames join the bank
2. depth: Depth Anything 3 (pose-conditioned, aligned to the trajectory scale) on [anchors, new keyframes]; anchors are
   the first frame and the bank frames whose content covers >= fov_thresh of a new keyframe or a next-target view. The
   depth of every DA3 input frame is replaced by this joint estimate (frame 0 gets its first DA3 depth in chunk 1)
3. condition = [first frame, 4 best, last 4 frames of the previous chunk]: bank frames covering >= fov_thresh of a target
   view, spaced by the motion thresholds -> local meshes rasterized into the target views -> saturated-coverage greedy
4. token correspondences from the condition meshes, optionally filtered by the geometric consistency of the conditions
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import time
import types
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from modules.inference.correspondence import (build_frame_mesh, condition_warp_correspondence, frame_rope_indices,
                                              front_facing_visibility, group_warp_correspondence, relative_motion,
                                              summarize_counts, summarize_warp_correspondence, token_intrinsics)
from modules.inference.visualization import save_condition_geometry
from modules.utils.mesh_utils import as_intrinsic_matrix, rasterize_mesh_to_views

DA3_SOURCE = Path(__file__).resolve().parents[2] / "extra_modules" / "Depth-Anything-3" / "src"


def load_da3_model(path: str, device):
    if str(DA3_SOURCE) not in sys.path:
        sys.path.insert(0, str(DA3_SOURCE))
    from depth_anything_3.api import DepthAnything3

    model = DepthAnything3.from_pretrained(path).to(device).eval()
    model._align_to_input_extrinsics_intrinsics = types.MethodType(_align_to_input_scale, model)
    return model


def _camera_centers(extrinsics) -> np.ndarray:
    w2c = np.asarray(extrinsics, dtype=np.float64)
    return -np.einsum("nji,nj->ni", w2c[:, :3, :3], w2c[:, :3, 3])


def _align_to_input_scale(self, extrinsics, intrinsics, prediction, align_to_input_ext_scale: bool = True,
                          ransac_view_thresh: int = 10):
    """DepthAnything3._align_to_input_extrinsics_intrinsics, which scales the depth to the input poses with a Umeyama
    Sim(3) fit of the camera paths. Camera centers on one line (e.g. a dolly followed by rotations in place) leave the
    rotation about that line undetermined and the fit fails; the scale is still defined there: the ratio of the RMS
    spreads of the predicted and the input camera centers."""
    from depth_anything_3.api import DepthAnything3
    from evo.core.geometry import GeometryException

    try:
        return DepthAnything3._align_to_input_extrinsics_intrinsics(self, extrinsics, intrinsics, prediction,
                                                                    align_to_input_ext_scale, ransac_view_thresh)
    except GeometryException:
        if not align_to_input_ext_scale:
            raise
    predicted, given = _camera_centers(prediction.extrinsics), _camera_centers(extrinsics.numpy())
    spread_predicted = np.sqrt(((predicted - predicted.mean(0)) ** 2).sum(1).mean())
    spread_given = np.sqrt(((given - given.mean(0)) ** 2).sum(1).mean())
    if spread_given < 1e-6:
        raise RuntimeError("the DA3 input cameras share one position: the trajectory gives the depth no scale")
    print(f"[DA3] collinear camera centers: scale from their spread ({spread_predicted / spread_given:.4f})", flush=True)
    prediction.extrinsics = extrinsics[..., :3, :].numpy()
    prediction.depth /= spread_predicted / spread_given
    return prediction


class HistoryGeometry:
    """History bank (keyframe indices), the DA3 depth of its frames and a cache of their local meshes.

    intrinsics [N, 4] (fx, fy, cx, cy) and extrinsics [N, 4, 4] OpenCV W2C cover the whole trajectory. Translations are
    normalized by a median depth; scene_scale stands in before any bank frame has depth (chunk 0's keyframes).
    """

    def __init__(self, intrinsics, extrinsics, scene_scale: float, rot_thresh: float = 2.0, trans_thresh: float = 0.02,
                 max_cached_meshes: int = 96):
        self.intrinsics = np.asarray(intrinsics, dtype=np.float32)
        self.extrinsics = np.asarray(extrinsics, dtype=np.float32)
        self.scene_scale = float(scene_scale)
        self.rot_thresh = rot_thresh
        self.trans_thresh = trans_thresh
        self.depth: dict[int, np.ndarray] = {}
        self.bank: list[int] = [0]
        self.meshes: OrderedDict[int, object] = OrderedDict()
        self.max_cached_meshes = max_cached_meshes

    # * Depth / camera motion

    def set_depth(self, frames, depths) -> None:
        for frame, depth in zip(frames, depths):
            self.depth[int(frame)] = np.asarray(depth, dtype=np.float32)
            self.meshes.pop(int(frame), None)

    def motion_scale(self, frame: int | None = None) -> float:
        """Median depth of frame; of the latest bank frame with depth when frame has none; scene_scale before any depth."""
        if frame is None or int(frame) not in self.depth:
            frame = next((f for f in reversed(self.bank) if f in self.depth), None)
        if frame is None:
            return self.scene_scale
        valid = self.depth[int(frame)][self.depth[int(frame)] > 0]
        return float(np.median(valid)) if valid.size else self.scene_scale

    def is_new_view(self, reference: int, frame: int, rot_thresh: float, trans_thresh: float,
                    scale: float | None = None) -> bool:
        rot, trans = relative_motion(self.extrinsics[reference], self.extrinsics[frame])
        scale = self.motion_scale(reference) if scale is None else scale
        return rot >= rot_thresh or trans / scale >= trans_thresh

    def select_keyframes(self, frames, num_last: int = 4, min_keyframes: int = 16, stride: int = 4, relax: float = 0.8,
                         max_relax: int = 30) -> tuple[list[int], float]:
        """Keyframes of a generated chunk: >= min_keyframes motion keyframes + its last num_last frames.

        Only every stride-th new frame (the last num_last aside) is a candidate. The walk starts at the latest bank
        frame; a candidate becomes a keyframe once its rotation or normalized translation w.r.t. the previous keyframe
        passes the thresholds, which are multiplied by `relax` until min_keyframes are found (evenly spaced candidates
        make up the rest for a static camera). The new frames have no depth yet, so translations are normalized by the
        latest bank frame with depth. Returns (keyframes, threshold factor used).
        """
        frames = sorted(int(f) for f in frames if int(f) not in self.bank)
        walk, last = frames[:len(frames) - num_last][::stride], frames[len(frames) - num_last:]
        need = min(min_keyframes, len(walk))
        scale = self.motion_scale()
        factor = 1.0
        for attempt in range(max_relax + 1):
            if attempt:
                factor *= relax
            picked, reference = [], self.bank[-1]
            for frame in walk:
                if self.is_new_view(reference, frame, self.rot_thresh * factor, self.trans_thresh * factor, scale):
                    picked.append(frame)
                    reference = frame
            if len(picked) >= need:
                break
        if len(picked) < need:
            picked = sorted(set(picked) | {walk[i] for i in np.linspace(0, len(walk) - 1, need).round().astype(int)})
        return sorted(set(picked) | set(last)), factor

    def space_by_motion(self, frames, rot_thresh: float, trans_thresh: float, fixed=()) -> list[int]:
        """frames (index order) without repeated views: a frame is kept once its rotation or normalized translation
        w.r.t. the previous kept frame and every fixed frame passes a threshold. Fixed frames are not returned."""
        fixed = [int(f) for f in fixed]
        kept = []
        for frame in sorted(set(int(f) for f in frames) - set(fixed)):
            if all(self.is_new_view(ref, frame, rot_thresh, trans_thresh) for ref in fixed + kept[-1:]):
                kept.append(frame)
        return kept

    # * Local meshes

    def build_mesh(self, frame: int):
        frame = int(frame)
        return build_frame_mesh(self.depth[frame], self.intrinsics[frame], self.extrinsics[frame])

    def build_meshes(self, frames, num_workers: int = 8) -> dict:
        missing = [int(f) for f in frames if int(f) not in self.meshes]
        if missing:
            with ThreadPoolExecutor(max_workers=num_workers) as pool:
                for frame, mesh in zip(missing, pool.map(self.build_mesh, missing)):
                    self.meshes[frame] = mesh
        for frame in frames:
            self.meshes.move_to_end(int(frame))
        meshes = {int(f): self.meshes[int(f)] for f in frames}
        while len(self.meshes) > self.max_cached_meshes:
            self.meshes.popitem(last=False)
        return meshes

    # * Persistence: one file per chunk (the depth written by its DA3 run + the bank after the update)

    def save(self, path: Path, frames, **extra) -> None:
        frames = [int(f) for f in frames]
        np.savez(
            path,
            frames=np.asarray(frames, dtype=np.int64),
            depth=np.stack([self.depth[f] for f in frames]) if frames else np.zeros((0, 1, 1), np.float32),
            bank=np.asarray(self.bank, dtype=np.int64),
            scene_scale=np.float64(self.scene_scale),
            **{k: np.asarray(v, dtype=np.int64) for k, v in extra.items()},
        )

    def load(self, path: Path) -> None:
        with np.load(path) as data:
            self.set_depth(data["frames"].astype(np.int64).tolist(), data["depth"])
            self.bank = data["bank"].astype(np.int64).tolist()
            self.scene_scale = float(data["scene_scale"])


# * FoV overlap

@torch.no_grad()
def fov_overlap(geometry: HistoryGeometry, sources, views, image_hw, device, cell: int = 16,
                point_stride: int = 4) -> np.ndarray:
    """[S, V] share of each view's cell x cell grid hit by the source frame's back-projected depth.

    A frustum-level overlap (no occlusion test): what part of the view the source frame has content for.
    """
    height, width = image_hw
    grid_h, grid_w = -(-height // cell), -(-width // cell)
    out = np.zeros((len(sources), len(views)), dtype=np.float32)
    if not len(sources) or not len(views):
        return out
    k = torch.as_tensor(geometry.intrinsics[list(views)], device=device)
    w2c = torch.as_tensor(geometry.extrinsics[list(views)], device=device)
    rows, cols = torch.meshgrid(torch.arange(0, height, point_stride, device=device),
                                torch.arange(0, width, point_stride, device=device), indexing="ij")
    ys, xs = rows.float(), cols.float()
    view_ids = torch.arange(len(views), device=device)[:, None]
    for i, source in enumerate(sources):
        depth = torch.as_tensor(geometry.depth[int(source)], device=device)[rows, cols]
        valid = torch.isfinite(depth) & (depth > 0)
        z = depth[valid]
        fx, fy, cx, cy = (float(v) for v in geometry.intrinsics[int(source)])
        points = torch.stack([(xs[valid] - cx) / fx * z, (ys[valid] - cy) / fy * z, z], dim=-1)
        c2w = torch.as_tensor(np.linalg.inv(geometry.extrinsics[int(source)]), device=device)
        points = points @ c2w[:3, :3].T + c2w[:3, 3]
        cam = torch.einsum("vij,pj->vpi", w2c[:, :3, :3], points) + w2c[:, None, :3, 3]  # [V, P, 3]
        depth_v = cam[..., 2]
        u = k[:, 0:1] * cam[..., 0] / depth_v.clamp(min=1e-6) + k[:, 2:3]
        v = k[:, 1:2] * cam[..., 1] / depth_v.clamp(min=1e-6) + k[:, 3:4]
        inside = (depth_v > 1e-3) & (u > -0.5) & (u < width - 0.5) & (v > -0.5) & (v < height - 0.5)
        cell_id = (torch.floor((v + 0.5) / cell).clamp(0, grid_h - 1) * grid_w
                   + torch.floor((u + 0.5) / cell).clamp(0, grid_w - 1)).long()
        hit = torch.zeros((len(views), grid_h * grid_w), dtype=torch.bool, device=device)
        hit[view_ids.expand_as(cell_id)[inside], cell_id[inside]] = True
        out[i] = hit.float().mean(dim=1).cpu().numpy()
    return out


# * Depth Anything 3

def select_da3_anchors(geometry: HistoryGeometry, current: list[int], target_frames, max_anchors: int, fov_thresh: float,
                       image_hw, device, first: int = 0, frame_stride: int = 4) -> list[int]:
    """Remaining bank frames related to the new keyframes or to the next target trajectory.

    The first frame (a condition of every chunk) always; then the bank frames covering >= fov_thresh of a new keyframe
    or target view, spaced by the bank's motion thresholds and ranked by that overlap, up to max_anchors. Empty in
    chunk 1, where no bank frame has depth yet.
    """
    current_set = set(current)
    remaining = [f for f in geometry.bank if f not in current_set and f in geometry.depth]
    if not remaining:
        return []
    views = list(current) + list(target_frames)[::frame_stride]
    overlap = dict(zip(remaining, fov_overlap(geometry, remaining, views, image_hw, device).max(axis=1).tolist()))
    keep = [first] if first in overlap else []
    related = geometry.space_by_motion([f for f in remaining if overlap[f] >= fov_thresh],
                                       geometry.rot_thresh, geometry.trans_thresh, fixed=keep)
    keep += sorted(related, key=lambda f: -overlap[f])[:max(max_anchors - len(keep), 0)]
    return sorted(keep)


def save_da3_glb(prediction, path: Path) -> None:
    """DA3's point cloud + camera export, written to `path` only."""
    from depth_anything_3.utils.export.glb import export_to_glb

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as export_dir:
        shutil.move(export_to_glb(prediction, export_dir, export_depth_vis=False), path)


@torch.no_grad()
def estimate_bank_depth(geometry: HistoryGeometry, da3_model, history_frames: np.ndarray, anchors: list[int],
                        current: list[int], device: str, process_res: int = 832, glb_path: Path | None = None) -> None:
    """DA3 (pose-conditioned, scale aligned to the trajectory poses) on [anchors, current]; the depth of every input
    frame is replaced."""
    started = time.time()
    inputs = list(anchors) + list(current)
    torch.cuda.empty_cache()
    prediction = da3_model.inference(
        image=[history_frames[f] for f in inputs],
        extrinsics=geometry.extrinsics[inputs].astype(np.float32),
        intrinsics=as_intrinsic_matrix(geometry.intrinsics[inputs]).astype(np.float32),
        align_to_input_ext_scale=True,
        process_res=process_res,
        process_res_method="upper_bound_resize",
    )
    depth = torch.as_tensor(np.asarray(prediction.depth, dtype=np.float32), device=device)[:, None]
    if tuple(depth.shape[-2:]) != tuple(history_frames.shape[1:3]):
        depth = F.interpolate(depth, size=tuple(history_frames.shape[1:3]), mode="bilinear", align_corners=False)
    if glb_path is not None:
        save_da3_glb(prediction, Path(glb_path))
    del prediction
    torch.cuda.empty_cache()
    geometry.set_depth(inputs, depth[:, 0].cpu().numpy())
    print(f"[DA3] {len(anchors)} anchors {anchors} + {len(current)} new keyframes {current} ({time.time() - started:.1f}s)",
          flush=True)


# * Condition frame selection

@torch.no_grad()
def saturated_greedy(vis: dict, base: list[int], candidates: list[int], num: int,
                     saturate_count: int) -> tuple[list[int], list[tuple[int, float]]]:
    """Greedy maximization of the saturated coverage  sum_p min(#selected frames seeing p, saturate_count).

    base frames are always in the set. Returns the picks (selection order) and their gains as a share of the target
    pixels. Stops early when no candidate adds anything.
    """
    shape = next(iter(vis.values())).shape
    device = next(iter(vis.values())).device
    top = torch.zeros((saturate_count, *shape), dtype=torch.float32, device=device)  # descending per pixel

    def insert(top, value):
        return torch.cat([top, value.float()[None]], dim=0).topk(saturate_count, dim=0).values

    for f in base:
        top = insert(top, vis[f])
    remaining, picked, gains = list(candidates), [], []
    while remaining and len(picked) < num:
        # Inserting a visibility map into the descending top-k only replaces its smallest entry where it exceeds it.
        values = torch.stack([(vis[f].float() - top[-1]).clamp(min=0).sum(dtype=torch.float64) for f in remaining])
        best = int(torch.argmax(values))
        gain = float(values[best])
        if gain <= 0:
            break
        pick = remaining.pop(best)
        picked.append(pick)
        gains.append((pick, gain / float(np.prod(shape))))
        top = insert(top, vis[pick])
    return picked, gains


def coarse_greedy_candidates(geometry: HistoryGeometry, base: list[int], candidates: list[int], target_frames,
                             max_candidates: int, saturate_count: int, image_hw, device, factor: int = 8,
                             frame_stride: int = 2) -> list[int]:
    """Shortlist for the full-resolution greedy: the same objective on low-res target views.

    Ranking by mean coverage would drop frames that only see what enters the view late in the chunk (their mean is low),
    although nothing else covers it; the marginal gain keeps them. Slots left once no candidate adds anything are filled
    by mean coverage.
    """
    targets = list(target_frames)[::frame_stride]
    token_hw = (image_hw[0] // factor, image_hw[1] // factor)
    k, e = token_intrinsics(geometry.intrinsics[targets], factor), geometry.extrinsics[targets]
    vis = {f: front_facing_visibility(mesh, k, e, token_hw, device)
           for f, mesh in geometry.build_meshes([*base, *candidates]).items()}
    picked, _ = saturated_greedy(vis, base, candidates, max_candidates, saturate_count)
    remaining = sorted((f for f in candidates if f not in picked), key=lambda f: -float(vis[f].float().mean()))
    return sorted(picked + remaining[:max_candidates - len(picked)])


def select_condition_frames(geometry: HistoryGeometry, chunk_start: int, target_frames: list[int], image_hw,
                            device: str, first: int = 0, num_last: int = 4, num_best: int = 4, saturate_count: int = 2,
                            max_candidates: int = 32, fov_thresh: float = 0.2, rot_thresh: float = 2.0,
                            trans_thresh: float = 0.02, fov_stride: int = 2) -> tuple[list[int], dict, dict]:
    """[first, best (sorted), last] for target_frames from the history bank, the target visibility and the local mesh
    of every candidate."""
    started = time.time()
    last = list(range(chunk_start - num_last, chunk_start))
    missing = [f for f in [first, *last] if f not in geometry.depth]
    if missing:
        raise RuntimeError(f"first / last frames {missing} have no depth; they must be bank frames updated by DA3")

    # a. Candidates: bank frames covering >= fov_thresh of a target view, without repeated views
    pool = [f for f in geometry.bank if f != first and f not in last]
    overlap = dict(zip(pool, fov_overlap(geometry, pool, list(target_frames)[::fov_stride], image_hw, device)
                       .max(axis=1).tolist()))
    in_fov = [f for f in pool if overlap[f] >= fov_thresh]
    candidates = geometry.space_by_motion(in_fov, rot_thresh, trans_thresh, fixed=[first, *last])
    if len(candidates) < num_best:  # too few: the best-overlapping remaining bank frames
        rest = sorted((f for f in pool if f not in candidates), key=lambda f: -overlap[f])
        candidates = sorted(candidates + rest[:num_best - len(candidates)])
    if len(candidates) > max_candidates:
        candidates = coarse_greedy_candidates(geometry, [first, *last], candidates, target_frames, max_candidates,
                                              saturate_count, image_hw, device)
    print(f"[select] bank {len(pool)} -> target FoV >= {fov_thresh:.0%}: {len(in_fov)} -> {len(candidates)} candidates "
          f"{candidates} ({time.time() - started:.1f}s)", flush=True)

    # b. Target visibility of every local mesh (front-facing faces only, no depth test across meshes)
    mesh_frames = [first] + candidates + last
    meshes = geometry.build_meshes(mesh_frames)
    k_target, e_target = geometry.intrinsics[target_frames], geometry.extrinsics[target_frames]
    vis = {f: front_facing_visibility(meshes[f], k_target, e_target, image_hw, device) for f in mesh_frames}

    # c. Greedy best frames
    best, gains = saturated_greedy(vis, [first, *last], candidates, num_best, saturate_count)
    if len(best) < num_best:  # nothing left to gain: fill with the best-covering remaining candidates
        coverage = {f: float(vis[f].float().mean()) for f in candidates}
        best += sorted((f for f in candidates if f not in best), key=lambda f: -coverage[f])[:num_best - len(best)]
    condition = [first] + sorted(best) + last
    counts = sum(vis[f].to(torch.int16) for f in condition).cpu().numpy().astype(np.uint8)
    print("[select] greedy picks (frame: gain) " + ", ".join(f"{f}:{g:.1%}" for f, g in gains)
          + f" | condition {condition} | coverage {summarize_counts(counts)} ({time.time() - started:.1f}s)", flush=True)
    return condition, vis, meshes


# * Geometric consistency of the condition frames -> warp correspondence filter
# The local meshes stay as they are; only the correspondences built from them are filtered. Consistency is judged in
# the target view, where an inconsistent condition puts the same content at a second place: a small depth error of a
# surface close to a condition camera becomes a large shift in a target view far from it.

@torch.no_grad()
def condition_consistency_votes(geometry: HistoryGeometry, condition: list[int], points: torch.Tensor,
                                valid: torch.Tensor, k_token: torch.Tensor, e_target: torch.Tensor, token_tol: float,
                                depth_margin: float, radius: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """Agree / conflict votes of the other condition frames on the surface point behind every correspondence.

    points [N, T, h, w, 3]: world point X of condition n's mesh on the center ray of target token (t, y, x), valid
    [N, T, h, w]; k_token [T, 4] / e_target [T, 4, 4] the target token cameras. X is projected into condition j
    (another frame) at depth z; each depth of j's (2r + 1)^2 pixel neighborhood there gives j's own surface point Y on
    that ray, reprojected into target view t:
      agree     some Y lands within token_tol tokens of (x, y): j puts the same content at the same target token
      conflict  otherwise, when the two frames contradict each other's free space (margin depth_margin):
                X in front of every Y (j saw past X), or X behind j's surface while that surface, projected into n, lies
                in front of n's depth there (n saw past Y): the same surface at two depths, not an occlusion
    No vote when X is outside j's image or next to j's invalid depth, or when X is behind Y and Y is hidden from n
    too (occluded in j). Returns (agree, conflict) int16 counts [N, T, h, w].
    """
    device = valid.device
    agree = torch.zeros(valid.shape, dtype=torch.int16, device=device)
    conflict = torch.zeros_like(agree)
    height, width = geometry.depth[int(condition[0])].shape
    r = torch.arange(-radius, radius + 1, device=device)
    offsets = torch.stack(torch.meshgrid(r, r, indexing="ij"), dim=-1).view(-1, 2)  # [K, 2] (du, dv)
    center = len(offsets) // 2

    def camera(frame):
        depth = torch.as_tensor(geometry.depth[int(frame)], device=device)
        w2c = torch.as_tensor(geometry.extrinsics[int(frame)], device=device)
        return depth, w2c, tuple(float(v) for v in geometry.intrinsics[int(frame)])

    def project(points_world, w2c, k):
        cam = points_world @ w2c[:3, :3].T + w2c[:3, 3]
        z = cam[..., 2]
        u = torch.round(k[0] * cam[..., 0] / z.clamp(min=1e-6) + k[2]).long()
        v = torch.round(k[1] * cam[..., 1] / z.clamp(min=1e-6) + k[3]).long()
        return z, u, v, (z > 1e-3) & (u >= 0) & (u < width) & (v >= 0) & (v < height)

    def neighbors(depth, u, v):
        qu = (u[None] + offsets[:, 0, None]).clamp(0, width - 1)  # [K, P]
        qv = (v[None] + offsets[:, 1, None]).clamp(0, height - 1)
        return qu, qv, depth[qv, qu]

    for n, frame_n in enumerate(condition):
        index = torch.nonzero(valid[n])  # [P, 3] (t, y, x)
        if not len(index):
            continue
        t, ty, tx = index.unbind(-1)
        x_world = points[n][valid[n]]
        k_t, r_t, c_t = k_token[t], e_target[t, :3, :3], e_target[t, :3, 3]
        depth_n, w2c_n, k_n = camera(frame_n)
        for frame_j in condition:
            if int(frame_j) == int(frame_n):
                continue
            depth_j, w2c_j, k_j = camera(frame_j)
            z, u, v, inside = project(x_world, w2c_j, k_j)
            qu, qv, d = neighbors(depth_j, u, v)
            ray = torch.stack([(qu.float() - k_j[2]) / k_j[0], (qv.float() - k_j[3]) / k_j[1], torch.ones_like(d)], dim=-1)
            y_world = (ray * d[..., None] - w2c_j[:3, 3]) @ w2c_j[:3, :3]  # [K, P, 3]
            y_target = torch.einsum("pij,kpj->kpi", r_t, y_world) + c_t[None]
            yz = y_target[..., 2]
            yu = k_t[:, 0] * y_target[..., 0] / yz.clamp(min=1e-6) + k_t[:, 2]
            yv = k_t[:, 1] * y_target[..., 1] / yz.clamp(min=1e-6) + k_t[:, 3]
            close = (d > 0) & (yz > 1e-3) & ((yu - tx) ** 2 + (yv - ty) ** 2 <= token_tol ** 2)
            known = inside & (d > 0).all(dim=0)
            agrees = inside & close.any(dim=0)
            in_free_space_of_j = z < (1 - depth_margin) * d.amin(dim=0)

            # X behind j's surface: does n see past j's surface point (center pixel) there?
            behind = known & ~agrees & (z > (1 + depth_margin) * d.amax(dim=0))
            zn, un, vn, inside_n = project(y_world[center], w2c_n, k_n)
            dn = neighbors(depth_n, un, vn)[2]
            j_in_free_space_of_n = inside_n & (dn > 0).all(dim=0) & (zn < (1 - depth_margin) * dn.amin(dim=0))

            conflicts = known & ~agrees & (in_free_space_of_j | (behind & j_in_free_space_of_n))
            agree[n][valid[n]] += agrees.to(torch.int16)
            conflict[n][valid[n]] += conflicts.to(torch.int16)
    return agree, conflict


@torch.no_grad()
def filter_warp_correspondence_by_consistency(geometry: HistoryGeometry, condition: list[int], meshes: dict,
                                              condition_warp_corres: torch.Tensor, target_frames, image_hw,
                                              downsample_factor: int, device: str, token_tol: float = 1.0,
                                              depth_margin: float = 0.03, min_score: float = 0.5,
                                              min_best_score: float = 0.34) -> tuple[torch.Tensor, dict]:
    """Drop the warp correspondences whose condition geometry the other condition frames contradict.

    A correspondence of condition n at target token (t, y, x) stands for the surface point of mesh n on that token's
    center ray. The other condition frames vote on it (condition_consistency_votes); its score is
    agree / (agree + conflict). A point no other condition observes keeps score 1, so it is never filtered. Where a
    token's correspondences are poorly consistent (some score < min_score), only those with score >= min_score are kept,
    or the best-scoring ones when none reaches it, unless even the best is below min_best_score (every source
    contradicted by most views that observe it, e.g. floaters stretched from an eave to the sky): then the token keeps
    no correspondence.

    condition_warp_corres [N, T, h, w, 3] (condition, source x, source y), -1 = none. Returns the filtered copy and
    per-token statistics.
    """
    token_hw = (image_hw[0] // downsample_factor, image_hw[1] // downsample_factor)
    k_token = token_intrinsics(geometry.intrinsics[list(target_frames)], downsample_factor)
    e_target = geometry.extrinsics[list(target_frames)]
    corres = torch.as_tensor(condition_warp_corres, device=device)
    valid = corres[..., 0] >= 0  # [N, T, h, w]

    depth = torch.zeros(valid.shape, dtype=torch.float32, device=device)
    for n, frame in enumerate(condition):
        if meshes[frame] is not None:
            depth[n] = rasterize_mesh_to_views(meshes[frame], k_token, e_target, *token_hw, device=device,
                                               return_torch=True)["depth"]
    checked = valid & (depth > 0)
    k = torch.as_tensor(k_token, device=device)
    e = torch.as_tensor(e_target, device=device)
    ys, xs = torch.meshgrid(torch.arange(token_hw[0], device=device, dtype=torch.float32),
                            torch.arange(token_hw[1], device=device, dtype=torch.float32), indexing="ij")
    rays = torch.stack([(xs[None] - k[:, 2, None, None]) / k[:, 0, None, None],
                        (ys[None] - k[:, 3, None, None]) / k[:, 1, None, None],
                        torch.ones((len(k), *token_hw), device=device)], dim=-1)  # [T, h, w, 3]
    cam = rays[None] * depth[..., None] - e[None, :, None, None, :3, 3]  # target camera point - t, [N, T, h, w, 3]
    points = torch.einsum("tji,nthwj->nthwi", e[:, :3, :3], cam)  # R^T (X_cam - t)

    agree, conflict = condition_consistency_votes(geometry, condition, points, checked, k, e, token_tol, depth_margin)
    observed = agree + conflict
    score = torch.where(observed > 0, agree.float() / observed.clamp(min=1).float(), torch.ones_like(depth))
    score = torch.where(checked, score, torch.where(valid, torch.ones_like(score), torch.full_like(score, -1.0)))

    poor = (valid & (score < min_score)).any(dim=0)  # [T, h, w]
    good = valid & (score >= min_score)
    best = valid & (score >= score.amax(dim=0, keepdim=True)) & (score >= min_best_score)
    fallback = poor & ~good.any(dim=0)
    keep = torch.where(poor[None], torch.where(fallback[None], best, good), valid)
    dropped = valid & ~keep
    filtered = corres.clone()
    filtered[dropped] = -1

    stats = {
        "count_before": valid.sum(dim=0).cpu().numpy().astype(np.uint8),
        "count_after": keep.sum(dim=0).cpu().numpy().astype(np.uint8),
        "summary": (f"poorly consistent tokens {poor.float().mean():.1%} (none consistent: {fallback.float().mean():.1%}), "
                    f"dropped {int(dropped.sum())} / {int(valid.sum())} correspondences"),
    }
    return filtered, stats


# * Subsequent chunk inputs

def build_subsequent_chunk_inputs(
    geometry: HistoryGeometry,
    history_frames: np.ndarray,
    chunk_start: int,
    target_frames: list[int],
    da3_model,
    device: str = "cuda",
    num_last: int = 4,
    num_best: int = 4,
    saturate_count: int = 2,
    max_candidates: int = 32,
    min_keyframes: int = 16,
    keyframe_stride: int = 4,
    fov_thresh: float = 0.2,
    da3_max_anchors: int = 64,
    da3_process_res: int = 832,
    downsample_factor: int = 16,
    temporal_factor: int = 4,
    geo_filter: bool = False,
    vis_dir: Path | None = None,
) -> dict:
    """History = frames [0, chunk_start) of history_frames, target = target_frames.

    The frames generated after the latest bank frame (the previous chunk) contribute their keyframes to the bank, DA3
    re-estimates them together with the related bank frames, then the condition frames are selected from the bank.
    geo_filter: keep only the geometrically consistent condition sources in the warp correspondence.
    vis_dir: receives the DA3 point cloud (scene_da3.glb) and the condition meshes / depth (conditions/).
    """
    started = time.time()
    image_hw = history_frames.shape[1:3]
    if len(target_frames) % temporal_factor:
        raise ValueError(f"{len(target_frames)} target frames is not a multiple of the temporal factor {temporal_factor}")

    # 1. History bank <- keyframes of the latest generated chunk
    new_frames = list(range(geometry.bank[-1] + 1, chunk_start))
    keyframes = []
    if new_frames:
        scale = geometry.motion_scale()
        keyframes, factor = geometry.select_keyframes(new_frames, num_last, min_keyframes, stride=keyframe_stride)
        geometry.bank += keyframes
        print(f"[bank] frames [{new_frames[0]}, {new_frames[-1]}]: +{len(keyframes)} keyframes (rot "
              f"{geometry.rot_thresh * factor:.2f} deg / trans {geometry.trans_thresh * factor:.4f} x depth {scale:.2f}) "
              f"-> {len(geometry.bank)} bank frames", flush=True)

    # 2. DA3 on [anchors, new keyframes] (+ frame 0 in chunk 1); all their depth is updated
    current = [f for f in geometry.bank if f not in geometry.depth]
    anchors = []
    if current:
        anchors = select_da3_anchors(geometry, current, target_frames, da3_max_anchors, fov_thresh, image_hw, device)
        estimate_bank_depth(geometry, da3_model, history_frames, anchors, current, device, process_res=da3_process_res,
                            glb_path=Path(vis_dir) / "scene_da3.glb" if vis_dir is not None else None)

    # 3. Candidates (FoV + motion spacing) -> target visibility -> greedy best frames: [first, best (sorted), last]
    condition, vis, meshes = select_condition_frames(
        geometry, chunk_start, target_frames, image_hw, device, num_last=num_last, num_best=num_best,
        saturate_count=saturate_count, max_candidates=max_candidates, fov_thresh=fov_thresh,
        rot_thresh=geometry.rot_thresh, trans_thresh=geometry.trans_thresh,
    )
    counts = sum(vis[f].to(torch.int16) for f in condition).cpu().numpy().astype(np.uint8)

    # 4. History-to-target token correspondence
    k_target, e_target = geometry.intrinsics[target_frames], geometry.extrinsics[target_frames]
    condition_warp_corres = torch.stack([
        condition_warp_correspondence(meshes[frame], local, geometry.intrinsics[frame], geometry.extrinsics[frame],
                                      k_target, e_target, vis[frame], image_hw, downsample_factor, device)
        for local, frame in enumerate(condition)
    ])  # [N_condition, T, h, w, 3]
    geo_filter_stats = None
    if geo_filter:
        condition_warp_corres, geo_filter_stats = filter_warp_correspondence_by_consistency(
            geometry, condition, meshes, condition_warp_corres, target_frames, image_hw, downsample_factor, device,
        )
        print(f"[geo filter] {geo_filter_stats['summary']}", flush=True)
    condition_warp_corres = condition_warp_corres.cpu().numpy()
    warp_corres = group_warp_correspondence(condition_warp_corres, temporal_factor)
    del vis
    torch.cuda.empty_cache()
    print(f"[select] warp correspondence {summarize_warp_correspondence(warp_corres)} ({time.time() - started:.1f}s)",
          flush=True)

    if vis_dir is not None:
        with ThreadPoolExecutor(max_workers=len(condition)) as pool:
            list(pool.map(lambda item: save_condition_geometry(
                Path(vis_dir) / "conditions", item[0], history_frames[item[1]], geometry.depth[item[1]],
                geometry.intrinsics[item[1]], geometry.extrinsics[item[1]],
            ), enumerate(condition)))

    return {
        "condition_frame_indices": np.asarray(condition, dtype=np.int64),
        "generation_frame_indices": np.asarray(target_frames, dtype=np.int64),
        "warp_corres": warp_corres,
        "frame_rope_indices": frame_rope_indices(len(condition), num_last, len(target_frames) // temporal_factor),
        "updated_frames": anchors + current,
        "keyframes": keyframes,
        "anchors": anchors,
        # visualization only
        "condition_warp_corres": condition_warp_corres,
        "condition_depths": np.stack([geometry.depth[f] for f in condition]),
        "visibility_counts": counts,
        "geo_filter": geo_filter_stats,
    }
