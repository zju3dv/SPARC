from __future__ import annotations

import threading

import numpy as np
import torch
import trimesh

import nvdiffrast.torch as dr


# * Camera conventions: OpenCV, x right / y down / z forward, extrinsics are W2C.

def as_homogeneous44(extrinsics) -> np.ndarray:
    """(3, 4) / (4, 4) / (N, 3, 4) / (N, 4, 4) -> (..., 4, 4) float32."""
    e = np.asarray(extrinsics, dtype=np.float32)
    if e.shape[-2:] == (4, 4):
        return e
    if e.shape[-2:] == (3, 4):
        out = np.broadcast_to(np.eye(4, dtype=np.float32), e.shape[:-2] + (4, 4)).copy()
        out[..., :3, :4] = e
        return out
    raise ValueError(f"extrinsics must be (..., 3, 4) or (..., 4, 4), got {e.shape}")


def as_intrinsic_matrix(intrinsics) -> np.ndarray:
    """(4,) / (N, 4) fx, fy, cx, cy or (3, 3) / (N, 3, 3) -> (..., 3, 3) float32."""
    k = np.asarray(intrinsics, dtype=np.float32)
    if k.shape[-2:] == (3, 3):
        return k
    if k.shape[-1] == 4:
        out = np.zeros(k.shape[:-1] + (3, 3), dtype=np.float32)
        out[..., 0, 0], out[..., 1, 1] = k[..., 0], k[..., 1]
        out[..., 0, 2], out[..., 1, 2] = k[..., 2], k[..., 3]
        out[..., 2, 2] = 1.0
        return out
    raise ValueError(f"intrinsics must be (..., 4) or (..., 3, 3), got {k.shape}")


def camera_center(extrinsics) -> np.ndarray:
    w2c = as_homogeneous44(extrinsics)
    return (-w2c[..., :3, :3].swapaxes(-1, -2) @ w2c[..., :3, 3:])[..., 0]


def depth_to_world_points(depth, intrinsics, extrinsics) -> np.ndarray:
    """[H, W] depth -> [H, W, 3] world points; pixel (row v, col u) sits at image coordinate (u, v)."""
    depth = np.asarray(depth, dtype=np.float32)
    height, width = depth.shape
    k = as_intrinsic_matrix(intrinsics)
    w2c = as_homogeneous44(extrinsics)

    v, u = np.meshgrid(np.arange(height, dtype=np.float32), np.arange(width, dtype=np.float32), indexing="ij")
    x = (u - k[0, 2]) / k[0, 0] * depth
    y = (v - k[1, 2]) / k[1, 1] * depth
    points_cam = np.stack([x, y, depth], axis=-1)

    rot_c2w = w2c[:3, :3].T
    return ((points_cam - w2c[:3, 3]) @ rot_c2w.T).astype(np.float32)


def _masked_gradient(points: np.ndarray, valid: np.ndarray, axis: int) -> np.ndarray:
    """Central difference along axis, falling back to one-sided differences next to invalid pixels."""
    n = points.shape[axis]
    fwd = np.zeros_like(points)
    bwd = np.zeros_like(points)
    valid_fwd = np.zeros_like(valid)
    valid_bwd = np.zeros_like(valid)

    head = [slice(None)] * 2
    tail = [slice(None)] * 2
    head[axis], tail[axis] = slice(0, n - 1), slice(1, n)
    head, tail = tuple(head), tuple(tail)

    diff = points[tail] - points[head]
    pair_valid = valid[tail] & valid[head]
    fwd[head], valid_fwd[head] = diff, pair_valid
    bwd[tail], valid_bwd[tail] = diff, pair_valid

    both = (valid_fwd & valid_bwd)[..., None]
    grad = np.where(both, 0.5 * (fwd + bwd), np.where(valid_fwd[..., None], fwd, bwd))
    grad[~(valid_fwd | valid_bwd)] = 0.0
    return grad


def estimate_normals(points_world: np.ndarray, valid_mask: np.ndarray, cam_center: np.ndarray) -> np.ndarray:
    """Per-pixel world-space normals from the point-map gradients, oriented towards the camera.

    Pixels without a valid neighbor in both image directions get a zero normal.
    """
    du = _masked_gradient(points_world, valid_mask, axis=1)
    dv = _masked_gradient(points_world, valid_mask, axis=0)
    normals = np.cross(du, dv)
    norm = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = np.where(norm > 1e-12, normals / np.maximum(norm, 1e-12), 0.0)

    to_camera = cam_center[None, None, :] - points_world
    flip = np.sum(normals * to_camera, axis=-1) < 0
    normals[flip] *= -1.0
    normals[~valid_mask] = 0.0
    return normals.astype(np.float32)


def grid_triangles(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two triangles per 2x2 block of valid pixels; returns faces into the masked vertex list and the id map."""
    height, width = mask.shape
    vertex_ids = np.full((height, width), -1, dtype=np.int64)
    vertex_ids[mask] = np.arange(int(mask.sum()))
    if height < 2 or width < 2:
        return np.zeros((0, 3), dtype=np.int64), vertex_ids

    v00 = vertex_ids[:-1, :-1]
    v01 = vertex_ids[:-1, 1:]
    v10 = vertex_ids[1:, :-1]
    v11 = vertex_ids[1:, 1:]
    mask_a = (v00 >= 0) & (v01 >= 0) & (v11 >= 0)
    mask_b = (v00 >= 0) & (v11 >= 0) & (v10 >= 0)
    faces = np.concatenate(
        [
            np.stack([v00[mask_a], v01[mask_a], v11[mask_a]], axis=1),
            np.stack([v00[mask_b], v11[mask_b], v10[mask_b]], axis=1),
        ],
        axis=0,
    )
    return faces, vertex_ids


def orient_faces_towards(vertices: np.ndarray, faces: np.ndarray, cam_center: np.ndarray) -> np.ndarray:
    """Swap the winding of faces whose geometric normal points away from cam_center."""
    if faces.shape[0] == 0:
        return faces
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)
    to_camera = cam_center[None, :] - (v0 + v1 + v2) / 3.0
    flip = np.sum(face_normals * to_camera, axis=-1) < 0
    faces = faces.copy()
    faces[flip] = faces[flip][:, [0, 2, 1]]
    return faces


def depth_frame_to_mesh(
    depth,
    intrinsics,
    extrinsics,
    image=None,
    normal=None,
    valid_mask=None,
    max_depth_jump_ratio: float | None = 0.05,
) -> trimesh.Trimesh | None:
    """World-space triangle mesh of one depth frame (one vertex per valid pixel).

    Args:
        depth: [H, W] depth along the camera z axis.
        intrinsics: (3, 3) or fx, fy, cx, cy.
        extrinsics: (3, 4) / (4, 4) OpenCV W2C.
        image: optional [H, W, 3] RGB (uint8 or float in [0, 1]) for vertex colors.
        normal: optional [H, W, 3] per-pixel normals in the OpenCV camera frame (e.g. MoGe output);
            rotated to world space and flipped to face the camera. Estimated from depth when None.
        valid_mask: optional [H, W] bool, combined with depth > 0 and finite.
        max_depth_jump_ratio: drop triangles whose depth range exceeds this fraction of their min depth.

    Faces are wound so that their normals face the source camera, and vertex normals come from
    `normal` or, when it is None, the point-map gradients. Returns None when no triangle survives.
    """
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError(f"depth must be [H, W], got {depth.shape}")
    mask = np.isfinite(depth) & (depth > 0)
    if valid_mask is not None:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.shape != depth.shape:
            raise ValueError(f"valid_mask {valid_mask.shape} does not match depth {depth.shape}")
        mask &= valid_mask

    w2c = as_homogeneous44(extrinsics)
    center = camera_center(w2c)
    points = depth_to_world_points(np.where(mask, depth, 0.0), intrinsics, w2c)
    if normal is None:
        normals = estimate_normals(points, mask, center)
    else:
        normal = np.nan_to_num(np.asarray(normal, dtype=np.float32))
        if normal.shape != depth.shape + (3,):
            raise ValueError(f"normal {normal.shape} does not match depth {depth.shape}")
        normals = normal @ w2c[:3, :3]
        normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)
        flip = np.sum(normals * (center - points), axis=-1) < 0
        normals[flip] *= -1.0

    faces, _ = grid_triangles(mask)
    vertices = points[mask]
    if max_depth_jump_ratio is not None and faces.shape[0] > 0:
        tri_depth = depth[mask][faces]
        d_min, d_max = tri_depth.min(axis=1), tri_depth.max(axis=1)
        faces = faces[(d_max - d_min) <= max_depth_jump_ratio * d_min]
    if faces.shape[0] == 0:
        return None
    faces = orient_faces_towards(vertices, faces, center)

    vertex_colors = None
    if image is not None:
        image = np.asarray(image)
        if image.shape[:2] != depth.shape:
            raise ValueError(f"image {image.shape[:2]} does not match depth {depth.shape}")
        colors = image[..., :3][mask]
        if not np.issubdtype(colors.dtype, np.integer):
            colors = np.clip(colors * 255.0, 0, 255)
        vertex_colors = colors.astype(np.uint8)

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=vertex_colors, process=False)
    mesh.vertex_normals = normals[mask]
    return mesh


# * Rasterize a mesh onto OpenCV views with nvdiffrast

_GLCTX_BY_DEVICE: dict[str, dr.RasterizeCudaContext] = {}
_GLCTX_LOCK = threading.Lock()


def _get_rasterize_context(device) -> dr.RasterizeCudaContext:
    key = str(torch.device(device))
    with _GLCTX_LOCK:
        if key not in _GLCTX_BY_DEVICE:
            _GLCTX_BY_DEVICE[key] = dr.RasterizeCudaContext(device=key)
        return _GLCTX_BY_DEVICE[key]


def _mesh_tensors(mesh, device):
    if isinstance(mesh, trimesh.Trimesh):
        verts, faces = mesh.vertices, mesh.faces
        colors = mesh.visual.vertex_colors if mesh.visual.kind == "vertex" else None
        colors = None if colors is None else np.asarray(colors)[:, :3] / 255.0
    else:
        verts, faces = mesh[0], mesh[1]
        colors = mesh[2] if len(mesh) > 2 else None

    def to_tensor(x, dtype):
        return torch.as_tensor(x if torch.is_tensor(x) else np.asarray(x), dtype=dtype, device=device).contiguous()

    return (
        to_tensor(verts, torch.float32),
        to_tensor(faces, torch.int32),
        None if colors is None else to_tensor(colors, torch.float32),
    )


@torch.no_grad()
def rasterize_mesh_to_views(
    mesh,
    intrinsics,
    extrinsics,
    height: int,
    width: int,
    device: str = "cuda",
    near: float = 1e-2,
    far_scale: float = 1.5,
    normal_eps: float = 1e-5,
    invalidate_backface: bool = True,
    return_color: bool = False,
    return_torch: bool = False,
    view_batch: int = 24,
) -> dict:
    """Rasterize a mesh into N OpenCV views and report, per pixel, which face is visible.

    Args:
        mesh: trimesh.Trimesh, or (vertices [V, 3], faces [F, 3][, vertex_colors [V, 3] in [0, 1]]).
        intrinsics: (N, 3, 3) or (N, 4) fx, fy, cx, cy, in the [height, width] pixel grid.
        extrinsics: (N, 3, 4) / (N, 4, 4) OpenCV W2C.
        invalidate_backface: drop pixels whose face normal points away from the viewing camera,
            i.e. dot(face_normal, surface - camera_center) > normal_eps. Faces built by
            depth_frame_to_mesh face their source camera, so this removes surfaces seen from behind.

    Returns dict (top-down image order, aligned with OpenCV / numpy images):
        face_id [N, H, W] int32, -1 where nothing valid is visible
        mask    [N, H, W] bool
        depth   [N, H, W] float32 camera-z, 0 where invalid
        color   [N, H, W, 3] float32 in [0, 1] (only with return_color)
    """
    glctx = _get_rasterize_context(device)
    H, W = int(height), int(width)
    verts, faces, vcol = _mesh_tensors(mesh, device)

    K = torch.as_tensor(as_intrinsic_matrix(intrinsics), device=device)
    E = torch.as_tensor(as_homogeneous44(extrinsics), device=device)
    if K.ndim == 2:
        K, E = K[None], E[None]
    if K.shape[0] != E.shape[0]:
        raise ValueError(f"intrinsics N={K.shape[0]} but extrinsics N={E.shape[0]}")
    N = E.shape[0]

    face_normals = None
    if invalidate_backface and faces.shape[0] > 0:
        f = faces.long()
        v0, v1, v2 = verts[f[:, 0]], verts[f[:, 1]], verts[f[:, 2]]
        face_normals = torch.nn.functional.normalize(torch.cross(v1 - v0, v2 - v0, dim=-1), dim=-1)

    out = {
        "face_id": torch.full((N, H, W), -1, dtype=torch.int32, device=device),
        "mask": torch.zeros((N, H, W), dtype=torch.bool, device=device),
        "depth": torch.zeros((N, H, W), dtype=torch.float32, device=device),
    }
    if return_color:
        out["color"] = torch.zeros((N, H, W, 3), dtype=torch.float32, device=device)
    if faces.shape[0] == 0:
        return out if return_torch else {k: v.cpu().numpy() for k, v in out.items()}

    for s in range(0, N, view_batch):
        k, e = K[s:s + view_batch], E[s:s + view_batch]
        R, t = e[:, :3, :3], e[:, :3, 3]
        v_cam = torch.einsum("nij,vj->nvi", R, verts) + t[:, None, :]
        x, y, z = v_cam.unbind(-1)
        w = torch.where(z.abs() < 1e-6, torch.full_like(z, 1e-6), z)

        # Pixel (col u, row v) is centered at image coordinate (u, v), nvdiffrast samples at (u + 0.5, v + 0.5).
        fx, fy = k[:, 0, 0:1], k[:, 1, 1:2]
        cx, cy = k[:, 0, 2:3] + 0.5, k[:, 1, 2:3] + 0.5
        clip_x = (2.0 * fx * x + (2.0 * cx - W) * w) / W
        clip_y = (-2.0 * fy * y + (H - 2.0 * cy) * w) / H

        in_front = z > near
        z_max = torch.where(in_front, z, torch.full_like(z, -float("inf"))).max(dim=1, keepdim=True).values
        z_far = torch.where(
            in_front.any(dim=1, keepdim=True),
            torch.clamp(z_max * far_scale, min=near * 10.0),
            torch.full_like(z_max, near * 10.0),
        )
        a = (z_far + near) / (z_far - near)
        b = -2.0 * z_far * near / (z_far - near)
        clip = torch.stack([clip_x, clip_y, a * w + b, w], dim=-1).contiguous()

        attrs = [z[..., None]]
        if return_color:
            attrs.append((vcol if vcol is not None else torch.zeros_like(verts))[None].expand(len(k), -1, -1))
        if face_normals is not None:
            attrs.append(v_cam)

        # nvdiffrast buffers are bottom-up; flip to top-down after interpolation.
        rast, _ = dr.rasterize(glctx, clip, faces, resolution=[H, W])
        attr, _ = dr.interpolate(torch.cat(attrs, dim=-1).contiguous(), rast, faces)
        rast, attr = torch.flip(rast, dims=[1]), torch.flip(attr, dims=[1])
        face_id = rast[..., 3].long() - 1
        mask = face_id >= 0
        depth = attr[..., 0]

        if face_normals is not None:
            point_cam = attr[..., -3:]
            normal_cam = torch.einsum("nij,nhwj->nhwi", R, face_normals[face_id.clamp(min=0)])
            backface = torch.sum(normal_cam * point_cam, dim=-1) > normal_eps
            mask &= ~backface

        sl = slice(s, s + len(k))
        out["mask"][sl] = mask
        out["face_id"][sl] = torch.where(mask, face_id, torch.full_like(face_id, -1)).int()
        out["depth"][sl] = depth * mask
        if return_color:
            out["color"][sl] = attr[..., 1:4] * mask[..., None]

    if return_torch:
        return out
    return {k: v.cpu().numpy() for k, v in out.items()}
