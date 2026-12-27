"""Embodied AI 3D spatial intelligence: tabletop 6-DoF grasp synthesis & mobile BEV navigation.

All geometry operates in metric camera coordinates (millimeters):
    +X right, +Y down, +Z forward (right-handed pinhole frame).

Designed for real-time (<25 ms) vectorized execution on Orbbec Astra Pro RGB-D streams
with deterministic RANSAC, 2D in-plane connected-component clustering with height-cliff
separation, bilateral gripper clearance verification, dual-mode floor-aware/ray-cast
Bird's-Eye View occupancy mapping, 120-ray virtual 2D LiDAR, acoustic DOA grounding,
and VLA-ready scene graph export.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, fields
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from orbbec_pro.pointcloud import colorize_depth, depth_to_pointcloud
from orbbec_pro.types import (
    CameraIntrinsics,
    DeviceTelemetry,
    SoundDOA,
    StereoExtrinsics,
    SyncedFrameBundle,
)

# Occupancy grid semantic class IDs (uint8)
BEV_UNKNOWN: int = 0
BEV_FREE_SPACE: int = 1
BEV_OBSTACLE: int = 2
BEV_OVERHANG_HAZARD: int = 3

# Palette (OpenCV BGR)
_BG_SLATE_BGR = (34, 22, 16)
_HUD_DARK_BGR = (24, 16, 12)
_TEXT_WHITE_BGR = (244, 246, 248)
_TEXT_MUTED_BGR = (182, 176, 166)
_CYAN_BGR = (245, 215, 48)
_GREEN_BGR = (96, 226, 84)
_AMBER_BGR = (52, 188, 250)
_RED_BGR = (74, 82, 244)
_MAGENTA_BGR = (210, 105, 245)
_TEAL_GRID_BGR = (115, 105, 58)


# ---------------------------------------------------------------------------
# Structured Dataclasses (JSON-serializable via dataclasses.fields)
# ---------------------------------------------------------------------------


@dataclass
class SupportPlane3D:
    """Dominant 3D support surface (tabletop, floor, or workbench) in metric camera frame."""

    normal_xyz: tuple[float, float, float]
    offset_d_mm: float
    inlier_count: int
    inlier_ratio: float
    inlier_rms_mm: float
    camera_tilt_deg: float
    plane_distance_mm: float


@dataclass
class GraspCandidate6DoF:
    """3D Oriented Bounding Box & parallel-jaw 6-DoF grasp synthesis for one segmented object."""

    object_id: int
    centroid_xyz_mm: tuple[float, float, float]
    dimensions_lwh_mm: tuple[float, float, float]
    volume_cm3: float
    point_count: int
    mean_rgb: tuple[int, int, int]
    grasp_center_xyz_mm: tuple[float, float, float]
    approach_vector_xyz: tuple[float, float, float]
    jaw_axis_xyz: tuple[float, float, float]
    rpy_deg: tuple[float, float, float]
    jaw_opening_mm: float
    graspable: bool
    clearance_ok: bool
    quality_score: float
    obb_corners_xyz_mm: list[tuple[float, float, float]]


@dataclass
class TabletopGraspResult:
    """Complete tabletop segmentation & ranked 6-DoF grasp plan."""

    plane: SupportPlane3D | None
    objects: list[GraspCandidate6DoF]
    best_grasp_id: int | None
    processing_ms: float


@dataclass
class AudioGroundedTarget3D:
    """Acoustic Direction-of-Arrival ray fused with 3D metric geometry."""

    azimuth_deg: float
    confidence: float
    matched_xyz_mm: tuple[float, float, float] | None
    matched_object_id: int | None
    angular_error_deg: float | None


@dataclass
class NavigationBEVResult:
    """2.5D Bird's-Eye View occupancy grid, 120-ray virtual LiDAR, and corridor guidance."""

    grid_size_cells: tuple[int, int]
    cell_size_mm: float
    occupancy_grid: NDArray[np.uint8]
    virtual_lidar_angles_deg: list[float]
    virtual_lidar_ranges_mm: list[float]
    min_obstacle_distance_mm: float | None
    best_heading_deg: float
    max_clear_corridor_mm: float
    safety_status: str
    free_area_m2: float
    audio_target: AudioGroundedTarget3D | None
    processing_ms: float


# ---------------------------------------------------------------------------
# Internal Geometry & Visualization Helpers
# ---------------------------------------------------------------------------


def _match_intrinsics(intr: CameraIntrinsics, width: int, height: int) -> CameraIntrinsics:
    if intr.width == width and intr.height == height:
        return intr
    return intr.scaled(width, height)


def _plane_orthonormal_basis(
    normal: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Construct right-handed orthonormal vectors (e1, e2) spanning the plane with e1 x e2 = n."""
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(normal[0])) > 0.85:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = ref - float(np.dot(ref, normal)) * normal
    e1_norm = float(np.linalg.norm(e1))
    e1 = e1 / max(e1_norm, 1e-12)
    e2 = np.cross(normal, e1)
    e2 = e2 / max(float(np.linalg.norm(e2)), 1e-12)
    return e1, e2


def _rotation_matrix_to_rpy_deg(rot: NDArray[np.float64]) -> tuple[float, float, float]:
    """Extract ZYX intrinsic (XYZ extrinsic) Euler angles (roll, pitch, yaw) in degrees."""
    sin_p = float(np.clip(-rot[2, 0], -1.0, 1.0))
    pitch = math.asin(sin_p)
    cos_p = math.cos(pitch)
    if abs(cos_p) > 1e-6:
        roll = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
        yaw = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
    else:
        roll = 0.0
        yaw = math.atan2(float(-rot[0, 1]), float(rot[1, 1]))
    return (
        float(math.degrees(roll)),
        float(math.degrees(pitch)),
        float(math.degrees(yaw)),
    )


def _fit_plane_ransac_svd(
    points: NDArray[np.float32],
    *,
    iters: int,
    thresh_mm: float,
    seed: int,
    min_inliers: int,
    min_ratio: float,
    min_abs_ny: float | None = None,
    prefer_upward_y: bool = False,
) -> tuple[NDArray[np.float64], float, NDArray[np.bool_]] | None:
    """Vectorized deterministic RANSAC plane estimation followed by 2-pass covariance refinement."""
    n_pts = points.shape[0]
    if n_pts < max(min_inliers, 30):
        return None

    # Deterministic subsample for fast vectorized hypothesis scoring
    max_sub = 4096
    if n_pts > max_sub:
        step = max(1, n_pts // max_sub)
        pts_sub = points[::step]
    else:
        pts_sub = points
    m = pts_sub.shape[0]

    rng = np.random.default_rng(seed)
    tri_idx = rng.integers(0, m, size=(iters, 3))
    p0 = pts_sub[tri_idx[:, 0]].astype(np.float64, copy=False)
    p1 = pts_sub[tri_idx[:, 1]].astype(np.float64, copy=False)
    p2 = pts_sub[tri_idx[:, 2]].astype(np.float64, copy=False)

    normals = np.cross(p1 - p0, p2 - p0)
    norms = np.linalg.norm(normals, axis=1)
    valid = norms > 10.0
    if not np.any(valid):
        return None

    normals = normals[valid] / norms[valid, None]
    p0_v = p0[valid]
    ds = -np.einsum("ij,ij->i", normals, p0_v)

    if min_abs_ny is not None:
        ny_ok = np.abs(normals[:, 1]) >= min_abs_ny
        if not np.any(ny_ok):
            return None
        normals = normals[ny_ok]
        ds = ds[ny_ok]

    # Score all candidate planes in one BLAS matmul: (m, K)
    pts_sub_f32 = pts_sub.astype(np.float32, copy=False)
    dists = np.abs(pts_sub_f32 @ normals.T.astype(np.float32) + ds.astype(np.float32)[None, :])
    counts = np.count_nonzero(dists <= float(thresh_mm), axis=0)
    best_k = int(np.argmax(counts))
    if int(counts[best_k]) < max(20, int(0.06 * m)):
        return None

    n = normals[best_k].astype(np.float64)
    d = float(ds[best_k])

    # 2-pass exact least-squares refinement (smallest eigenvector of 3x3 covariance)
    thresh_f32 = np.float32(thresh_mm)
    for _ in range(2):
        signed_f32 = points @ n.astype(np.float32) + np.float32(d)
        inlier_mask = np.abs(signed_f32) <= thresh_f32
        inlier_count = int(np.count_nonzero(inlier_mask))
        if inlier_count < min_inliers:
            return None
        inliers = points[inlier_mask]
        if inlier_count > 8192:
            inliers = inliers[:: max(1, inlier_count // 8192)]
        inliers_f64 = inliers.astype(np.float64)
        centroid = inliers_f64.mean(axis=0)
        centered = inliers_f64 - centroid
        cov = centered.T @ centered
        _, eigvecs = np.linalg.eigh(cov)
        n = eigvecs[:, 0]
        n = n / max(float(np.linalg.norm(n)), 1e-12)
        d = -float(np.dot(n, centroid))

    # Orient normal consistently
    if prefer_upward_y:
        # In camera frame (+Y down), upward floor normal has ny < 0
        if n[1] > 0.0:
            n = -n
            d = -d
    else:
        # Orient toward camera origin (0,0,0): n·(0 - P) = d > 0 (yields nz < 0 for visible planes)
        if d < 0.0 or (abs(d) < 1e-6 and n[2] > 0.0):
            n = -n
            d = -d

    if min_abs_ny is not None and abs(float(n[1])) < min_abs_ny:
        return None

    final_signed = points @ n.astype(np.float32) + np.float32(d)
    inlier_mask = np.abs(final_signed) <= thresh_f32
    inlier_count = int(np.count_nonzero(inlier_mask))
    if inlier_count < min_inliers or (float(inlier_count) / float(n_pts)) < min_ratio:
        return None

    return n, d, inlier_mask


def _draw_hud_pill(
    img: NDArray[np.uint8],
    text: str,
    org: tuple[int, int],
    *,
    bg: tuple[int, int, int] = _HUD_DARK_BGR,
    fg: tuple[int, int, int] = _TEXT_WHITE_BGR,
    border: tuple[int, int, int] | None = None,
    font_scale: float = 0.42,
    alpha: float = 0.76,
) -> tuple[int, int]:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, 1)
    pad_x, pad_y = 7, 4
    x1 = max(0, min(org[0], img.shape[1] - 2))
    y1 = max(0, min(org[1], img.shape[0] - 2))
    x2 = min(img.shape[1] - 1, x1 + tw + pad_x * 2)
    y2 = min(img.shape[0] - 1, y1 + th + baseline + pad_y * 2)
    if x2 > x1 and y2 > y1:
        roi = img[y1:y2, x1:x2]
        overlay = np.full_like(roi, bg)
        cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)
        if border is not None:
            cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), border, 1, cv2.LINE_AA)
    cv2.putText(
        img,
        text,
        (x1 + pad_x, min(img.shape[0] - 3, y1 + pad_y + th)),
        font,
        font_scale,
        fg,
        1,
        cv2.LINE_AA,
    )
    return (x2 - x1, y2 - y1)


def _project_points_3d(
    pts_xyz: NDArray[np.float64],
    intr: CameraIntrinsics,
    extrinsics: StereoExtrinsics | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Project (K, 3) metric mm points into pixel coordinates (u, v, z)."""
    if extrinsics is not None:
        rot = np.asarray(extrinsics.rotation, dtype=np.float64)
        trans = np.asarray(extrinsics.translation_mm, dtype=np.float64)
        p = pts_xyz @ rot.T + trans
    else:
        p = pts_xyz
    z = p[:, 2]
    safe_z = np.where(z > 10.0, z, 10.0)
    u = intr.fx * (p[:, 0] / safe_z) + intr.cx
    v = intr.fy * (p[:, 1] / safe_z) + intr.cy
    return u, v, z


def _dataclass_to_plain(obj: Any) -> Any:
    """Recursively convert dataclasses and NumPy scalars into JSON-safe native Python types."""
    if obj is None:
        return None
    if hasattr(obj, "__dataclass_fields__"):
        out: dict[str, Any] = {}
        for f in fields(obj):
            out[f.name] = _dataclass_to_plain(getattr(obj, f.name))
        return out
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return round(val, 3) if math.isfinite(val) else 0.0
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, tuple):
        return [_dataclass_to_plain(v) for v in obj]
    if isinstance(obj, list):
        return [_dataclass_to_plain(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _dataclass_to_plain(v) for k, v in obj.items()}
    return obj


# ---------------------------------------------------------------------------
# Engine 1: Tabletop 6-DoF Grasp Planner
# ---------------------------------------------------------------------------


class TabletopGraspPlanner3D:
    """Metric 3D tabletop segmentation, OBB estimation, and parallel-jaw 6-DoF grasp synthesis."""

    def __init__(
        self,
        max_gripper_mm: float = 95.0,
        min_obj_height_mm: float = 18.0,
        max_obj_height_mm: float = 550.0,
        ransac_iters: int = 90,
        plane_inlier_thresh_mm: float = 14.0,
    ) -> None:
        self.max_gripper_mm = float(max_gripper_mm)
        self.min_obj_height_mm = float(min_obj_height_mm)
        self.max_obj_height_mm = float(max_obj_height_mm)
        self.ransac_iters = int(ransac_iters)
        self.plane_inlier_thresh_mm = float(plane_inlier_thresh_mm)
        self._last_extrinsics: StereoExtrinsics | None = None

    def analyze(
        self,
        bundle: SyncedFrameBundle,
        extrinsics: StereoExtrinsics | None = None,
    ) -> TabletopGraspResult:
        """Detect support plane, segment foreground objects, and synthesize ranked 6-DoF grasps."""
        t0 = time.perf_counter()
        self._last_extrinsics = extrinsics

        stride = 2
        pc = depth_to_pointcloud(
            bundle.depth,
            rgb=bundle.rgb,
            extrinsics=extrinsics,
            stride=stride,
            min_depth_mm=350.0,
            max_depth_mm=3200.0,
        )
        pts = pc.points_xyz_mm
        if pts.shape[0] < 200:
            return TabletopGraspResult(
                plane=None,
                objects=[],
                best_grasp_id=None,
                processing_ms=(time.perf_counter() - t0) * 1000.0,
            )

        plane_fit = _fit_plane_ransac_svd(
            pts,
            iters=self.ransac_iters,
            thresh_mm=self.plane_inlier_thresh_mm,
            seed=42,
            min_inliers=150,
            min_ratio=0.08,
        )
        if plane_fit is None:
            return TabletopGraspResult(
                plane=None,
                objects=[],
                best_grasp_id=None,
                processing_ms=(time.perf_counter() - t0) * 1000.0,
            )

        n, d, inlier_mask = plane_fit
        signed_h = (pts @ n.astype(np.float32) + np.float32(d)).astype(np.float64)
        inlier_count = int(np.count_nonzero(inlier_mask))
        inlier_ratio = float(inlier_count) / float(pts.shape[0])
        inlier_rms = float(np.sqrt(np.mean(signed_h[inlier_mask] ** 2)))
        camera_tilt_deg = float(math.degrees(math.asin(float(np.clip(-n[2], -1.0, 1.0)))))
        inlier_z = pts[inlier_mask, 2]
        z_lo_inlier = float(inlier_z.min())
        z_hi_inlier = float(inlier_z.max())
        if n[2] < -0.15:
            z_optical = float(-d / n[2])
            if z_lo_inlier <= z_optical <= z_hi_inlier:
                plane_distance_mm = z_optical
            else:
                plane_distance_mm = float(np.median(inlier_z))
        else:
            plane_distance_mm = float(np.median(inlier_z))

        support_plane = SupportPlane3D(
            normal_xyz=(float(n[0]), float(n[1]), float(n[2])),
            offset_d_mm=float(d),
            inlier_count=inlier_count,
            inlier_ratio=inlier_ratio,
            inlier_rms_mm=inlier_rms,
            camera_tilt_deg=camera_tilt_deg,
            plane_distance_mm=plane_distance_mm,
        )

        # Foreground points protruding toward camera above support plane
        fg_mask = (signed_h >= self.min_obj_height_mm) & (signed_h <= self.max_obj_height_mm)
        fg_idx = np.flatnonzero(fg_mask)
        if fg_idx.size < 35:
            return TabletopGraspResult(
                plane=support_plane,
                objects=[],
                best_grasp_id=None,
                processing_ms=(time.perf_counter() - t0) * 1000.0,
            )

        fg_pts = pts[fg_idx].astype(np.float64)
        fg_h = signed_h[fg_idx]
        fg_rgb = pc.colors_rgb[fg_idx] if pc.colors_rgb is not None else None
        fg_uv = pc.uv_depth[fg_idx] if pc.uv_depth is not None else None

        e1, e2 = _plane_orthonormal_basis(n)
        u1 = fg_pts @ e1
        u2 = fg_pts @ e2

        # Step 1: Fast 2D in-plane 15mm grid connected-component clustering
        labels = self._cluster_foreground_points(
            u1=u1,
            u2=u2,
            fg_h=fg_h,
            fg_uv=fg_uv,
            depth_shape=bundle.depth.depth_mm.shape,
            stride=stride,
        )

        unique_labels, counts = np.unique(labels, return_counts=True)
        valid_labels = unique_labels[(unique_labels > 0) & (counts >= 35)]

        candidates: list[GraspCandidate6DoF] = []
        for lbl in valid_labels:
            c_mask = labels == lbl
            c_pts = fg_pts[c_mask]
            c_h = fg_h[c_mask]
            c_u1 = u1[c_mask]
            c_u2 = u2[c_mask]
            c_rgb = fg_rgb[c_mask] if fg_rgb is not None else None

            other_mask = ~c_mask
            other_pts = fg_pts[other_mask]
            other_h = fg_h[other_mask]

            cand = self._synthesize_candidate(
                c_pts=c_pts,
                c_h=c_h,
                c_u1=c_u1,
                c_u2=c_u2,
                c_rgb=c_rgb,
                other_pts=other_pts,
                other_h=other_h,
                n=n,
                d=d,
                e1=e1,
                e2=e2,
            )
            if cand is not None:
                candidates.append(cand)

        # Rank by quality_score descending and assign deterministic sequential IDs
        candidates.sort(key=lambda c: c.quality_score, reverse=True)
        for idx, cand in enumerate(candidates, start=1):
            cand.object_id = idx

        best_id: int | None = None
        for cand in candidates:
            if cand.graspable:
                best_id = cand.object_id
                break

        return TabletopGraspResult(
            plane=support_plane,
            objects=candidates,
            best_grasp_id=best_id,
            processing_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def _cluster_foreground_points(
        self,
        *,
        u1: NDArray[np.float64],
        u2: NDArray[np.float64],
        fg_h: NDArray[np.float64],
        fg_uv: NDArray[np.int32] | None,
        depth_shape: tuple[int, int],
        stride: int,
    ) -> NDArray[np.int32]:
        """2D in-plane 15mm grid connected components + image-space & height-cliff refinement."""
        grid_mm = 15.0
        u1_min = float(u1.min())
        u2_min = float(u2.min())
        gx = np.floor((u1 - u1_min) / grid_mm).astype(np.int32)
        gy = np.floor((u2 - u2_min) / grid_mm).astype(np.int32)

        nx = int(gx.max()) + 1
        ny = int(gy.max()) + 1
        if nx * ny > 4_000_000:
            # Guard against extreme outliers causing giant sparse grid
            p1_lo, p1_hi = np.percentile(u1, [0.5, 99.5])
            p2_lo, p2_hi = np.percentile(u2, [0.5, 99.5])
            gx = np.clip(np.floor((u1 - p1_lo) / grid_mm).astype(np.int32), 0, 1500)
            gy = np.clip(np.floor((u2 - p2_lo) / grid_mm).astype(np.int32), 0, 1500)
            nx = int(gx.max()) + 1
            ny = int(gy.max()) + 1

        occ = np.zeros((ny, nx), dtype=np.uint8)
        occ[gy, gx] = 1
        struct8 = np.ones((3, 3), dtype=np.int32)
        grid_labels, n_coarse = ndimage.label(occ, structure=struct8)
        coarse_labels = grid_labels[gy, gx].astype(np.int32)

        if fg_uv is None or n_coarse == 0:
            return coarse_labels

        # Fine 4mm column max-height lookup to detect height cliffs between tightly-spaced objects
        fine_mm = 4.0
        fx_idx = np.floor((u1 - u1_min) / fine_mm).astype(np.int32)
        fy_idx = np.floor((u2 - u2_min) / fine_mm).astype(np.int32)
        # Clip fine indices safely
        f_nx = int(fx_idx.max()) + 1
        f_ny = int(fy_idx.max()) + 1
        if f_nx * f_ny <= 6_000_000:
            fine_hmax = np.zeros((f_ny, f_nx), dtype=np.float32)
            np.maximum.at(fine_hmax, (fy_idx, fx_idx), fg_h.astype(np.float32))
            pt_col_hmax = fine_hmax[fy_idx, fx_idx]
        else:
            pt_col_hmax = fg_h.astype(np.float32)

        # Refine each coarse cluster using stride-2 image connectivity + height-cliff edge break
        sub_h = (depth_shape[0] + stride - 1) // stride
        sub_w = (depth_shape[1] + stride - 1) // stride
        img_u = fg_uv[:, 0] // stride
        img_v = fg_uv[:, 1] // stride

        final_labels = np.zeros_like(coarse_labels)
        next_label = 1

        for coarse_id in range(1, n_coarse + 1):
            members = np.flatnonzero(coarse_labels == coarse_id)
            if members.size < 35:
                continue

            sub_ids = self._split_cluster_image_height(
                members=members,
                img_u=img_u,
                img_v=img_v,
                u1=u1,
                u2=u2,
                fg_h=fg_h,
                pt_col_hmax=pt_col_hmax,
                sub_h=sub_h,
                sub_w=sub_w,
            )
            uniq_sub, sub_cnts = np.unique(sub_ids, return_counts=True)
            large_subs = uniq_sub[sub_cnts >= 35]

            if large_subs.size <= 1:
                final_labels[members] = next_label
                next_label += 1
            else:
                # Assign each >=35-pt sub-cluster its own label; assign tiny fragments to nearest large sub-cluster
                sub_to_final: dict[int, int] = {}
                large_centroids = np.empty((large_subs.size, 2), dtype=np.float64)
                for k, sid in enumerate(large_subs):
                    sub_to_final[int(sid)] = next_label
                    m_sub = members[sub_ids == sid]
                    final_labels[m_sub] = next_label
                    large_centroids[k, 0] = float(np.mean(u1[m_sub]))
                    large_centroids[k, 1] = float(np.mean(u2[m_sub]))
                    next_label += 1

                # Re-absorb tiny (<35-pt) fringe fragments into nearest large sub-cluster
                small_mask = ~np.isin(sub_ids, large_subs)
                if np.any(small_mask):
                    small_members = members[small_mask]
                    pts_2d = np.column_stack((u1[small_members], u2[small_members]))
                    d2 = np.sum((pts_2d[:, None, :] - large_centroids[None, :, :]) ** 2, axis=2)
                    nearest_k = np.argmin(d2, axis=1)
                    large_final_ids = np.array([sub_to_final[int(s)] for s in large_subs], dtype=np.int32)
                    final_labels[small_members] = large_final_ids[nearest_k]

        return final_labels

    @staticmethod
    def _split_cluster_image_height(
        *,
        members: NDArray[np.intp],
        img_u: NDArray[np.int32],
        img_v: NDArray[np.int32],
        u1: NDArray[np.float64],
        u2: NDArray[np.float64],
        fg_h: NDArray[np.float64],
        pt_col_hmax: NDArray[np.float32],
        sub_h: int,
        sub_w: int,
    ) -> NDArray[np.int32]:
        """Vectorized pixel-graph connected components with height-cliff separation."""
        mu = img_u[members]
        mv = img_v[members]
        u_min, u_max = int(mu.min()), int(mu.max())
        v_min, v_max = int(mv.min()), int(mv.max())
        roi_w = min(sub_w, u_max - u_min + 1)
        roi_h = min(sub_h, v_max - v_min + 1)

        idx_grid = np.full((roi_h, roi_w), -1, dtype=np.int32)
        lu = np.clip(mu - u_min, 0, roi_w - 1)
        lv = np.clip(mv - v_min, 0, roi_h - 1)
        local_ids = np.arange(members.size, dtype=np.int32)
        idx_grid[lv, lu] = local_ids

        m_u1 = u1[members]
        m_u2 = u2[members]
        m_h = fg_h[members]
        m_hmax = pt_col_hmax[members]

        src_list: list[NDArray[np.int32]] = []
        dst_list: list[NDArray[np.int32]] = []

        # 4-neighbor horizontal and vertical pixel pairs
        for a, b in (
            (idx_grid[:, :-1], idx_grid[:, 1:]),
            (idx_grid[:-1, :], idx_grid[1:, :]),
        ):
            both = (a >= 0) & (b >= 0)
            if not np.any(both):
                continue
            ia = a[both]
            ib = b[both]
            du_plane = np.hypot(m_u1[ia] - m_u1[ib], m_u2[ia] - m_u2[ib])
            dh = np.abs(m_h[ia] - m_h[ib])
            dh_col = np.abs(m_hmax[ia] - m_hmax[ib])

            # Break edge only on a clear inter-object height cliff across a physical gap or step
            cliff_break = (dh_col > 24.0) & ((du_plane > 5.5) | (dh > 12.0))
            keep = ~cliff_break
            if np.any(keep):
                src_list.append(ia[keep])
                dst_list.append(ib[keep])

        n_nodes = members.size
        if not src_list:
            return np.arange(n_nodes, dtype=np.int32)

        src = np.concatenate(src_list)
        dst = np.concatenate(dst_list)
        data = np.ones(src.size, dtype=np.int8)
        adj = coo_matrix((data, (src, dst)), shape=(n_nodes, n_nodes))
        _, comp_labels = connected_components(adj, directed=False, return_labels=True)
        return comp_labels.astype(np.int32, copy=False)

    def _synthesize_candidate(
        self,
        *,
        c_pts: NDArray[np.float64],
        c_h: NDArray[np.float64],
        c_u1: NDArray[np.float64],
        c_u2: NDArray[np.float64],
        c_rgb: NDArray[np.uint8] | None,
        other_pts: NDArray[np.float64],
        other_h: NDArray[np.float64],
        n: NDArray[np.float64],
        d: float,
        e1: NDArray[np.float64],
        e2: NDArray[np.float64],
    ) -> GraspCandidate6DoF | None:
        """Compute uniform-density 2D PCA OBB, bilateral clearance check, and 6-DoF grasp pose."""
        uv_2d = np.column_stack((c_u1, c_u2))

        # Uniform-density 2D spatial binning (4mm cells) via fast 1D packed int64 unique
        cell_res = 4.0
        qx = np.floor(c_u1 / cell_res).astype(np.int64)
        qy = np.floor(c_u2 / cell_res).astype(np.int64)
        qx0 = int(qx.min())
        qy0 = int(qy.min())
        packed = ((qx - qx0) << 32) | (qy - qy0)
        uniq_packed = np.unique(packed)
        if uniq_packed.size >= 8:
            ux = ((uniq_packed >> 32) + qx0).astype(np.float64)
            uy = ((uniq_packed & 0xFFFFFFFF) + qy0).astype(np.float64)
            pca_pts = np.column_stack(((ux + 0.5) * cell_res, (uy + 0.5) * cell_res))
        else:
            pca_pts = uv_2d

        mean_2d = pca_pts.mean(axis=0)
        centered_2d = pca_pts - mean_2d
        cov_2d = centered_2d.T @ centered_2d
        eigvals, eigvecs = np.linalg.eigh(cov_2d)
        # Largest eigenvalue = major axis (column 1), smallest = minor axis (column 0)
        v_maj_2d = eigvecs[:, 1]
        v_min_2d = eigvecs[:, 0]

        def _extents_for_axes(
            vmaj: NDArray[np.float64], vmin: NDArray[np.float64]
        ) -> tuple[float, float, float, float, float, float]:
            s_maj = uv_2d @ vmaj
            s_min = uv_2d @ vmin
            maj_lo, maj_hi = np.percentile(s_maj, [0.5, 99.5])
            min_lo, min_hi = np.percentile(s_min, [0.5, 99.5])
            return (
                float(maj_lo),
                float(maj_hi),
                float(min_lo),
                float(min_hi),
                float(max(maj_hi - maj_lo, 1.0)),
                float(max(min_hi - min_lo, 1.0)),
            )

        maj_lo, maj_hi, min_lo, min_hi, length_mm, width_mm = _extents_for_axes(v_maj_2d, v_min_2d)

        # For near-square footprints (ambiguous PCA eigenvalues), compare with minAreaRect on denoised hull
        if length_mm / max(width_mm, 1e-3) < 1.35 and uniq_packed.size >= 8:
            # Trim extreme 1% fringe before minAreaRect
            s_maj_c = pca_pts @ v_maj_2d
            s_min_c = pca_pts @ v_min_2d
            in_core = (
                (s_maj_c >= maj_lo)
                & (s_maj_c <= maj_hi)
                & (s_min_c >= min_lo)
                & (s_min_c <= min_hi)
            )
            hull_src = pca_pts[in_core] if int(np.count_nonzero(in_core)) >= 6 else pca_pts
            rect = cv2.minAreaRect(hull_src.astype(np.float32))
            angle_rad = math.radians(float(rect[2]))
            ca, sa = math.cos(angle_rad), math.sin(angle_rad)
            r_v1 = np.array([ca, sa], dtype=np.float64)
            r_v2 = np.array([-sa, ca], dtype=np.float64)
            r_res = _extents_for_axes(r_v1, r_v2)
            if r_res[4] * r_res[5] < length_mm * width_mm * 0.96:
                v_maj_2d, v_min_2d = r_v1, r_v2
                maj_lo, maj_hi, min_lo, min_hi, length_mm, width_mm = r_res

        # Ensure length_mm >= width_mm strictly
        if width_mm > length_mm:
            v_maj_2d, v_min_2d = v_min_2d, -v_maj_2d
            maj_lo, maj_hi, min_lo, min_hi = min_lo, min_hi, -maj_hi, -maj_lo
            length_mm, width_mm = width_mm, length_mm

        # Physical footprint filtering (< 900 mm max footprint, >= 10 mm min object size)
        if length_mm >= 900.0 or length_mm < 12.0 or width_mm < 8.0:
            return None

        # Height above support plane (98th percentile top; grounded to plane if resting on table)
        h_lo, h_hi = np.percentile(c_h, [2.0, 98.0])
        if float(h_lo) <= self.min_obj_height_mm + 25.0:
            base_h = 0.0
            height_mm = float(max(h_hi, 1.0))
        else:
            base_h = float(h_lo)
            height_mm = float(max(h_hi - h_lo, 1.0))

        if height_mm < 10.0:
            return None

        # Lift 2D axes back into 3D camera coordinates
        axis_major = v_maj_2d[0] * e1 + v_maj_2d[1] * e2
        axis_major /= max(float(np.linalg.norm(axis_major)), 1e-12)
        axis_minor = v_min_2d[0] * e1 + v_min_2d[1] * e2
        axis_minor /= max(float(np.linalg.norm(axis_minor)), 1e-12)

        # Canonical sign disambiguation + right-handedness (axis_major x axis_minor = n)
        if axis_major[0] < -1e-6 or (abs(axis_major[0]) <= 1e-6 and axis_major[1] < 0.0):
            axis_major = -axis_major
            maj_lo, maj_hi = -maj_hi, -maj_lo
        if float(np.dot(np.cross(axis_major, axis_minor), n)) < 0.0:
            axis_minor = -axis_minor
            min_lo, min_hi = -min_hi, -min_lo

        # Recompute exact projections along canonicalized 3D axes for exact OBB placement
        s_maj_3d = c_pts @ axis_major
        s_min_3d = c_pts @ axis_minor
        maj_lo_3d, maj_hi_3d = np.percentile(s_maj_3d, [0.5, 99.5])
        min_lo_3d, min_hi_3d = np.percentile(s_min_3d, [0.5, 99.5])
        maj_mid = 0.5 * float(maj_lo_3d + maj_hi_3d)
        min_mid = 0.5 * float(min_lo_3d + min_hi_3d)
        h_mid = base_h + 0.5 * height_mm

        # Exact 3D OBB center: P · n = h - d => P = s_maj*a_maj + s_min*a_min + (h - d)*n
        obb_center = maj_mid * axis_major + min_mid * axis_minor + (h_mid - d) * n

        hl = 0.5 * length_mm
        hw = 0.5 * width_mm
        hh = 0.5 * height_mm

        # 8 OBB corners: 4 bottom (on support plane), 4 top (matching CCW order)
        corner_signs = (
            (-1.0, -1.0, -1.0),
            (+1.0, -1.0, -1.0),
            (+1.0, +1.0, -1.0),
            (-1.0, +1.0, -1.0),
            (-1.0, -1.0, +1.0),
            (+1.0, -1.0, +1.0),
            (+1.0, +1.0, +1.0),
            (-1.0, +1.0, +1.0),
        )
        obb_corners: list[tuple[float, float, float]] = []
        for sx, sy, sz in corner_signs:
            pt = obb_center + sx * hl * axis_major + sy * hw * axis_minor + sz * hh * n
            obb_corners.append((float(pt[0]), float(pt[1]), float(pt[2])))

        # 6-DoF top-grasp pose: approach along -n (from camera toward object/table)
        approach = -n
        jaw_axis = axis_minor
        grasp_h = base_h + min(max(height_mm * 0.65, height_mm - 25.0), max(height_mm - 5.0, height_mm * 0.5))
        grasp_center = maj_mid * axis_major + min_mid * axis_minor + (grasp_h - d) * n

        # Right-handed gripper rotation matrix [x_g, y_g=jaw_axis, z_g=approach]
        x_g = np.cross(jaw_axis, approach)
        x_g /= max(float(np.linalg.norm(x_g)), 1e-12)
        rot_grip = np.column_stack((x_g, jaw_axis, approach))
        rpy_deg = _rotation_matrix_to_rpy_deg(rot_grip)

        # Parallel-jaw opening with 16.0 mm finger safety margin
        jaw_opening_mm = float(width_mm + 16.0)

        # Bilateral 18-20mm finger collision pocket check outside minor-axis faces
        clearance_ok = self._check_bilateral_clearance(
            obb_center=obb_center,
            axis_major=axis_major,
            axis_minor=axis_minor,
            length_mm=length_mm,
            width_mm=width_mm,
            base_h=base_h,
            height_mm=height_mm,
            grasp_h=grasp_h,
            other_pts=other_pts,
            other_h=other_h,
        )

        graspable = bool((jaw_opening_mm <= self.max_gripper_mm) and clearance_ok)

        # Composite quality score in [0.0, 1.0]
        z_mm = float(obb_center[2])
        if jaw_opening_mm <= self.max_gripper_mm:
            width_score = 1.0 - 0.55 * (jaw_opening_mm / max(self.max_gripper_mm, 1.0))
        else:
            width_score = 0.15 * math.exp(-(jaw_opening_mm - self.max_gripper_mm) / 40.0)

        density_score = float(np.clip(c_pts.shape[0] / 350.0, 0.15, 1.0))
        clearance_score = 1.0 if clearance_ok else 0.10
        if 450.0 <= z_mm <= 1500.0:
            range_score = 1.0
        elif z_mm < 450.0:
            range_score = math.exp(-(((450.0 - z_mm) / 150.0) ** 2))
        else:
            range_score = math.exp(-(((z_mm - 1500.0) / 650.0) ** 2))

        raw_score = (
            0.35 * width_score
            + 0.25 * density_score
            + 0.25 * clearance_score
            + 0.15 * range_score
        )
        quality_score = (
            float(np.clip(raw_score, 0.0, 1.0))
            if graspable
            else float(np.clip(raw_score * 0.35, 0.0, 0.45))
        )

        if c_rgb is not None and c_rgb.shape[0] > 0:
            rgb_m = np.rint(c_rgb.mean(axis=0)).astype(np.int32)
            mean_rgb = (int(rgb_m[0]), int(rgb_m[1]), int(rgb_m[2]))
        else:
            mean_rgb = (180, 180, 180)

        volume_cm3 = float((length_mm * width_mm * height_mm) / 1000.0)

        return GraspCandidate6DoF(
            object_id=0,
            centroid_xyz_mm=(float(obb_center[0]), float(obb_center[1]), float(obb_center[2])),
            dimensions_lwh_mm=(float(length_mm), float(width_mm), float(height_mm)),
            volume_cm3=volume_cm3,
            point_count=int(c_pts.shape[0]),
            mean_rgb=mean_rgb,
            grasp_center_xyz_mm=(
                float(grasp_center[0]),
                float(grasp_center[1]),
                float(grasp_center[2]),
            ),
            approach_vector_xyz=(float(approach[0]), float(approach[1]), float(approach[2])),
            jaw_axis_xyz=(float(jaw_axis[0]), float(jaw_axis[1]), float(jaw_axis[2])),
            rpy_deg=rpy_deg,
            jaw_opening_mm=jaw_opening_mm,
            graspable=graspable,
            clearance_ok=clearance_ok,
            quality_score=quality_score,
            obb_corners_xyz_mm=obb_corners,
        )

    @staticmethod
    def _check_bilateral_clearance(
        *,
        obb_center: NDArray[np.float64],
        axis_major: NDArray[np.float64],
        axis_minor: NDArray[np.float64],
        length_mm: float,
        width_mm: float,
        base_h: float,
        height_mm: float,
        grasp_h: float,
        other_pts: NDArray[np.float64],
        other_h: NDArray[np.float64],
    ) -> bool:
        """Verify 18-20mm parallel-jaw finger pockets on both sides of minor axis are collision-free."""
        if other_pts.shape[0] == 0:
            return True

        rel = other_pts - obb_center
        # Finger pad span along major axis
        finger_half_len = max(16.0, min(28.0, 0.45 * length_mm))
        u_maj = rel @ axis_major
        in_maj = np.abs(u_maj) <= finger_half_len
        if not np.any(in_maj):
            return True

        rel_f = rel[in_maj]
        h_f = other_h[in_maj]

        # Height envelope traversed by gripper fingers approaching from above
        h_min_finger = max(base_h + 10.0, grasp_h - 30.0)
        h_max_finger = base_h + height_mm + 80.0
        in_h = (h_f >= h_min_finger) & (h_f <= h_max_finger)
        if not np.any(in_h):
            return True

        u_min = rel_f[in_h] @ axis_minor
        hw = 0.5 * width_mm
        inner_pad = hw + 2.0
        outer_pad = hw + 20.0  # 18mm thick finger collision zone outside minor-axis face

        left_hits = int(np.count_nonzero((u_min >= -outer_pad) & (u_min <= -inner_pad)))
        right_hits = int(np.count_nonzero((u_min >= inner_pad) & (u_min <= outer_pad)))
        return (left_hits < 5) and (right_hits < 5)

    def render_grasp_hud(
        self,
        bundle: SyncedFrameBundle,
        result: TabletopGraspResult,
    ) -> NDArray[np.uint8]:
        """Render 3D OBB wireframes, support-plane grid, and 6-DoF gripper schematics onto HUD."""
        use_rgb = bundle.rgb is not None and float(bundle.rgb.bgr.mean()) > 8.0
        if use_rgb and bundle.rgb is not None:
            canvas = bundle.rgb.bgr.copy()
            h_img, w_img = canvas.shape[:2]
            intr = _match_intrinsics(bundle.rgb.intrinsics, w_img, h_img)
            if self._last_extrinsics is not None:
                ext: StereoExtrinsics | None = self._last_extrinsics
            elif bundle.rgb.intrinsics == bundle.depth.intrinsics:
                ext = None
            else:
                ext = StereoExtrinsics.astra_pro_nominal()
        else:
            canvas = colorize_depth(bundle.depth, min_mm=350.0, max_mm=3200.0)
            h_img, w_img = canvas.shape[:2]
            intr = _match_intrinsics(bundle.depth.intrinsics, w_img, h_img)
            ext = None

        # 1. Support-plane metric reference grid
        if result.plane is not None:
            n = np.array(result.plane.normal_xyz, dtype=np.float64)
            d = result.plane.offset_d_mm
            e1, e2 = _plane_orthonormal_basis(n)
            # Intersect optical axis (0, 0, z) with plane: nz * z + d = 0
            if abs(float(n[2])) > 0.15:
                z_center = float(np.clip(-d / float(n[2]), 400.0, 2200.0))
                p_center = np.array([0.0, 0.0, z_center], dtype=np.float64)
            else:
                p_center = -d * n + np.array([0.0, 0.0, result.plane.plane_distance_mm], dtype=np.float64)
                p_center = p_center - (float(np.dot(n, p_center)) + d) * n

            grid_half = 360.0
            grid_steps = np.linspace(-grid_half, grid_half, 7)
            for g in grid_steps:
                for p_start, p_end in (
                    (p_center + g * e1 - grid_half * e2, p_center + g * e1 + grid_half * e2),
                    (p_center - grid_half * e1 + g * e2, p_center + grid_half * e1 + g * e2),
                ):
                    seg = np.vstack((p_start, p_end))
                    us, vs, zs = _project_points_3d(seg, intr, ext)
                    if zs[0] > 120.0 and zs[1] > 120.0:
                        cv2.line(
                            canvas,
                            (int(round(us[0])), int(round(vs[0]))),
                            (int(round(us[1])), int(round(vs[1]))),
                            _TEAL_GRID_BGR,
                            1,
                            cv2.LINE_AA,
                        )

        # 2. Project 3D OBB wireframes and 6-DoF parallel-jaw gripper schematic per object
        obb_edges = (
            (0, 1), (1, 2), (2, 3), (3, 0),  # bottom face
            (4, 5), (5, 6), (6, 7), (7, 4),  # top face
            (0, 4), (1, 5), (2, 6), (3, 7),  # vertical pillars
        )

        for obj in result.objects:
            is_best = (result.best_grasp_id is not None) and (obj.object_id == result.best_grasp_id)
            if is_best:
                color = _CYAN_BGR
                thick = 2
                status_tag = "BEST"
            elif obj.graspable:
                color = _GREEN_BGR
                thick = 2
                status_tag = "GRASP"
            elif not obj.clearance_ok:
                color = _AMBER_BGR
                thick = 1
                status_tag = "BLOCKED"
            else:
                color = _RED_BGR
                thick = 1
                status_tag = "WIDE"

            corners = np.asarray(obj.obb_corners_xyz_mm, dtype=np.float64)
            cu, cv_p, cz = _project_points_3d(corners, intr, ext)
            if np.all(cz > 80.0):
                for i0, i1 in obb_edges:
                    cv2.line(
                        canvas,
                        (int(round(cu[i0])), int(round(cv_p[i0]))),
                        (int(round(cu[i1])), int(round(cv_p[i1]))),
                        color,
                        thick,
                        cv2.LINE_AA,
                    )

            # Parallel-jaw gripper schematic in 3D
            gc = np.asarray(obj.grasp_center_xyz_mm, dtype=np.float64)
            app = np.asarray(obj.approach_vector_xyz, dtype=np.float64)
            jaw = np.asarray(obj.jaw_axis_xyz, dtype=np.float64)
            half_open = 0.5 * obj.jaw_opening_mm

            wrist_top = gc - 52.0 * app
            wrist_bar = gc - 22.0 * app
            jaw_l_base = wrist_bar - half_open * jaw
            jaw_r_base = wrist_bar + half_open * jaw
            jaw_l_tip = gc + 12.0 * app - half_open * jaw
            jaw_r_tip = gc + 12.0 * app + half_open * jaw

            grip_pts = np.vstack((wrist_top, wrist_bar, jaw_l_base, jaw_r_base, jaw_l_tip, jaw_r_tip, gc))
            gu, gv, gz = _project_points_3d(grip_pts, intr, ext)
            if np.all(gz > 80.0):
                grip_segs = ((0, 1), (2, 3), (2, 4), (3, 5))
                for s0, s1 in grip_segs:
                    cv2.line(
                        canvas,
                        (int(round(gu[s0])), int(round(gv[s0]))),
                        (int(round(gu[s1])), int(round(gv[s1]))),
                        color,
                        2 if is_best else 1,
                        cv2.LINE_AA,
                    )
                cv2.circle(
                    canvas,
                    (int(round(gu[6])), int(round(gv[6]))),
                    4 if is_best else 3,
                    color,
                    -1,
                    cv2.LINE_AA,
                )

            # Per-object metric label
            if np.all(cz > 80.0):
                lx = int(np.clip(np.min(cu), 6, max(6, w_img - 270)))
                ly = int(np.clip(np.min(cv_p) - 22, 34, max(34, h_img - 28)))
                l_mm, w_mm, h_mm = obj.dimensions_lwh_mm
                label = (
                    f"#{obj.object_id}[{status_tag}] "
                    f"{l_mm:.0f}x{w_mm:.0f}x{h_mm:.0f}mm | "
                    f"Open:{obj.jaw_opening_mm:.0f}mm | Z={obj.centroid_xyz_mm[2]:.0f}mm"
                )
                _draw_hud_pill(canvas, label, (lx, ly), border=color, font_scale=0.36)

        # 3. Top telemetry bar
        graspable_cnt = sum(1 for o in result.objects if o.graspable)
        if result.plane is not None:
            header = (
                f"6-DoF GRASP | Plane Z={result.plane.plane_distance_mm:.0f}mm "
                f"Tilt={result.plane.camera_tilt_deg:.1f}deg RMS={result.plane.inlier_rms_mm:.1f}mm | "
                f"Obj:{len(result.objects)} ({graspable_cnt} ok) | "
                f"Best:{'#' + str(result.best_grasp_id) if result.best_grasp_id else 'NONE'} | "
                f"{result.processing_ms:.1f}ms"
            )
            hdr_col = _CYAN_BGR if result.best_grasp_id is not None else _AMBER_BGR
        else:
            header = f"6-DoF GRASP | NO SUPPORT PLANE DETECTED | {result.processing_ms:.1f}ms"
            hdr_col = _RED_BGR

        _draw_hud_pill(canvas, header, (8, 8), border=hdr_col, font_scale=0.39)
        return canvas


# ---------------------------------------------------------------------------
# Engine 2: Mobile Robot 2.5D BEV Navigation & Acoustic Grounding
# ---------------------------------------------------------------------------


class MobileNavigationEngine3D:
    """Floor-aware + ray-cast 2.5D BEV occupancy mapper, 120-ray virtual LiDAR, and DOA fusion."""

    def __init__(
        self,
        robot_width_mm: float = 420.0,
        clearance_y_range_mm: tuple[float, float] = (-500.0, 650.0),
        max_range_mm: float = 4000.0,
        cell_size_mm: float = 25.0,
    ) -> None:
        self.robot_width_mm = float(robot_width_mm)
        self.clearance_y_range_mm = (float(clearance_y_range_mm[0]), float(clearance_y_range_mm[1]))
        self.max_range_mm = float(max_range_mm)
        self.cell_size_mm = float(cell_size_mm)
        self._grid_n = int(round(self.max_range_mm / self.cell_size_mm))
        self._half_x_mm = 0.5 * self._grid_n * self.cell_size_mm
        self._num_rays = 120
        self._fov_half_deg = 29.3
        self._ray_angles_deg = np.linspace(-self._fov_half_deg, self._fov_half_deg, self._num_rays)

    def analyze(
        self,
        bundle: SyncedFrameBundle,
        doa: SoundDOA | None = None,
        grasp_objects: list[GraspCandidate6DoF] | None = None,
    ) -> NavigationBEVResult:
        """Compute BEV occupancy map, virtual 2D LiDAR scan, optimal corridor, and 3D DOA lock."""
        t0 = time.perf_counter()
        grid_n = self._grid_n
        half_x = self._half_x_mm
        cell_mm = self.cell_size_mm
        occ = np.full((grid_n, grid_n), BEV_UNKNOWN, dtype=np.uint8)

        pc = depth_to_pointcloud(
            bundle.depth,
            rgb=None,
            stride=2,
            min_depth_mm=250.0,
            max_depth_mm=self.max_range_mm,
        )
        pts = pc.points_xyz_mm
        uv = pc.uv_depth

        if pts.shape[0] < 50:
            audio_target = self._fuse_audio_target(
                doa=doa,
                grasp_objects=grasp_objects,
                obs_pts=np.empty((0, 3), dtype=np.float32),
            )
            return NavigationBEVResult(
                grid_size_cells=(grid_n, grid_n),
                cell_size_mm=cell_mm,
                occupancy_grid=occ,
                virtual_lidar_angles_deg=[float(a) for a in self._ray_angles_deg],
                virtual_lidar_ranges_mm=[0.0] * self._num_rays,
                min_obstacle_distance_mm=None,
                best_heading_deg=0.0,
                max_clear_corridor_mm=self.max_range_mm,
                safety_status="CLEAR",
                free_area_m2=0.0,
                audio_target=audio_target,
                processing_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Dual-mode classification: attempt horizontal-ish floor plane fit in bottom half of frame
        h_frame = bundle.depth.depth_mm.shape[0]
        bottom_mask = (uv[:, 1] >= (h_frame // 2)) if uv is not None else (pts[:, 1] > 0.0)
        bottom_pts = pts[bottom_mask]

        floor_fit = None
        if bottom_pts.shape[0] >= 150:
            candidate_floor = _fit_plane_ransac_svd(
                bottom_pts,
                iters=60,
                thresh_mm=22.0,
                seed=1337,
                min_inliers=120,
                min_ratio=0.18,
                min_abs_ny=0.65,
                prefer_upward_y=True,
            )
            if candidate_floor is not None:
                fn, fd, _ = candidate_floor
                # Floor must lie below camera origin (fd > 50 mm when fn points upward, ny < 0)
                if fd > 50.0:
                    floor_fit = (fn, fd)

        if floor_fit is not None:
            fn, fd = floor_fit
            h_above_floor = pts.astype(np.float64) @ fn + fd
            free_mask = np.abs(h_above_floor) <= 35.0
            obs_mask = (h_above_floor > 35.0) & (h_above_floor <= 1200.0)
            overhang_mask = h_above_floor > 1200.0
        else:
            # Horizontal camera mode (floor not visible): classify by camera-frame Y clearance band
            y_min_obs = self.clearance_y_range_mm[0]
            y_max_obs = min(self.clearance_y_range_mm[1], 450.0)
            y_vals = pts[:, 1]
            obs_mask = (y_vals >= y_min_obs) & (y_vals <= y_max_obs)
            overhang_mask = y_vals < y_min_obs
            free_mask = y_vals > y_max_obs

        # Populate BEV occupancy grid with strict precedence: OBSTACLE > OVERHANG > FREE_SPACE
        def _splat_grid(mask: NDArray[np.bool_], class_id: int, min_pts_per_cell: int) -> None:
            if not np.any(mask):
                return
            sel = pts[mask]
            in_bounds = (
                (sel[:, 0] >= -half_x)
                & (sel[:, 0] < half_x)
                & (sel[:, 2] >= 0.0)
                & (sel[:, 2] < self.max_range_mm)
            )
            if not np.any(in_bounds):
                return
            sel = sel[in_bounds]
            col = np.floor((sel[:, 0] + half_x) / cell_mm).astype(np.int32)
            row = np.floor(sel[:, 2] / cell_mm).astype(np.int32)
            np.clip(col, 0, grid_n - 1, out=col)
            np.clip(row, 0, grid_n - 1, out=row)
            if min_pts_per_cell <= 1:
                occ[row, col] = class_id
            else:
                flat_idx = row * grid_n + col
                counts = np.bincount(flat_idx, minlength=grid_n * grid_n).reshape(grid_n, grid_n)
                occ[counts >= min_pts_per_cell] = class_id

        _splat_grid(free_mask, BEV_FREE_SPACE, min_pts_per_cell=1)
        _splat_grid(overhang_mask, BEV_OVERHANG_HAZARD, min_pts_per_cell=2)
        _splat_grid(obs_mask, BEV_OBSTACLE, min_pts_per_cell=2)

        # Compute 120-ray Virtual 2D LiDAR scan from obstacle points
        obs_pts = pts[obs_mask]
        ray_ranges = self._compute_virtual_lidar(obs_pts)

        # Also track farthest observed depth per ray (all valid points) for ray-cast FREE_SPACE
        all_ray_max = self._compute_ray_max_observed(pts)
        self._raycast_free_space(occ, ray_ranges, all_ray_max)

        # Inflate obstacle ranges by robot width and pick optimal collision-free heading
        best_heading_deg, max_clear_corridor_mm = self._plan_best_corridor(ray_ranges, all_ray_max)

        nonzero_ranges = ray_ranges[ray_ranges > 0.0]
        min_obs_mm: float | None = float(nonzero_ranges.min()) if nonzero_ranges.size > 0 else None

        if min_obs_mm is None or min_obs_mm > 1000.0:
            safety_status = "CLEAR"
        elif min_obs_mm >= 550.0:
            safety_status = "CAUTION"
        else:
            safety_status = "EMERGENCY_STOP"

        cell_area_m2 = (cell_mm / 1000.0) ** 2
        free_area_m2 = float(np.count_nonzero(occ == BEV_FREE_SPACE)) * cell_area_m2

        audio_target = self._fuse_audio_target(
            doa=doa,
            grasp_objects=grasp_objects,
            obs_pts=obs_pts,
        )

        return NavigationBEVResult(
            grid_size_cells=(grid_n, grid_n),
            cell_size_mm=cell_mm,
            occupancy_grid=occ,
            virtual_lidar_angles_deg=[float(a) for a in self._ray_angles_deg],
            virtual_lidar_ranges_mm=[float(r) for r in ray_ranges],
            min_obstacle_distance_mm=min_obs_mm,
            best_heading_deg=best_heading_deg,
            max_clear_corridor_mm=max_clear_corridor_mm,
            safety_status=safety_status,
            free_area_m2=free_area_m2,
            audio_target=audio_target,
            processing_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def _compute_virtual_lidar(self, obs_pts: NDArray[np.float32]) -> NDArray[np.float64]:
        """Compute 120-ray virtual LiDAR scan taking 5th-percentile nearest obstacle distance per bin."""
        ranges = np.zeros(self._num_rays, dtype=np.float64)
        if obs_pts.shape[0] == 0:
            return ranges

        ang_deg = np.degrees(np.arctan2(obs_pts[:, 0], obs_pts[:, 2]))
        in_fov = (ang_deg >= -self._fov_half_deg) & (ang_deg <= self._fov_half_deg)
        if not np.any(in_fov):
            return ranges

        ang_f = ang_deg[in_fov]
        pts_f = obs_pts[in_fov]
        dist_xz = np.hypot(pts_f[:, 0], pts_f[:, 2]).astype(np.float64)

        bin_w = (2.0 * self._fov_half_deg) / float(self._num_rays)
        bin_idx = np.floor((ang_f + self._fov_half_deg) / bin_w).astype(np.int32)
        np.clip(bin_idx, 0, self._num_rays - 1, out=bin_idx)

        # Sort by bin_idx once for O(N log N) contiguous slicing (zero full-array scans per bin)
        order = np.argsort(bin_idx, kind="mergesort")
        bins_sorted = bin_idx[order]
        dist_sorted = dist_xz[order]
        split_pts = np.flatnonzero(np.diff(bins_sorted)) + 1
        starts = np.concatenate(([0], split_pts))
        ends = np.concatenate((split_pts, [bins_sorted.size]))

        for s, e in zip(starts, ends):
            cnt = int(e - s)
            if cnt >= 3:
                b = int(bins_sorted[s])
                seg = dist_sorted[s:e]
                k = max(0, int(0.05 * (cnt - 1)))
                ranges[b] = float(np.partition(seg, k)[k])

        return ranges

    def _compute_ray_max_observed(self, pts: NDArray[np.float32]) -> NDArray[np.float64]:
        """Farthest observed valid depth distance along each of the 120 angular rays."""
        max_obs = np.zeros(self._num_rays, dtype=np.float64)
        if pts.shape[0] == 0:
            return max_obs
        ang_deg = np.degrees(np.arctan2(pts[:, 0], pts[:, 2]))
        in_fov = (ang_deg >= -self._fov_half_deg) & (ang_deg <= self._fov_half_deg)
        if not np.any(in_fov):
            return max_obs
        pts_f = pts[in_fov]
        ang_f = ang_deg[in_fov]
        dist_xz = np.hypot(pts_f[:, 0], pts_f[:, 2]).astype(np.float64)

        bin_w = (2.0 * self._fov_half_deg) / float(self._num_rays)
        bin_idx = np.floor((ang_f + self._fov_half_deg) / bin_w).astype(np.int32)
        np.clip(bin_idx, 0, self._num_rays - 1, out=bin_idx)
        np.maximum.at(max_obs, bin_idx, dist_xz)
        return max_obs

    def _raycast_free_space(
        self,
        occ: NDArray[np.uint8],
        ray_ranges: NDArray[np.float64],
        all_ray_max: NDArray[np.float64],
    ) -> None:
        """Vectorized ray-casting marking empty space strictly in front of observed returns as FREE."""
        # Free limit per ray: up to obstacle - 45mm, or up to observed background if no obstacle
        free_limit = np.where(
            ray_ranges > 0.0,
            np.maximum(ray_ranges - 45.0, 0.0),
            np.maximum(all_ray_max - 45.0, 0.0),
        )
        active = free_limit > 100.0
        if not np.any(active):
            return

        r_samples = np.linspace(50.0, self.max_range_mm - 25.0, self._grid_n, dtype=np.float64)
        ang_rad = np.deg2rad(self._ray_angles_deg[active])
        sin_a = np.sin(ang_rad)[:, None]
        cos_a = np.cos(ang_rad)[:, None]
        lim = free_limit[active][:, None]

        valid_step = r_samples[None, :] < lim
        xs = r_samples[None, :] * sin_a
        zs = r_samples[None, :] * cos_a

        in_grid = (
            valid_step
            & (xs >= -self._half_x_mm)
            & (xs < self._half_x_mm)
            & (zs >= 0.0)
            & (zs < self.max_range_mm)
        )
        if not np.any(in_grid):
            return

        cols = np.floor((xs[in_grid] + self._half_x_mm) / self.cell_size_mm).astype(np.int32)
        rows = np.floor(zs[in_grid] / self.cell_size_mm).astype(np.int32)
        np.clip(cols, 0, self._grid_n - 1, out=cols)
        np.clip(rows, 0, self._grid_n - 1, out=rows)

        # Only fill UNKNOWN cells; never overwrite OBSTACLE or OVERHANG_HAZARD
        is_unk = occ[rows, cols] == BEV_UNKNOWN
        if np.any(is_unk):
            occ[rows[is_unk], cols[is_unk]] = BEV_FREE_SPACE

    def _plan_best_corridor(
        self,
        ray_ranges: NDArray[np.float64],
        all_ray_max: NDArray[np.float64],
    ) -> tuple[float, float]:
        """Select optimal collision-free heading accounting for full robot footprint width."""
        angles = self._ray_angles_deg
        half_w = 0.5 * self.robot_width_mm

        obs_idx = np.flatnonzero(ray_ranges > 0.0)
        if obs_idx.size == 0:
            max_clear = float(np.max(all_ray_max)) if np.any(all_ray_max > 0.0) else self.max_range_mm
            return 0.0, float(min(max(max_clear, 0.0), self.max_range_mm))

        obs_angles_rad = np.deg2rad(angles[obs_idx])[None, :]  # (1, K)
        obs_r = ray_ranges[obs_idx][None, :]                    # (1, K)
        cand_angles_rad = np.deg2rad(angles)[:, None]           # (N, 1)

        d_theta = obs_angles_rad - cand_angles_rad              # (N, K)
        lat_dist = obs_r * np.abs(np.sin(d_theta))
        fwd_dist = obs_r * np.cos(d_theta)

        blocks = (fwd_dist > 0.0) & (lat_dist <= half_w)
        # Clear distance along each candidate heading
        blocked_fwd = np.where(blocks, fwd_dist, self.max_range_mm)
        clear_dist = np.min(blocked_fwd, axis=1)

        # Also cap each heading by any open-corridor observed depth if available, else max_range_mm
        # (Unblocked headings remain capped at max_range_mm or observed corridor depth)
        fov_margin_deg = np.minimum(
            angles - (-self._fov_half_deg),
            self._fov_half_deg - angles,
        )

        # Angular clearance to nearest obstacle that is closer than 85% of this heading's clear_dist
        near_mask = obs_r < (0.85 * clear_dist[:, None])
        ang_diff_deg = np.abs(angles[obs_idx][None, :] - angles[:, None])
        ang_to_near_obs = np.min(np.where(near_mask, ang_diff_deg, 60.0), axis=1)
        corridor_ang_margin = np.minimum(ang_to_near_obs, fov_margin_deg)

        # Score favors maximum clear corridor depth, then centered angular margin, then slight forward bias
        scores = clear_dist + 18.0 * corridor_ang_margin - 2.0 * np.abs(angles)
        best_i = int(np.argmax(scores))
        return float(angles[best_i]), float(clear_dist[best_i])

    @staticmethod
    def _fuse_audio_target(
        *,
        doa: SoundDOA | None,
        grasp_objects: list[GraspCandidate6DoF] | None,
        obs_pts: NDArray[np.float32],
    ) -> AudioGroundedTarget3D | None:
        """Intersect high-confidence acoustic DOA ray (±8°) with 3D objects or nearest obstacle cluster."""
        if doa is None or doa.confidence < 0.25:
            return None

        az = float(doa.azimuth_deg)
        conf = float(doa.confidence)
        tol_deg = 8.0

        # Priority 1: Match against segmented 6-DoF tabletop objects
        if grasp_objects:
            best_obj: GraspCandidate6DoF | None = None
            best_err = tol_deg + 1.0
            for obj in grasp_objects:
                cx, _, cz = obj.centroid_xyz_mm
                if cz <= 1.0:
                    continue
                obj_az = math.degrees(math.atan2(cx, cz))
                err = abs(obj_az - az)
                if err <= tol_deg and err < best_err:
                    best_err = err
                    best_obj = obj
            if best_obj is not None:
                return AudioGroundedTarget3D(
                    azimuth_deg=az,
                    confidence=conf,
                    matched_xyz_mm=best_obj.centroid_xyz_mm,
                    matched_object_id=best_obj.object_id,
                    angular_error_deg=float(best_err),
                )

        # Priority 2: Intersect acoustic cone with nearest 3D obstacle cluster
        if obs_pts.shape[0] >= 10:
            pts_az = np.degrees(np.arctan2(obs_pts[:, 0], obs_pts[:, 2]))
            in_cone = np.abs(pts_az - az) <= tol_deg
            if int(np.count_nonzero(in_cone)) >= 10:
                cone_pts = obs_pts[in_cone]
                cone_rng = np.hypot(cone_pts[:, 0], cone_pts[:, 2])
                near_ref = float(np.percentile(cone_rng, 5.0))
                near_cluster = cone_pts[cone_rng <= (near_ref + 150.0)]
                if near_cluster.shape[0] > 0:
                    med = np.median(near_cluster, axis=0)
                    mx, my, mz = float(med[0]), float(med[1]), float(med[2])
                    matched_az = math.degrees(math.atan2(mx, mz))
                    return AudioGroundedTarget3D(
                        azimuth_deg=az,
                        confidence=conf,
                        matched_xyz_mm=(mx, my, mz),
                        matched_object_id=None,
                        angular_error_deg=float(abs(matched_az - az)),
                    )

        return AudioGroundedTarget3D(
            azimuth_deg=az,
            confidence=conf,
            matched_xyz_mm=None,
            matched_object_id=None,
            angular_error_deg=None,
        )

    def render_bev_hud(
        self,
        result: NavigationBEVResult,
        width: int = 640,
        height: int = 480,
    ) -> NDArray[np.uint8]:
        """Render tactical dark-mode robotics Bird's-Eye Radar HUD (BGR uint8)."""
        canvas = np.full((height, width, 3), _BG_SLATE_BGR, dtype=np.uint8)
        cx = width // 2
        cy = height - 42
        max_r_mm = result.grid_size_cells[0] * result.cell_size_mm
        usable_h = max(height - 96, 120)
        usable_w = max(width - 60, 160)
        scale = min(usable_h / max(max_r_mm, 1.0), (usable_w * 0.5) / max(0.5 * max_r_mm, 1.0))

        def _world_to_px(x_mm: float, z_mm: float) -> tuple[int, int]:
            px = int(round(cx + x_mm * scale))
            py = int(round(cy - z_mm * scale))
            return px, py

        # 1. Colorize and composite occupancy grid onto radar plot region
        grid = result.occupancy_grid
        gh, gw = grid.shape
        grid_bgr = np.zeros((gh, gw, 3), dtype=np.uint8)
        grid_bgr[grid == BEV_FREE_SPACE] = (65, 138, 52)        # emerald green
        grid_bgr[grid == BEV_OBSTACLE] = (68, 72, 232)          # crimson red
        grid_bgr[grid == BEV_OVERHANG_HAZARD] = (46, 178, 245)  # amber

        # Flip vertically so Z=0 (row 0) is at bottom (cy) and Z=max is at top
        grid_bgr_vis = np.flipud(grid_bgr)
        plot_px = max(16, int(round(max_r_mm * scale)))
        x0 = cx - plot_px // 2
        y0 = cy - plot_px
        resized = cv2.resize(grid_bgr_vis, (plot_px, plot_px), interpolation=cv2.INTER_NEAREST)

        # Clip safely to canvas bounds
        sx1, sy1 = max(0, x0), max(0, y0)
        sx2, sy2 = min(width, x0 + plot_px), min(height, y0 + plot_px)
        rx1, ry1 = sx1 - x0, sy1 - y0
        rx2, ry2 = rx1 + (sx2 - sx1), ry1 + (sy2 - sy1)
        if sx2 > sx1 and sy2 > sy1:
            sub_grid = resized[ry1:ry2, rx1:rx2]
            non_unk = np.any(sub_grid > 0, axis=2)
            roi = canvas[sy1:sy2, sx1:sx2]
            blended = cv2.addWeighted(sub_grid, 0.78, roi, 0.22, 0.0)
            roi[non_unk] = blended[non_unk]

        # 2. Metric range rings (1m, 2m, 3m, 4m)
        ring_col = (74, 62, 52)
        for meters in (1, 2, 3, 4):
            r_mm = meters * 1000.0
            if r_mm > max_r_mm + 1.0:
                continue
            r_px = int(round(r_mm * scale))
            cv2.ellipse(canvas, (cx, cy), (r_px, r_px), 0, 180, 360, ring_col, 1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                f"{meters}m",
                (cx + 5, max(36, cy - r_px + 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                _TEXT_MUTED_BGR,
                1,
                cv2.LINE_AA,
            )

        # 3. Camera frustum FOV rays (-29.3 deg, 0 deg, +29.3 deg)
        for deg, col in ((-self._fov_half_deg, (115, 102, 82)), (0.0, (66, 56, 48)), (self._fov_half_deg, (115, 102, 82))):
            rad = math.radians(deg)
            p_end = _world_to_px(max_r_mm * math.sin(rad), max_r_mm * math.cos(rad))
            cv2.line(canvas, (cx, cy), p_end, col, 1, cv2.LINE_AA)

        # 4. Virtual 2D LiDAR laser scan polyline
        scan_pts: list[tuple[int, int]] = []
        for ang, rng in zip(result.virtual_lidar_angles_deg, result.virtual_lidar_ranges_mm):
            if rng > 0.0:
                rad = math.radians(ang)
                pt_px = _world_to_px(rng * math.sin(rad), rng * math.cos(rad))
                scan_pts.append(pt_px)
                cv2.circle(canvas, pt_px, 2, (120, 240, 255), -1, cv2.LINE_AA)
            else:
                if len(scan_pts) >= 2:
                    cv2.polylines(
                        canvas,
                        [np.asarray(scan_pts, dtype=np.int32)],
                        False,
                        (140, 235, 255),
                        1,
                        cv2.LINE_AA,
                    )
                scan_pts = []
        if len(scan_pts) >= 2:
            cv2.polylines(
                canvas,
                [np.asarray(scan_pts, dtype=np.int32)],
                False,
                (140, 235, 255),
                1,
                cv2.LINE_AA,
            )

        # 5. Optimal collision-free corridor rails & bold cyan heading arrow
        head_rad = math.radians(result.best_heading_deg)
        ux, uz = math.sin(head_rad), math.cos(head_rad)
        # Perpendicular right vector in X-Z plane: (cos, -sin)
        rx, rz = math.cos(head_rad), -math.sin(head_rad)
        half_w = 0.5 * self.robot_width_mm
        corr_len = min(result.max_clear_corridor_mm, max_r_mm)
        for side in (-1.0, +1.0):
            p0 = _world_to_px(side * half_w * rx, side * half_w * rz)
            p1 = _world_to_px(side * half_w * rx + corr_len * ux, side * half_w * rz + corr_len * uz)
            cv2.line(canvas, p0, p1, (165, 145, 45), 1, cv2.LINE_AA)

        tip = _world_to_px(corr_len * ux, corr_len * uz)
        cv2.arrowedLine(canvas, (cx, cy), tip, _CYAN_BGR, 2, cv2.LINE_AA, tipLength=0.08)

        # 6. Robot footprint box at origin
        rw_px = max(8, int(round(0.5 * self.robot_width_mm * scale)))
        rl_px = max(8, int(round(160.0 * scale)))
        cv2.rectangle(canvas, (cx - rw_px, cy - rl_px), (cx + rw_px, cy + rl_px // 2), _TEXT_WHITE_BGR, 1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), 3, _CYAN_BGR, -1, cv2.LINE_AA)

        # 7. Acoustic DOA ray & locked 3D sound target marker
        if result.audio_target is not None:
            at = result.audio_target
            doa_rad = math.radians(at.azimuth_deg)
            doa_end = _world_to_px(max_r_mm * 0.92 * math.sin(doa_rad), max_r_mm * 0.92 * math.cos(doa_rad))
            cv2.line(canvas, (cx, cy), doa_end, _MAGENTA_BGR, 1, cv2.LINE_AA)
            if at.matched_xyz_mm is not None:
                tx, _, tz = at.matched_xyz_mm
                tpx = _world_to_px(tx, tz)
                cv2.circle(canvas, tpx, 10, _MAGENTA_BGR, 1, cv2.LINE_AA)
                cv2.circle(canvas, tpx, 5, _MAGENTA_BGR, 2, cv2.LINE_AA)
                _draw_hud_pill(
                    canvas,
                    f"AUDIO {at.azimuth_deg:+.1f}deg Z={tz:.0f}mm",
                    (min(width - 175, max(8, tpx[0] + 10)), max(38, tpx[1] - 14)),
                    border=_MAGENTA_BGR,
                    font_scale=0.34,
                )

        # 8. Top telemetry bar & safety status badge
        if result.safety_status == "CLEAR":
            status_col = _GREEN_BGR
        elif result.safety_status == "CAUTION":
            status_col = _AMBER_BGR
        else:
            status_col = _RED_BGR

        obs_txt = f"{result.min_obstacle_distance_mm:.0f}mm" if result.min_obstacle_distance_mm is not None else "NONE"
        hdr = (
            f"BEV NAV [{result.safety_status}] | MinObs:{obs_txt} | "
            f"Head:{result.best_heading_deg:+.1f}deg ({result.max_clear_corridor_mm / 1000.0:.2f}m) | "
            f"Free:{result.free_area_m2:.2f}m2 | {result.processing_ms:.1f}ms"
        )
        _draw_hud_pill(canvas, hdr, (8, 8), border=status_col, font_scale=0.37)

        # Compact legend bottom-left
        _draw_hud_pill(
            canvas,
            "GREEN:Free  RED:Obs  AMBER:Overhang  CYAN:Corridor  MAGENTA:DOA",
            (8, height - 26),
            font_scale=0.33,
            fg=_TEXT_MUTED_BGR,
        )
        return canvas


# ---------------------------------------------------------------------------
# VLA / LLM Embodied World-State Scene Graph Builder
# ---------------------------------------------------------------------------


def build_vla_scene_graph(
    telemetry: DeviceTelemetry | None,
    grasp: TabletopGraspResult,
    nav: NavigationBEVResult,
) -> dict[str, Any]:
    """Assemble a deterministic, JSON-serializable Embodied World State for VLA/LLM planners."""
    occ = nav.occupancy_grid
    occ_summary = {
        "grid_size_cells": [int(nav.grid_size_cells[0]), int(nav.grid_size_cells[1])],
        "cell_size_mm": round(float(nav.cell_size_mm), 2),
        "free_cells": int(np.count_nonzero(occ == BEV_FREE_SPACE)),
        "obstacle_cells": int(np.count_nonzero(occ == BEV_OBSTACLE)),
        "overhang_hazard_cells": int(np.count_nonzero(occ == BEV_OVERHANG_HAZARD)),
        "unknown_cells": int(np.count_nonzero(occ == BEV_UNKNOWN)),
    }

    nonzero_lidar = [r for r in nav.virtual_lidar_ranges_mm if r > 0.0]
    lidar_summary = {
        "num_rays": len(nav.virtual_lidar_angles_deg),
        "fov_deg": [
            round(float(nav.virtual_lidar_angles_deg[0]), 2) if nav.virtual_lidar_angles_deg else 0.0,
            round(float(nav.virtual_lidar_angles_deg[-1]), 2) if nav.virtual_lidar_angles_deg else 0.0,
        ],
        "valid_obstacle_returns": len(nonzero_lidar),
        "min_range_mm": round(float(min(nonzero_lidar)), 2) if nonzero_lidar else None,
    }

    manip_objects: list[dict[str, Any]] = []
    for obj in grasp.objects:
        entry = _dataclass_to_plain(obj)
        entry["is_best_grasp"] = bool(grasp.best_grasp_id is not None and obj.object_id == grasp.best_grasp_id)
        manip_objects.append(entry)

    # Deterministic action recommendations for downstream VLA / robot controllers
    recommendations: list[dict[str, Any]] = []
    if nav.safety_status == "EMERGENCY_STOP":
        recommendations.append(
            {
                "priority": 1,
                "action": "EMERGENCY_STOP",
                "reason": (
                    f"Obstacle within critical safety threshold "
                    f"({nav.min_obstacle_distance_mm:.0f} mm < 550 mm)."
                    if nav.min_obstacle_distance_mm is not None
                    else "Critical proximity alert."
                ),
                "target_heading_deg": round(float(nav.best_heading_deg), 2),
                "max_linear_vel_mps": 0.0,
            }
        )
    else:
        speed_scale = 0.25 if nav.safety_status == "CAUTION" else 0.65
        recommendations.append(
            {
                "priority": 2,
                "action": "NAVIGATE_CORRIDOR",
                "reason": f"Safety={nav.safety_status}; widest clear corridor at {nav.best_heading_deg:+.1f} deg.",
                "target_heading_deg": round(float(nav.best_heading_deg), 2),
                "clear_distance_mm": round(float(nav.max_clear_corridor_mm), 1),
                "max_linear_vel_mps": speed_scale,
            }
        )

    if grasp.best_grasp_id is not None:
        best_obj = next((o for o in grasp.objects if o.object_id == grasp.best_grasp_id), None)
        if best_obj is not None:
            recommendations.append(
                {
                    "priority": 1 if nav.safety_status != "EMERGENCY_STOP" else 3,
                    "action": "EXECUTE_TOP_GRASP",
                    "object_id": int(best_obj.object_id),
                    "grasp_center_xyz_mm": [round(float(v), 2) for v in best_obj.grasp_center_xyz_mm],
                    "rpy_deg": [round(float(v), 2) for v in best_obj.rpy_deg],
                    "jaw_opening_mm": round(float(best_obj.jaw_opening_mm), 2),
                    "quality_score": round(float(best_obj.quality_score), 3),
                }
            )
    elif grasp.objects:
        recommendations.append(
            {
                "priority": 3,
                "action": "REPOSITION_FOR_GRASP",
                "reason": "Detected objects exceed gripper width or lack bilateral finger clearance.",
            }
        )

    if nav.audio_target is not None:
        recommendations.append(
            {
                "priority": 2,
                "action": "ORIENT_TO_ACOUSTIC_SOURCE",
                "azimuth_deg": round(float(nav.audio_target.azimuth_deg), 2),
                "confidence": round(float(nav.audio_target.confidence), 3),
                "matched_xyz_mm": (
                    [round(float(v), 2) for v in nav.audio_target.matched_xyz_mm]
                    if nav.audio_target.matched_xyz_mm is not None
                    else None
                ),
                "matched_object_id": nav.audio_target.matched_object_id,
            }
        )

    telemetry_dict: dict[str, Any] | None = None
    if telemetry is not None:
        telemetry_dict = {
            "name": telemetry.name,
            "serial_number": telemetry.serial_number,
            "firmware_version": telemetry.firmware_version,
            "laser_enabled": telemetry.laser_enabled,
            "ldp_enabled": telemetry.ldp_enabled,
            "registration_supported": telemetry.registration_supported,
        }

    return {
        "coordinate_frame": "camera_metric_mm_X_right_Y_down_Z_forward",
        "sensor_telemetry": telemetry_dict,
        "support_plane": _dataclass_to_plain(grasp.plane),
        "manipulable_objects_6dof": manip_objects,
        "best_grasp_id": grasp.best_grasp_id,
        "navigation_corridor": {
            "safety_status": nav.safety_status,
            "min_obstacle_distance_mm": (
                round(float(nav.min_obstacle_distance_mm), 2)
                if nav.min_obstacle_distance_mm is not None
                else None
            ),
            "best_heading_deg": round(float(nav.best_heading_deg), 2),
            "max_clear_corridor_mm": round(float(nav.max_clear_corridor_mm), 2),
            "free_area_m2": round(float(nav.free_area_m2), 4),
            "occupancy_summary": occ_summary,
            "virtual_lidar_summary": lidar_summary,
        },
        "acoustic_attention_3d": _dataclass_to_plain(nav.audio_target),
        "action_recommendations": recommendations,
        "timings_ms": {
            "tabletop_grasp_ms": round(float(grasp.processing_ms), 2),
            "mobile_nav_ms": round(float(nav.processing_ms), 2),
        },
    }
