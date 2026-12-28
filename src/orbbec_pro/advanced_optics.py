"""Advanced Optical Physics & Divergent Sensing Engines for Orbbec Astra Pro.

Exploits Astra Pro's 100µm (0.1 mm) structured-light depth precision, 1280×1024
850nm near-infrared channel, and synchronized RGB-D stream to deliver three
production-grade spatial-sensing engines:

1. ``MultiFrameMeshReconstructor3D``:
   Variance-weighted online Welford super-fusion with outlier-spike rejection,
   discontinuity-aware photometric surface normal estimation, and step-culled
   ``.OBJ`` mesh export (no rubber-sheet artifacts across depth jumps).

2. ``OpticalMicroMotionVibrometer``:
   Non-contact sub-millimeter axial vibrometry exploiting spatial √N noise
   suppression over 100µm structured-light patches to recover 20–80µm respiration
   waveforms (even in pitch darkness) and mechanical oscillations.

3. ``CrossSpectralMaterialScanner``:
   Cross-spectral (400–700nm RGB + 850nm NIR + structured-light speckle dropout)
   classifier separating invisible transparent glass / specular hazards from
   thin stereo occlusion shadows, and distinguishing 850nm-reflective black
   dyed fabrics from carbon-black IR-absorptive materials and bio/foliage.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy import signal

from orbbec_pro.pointcloud import (
    align_ir_to_depth_grid,
    align_rgb_to_depth,
    colorize_depth,
    normalize_ir_u8,
)
from orbbec_pro.types import (
    CameraIntrinsics,
    DepthFrame,
    IRFrame,
    RGBFrame,
    StereoExtrinsics,
    SyncedFrameBundle,
)

# Dark-slate HUD palette (BGR)
_HUD_BG_BGR = (34, 21, 14)
_HUD_PANEL_BGR = (24, 15, 10)
_HUD_GRID_BGR = (58, 44, 34)
_HUD_CYAN_BGR = (240, 200, 56)
_HUD_GREEN_BGR = (110, 225, 95)
_HUD_AMBER_BGR = (60, 190, 250)
_HUD_RED_BGR = (70, 75, 245)
_HUD_TEXT_BGR = (242, 245, 248)
_HUD_MUTED_BGR = (175, 168, 158)

# Cross-spectral material class IDs & metadata
CLASS_UNCLASSIFIED = 0
CLASS_SPECULAR_OR_GLASS_HAZARD = 1
CLASS_NIR_TRANSPARENT_DARK_DYE = 2
CLASS_CARBON_IR_ABSORPTIVE_DARK = 3
CLASS_HIGH_NIR_BIO_OR_FOLIAGE = 4
CLASS_STANDARD_DIFFUSE_MATTE = 5

MATERIAL_CLASS_NAMES: dict[int, str] = {
    CLASS_UNCLASSIFIED: "UNCLASSIFIED_OR_OCCLUSION",
    CLASS_SPECULAR_OR_GLASS_HAZARD: "SPECULAR_OR_GLASS_HAZARD",
    CLASS_NIR_TRANSPARENT_DARK_DYE: "NIR_TRANSPARENT_DARK_DYE",
    CLASS_CARBON_IR_ABSORPTIVE_DARK: "CARBON_IR_ABSORPTIVE_DARK",
    CLASS_HIGH_NIR_BIO_OR_FOLIAGE: "HIGH_NIR_BIO_OR_FOLIAGE",
    CLASS_STANDARD_DIFFUSE_MATTE: "STANDARD_DIFFUSE_MATTE",
}

MATERIAL_CLASS_COLORS_BGR: dict[int, tuple[int, int, int]] = {
    CLASS_UNCLASSIFIED: (28, 24, 24),
    CLASS_SPECULAR_OR_GLASS_HAZARD: (50, 45, 245),
    CLASS_NIR_TRANSPARENT_DARK_DYE: (235, 70, 215),
    CLASS_CARBON_IR_ABSORPTIVE_DARK: (150, 85, 45),
    CLASS_HIGH_NIR_BIO_OR_FOLIAGE: (85, 220, 95),
    CLASS_STANDARD_DIFFUSE_MATTE: (185, 165, 90),
}


def _match_intrinsics(intr: CameraIntrinsics, width: int, height: int) -> CameraIntrinsics:
    if intr.width == width and intr.height == height:
        return intr
    return intr.scaled(width, height)


def _draw_badge(
    img: NDArray[np.uint8],
    text: str,
    org: tuple[int, int],
    bg_color: tuple[int, int, int] = (20, 14, 10),
    fg_color: tuple[int, int, int] = _HUD_TEXT_BGR,
    border_color: tuple[int, int, int] | None = None,
    font_scale: float = 0.44,
    thickness: int = 1,
    alpha: float = 0.78,
) -> tuple[int, int]:
    """Draw a semi-transparent pill badge with crisp anti-aliased text."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = 8, 5
    x1 = max(0, org[0])
    y1 = max(0, org[1])
    x2 = min(img.shape[1] - 1, x1 + tw + pad_x * 2)
    y2 = min(img.shape[0] - 1, y1 + th + baseline + pad_y * 2)
    if x2 > x1 and y2 > y1:
        roi = img[y1:y2, x1:x2]
        overlay = np.full_like(roi, bg_color)
        cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)
        if border_color is not None:
            cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), border_color, 1, cv2.LINE_AA)
    cv2.putText(
        img,
        text,
        (x1 + pad_x, min(img.shape[0] - 2, y1 + pad_y + th)),
        font,
        font_scale,
        fg_color,
        thickness,
        cv2.LINE_AA,
    )
    return (x2 - x1, y2 - y1)


# ============================================================================
# 1. MultiFrameMeshReconstructor3D
# ============================================================================


@dataclass
class MeshReconstructionResult:
    """Output of multi-frame variance-weighted depth super-fusion & normal estimation."""

    frames_integrated: int
    fused_depth_mm: NDArray[np.float32]       # (H, W), 0.0 where invalid
    sigma_map_mm: NDArray[np.float32]         # (H, W), per-pixel temporal std (mm), 0.0 where invalid
    normal_map_xyz: NDArray[np.float32]       # (H, W, 3), unit normals oriented toward camera (-Z)
    normal_map_bgr: NDArray[np.uint8]         # (H, W, 3), R=(nx+1)/2, G=(-ny+1)/2, B=(-nz+1)/2
    median_sigma_mm: float
    valid_ratio: float
    vertex_count: int
    triangle_count: int


class MultiFrameMeshReconstructor3D:
    """Online Welford sub-millimeter depth super-fusion, normal estimator & clean .OBJ exporter."""

    def __init__(
        self,
        outlier_jump_mm: float = 30.0,
        min_valid_count: int = 3,
        max_edge_step_mm: float = 35.0,
    ) -> None:
        if outlier_jump_mm <= 0.0:
            raise ValueError(f"outlier_jump_mm must be > 0, got {outlier_jump_mm}")
        if min_valid_count < 1:
            raise ValueError(f"min_valid_count must be >= 1, got {min_valid_count}")
        if max_edge_step_mm <= 0.0:
            raise ValueError(f"max_edge_step_mm must be > 0, got {max_edge_step_mm}")

        self.outlier_jump_mm = float(outlier_jump_mm)
        self.min_valid_count = int(min_valid_count)
        self.max_edge_step_mm = float(max_edge_step_mm)

        self._shape: tuple[int, int] | None = None
        self._intrinsics: CameraIntrinsics | None = None
        self._frames_integrated: int = 0

        self._count: NDArray[np.int32] | None = None
        self._mean_z: NDArray[np.float64] | None = None
        self._m2_z: NDArray[np.float64] | None = None
        self._outlier_streak: NDArray[np.uint8] | None = None

        self._rgb_sum: NDArray[np.float64] | None = None
        self._rgb_count: NDArray[np.int32] | None = None

    def reset(self) -> None:
        """Clear all integrated depth/color accumulators."""
        self._shape = None
        self._intrinsics = None
        self._frames_integrated = 0
        self._count = None
        self._mean_z = None
        self._m2_z = None
        self._outlier_streak = None
        self._rgb_sum = None
        self._rgb_count = None

    def push_frame(
        self,
        depth: DepthFrame,
        rgb: RGBFrame | None = None,
        extrinsics: StereoExtrinsics | None = None,
    ) -> None:
        """Integrate a single depth frame (+ optional RGB) using vectorized Welford updates."""
        z_f32 = np.asarray(depth.depth_mm, dtype=np.float32)
        if z_f32.ndim != 2:
            raise ValueError(f"depth.depth_mm must be 2D, got shape {z_f32.shape}")
        h, w = z_f32.shape

        if self._shape is None:
            self._shape = (h, w)
            self._intrinsics = _match_intrinsics(depth.intrinsics, w, h)
            self._count = np.zeros((h, w), dtype=np.int32)
            self._mean_z = np.zeros((h, w), dtype=np.float64)
            self._m2_z = np.zeros((h, w), dtype=np.float64)
            self._outlier_streak = np.zeros((h, w), dtype=np.uint8)
        elif self._shape != (h, w):
            raise ValueError(
                f"Depth frame shape {(h, w)} does not match accumulator shape {self._shape}"
            )

        assert self._count is not None
        assert self._mean_z is not None
        assert self._m2_z is not None
        assert self._outlier_streak is not None

        z = z_f32.astype(np.float64, copy=False)
        valid = (z > 0.0) & np.isfinite(z)

        # Classify each valid pixel relative to current running state
        is_empty = valid & (self._count == 0)
        has_obs = valid & (self._count > 0)
        diff = np.abs(z - self._mean_z)
        is_inlier = has_obs & (diff <= self.outlier_jump_mm)
        is_outlier = has_obs & (diff > self.outlier_jump_mm)

        # Outlier handling by support count:
        # - count == 1: initial sample may itself be a spike -> replace with new sample
        # - count >= 2: skip transient flyer; only reset after >=3 consecutive outliers (real scene shift)
        single_replace = is_outlier & (self._count == 1)
        persistent_outlier = is_outlier & (self._count >= 2)
        if np.any(persistent_outlier):
            self._outlier_streak[persistent_outlier] = np.minimum(
                self._outlier_streak[persistent_outlier].astype(np.int32) + 1, 255
            ).astype(np.uint8)
        scene_reset = persistent_outlier & (self._outlier_streak >= 3)

        init_or_reset = is_empty | single_replace | scene_reset

        # 1. Initialize or reset pixels
        if np.any(init_or_reset):
            self._count[init_or_reset] = 1
            self._mean_z[init_or_reset] = z[init_or_reset]
            self._m2_z[init_or_reset] = 0.0
            self._outlier_streak[init_or_reset] = 0

        # 2. Vectorized Welford online mean & M2 variance update on inliers
        if np.any(is_inlier):
            new_cnt = self._count[is_inlier] + 1
            old_mean = self._mean_z[is_inlier]
            z_in = z[is_inlier]
            delta = z_in - old_mean
            new_mean = old_mean + delta / new_cnt.astype(np.float64)
            delta2 = z_in - new_mean

            self._count[is_inlier] = new_cnt
            self._mean_z[is_inlier] = new_mean
            self._m2_z[is_inlier] += delta * delta2
            self._outlier_streak[is_inlier] = 0

        # 3. Running RGB color average registered onto depth pixel grid
        if rgb is not None:
            if self._rgb_sum is None:
                self._rgb_sum = np.zeros((h, w, 3), dtype=np.float64)
                self._rgb_count = np.zeros((h, w), dtype=np.int32)
            assert self._rgb_count is not None

            aligned_bgr = align_rgb_to_depth(depth, rgb, extrinsics=extrinsics)
            aligned_rgb = aligned_bgr[:, :, ::-1].astype(np.float64)
            has_rgb = np.any(aligned_bgr > 0, axis=2)

            rgb_reset_mask = init_or_reset & has_rgb
            if np.any(rgb_reset_mask):
                self._rgb_sum[rgb_reset_mask] = aligned_rgb[rgb_reset_mask]
                self._rgb_count[rgb_reset_mask] = 1

            rgb_inlier_mask = is_inlier & has_rgb
            if np.any(rgb_inlier_mask):
                self._rgb_sum[rgb_inlier_mask] += aligned_rgb[rgb_inlier_mask]
                self._rgb_count[rgb_inlier_mask] += 1

        self._frames_integrated += 1

    def _compute_fused_and_sigma(self) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]:
        if self._shape is None or self._count is None or self._mean_z is None or self._m2_z is None:
            raise RuntimeError("No depth frames have been integrated yet.")

        valid = self._count >= self.min_valid_count
        fused = np.zeros(self._shape, dtype=np.float32)
        fused[valid] = self._mean_z[valid].astype(np.float32)

        sigma = np.zeros(self._shape, dtype=np.float32)
        var_mask = valid & (self._count >= 2)
        if np.any(var_mask):
            denom = (self._count[var_mask] - 1).astype(np.float64)
            variance = np.maximum(self._m2_z[var_mask] / denom, 0.0)
            sigma[var_mask] = np.sqrt(variance).astype(np.float32)

        return fused, sigma, valid

    def _estimate_normals(
        self,
        fused_depth_mm: NDArray[np.float32],
        valid_mask: NDArray[np.bool_],
    ) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
        """Compute discontinuity-aware metric surface normals oriented toward camera (-Z)."""
        assert self._intrinsics is not None
        h, w = fused_depth_mm.shape
        intr = self._intrinsics

        # Step-gated 5x5 Gaussian bilateral pre-smoothing strictly for noise-free gradients
        # (never crosses step discontinuities > min(18 mm, 0.5 * max_edge_step_mm))
        step_gate = min(18.0, self.max_edge_step_mm * 0.5)
        z_pad = np.pad(fused_depth_mm, 2, mode="edge")
        v_pad = np.pad(valid_mask, 2, mode="constant", constant_values=False)
        z_center = fused_depth_mm

        num = np.zeros((h, w), dtype=np.float64)
        den = np.zeros((h, w), dtype=np.float64)
        sigma_s2 = 2.0 * (1.4 ** 2)
        sigma_r2 = 2.0 * (max(step_gate * 0.45, 2.5) ** 2)

        for dy in range(-2, 3):
            for dx in range(-2, 3):
                w_spatial = np.exp(-(dx * dx + dy * dy) / sigma_s2)
                zn = z_pad[2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w]
                vn = v_pad[2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w]
                dz = zn - z_center
                ok = valid_mask & vn & (np.abs(dz) <= step_gate)
                w_tot = np.where(ok, w_spatial * np.exp(-(dz * dz) / sigma_r2), 0.0)
                num += w_tot * zn
                den += w_tot

        z_smooth = np.where(den > 1e-12, num / np.maximum(den, 1e-12), z_center).astype(np.float32)

        # Back-project smoothed depth to 3D metric coordinates (X right, Y down, Z forward)
        u_grid = np.arange(w, dtype=np.float32)[None, :]
        v_grid = np.arange(h, dtype=np.float32)[:, None]
        fx = np.float32(intr.fx)
        fy = np.float32(intr.fy)
        cx = np.float32(intr.cx)
        cy = np.float32(intr.cy)

        px = (u_grid - cx) * z_smooth / fx
        py = (v_grid - cy) * z_smooth / fy
        pz = z_smooth

        # Discontinuity-aware central / one-sided tangent vectors along +u and +v
        edge_tol = self.max_edge_step_mm

        # Horizontal neighbors (left/right)
        z_l = np.pad(pz[:, :-1], ((0, 0), (1, 0)), mode="edge")
        z_r = np.pad(pz[:, 1:], ((0, 0), (0, 1)), mode="edge")
        v_l = np.pad(valid_mask[:, :-1], ((0, 0), (1, 0)), mode="constant", constant_values=False)
        v_r = np.pad(valid_mask[:, 1:], ((0, 0), (0, 1)), mode="constant", constant_values=False)
        ok_l = valid_mask & v_l & (np.abs(pz - z_l) <= edge_tol)
        ok_r = valid_mask & v_r & (np.abs(z_r - pz) <= edge_tol)

        x_l = np.pad(px[:, :-1], ((0, 0), (1, 0)), mode="edge")
        x_r = np.pad(px[:, 1:], ((0, 0), (0, 1)), mode="edge")
        y_l = np.pad(py[:, :-1], ((0, 0), (1, 0)), mode="edge")
        y_r = np.pad(py[:, 1:], ((0, 0), (0, 1)), mode="edge")

        both_h = ok_l & ok_r
        tu_x = np.where(both_h, x_r - x_l, np.where(ok_r, x_r - px, np.where(ok_l, px - x_l, 0.0)))
        tu_y = np.where(both_h, y_r - y_l, np.where(ok_r, y_r - py, np.where(ok_l, py - y_l, 0.0)))
        tu_z = np.where(both_h, z_r - z_l, np.where(ok_r, z_r - pz, np.where(ok_l, pz - z_l, 0.0)))

        # Vertical neighbors (up/down)
        z_u = np.pad(pz[:-1, :], ((1, 0), (0, 0)), mode="edge")
        z_d = np.pad(pz[1:, :], ((0, 1), (0, 0)), mode="edge")
        v_u = np.pad(valid_mask[:-1, :], ((1, 0), (0, 0)), mode="constant", constant_values=False)
        v_d = np.pad(valid_mask[1:, :], ((0, 1), (0, 0)), mode="constant", constant_values=False)
        ok_u = valid_mask & v_u & (np.abs(pz - z_u) <= edge_tol)
        ok_d = valid_mask & v_d & (np.abs(z_d - pz) <= edge_tol)

        x_u = np.pad(px[:-1, :], ((1, 0), (0, 0)), mode="edge")
        x_d = np.pad(px[1:, :], ((0, 1), (0, 0)), mode="edge")
        y_u = np.pad(py[:-1, :], ((1, 0), (0, 0)), mode="edge")
        y_d = np.pad(py[1:, :], ((0, 1), (0, 0)), mode="edge")

        both_v = ok_u & ok_d
        tv_x = np.where(both_v, x_d - x_u, np.where(ok_d, x_d - px, np.where(ok_u, px - x_u, 0.0)))
        tv_y = np.where(both_v, y_d - y_u, np.where(ok_d, y_d - py, np.where(ok_u, py - y_u, 0.0)))
        tv_z = np.where(both_v, z_d - z_u, np.where(ok_d, z_d - pz, np.where(ok_u, pz - z_u, 0.0)))

        # Cross product N = T_v x T_u points toward camera (-Z) for frontal surfaces
        nx = tv_y * tu_z - tv_z * tu_y
        ny = tv_z * tu_x - tv_x * tu_z
        nz = tv_x * tu_y - tv_y * tu_x

        norm = np.sqrt(nx * nx + ny * ny + nz * nz)
        good_norm = valid_mask & (norm > 1e-8)

        normal_xyz = np.zeros((h, w, 3), dtype=np.float32)
        if np.any(good_norm):
            inv_n = 1.0 / np.where(good_norm, norm, 1.0)
            nx_u = (nx * inv_n).astype(np.float32)
            ny_u = (ny * inv_n).astype(np.float32)
            nz_u = (nz * inv_n).astype(np.float32)

            # Enforce camera-facing orientation (nz <= 0)
            flip = nz_u > 0.0
            nx_u = np.where(flip, -nx_u, nx_u)
            ny_u = np.where(flip, -ny_u, ny_u)
            nz_u = np.where(flip, -nz_u, nz_u)

            normal_xyz[good_norm, 0] = nx_u[good_norm]
            normal_xyz[good_norm, 1] = ny_u[good_norm]
            normal_xyz[good_norm, 2] = nz_u[good_norm]

        # Isolated valid pixels without usable neighbors default to camera-facing (0, 0, -1)
        isolated_valid = valid_mask & (~good_norm)
        if np.any(isolated_valid):
            normal_xyz[isolated_valid, 2] = -1.0

        # Standard normal-map BGR visualization:
        # R = (nx + 1)/2, G = (-ny + 1)/2, B = (-nz + 1)/2
        normal_bgr = np.zeros((h, w, 3), dtype=np.uint8)
        if np.any(valid_mask):
            r_ch = np.clip((normal_xyz[:, :, 0] + 1.0) * 127.5, 0.0, 255.0).astype(np.uint8)
            g_ch = np.clip((-normal_xyz[:, :, 1] + 1.0) * 127.5, 0.0, 255.0).astype(np.uint8)
            b_ch = np.clip((-normal_xyz[:, :, 2] + 1.0) * 127.5, 0.0, 255.0).astype(np.uint8)
            normal_bgr[:, :, 0] = np.where(valid_mask, b_ch, 0)
            normal_bgr[:, :, 1] = np.where(valid_mask, g_ch, 0)
            normal_bgr[:, :, 2] = np.where(valid_mask, r_ch, 0)

        return normal_xyz, normal_bgr

    def _build_mesh_geometry(
        self,
        fused_depth_mm: NDArray[np.float32],
        valid_mask: NDArray[np.bool_],
        normal_xyz: NDArray[np.float32],
        mesh_stride: int = 2,
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.int32]]:
        """Build indexed vertices, vertex colors [0..1], vertex normals, and step-culled triangles."""
        if mesh_stride < 1:
            raise ValueError(f"mesh_stride must be >= 1, got {mesh_stride}")
        assert self._intrinsics is not None

        intr = self._intrinsics
        z_sub = fused_depth_mm[::mesh_stride, ::mesh_stride]
        v_sub = valid_mask[::mesh_stride, ::mesh_stride]
        n_sub = normal_xyz[::mesh_stride, ::mesh_stride]
        hs, ws = z_sub.shape

        # Compute quad validity and step-discontinuity culling BEFORE indexing
        if hs >= 2 and ws >= 2:
            v00 = v_sub[:-1, :-1]
            v01 = v_sub[:-1, 1:]
            v10 = v_sub[1:, :-1]
            v11 = v_sub[1:, 1:]
            quad_valid = v00 & v01 & v10 & v11

            z00 = z_sub[:-1, :-1]
            z01 = z_sub[:-1, 1:]
            z10 = z_sub[1:, :-1]
            z11 = z_sub[1:, 1:]

            max_step = np.maximum.reduce(
                [
                    np.abs(z00 - z01),
                    np.abs(z00 - z10),
                    np.abs(z11 - z01),
                    np.abs(z11 - z10),
                    np.abs(z01 - z10),
                ]
            )
            good_quad = quad_valid & (max_step <= self.max_edge_step_mm)
        else:
            good_quad = np.zeros((0, 0), dtype=np.bool_)

        # Assign 1-based vertex indices to all valid subsampled grid points
        vid_map = np.full((hs, ws), -1, dtype=np.int32)
        vr, vc = np.nonzero(v_sub)
        n_verts = int(vr.size)
        if n_verts == 0:
            empty_f3 = np.empty((0, 3), dtype=np.float32)
            empty_i3 = np.empty((0, 3), dtype=np.int32)
            return empty_f3, empty_f3, empty_f3, empty_i3

        vid_map[vr, vc] = np.arange(1, n_verts + 1, dtype=np.int32)

        u_px = (vc * mesh_stride).astype(np.float32)
        v_px = (vr * mesh_stride).astype(np.float32)
        zv = z_sub[vr, vc].astype(np.float32, copy=False)

        verts_xyz = np.empty((n_verts, 3), dtype=np.float32)
        verts_xyz[:, 0] = (u_px - np.float32(intr.cx)) * zv / np.float32(intr.fx)
        verts_xyz[:, 1] = (v_px - np.float32(intr.cy)) * zv / np.float32(intr.fy)
        verts_xyz[:, 2] = zv

        verts_nrm = n_sub[vr, vc].astype(np.float32, copy=False)

        # Normalized [0..1] RGB vertex colors: averaged RGB if available, else depth-turbo fallback
        verts_rgb = np.empty((n_verts, 3), dtype=np.float32)
        if self._rgb_sum is not None and self._rgb_count is not None:
            rgb_sum_sub = self._rgb_sum[::mesh_stride, ::mesh_stride][vr, vc]
            rgb_cnt_sub = self._rgb_count[::mesh_stride, ::mesh_stride][vr, vc]
            has_col = rgb_cnt_sub > 0
            verts_rgb[:] = 0.55
            if np.any(has_col):
                verts_rgb[has_col] = np.clip(
                    (rgb_sum_sub[has_col] / rgb_cnt_sub[has_col, None]) / 255.0,
                    0.0,
                    1.0,
                ).astype(np.float32)
        else:
            # Synthesize pleasant turbo depth-gradient colors normalized to [0..1]
            z_lo = float(np.percentile(zv, 2))
            z_hi = float(np.percentile(zv, 98))
            span = max(z_hi - z_lo, 100.0)
            norm = np.clip((z_hi - zv) / span, 0.0, 1.0)
            gray = (norm * 255.0).astype(np.uint8).reshape(n_verts, 1)
            bgr = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO).reshape(n_verts, 3)
            verts_rgb = (bgr[:, ::-1].astype(np.float32) / 255.0)

        # Assemble 2 camera-facing triangles per valid non-step quad
        qr, qc = np.nonzero(good_quad)
        n_quads = int(qr.size)
        if n_quads == 0:
            return verts_xyz, verts_rgb, verts_nrm, np.empty((0, 3), dtype=np.int32)

        i00 = vid_map[qr, qc]
        i01 = vid_map[qr, qc + 1]
        i10 = vid_map[qr + 1, qc]
        i11 = vid_map[qr + 1, qc + 1]

        tris = np.empty((n_quads * 2, 3), dtype=np.int32)
        # Winding (00, 10, 01) and (10, 11, 01) gives outward normal toward -Z (camera)
        tris[0::2, 0] = i00
        tris[0::2, 1] = i10
        tris[0::2, 2] = i01
        tris[1::2, 0] = i10
        tris[1::2, 1] = i11
        tris[1::2, 2] = i01

        return verts_xyz, verts_rgb, verts_nrm, tris

    def finalize(self, mesh_stride: int = 2) -> MeshReconstructionResult:
        """Finalize fused depth, per-pixel uncertainty map, normals, and mesh counts."""
        fused, sigma, valid = self._compute_fused_and_sigma()
        normal_xyz, normal_bgr = self._estimate_normals(fused, valid)
        verts_xyz, _, _, tris = self._build_mesh_geometry(fused, valid, normal_xyz, mesh_stride)

        valid_sigma = sigma[valid & (self._count >= 2)] if self._count is not None else np.empty((0,))
        median_sigma = float(np.median(valid_sigma)) if valid_sigma.size > 0 else 0.0
        valid_ratio = float(np.count_nonzero(valid)) / float(valid.size)

        return MeshReconstructionResult(
            frames_integrated=self._frames_integrated,
            fused_depth_mm=fused,
            sigma_map_mm=sigma,
            normal_map_xyz=normal_xyz,
            normal_map_bgr=normal_bgr,
            median_sigma_mm=median_sigma,
            valid_ratio=valid_ratio,
            vertex_count=int(verts_xyz.shape[0]),
            triangle_count=int(tris.shape[0]),
        )

    def export_obj(self, path: str | Path, mesh_stride: int = 2) -> tuple[Path, int, int]:
        """Export step-culled indexed 3D mesh with vertex RGB and normals to Wavefront .OBJ."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        fused, _, valid = self._compute_fused_and_sigma()
        normal_xyz, _ = self._estimate_normals(fused, valid)
        verts_xyz, verts_rgb, verts_nrm, tris = self._build_mesh_geometry(
            fused, valid, normal_xyz, mesh_stride=mesh_stride
        )

        n_verts = int(verts_xyz.shape[0])
        n_tris = int(tris.shape[0])

        with out_path.open("w", encoding="ascii") as f:
            f.write("# Generated by orbbec-pro MultiFrameMeshReconstructor3D\n")
            f.write(
                f"# frames={self._frames_integrated} stride={mesh_stride} "
                f"max_edge_step_mm={self.max_edge_step_mm:.1f}\n"
            )
            f.write(f"# vertices={n_verts} triangles={n_tris}\n")

            if n_verts > 0:
                v_lines = [
                    f"v {x:.3f} {y:.3f} {z:.3f} {r:.4f} {g:.4f} {b:.4f}\n"
                    for (x, y, z), (r, g, b) in zip(
                        verts_xyz.tolist(), verts_rgb.tolist(), strict=True
                    )
                ]
                f.writelines(v_lines)

                vn_lines = [
                    f"vn {nx:.5f} {ny:.5f} {nz:.5f}\n"
                    for nx, ny, nz in verts_nrm.tolist()
                ]
                f.writelines(vn_lines)

            if n_tris > 0:
                f_lines = [
                    f"f {a}//{a} {b}//{b} {c}//{c}\n"
                    for a, b, c in tris.tolist()
                ]
                f.writelines(f_lines)

        return out_path, n_verts, n_tris


# ============================================================================
# 2. OpticalMicroMotionVibrometer
# ============================================================================


@dataclass
class VibrometerResult:
    """Non-contact sub-millimeter axial vibrometry & spectral analysis result."""

    frame_count: int
    duration_sec: float
    effective_fps: float
    roi_xywh: tuple[int, int, int, int]
    mean_distance_mm: float
    timestamps_sec: list[float]
    displacement_mm: list[float]   # Zero-mean detrended ΔZ(t); positive = moving closer to camera
    peak_to_peak_mm: float         # Robust 95th - 5th percentile excursion (mm)
    rms_amplitude_mm: float
    dominant_freq_hz: float
    rate_bpm: float
    spectral_snr_db: float
    motion_regime: str             # "RESPIRATION_BAND" | "MECHANICAL_VIBRATION" | "STATIC_NOISE_FLOOR"


class OpticalMicroMotionVibrometer:
    """Non-contact 20–80µm respiration & mechanical vibrometry using 100µm depth patches."""

    def __init__(
        self,
        band_tolerance_mm: float = 60.0,
        trim_fraction: float = 0.15,
        min_freq_hz: float = 0.08,
        max_freq_hz: float = 12.0,
    ) -> None:
        self.band_tolerance_mm = float(band_tolerance_mm)
        self.trim_fraction = float(trim_fraction)
        self.min_freq_hz = float(min_freq_hz)
        self.max_freq_hz = float(max_freq_hz)

    def auto_select_roi(
        self,
        depth_mm: NDArray[np.float32],
        roi_size: int = 64,
    ) -> tuple[int, int, int, int]:
        """Select a high-validity, smooth foreground patch near center/chest ([350..2500 mm])."""
        z = np.asarray(depth_mm, dtype=np.float32)
        if z.ndim != 2:
            raise ValueError(f"depth_mm must be 2D, got shape {z.shape}")
        h, w = z.shape
        rw = max(4, min(int(roi_size), w))
        rh = max(4, min(int(roi_size), h))

        fg = (z >= 350.0) & (z <= 2500.0) & np.isfinite(z)
        z_fg = np.where(fg, z, 0.0).astype(np.float64)
        z2_fg = z_fg * z_fg

        # Integral images for O(1) candidate patch statistics
        ii_cnt = cv2.integral(fg.astype(np.uint8))
        ii_sum = cv2.integral(z_fg)
        ii_sq = cv2.integral(z2_fg)

        area = float(rw * rh)
        stride = max(4, min(rw, rh) // 4)
        cx_img = w * 0.5
        cy_img = h * 0.52
        max_dist = max(float(np.hypot(cx_img, cy_img)), 1.0)

        ys = list(range(0, max(1, h - rh + 1), stride))
        xs = list(range(0, max(1, w - rw + 1), stride))
        if ys[-1] != h - rh:
            ys.append(h - rh)
        if xs[-1] != w - rw:
            xs.append(w - rw)

        best_score = -1.0
        best_roi = ((w - rw) // 2, (h - rh) // 2, rw, rh)
        fallback_ratio = -1.0
        fallback_roi = best_roi

        for y in ys:
            y2 = y + rh
            for x in xs:
                x2 = x + rw
                cnt = int(ii_cnt[y2, x2] - ii_cnt[y, x2] - ii_cnt[y2, x] + ii_cnt[y, x])
                valid_ratio = cnt / area
                if valid_ratio > fallback_ratio:
                    fallback_ratio = valid_ratio
                    fallback_roi = (x, y, rw, rh)
                if valid_ratio < 0.50 or cnt < 16:
                    continue

                s1 = float(ii_sum[y2, x2] - ii_sum[y, x2] - ii_sum[y2, x] + ii_sum[y, x])
                s2 = float(ii_sq[y2, x2] - ii_sq[y, x2] - ii_sq[y2, x] + ii_sq[y, x])
                mean_z = s1 / cnt
                var_z = max(0.0, s2 / cnt - mean_z * mean_z)
                std_z = float(np.sqrt(var_z))

                dist_norm = float(np.hypot((x + rw * 0.5) - cx_img, (y + rh * 0.5) - cy_img)) / max_dist
                center_weight = 1.0 - 0.35 * dist_norm
                near_weight = 1.0 / (1.0 + (mean_z / 1000.0) * 0.25)
                smooth_weight = 1.0 / (1.0 + std_z / 40.0)
                score = valid_ratio * center_weight * near_weight * smooth_weight

                if score > best_score:
                    best_score = score
                    best_roi = (x, y, rw, rh)

        return best_roi if best_score > 0.0 else fallback_roi

    @staticmethod
    def _extract_timestamps_sec(frames: list[DepthFrame]) -> NDArray[np.float64]:
        n = len(frames)
        if n <= 1:
            return np.zeros((n,), dtype=np.float64)

        ts_ns = np.array([f.timestamp_ns for f in frames], dtype=np.int64)
        if ts_ns[-1] > ts_ns[0] and np.all(np.diff(ts_ns) >= 0):
            t_sec = (ts_ns - ts_ns[0]).astype(np.float64) * 1e-9
            if np.any(np.diff(t_sec) > 0):
                return t_sec

        dev_us = np.array([f.device_timestamp_us for f in frames], dtype=np.int64)
        if dev_us[-1] > dev_us[0] and np.all(np.diff(dev_us) >= 0):
            t_sec = (dev_us - dev_us[0]).astype(np.float64) * 1e-6
            if np.any(np.diff(t_sec) > 0):
                return t_sec

        return np.arange(n, dtype=np.float64) / 30.0

    def _compute_spectrum(
        self,
        disp_mm: NDArray[np.float64],
        effective_fps: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float]:
        """Compute Hann-windowed 8x zero-padded power spectrum and dominant peak / SNR."""
        n = disp_mm.size
        if n < 4 or effective_fps <= 0.0:
            return np.zeros((1,), dtype=np.float64), np.zeros((1,), dtype=np.float64), 0.0, 0.0

        n_fft = max(256, 1 << int(np.ceil(np.log2(n * 8))))
        win = np.hanning(n)
        win_sum = float(np.sum(win))
        if win_sum <= 0.0:
            win = np.ones(n, dtype=np.float64)
            win_sum = float(n)

        spectrum = np.fft.rfft(disp_mm * win, n=n_fft)
        power = (np.abs(spectrum) / win_sum) ** 2
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / effective_fps)

        f_hi = min(self.max_freq_hz, effective_fps * 0.5 * 0.9)
        f_lo = self.min_freq_hz
        band_mask = (freqs >= f_lo) & (freqs <= f_hi)
        if not np.any(band_mask):
            return freqs, power, 0.0, 0.0

        band_freqs = freqs[band_mask]
        band_power = power[band_mask]

        pk_idx = int(np.argmax(band_power))
        dom_freq = float(band_freqs[pk_idx])
        peak_power = float(band_power[pk_idx])

        # Estimate spectral noise floor outside the Hann main lobe around the peak
        duration = max((n - 1) / effective_fps, 1e-6)
        lobe_half_width = max(2.0 / duration, 0.12)
        bg_mask = np.abs(band_freqs - dom_freq) > lobe_half_width
        bg_vals = band_power[bg_mask] if np.count_nonzero(bg_mask) >= 5 else band_power
        bg_median = float(np.median(bg_vals))

        snr_db = float(10.0 * np.log10(max(peak_power, 1e-18) / max(bg_median, 1e-18)))
        return freqs, power, dom_freq, snr_db

    def analyze_sequence(
        self,
        frames: list[DepthFrame],
        roi_xywh: tuple[int, int, int, int] | None = None,
    ) -> VibrometerResult:
        """Measure sub-millimeter axial micro-motion from a sequence of DepthFrames."""
        if len(frames) < 4:
            raise ValueError(f"At least 4 depth frames are required, got {len(frames)}")

        h, w = frames[0].depth_mm.shape
        if roi_xywh is None:
            roi_xywh = self.auto_select_roi(frames[0].depth_mm, roi_size=64)

        rx, ry, rw, rh = roi_xywh
        rx = max(0, min(int(rx), w - 1))
        ry = max(0, min(int(ry), h - 1))
        rw = max(1, min(int(rw), w - rx))
        rh = max(1, min(int(rh), h - ry))
        roi_clamped = (rx, ry, rw, rh)

        # Estimate robust baseline median depth across sampled frames
        sample_indices = np.linspace(0, len(frames) - 1, min(len(frames), 15), dtype=int)
        baseline_samples: list[NDArray[np.float32]] = []
        for idx in sample_indices:
            patch = frames[int(idx)].depth_mm[ry : ry + rh, rx : rx + rw]
            valid_vals = patch[(patch > 0.0) & np.isfinite(patch)]
            if valid_vals.size > 0:
                baseline_samples.append(valid_vals)

        if not baseline_samples:
            t_sec = self._extract_timestamps_sec(frames)
            dur = float(t_sec[-1] - t_sec[0]) if t_sec.size > 1 else 0.0
            fps = float((len(frames) - 1) / dur) if dur > 0.0 else 0.0
            return VibrometerResult(
                frame_count=len(frames),
                duration_sec=dur,
                effective_fps=fps,
                roi_xywh=roi_clamped,
                mean_distance_mm=0.0,
                timestamps_sec=t_sec.tolist(),
                displacement_mm=[0.0] * len(frames),
                peak_to_peak_mm=0.0,
                rms_amplitude_mm=0.0,
                dominant_freq_hz=0.0,
                rate_bpm=0.0,
                spectral_snr_db=0.0,
                motion_regime="STATIC_NOISE_FLOOR",
            )

        baseline_z = float(np.median(np.concatenate(baseline_samples)))

        # Per-frame 15%..85% trimmed mean relative to baseline_z ± 60 mm
        z_series = np.full(len(frames), np.nan, dtype=np.float64)
        for i, fr in enumerate(frames):
            patch = fr.depth_mm[ry : ry + rh, rx : rx + rw]
            in_band = (
                (patch > 0.0)
                & np.isfinite(patch)
                & (np.abs(patch - baseline_z) <= self.band_tolerance_mm)
            )
            vals = patch[in_band]
            if vals.size >= 8:
                sorted_vals = np.sort(vals)
                n_v = sorted_vals.size
                lo_i = int(np.floor(self.trim_fraction * n_v))
                hi_i = max(lo_i + 1, int(np.ceil((1.0 - self.trim_fraction) * n_v)))
                z_series[i] = float(np.mean(sorted_vals[lo_i:hi_i]))
            else:
                any_valid = patch[(patch > 0.0) & np.isfinite(patch)]
                if any_valid.size > 0:
                    z_series[i] = float(np.median(any_valid))

        # Fill any isolated invalid frames via linear interpolation
        good = np.isfinite(z_series)
        if not np.all(good):
            idx_all = np.arange(len(frames), dtype=np.float64)
            z_series = np.interp(idx_all, idx_all[good], z_series[good])

        mean_distance_mm = float(np.mean(z_series))

        # Timestamps & uniform resampling when capture timestamps have jitter
        t_raw = self._extract_timestamps_sec(frames)
        duration_sec = float(t_raw[-1] - t_raw[0])
        effective_fps = float((len(frames) - 1) / duration_sec) if duration_sec > 0.0 else 0.0

        # Positive displacement = moving closer to camera (-ΔZ)
        disp_raw = -(z_series - mean_distance_mm)
        if duration_sec > 0.0:
            t_uni = np.linspace(t_raw[0], t_raw[-1], len(frames), dtype=np.float64)
            dt = np.diff(t_raw)
            has_jitter = bool(np.std(dt) > 1e-4 * np.mean(dt)) if dt.size > 1 else False
            if has_jitter:
                # Ensure strictly monotonic x for interpolation
                keep = np.concatenate(([True], np.diff(t_raw) > 0.0))
                disp_uni = np.interp(t_uni, t_raw[keep], disp_raw[keep])
            else:
                disp_uni = disp_raw.copy()
        else:
            t_uni = t_raw
            disp_uni = disp_raw.copy()

        # Linear detrending to suppress slow posture drift, then enforce exact zero-mean
        disp_detrended = signal.detrend(disp_uni, type="linear")
        disp_detrended = disp_detrended - float(np.mean(disp_detrended))

        p5, p95 = np.percentile(disp_detrended, [5.0, 95.0])
        peak_to_peak_mm = float(p95 - p5)
        _, _, dom_freq_hz, snr_db = self._compute_spectrum(disp_detrended, effective_fps)

        # Short-window Rayleigh/detrend bias correction:
        # When fewer than ~3 full oscillation cycles fit in the window, naive linear detrending
        # + Hann windowing leaks energy between the linear trend, +f, and -f lobes.
        # Refine via BIC-selected Generalized Least-Squares comparing:
        #   Model 0 (pure oscillation):  y = c0 + A*cos(wt) + B*sin(wt)
        #   Model 1 (drift+oscillation): y = c0 + c1*t + A*cos(wt) + B*sin(wt)
        if (
            duration_sec > 0.0
            and dom_freq_hz > 0.0
            and (dom_freq_hz * duration_sec) < 3.0
            and snr_db >= 8.0
            and peak_to_peak_mm >= 0.12
        ):
            f_search_hi = min(self.max_freq_hz, effective_fps * 0.45, max(1.0, 3.0 / duration_sec))
            f_search_lo = max(self.min_freq_hz, 0.10)
            if f_search_hi > f_search_lo:
                n_pts = float(t_uni.size)
                t_norm = (t_uni - float(np.mean(t_uni))) / duration_sec
                ones = np.ones_like(t_uni)
                reg0 = np.diag([1e-9, 1e-9, 1e-9])
                reg1 = np.diag([1e-9, 1e-3, 1e-9, 1e-9])
                rss_trend = float(np.sum(disp_detrended * disp_detrended))

                cand_freqs = np.linspace(f_search_lo, f_search_hi, 320, dtype=np.float64)
                best0_rss = float("inf")
                best0_f = dom_freq_hz
                best0_beta: NDArray[np.float64] | None = None

                best1_rss = float("inf")
                best1_f = dom_freq_hz
                best1_beta: NDArray[np.float64] | None = None

                for f_cand in cand_freqs:
                    omega_t = (2.0 * np.pi * f_cand) * t_uni
                    cw = np.cos(omega_t)
                    sw = np.sin(omega_t)

                    x0 = np.column_stack((ones, cw, sw))
                    try:
                        b0 = np.linalg.solve(x0.T @ x0 + reg0, x0.T @ disp_uni)
                        r0 = disp_uni - (x0 @ b0)
                        rss0 = float(np.dot(r0, r0))
                        if rss0 < best0_rss:
                            best0_rss = rss0
                            best0_f = float(f_cand)
                            best0_beta = b0
                    except np.linalg.LinAlgError:
                        pass

                    x1 = np.column_stack((ones, t_norm, cw, sw))
                    try:
                        b1 = np.linalg.solve(x1.T @ x1 + reg1, x1.T @ disp_uni)
                        r1 = disp_uni - (x1 @ b1)
                        rss1 = float(np.dot(r1, r1))
                        if rss1 < best1_rss:
                            best1_rss = rss1
                            best1_f = float(f_cand)
                            best1_beta = b1
                    except np.linalg.LinAlgError:
                        pass

                if best0_beta is not None and best1_beta is not None:
                    log_n = float(np.log(max(n_pts, 2.0)))
                    bic0 = n_pts * float(np.log(max(best0_rss / n_pts, 1e-18))) + 3.0 * log_n
                    bic1 = n_pts * float(np.log(max(best1_rss / n_pts, 1e-18))) + 4.0 * log_n

                    if bic1 + 2.0 < bic0:
                        chosen_rss, chosen_f = best1_rss, best1_f
                        disp_clean = disp_uni - (best1_beta[0] + best1_beta[1] * t_norm)
                    else:
                        chosen_rss, chosen_f = best0_rss, best0_f
                        disp_clean = disp_uni - best0_beta[0]

                    r2_gain = 1.0 - (chosen_rss / max(rss_trend, 1e-18))
                    if r2_gain >= 0.45:
                        disp_detrended = disp_clean - float(np.mean(disp_clean))
                        p5, p95 = np.percentile(disp_detrended, [5.0, 95.0])
                        peak_to_peak_mm = float(p95 - p5)
                        dom_freq_hz = chosen_f
                        _, _, _, snr_refined = self._compute_spectrum(disp_detrended, effective_fps)
                        snr_db = max(snr_db, snr_refined)

        rms_amplitude_mm = float(np.sqrt(np.mean(disp_detrended * disp_detrended)))
        rate_bpm = float(dom_freq_hz * 60.0)

        if 0.10 <= dom_freq_hz <= 0.75 and peak_to_peak_mm >= 0.35:
            regime = "RESPIRATION_BAND"
        elif dom_freq_hz > 0.75 and peak_to_peak_mm >= 0.15:
            regime = "MECHANICAL_VIBRATION"
        else:
            regime = "STATIC_NOISE_FLOOR"

        return VibrometerResult(
            frame_count=len(frames),
            duration_sec=duration_sec,
            effective_fps=effective_fps,
            roi_xywh=roi_clamped,
            mean_distance_mm=mean_distance_mm,
            timestamps_sec=[float(x) for x in t_uni],
            displacement_mm=[float(x) for x in disp_detrended],
            peak_to_peak_mm=peak_to_peak_mm,
            rms_amplitude_mm=rms_amplitude_mm,
            dominant_freq_hz=dom_freq_hz,
            rate_bpm=rate_bpm,
            spectral_snr_db=snr_db,
            motion_regime=regime,
        )

    def render_vibrometer_hud(
        self,
        result: VibrometerResult,
        ref_depth: DepthFrame | None = None,
        width: int = 800,
        height: int = 460,
    ) -> NDArray[np.uint8]:
        """Render an oscilloscope-grade dark-mode HUD with waveform, FFT spectrum & ROI preview."""
        canvas = np.full((height, width, 3), _HUD_BG_BGR, dtype=np.uint8)

        # Header bar
        header_h = 42
        cv2.rectangle(canvas, (0, 0), (width - 1, header_h), _HUD_PANEL_BGR, -1)
        cv2.line(canvas, (0, header_h), (width - 1, header_h), _HUD_GRID_BGR, 1)

        if result.motion_regime == "RESPIRATION_BAND":
            regime_col = _HUD_GREEN_BGR
        elif result.motion_regime == "MECHANICAL_VIBRATION":
            regime_col = _HUD_AMBER_BGR
        else:
            regime_col = _HUD_MUTED_BGR

        cv2.putText(
            canvas,
            "OPTICAL MICRO-MOTION VIBROMETER (100um)",
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            _HUD_CYAN_BGR,
            1,
            cv2.LINE_AA,
        )
        _draw_badge(
            canvas,
            f"{result.motion_regime} | {result.dominant_freq_hz:.2f} Hz ({result.rate_bpm:.1f} BPM)",
            (max(12, width - 355), 8),
            fg_color=regime_col,
            border_color=regime_col,
            font_scale=0.40,
        )

        # Layout geometry: Left charts (66% width), Right ROI preview & telemetry (34% width)
        pad = 12
        right_w = max(210, int(width * 0.31))
        left_w = max(260, width - right_w - pad * 3)
        avail_h = height - header_h - pad * 3
        wave_h = int(avail_h * 0.54)
        fft_h = avail_h - wave_h

        wx1, wy1 = pad, header_h + pad
        wx2, wy2 = wx1 + left_w, wy1 + wave_h

        fx1, fy1 = pad, wy2 + pad
        fx2, fy2 = fx1 + left_w, fy1 + fft_h

        rx1, ry1 = wx2 + pad, header_h + pad
        rx2, ry2 = width - pad, height - pad

        # --- Top-Left: Sub-millimeter axial waveform ΔZ(t) ---
        cv2.rectangle(canvas, (wx1, wy1), (wx2, wy2), _HUD_PANEL_BGR, -1)
        cv2.rectangle(canvas, (wx1, wy1), (wx2, wy2), _HUD_GRID_BGR, 1)

        plot_l = wx1 + 48
        plot_r = wx2 - 14
        plot_t = wy1 + 26
        plot_b = wy2 - 22

        # Grid lines
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            gy = int(round(plot_t + frac * (plot_b - plot_t)))
            col = (82, 70, 58) if frac == 0.5 else _HUD_GRID_BGR
            cv2.line(canvas, (plot_l, gy), (plot_r, gy), col, 1, cv2.LINE_AA)
        for frac in (0.2, 0.4, 0.6, 0.8):
            gx = int(round(plot_l + frac * (plot_r - plot_l)))
            cv2.line(canvas, (gx, plot_t), (gx, plot_b), _HUD_GRID_BGR, 1, cv2.LINE_AA)

        disp = np.asarray(result.displacement_mm, dtype=np.float64)
        ts = np.asarray(result.timestamps_sec, dtype=np.float64)
        y_span = max(float(np.max(np.abs(disp))) * 1.25 if disp.size > 0 else 0.5, 0.25)

        cv2.putText(
            canvas,
            f"AXIAL DISPLACEMENT dZ(t) | P2P {result.peak_to_peak_mm:.3f}mm | RMS {result.rms_amplitude_mm:.3f}mm",
            (wx1 + 8, wy1 + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            _HUD_TEXT_BGR,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(canvas, f"+{y_span:.2f}", (wx1 + 4, plot_t + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.32, _HUD_MUTED_BGR, 1, cv2.LINE_AA)
        cv2.putText(canvas, " 0.00", (wx1 + 4, (plot_t + plot_b) // 2 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.32, _HUD_MUTED_BGR, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"-{y_span:.2f}", (wx1 + 4, plot_b + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.32, _HUD_MUTED_BGR, 1, cv2.LINE_AA)

        if disp.size >= 2 and ts.size == disp.size:
            t_max = max(float(ts[-1] - ts[0]), 1e-6)
            xs_px = plot_l + ((ts - ts[0]) / t_max) * (plot_r - plot_l)
            ys_px = (plot_t + plot_b) * 0.5 - (disp / y_span) * ((plot_b - plot_t) * 0.5)
            ys_px = np.clip(ys_px, plot_t, plot_b)
            pts = np.stack([xs_px, ys_px], axis=1).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], isClosed=False, color=_HUD_CYAN_BGR, thickness=2, lineType=cv2.LINE_AA)
            cv2.putText(
                canvas,
                f"0.0s -> {t_max:.2f}s ({result.effective_fps:.1f} FPS)",
                (plot_r - 145, wy2 - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.33,
                _HUD_MUTED_BGR,
                1,
                cv2.LINE_AA,
            )

        # --- Bottom-Left: FFT Power Spectrum ---
        cv2.rectangle(canvas, (fx1, fy1), (fx2, fy2), _HUD_PANEL_BGR, -1)
        cv2.rectangle(canvas, (fx1, fy1), (fx2, fy2), _HUD_GRID_BGR, 1)

        fplot_l = fx1 + 48
        fplot_r = fx2 - 14
        fplot_t = fy1 + 26
        fplot_b = fy2 - 22

        cv2.putText(
            canvas,
            f"FFT POWER SPECTRUM | Peak {result.dominant_freq_hz:.2f} Hz ({result.rate_bpm:.1f} BPM) | SNR {result.spectral_snr_db:.1f} dB",
            (fx1 + 8, fy1 + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.37,
            _HUD_TEXT_BGR,
            1,
            cv2.LINE_AA,
        )

        freqs, power, _, _ = self._compute_spectrum(disp, result.effective_fps)
        f_disp_max = min(max(2.5, result.dominant_freq_hz * 2.2), max(self.max_freq_hz, 1.0))
        if result.effective_fps > 0.0:
            f_disp_max = min(f_disp_max, result.effective_fps * 0.45)
        f_disp_max = max(f_disp_max, 1.0)

        # Shade respiration band [0.10..0.75 Hz]
        rx_lo = int(round(fplot_l + (0.10 / f_disp_max) * (fplot_r - fplot_l)))
        rx_hi = int(round(fplot_l + (min(0.75, f_disp_max) / f_disp_max) * (fplot_r - fplot_l)))
        if rx_hi > rx_lo:
            band_roi = canvas[fplot_t:fplot_b, max(fplot_l, rx_lo) : min(fplot_r, rx_hi)]
            band_tint = np.full_like(band_roi, (45, 75, 45))
            cv2.addWeighted(band_tint, 0.35, band_roi, 0.65, 0.0, dst=band_roi)

        mask_vis = (freqs >= 0.05) & (freqs <= f_disp_max)
        if np.count_nonzero(mask_vis) >= 2:
            fv = freqs[mask_vis]
            pv = np.sqrt(np.maximum(power[mask_vis], 0.0))  # amplitude spectrum
            p_max = max(float(np.max(pv)), 1e-6)
            fxs = fplot_l + (fv / f_disp_max) * (fplot_r - fplot_l)
            fys = fplot_b - (pv / p_max) * (fplot_b - fplot_t - 4)
            fpts = np.stack([fxs, fys], axis=1).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [fpts], isClosed=False, color=regime_col, thickness=2, lineType=cv2.LINE_AA)

            # Peak marker
            if 0.05 <= result.dominant_freq_hz <= f_disp_max:
                pk_x = int(round(fplot_l + (result.dominant_freq_hz / f_disp_max) * (fplot_r - fplot_l)))
                cv2.line(canvas, (pk_x, fplot_t), (pk_x, fplot_b), _HUD_RED_BGR, 1, cv2.LINE_AA)
                cv2.circle(canvas, (pk_x, fplot_t + 6), 4, _HUD_RED_BGR, -1, cv2.LINE_AA)

        cv2.putText(canvas, "0 Hz", (fplot_l, fy2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.32, _HUD_MUTED_BGR, 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"{f_disp_max:.1f} Hz",
            (fplot_r - 36, fy2 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            _HUD_MUTED_BGR,
            1,
            cv2.LINE_AA,
        )

        # --- Right Panel: ROI Preview + Telemetry ---
        cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), _HUD_PANEL_BGR, -1)
        cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), _HUD_GRID_BGR, 1)

        cv2.putText(
            canvas,
            "ROI DEPTH PREVIEW",
            (rx1 + 10, ry1 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            _HUD_CYAN_BGR,
            1,
            cv2.LINE_AA,
        )

        preview_top = ry1 + 28
        preview_w = max(40, (rx2 - rx1) - 16)
        preview_h = int(preview_w * 0.75)
        if preview_top + preview_h > ry2 - 115:
            preview_h = max(40, (ry2 - 115) - preview_top)

        if ref_depth is not None and preview_h >= 40:
            depth_vis = colorize_depth(ref_depth)
            dh, dw = depth_vis.shape[:2]
            rx, ry, rw, rh = result.roi_xywh
            cv2.rectangle(depth_vis, (rx, ry), (rx + rw, ry + rh), _HUD_CYAN_BGR, 3, cv2.LINE_AA)
            cx_r, cy_r = rx + rw // 2, ry + rh // 2
            cv2.drawMarker(depth_vis, (cx_r, cy_r), _HUD_TEXT_BGR, cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA)
            thumb = cv2.resize(depth_vis, (preview_w, preview_h), interpolation=cv2.INTER_AREA)
            canvas[preview_top : preview_top + preview_h, rx1 + 8 : rx1 + 8 + preview_w] = thumb
            cv2.rectangle(
                canvas,
                (rx1 + 8, preview_top),
                (rx1 + 8 + preview_w - 1, preview_top + preview_h - 1),
                _HUD_CYAN_BGR,
                1,
            )
            info_y = preview_top + preview_h + 20
        else:
            info_y = preview_top + 18

        telemetry_lines = [
            f"Distance: {result.mean_distance_mm:.1f} mm",
            f"ROI: x={result.roi_xywh[0]} y={result.roi_xywh[1]}",
            f"Size: {result.roi_xywh[2]}x{result.roi_xywh[3]} px",
            f"Frames: {result.frame_count} ({result.duration_sec:.2f}s)",
            f"P2P: {result.peak_to_peak_mm:.3f} mm",
            f"SNR: {result.spectral_snr_db:.1f} dB",
        ]
        for line in telemetry_lines:
            if info_y >= ry2 - 6:
                break
            cv2.putText(
                canvas,
                line,
                (rx1 + 10, info_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.39,
                _HUD_TEXT_BGR,
                1,
                cv2.LINE_AA,
            )
            info_y += 19

        return canvas


# ============================================================================
# 3. CrossSpectralMaterialScanner
# ============================================================================


@dataclass
class SpectralMaterialResult:
    """Cross-spectral RGB + 850nm NIR + speckle-dropout material & glass hazard map."""

    class_map: NDArray[np.uint8]                    # (H, W), values in 0..5
    class_ratios: dict[str, float]                  # class_name -> area fraction [0..1]
    glass_hazard_detected: bool
    glass_hazard_bboxes: list[tuple[int, int, int, int]]
    nir_rgb_ratio_mean: float


class CrossSpectralMaterialScanner:
    """Fuses 400–700nm RGB, 850nm NIR (1280×1024 -> depth grid), and depth dropouts."""

    def __init__(
        self,
        occlusion_kernel_px: int = 11,
        min_glass_area_px: int = 150,
    ) -> None:
        if occlusion_kernel_px < 3:
            raise ValueError(f"occlusion_kernel_px must be >= 3, got {occlusion_kernel_px}")
        self.occlusion_kernel_px = int(occlusion_kernel_px)
        self.min_glass_area_px = int(min_glass_area_px)

    def _prepare_rgb_on_depth_grid(
        self,
        bundle: SyncedFrameBundle,
        extrinsics: StereoExtrinsics | None,
    ) -> NDArray[np.uint8] | None:
        """Align RGB onto depth grid, preserving visible RGB through depth==0 glass cutouts."""
        if bundle.rgb is None:
            return None

        depth = bundle.depth
        h, w = depth.depth_mm.shape
        rgb = bundle.rgb

        # Direct resized RGB acts as fallback for depth==0 transparent regions & out-of-FOV edges
        rgb_h, rgb_w = rgb.bgr.shape[:2]
        if (rgb_h, rgb_w) == (h, w):
            rgb_fallback = rgb.bgr
        else:
            interp = cv2.INTER_AREA if (rgb_w > w or rgb_h > h) else cv2.INTER_LINEAR
            rgb_fallback = cv2.resize(rgb.bgr, (w, h), interpolation=interp)

        aligned = align_rgb_to_depth(depth, rgb, extrinsics=extrinsics)
        valid_depth = (depth.depth_mm > 0.0) & np.isfinite(depth.depth_mm)
        has_aligned = np.any(aligned > 0, axis=2) & valid_depth

        # Combine: exact stereo-projected RGB where depth is valid & inside RGB FOV,
        # and direct RGB view for depth==0 dropout holes (transparent glass / mirrors)
        out = rgb_fallback.copy()
        out[has_aligned] = aligned[has_aligned]
        return out

    @staticmethod
    def _prepare_ir_norm(bundle: SyncedFrameBundle, target_hw: tuple[int, int]) -> tuple[NDArray[np.float32], NDArray[np.float32]] | None:
        """Align 1280x1024 (or arbitrary) uint16 IR to depth grid and normalize to [0..1]."""
        if bundle.ir is None:
            return None

        ir_aligned = align_ir_to_depth_grid(bundle.ir.ir_u16, target_hw)
        ir_f32 = ir_aligned.astype(np.float32, copy=False)

        # Physical ratio normalization preserving zero-reflectance floor and ignoring 1% glare spikes
        p99 = float(np.percentile(ir_f32, 99.0))
        scale_hi = max(p99, 255.0)
        ir_norm = np.clip(ir_f32 / scale_hi, 0.0, 1.0).astype(np.float32)
        return ir_f32, ir_norm

    def analyze(
        self,
        bundle: SyncedFrameBundle,
        extrinsics: StereoExtrinsics | None = None,
    ) -> SpectralMaterialResult:
        """Run cross-spectral material segmentation and invisible glass / specular hazard detection."""
        depth_mm = np.asarray(bundle.depth.depth_mm, dtype=np.float32)
        h, w = depth_mm.shape
        valid_depth = (depth_mm > 0.0) & np.isfinite(depth_mm)
        dropout_mask = ~valid_depth

        rgb_bgr = self._prepare_rgb_on_depth_grid(bundle, extrinsics=extrinsics)
        ir_pack = self._prepare_ir_norm(bundle, (h, w))
        ir_f32, ir_norm = ir_pack if ir_pack is not None else (None, None)

        class_map = np.full((h, w), CLASS_UNCLASSIFIED, dtype=np.uint8)

        # Compute RGB luminance & texture cues if RGB is available
        luma: NDArray[np.float32] | None = None
        rgb_norm: NDArray[np.float32] | None = None
        bg_norm: NDArray[np.float32] | None = None
        grad_mag: NDArray[np.float32] | None = None

        if rgb_bgr is not None:
            b_f = rgb_bgr[:, :, 0].astype(np.float32)
            g_f = rgb_bgr[:, :, 1].astype(np.float32)
            r_f = rgb_bgr[:, :, 2].astype(np.float32)
            luma = 0.2126 * r_f + 0.7152 * g_f + 0.0722 * b_f
            rgb_norm = luma / 255.0
            bg_norm = (0.5 * (b_f + g_f)) / 255.0

            gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
            grad_mag = cv2.magnitude(gx, gy)

        # --- Step 1: Invisible Glass / Specular Hazard Detection on Depth-Dropout Islands ---
        # Morphological opening with an 11x11 ellipse eliminates thin (<10px) stereo occlusion
        # shadows along depth edges while preserving genuine 2D transparent/specular surfaces.
        k = self.occlusion_kernel_px
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        opened_dropouts = cv2.morphologyEx(dropout_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        # Intersect with original dropout mask so dilation never bleeds into valid depth pixels
        interior_dropouts = (opened_dropouts > 0) & dropout_mask

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            interior_dropouts.astype(np.uint8), connectivity=8
        )

        glass_bboxes: list[tuple[int, int, int, int]] = []
        ir_max_val = float(np.max(ir_f32)) if ir_f32 is not None else 0.0

        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < self.min_glass_area_px:
                continue

            comp_mask = labels == lbl
            is_rgb_visible = False
            is_ir_glare = False

            if luma is not None and grad_mag is not None:
                comp_luma = luma[comp_mask]
                mean_luma = float(np.mean(comp_luma))
                std_luma = float(np.std(comp_luma))
                mean_grad = float(np.mean(grad_mag[comp_mask]))
                if mean_luma >= 22.0 and (std_luma >= 5.0 or mean_grad >= 4.0 or mean_luma >= 45.0):
                    is_rgb_visible = True

            if ir_norm is not None and ir_f32 is not None and ir_max_val > 255.0:
                comp_ir = ir_norm[comp_mask]
                glare_frac = float(np.mean(comp_ir >= 0.92))
                if glare_frac >= 0.15 or float(np.mean(comp_ir)) >= 0.85:
                    is_ir_glare = True

            if is_rgb_visible or is_ir_glare:
                class_map[comp_mask] = CLASS_SPECULAR_OR_GLASS_HAZARD
                bx = int(stats[lbl, cv2.CC_STAT_LEFT])
                by = int(stats[lbl, cv2.CC_STAT_TOP])
                bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                glass_bboxes.append((bx, by, bw, bh))

        # --- Step 2: Cross-Spectral Material Classification on Valid-Depth Surfaces ---
        nir_rgb_ratio_mean = 0.0
        if np.any(valid_depth):
            # Default all valid-depth pixels to standard diffuse matte
            class_map[valid_depth] = CLASS_STANDARD_DIFFUSE_MATTE

            if rgb_norm is not None and luma is not None and bg_norm is not None and ir_norm is not None:
                nir_rgb_ratio = ir_norm / (rgb_norm + 0.05)
                nir_bg_ratio = ir_norm / (bg_norm + 0.05)
                nir_rgb_ratio_mean = float(np.mean(nir_rgb_ratio[valid_depth]))

                # Class 4: High-NIR Bio / Foliage / Skin
                bio_mask = (
                    valid_depth
                    & (luma >= 52.0)
                    & (luma <= 220.0)
                    & (ir_norm > 0.45)
                    & (nir_bg_ratio > 1.45)
                    & (ir_norm > rgb_norm * 1.25)
                )
                class_map[bio_mask] = CLASS_HIGH_NIR_BIO_OR_FOLIAGE

                # Class 3: Carbon-Black / Anodized Metal / Rubber (dark in both visible & 850nm)
                carbon_mask = valid_depth & (luma < 52.0) & (ir_norm <= 0.35)
                class_map[carbon_mask] = CLASS_CARBON_IR_ABSORPTIVE_DARK

                # Class 2: 850nm-Reflective Dark Dye / Technical Fabric
                dark_dye_mask = (
                    valid_depth
                    & (luma < 52.0)
                    & (ir_norm > 0.48)
                    & (nir_rgb_ratio > 2.2)
                )
                class_map[dark_dye_mask] = CLASS_NIR_TRANSPARENT_DARK_DYE

            elif ir_norm is not None:
                # IR + Depth only (pitch darkness): distinguish IR-absorptive dark from diffuse
                class_map[valid_depth & (ir_norm <= 0.25)] = CLASS_CARBON_IR_ABSORPTIVE_DARK

        total_px = float(h * w)
        class_ratios = {
            name: float(np.count_nonzero(class_map == cid)) / total_px
            for cid, name in MATERIAL_CLASS_NAMES.items()
        }

        return SpectralMaterialResult(
            class_map=class_map,
            class_ratios=class_ratios,
            glass_hazard_detected=len(glass_bboxes) > 0,
            glass_hazard_bboxes=glass_bboxes,
            nir_rgb_ratio_mean=nir_rgb_ratio_mean,
        )

    def render_material_hud(
        self,
        bundle: SyncedFrameBundle,
        result: SpectralMaterialResult,
    ) -> NDArray[np.uint8]:
        """Render blended spectral material overlay with hazard boxes & legend bar (BGR uint8)."""
        h, w = result.class_map.shape

        # Base layer: aligned/fallback RGB if present, else normalized 850nm IR
        base_bgr = self._prepare_rgb_on_depth_grid(bundle, extrinsics=None)
        if base_bgr is None:
            if bundle.ir is not None:
                ir_aligned = align_ir_to_depth_grid(bundle.ir.ir_u16, (h, w))
                ir_u8 = normalize_ir_u8(
                    IRFrame(
                        ir_u16=ir_aligned,
                        laser_enabled=bundle.ir.laser_enabled,
                        timestamp_ns=bundle.ir.timestamp_ns,
                        device_timestamp_us=bundle.ir.device_timestamp_us,
                        frame_index=bundle.ir.frame_index,
                    ),
                    clahe=True,
                )
                base_bgr = cv2.cvtColor(ir_u8, cv2.COLOR_GRAY2BGR)
            else:
                base_bgr = colorize_depth(bundle.depth)

        # Build LUT-mapped color overlay for classes 0..5
        lut = np.zeros((256, 3), dtype=np.uint8)
        for cid, col in MATERIAL_CLASS_COLORS_BGR.items():
            lut[cid] = col
        overlay = lut[result.class_map]

        blended = cv2.addWeighted(base_bgr, 0.55, overlay, 0.45, 0.0)

        # Draw glass / specular hazard bounding boxes and warning labels
        for bx, by, bw, bh in result.glass_hazard_bboxes:
            cv2.rectangle(blended, (bx, by), (bx + bw, by + bh), _HUD_RED_BGR, 2, cv2.LINE_AA)
            # Corner accents
            tick = min(14, max(6, min(bw, bh) // 4))
            for cx, cy, dx, dy in (
                (bx, by, 1, 1),
                (bx + bw, by, -1, 1),
                (bx, by + bh, 1, -1),
                (bx + bw, by + bh, -1, -1),
            ):
                cv2.line(blended, (cx, cy), (cx + dx * tick, cy), _HUD_AMBER_BGR, 2, cv2.LINE_AA)
                cv2.line(blended, (cx, cy), (cx, cy + dy * tick), _HUD_AMBER_BGR, 2, cv2.LINE_AA)

            label_y = max(36, by - 24)
            _draw_badge(
                blended,
                "GLASS / SPECULAR HAZARD!",
                (bx, label_y),
                bg_color=(20, 15, 75),
                fg_color=_HUD_TEXT_BGR,
                border_color=_HUD_RED_BGR,
                font_scale=0.40,
            )

        # Top status banner
        status_txt = "GLASS HAZARD DETECTED" if result.glass_hazard_detected else "PATH CLEAR"
        status_col = _HUD_RED_BGR if result.glass_hazard_detected else _HUD_GREEN_BGR
        _draw_badge(
            blended,
            f"CROSS-SPECTRAL MATERIAL SCANNER | NIR/RGB {result.nir_rgb_ratio_mean:.2f} | {status_txt}",
            (10, 8),
            fg_color=_HUD_TEXT_BGR,
            border_color=status_col,
            font_scale=0.41,
        )

        # Bottom spectral class legend bar
        legend_h = 34
        canvas = np.zeros((h + legend_h, w, 3), dtype=np.uint8)
        canvas[:h, :w] = blended
        canvas[h:, :] = _HUD_PANEL_BGR
        cv2.line(canvas, (0, h), (w - 1, h), _HUD_GRID_BGR, 1)

        legend_items = [
            (CLASS_SPECULAR_OR_GLASS_HAZARD, "GLASS/SPEC"),
            (CLASS_NIR_TRANSPARENT_DARK_DYE, "NIR-FABRIC"),
            (CLASS_CARBON_IR_ABSORPTIVE_DARK, "CARBON-DARK"),
            (CLASS_HIGH_NIR_BIO_OR_FOLIAGE, "BIO/FOLIAGE"),
            (CLASS_STANDARD_DIFFUSE_MATTE, "DIFFUSE"),
        ]
        slot_w = max(80, w // len(legend_items))
        for idx, (cid, short_name) in enumerate(legend_items):
            lx = idx * slot_w + 8
            ly = h + 10
            col = MATERIAL_CLASS_COLORS_BGR[cid]
            cv2.rectangle(canvas, (lx, ly), (lx + 12, ly + 12), col, -1)
            cv2.rectangle(canvas, (lx, ly), (lx + 12, ly + 12), _HUD_TEXT_BGR, 1)
            pct = result.class_ratios.get(MATERIAL_CLASS_NAMES[cid], 0.0) * 100.0
            cv2.putText(
                canvas,
                f"{short_name} {pct:4.1f}%",
                (lx + 17, ly + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.33,
                _HUD_TEXT_BGR,
                1,
                cv2.LINE_AA,
            )

        return canvas
