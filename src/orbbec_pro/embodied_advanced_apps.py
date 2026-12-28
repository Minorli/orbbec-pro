"""Next-generation industrial 3D optical, safety & metrology applications for Orbbec Astra Pro.

All geometry operates in right-handed pinhole camera coordinates (millimeters):
    +X right, +Y down, +Z forward.

Modules:
    1. ``HDRDepthFusionEngine``:
       Multi-exposure structured-light HDR depth fusion with vectorized 8-neighbor
       support and differential-geometry grazing-angle flying-pixel purification.
    2. ``VolumetricSafetyFence3D``:
       ISO/TS 15066 collaborative-robot 3D virtual light curtain with 3D intruder
       clustering, sliding-window OLS velocity tracking, Time-To-Collision (TTC)
       predictive E-STOP, and deterministic speed-override scaling.
    3. ``VolumetricMetrologyInspector3D``:
       Tilt-invariant 2.5D Divergence-Theorem Riemann solid volume cubing (OBB
       shipping dimensions + true integrated solid volume + fill factor + volumetric
       weight) paired with sub-millimeter surface planarity & bulge/dent defect QA.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from orbbec_pro.embodied_robotics import (
    _draw_hud_pill,
    _fit_plane_ransac_svd,
    _match_intrinsics,
    _plane_orthonormal_basis,
    _project_points_3d,
)
from orbbec_pro.pointcloud import (
    align_ir_to_depth_grid,
    align_rgb_to_depth,
    colorize_depth,
)
from orbbec_pro.types import (
    CameraIntrinsics,
    DepthFrame,
    DepthPrecision,
    IRFrame,
    StereoExtrinsics,
    SyncedFrameBundle,
)

# Palette (OpenCV BGR)
_BG_DARK_BGR = (24, 16, 12)
_TEXT_WHITE_BGR = (244, 246, 248)
_TEXT_MUTED_BGR = (182, 176, 166)
_CYAN_BGR = (245, 215, 48)
_EMERALD_BGR = (155, 245, 85)
_GREEN_BGR = (96, 226, 84)
_AMBER_BGR = (52, 188, 250)
_RED_BGR = (68, 76, 245)
_MAGENTA_BGR = (245, 55, 245)
_BLUE_DENT_BGR = (245, 120, 48)


# ============================================================================
# 1. HDRDepthFusionEngine — Multi-Exposure HDR Depth & Flying-Pixel Purifier
# ============================================================================


@dataclass
class HDRDepthResult:
    """Fused multi-exposure structured-light HDR depth output & optical recovery telemetry."""

    brackets_fused: int
    fused_depth_mm: NDArray[np.float32]
    confidence_map: NDArray[np.float32]
    single_nominal_valid_ratio: float
    hdr_fused_valid_ratio: float
    coverage_gain_pct: float
    flying_pixels_purged: int
    recovered_dark_or_far_pixels: int
    recovered_bright_close_pixels: int
    processing_ms: float
    nominal_depth_frame: DepthFrame | None = None


class HDRDepthFusionEngine:
    """Multi-exposure structured-light HDR depth fusion and flying-pixel edge purifier.

    Combines low-exposure (close/reflective surface recovery), nominal, and high-exposure
    (dark absorptive / far corner recovery) structured-light brackets while removing
    mid-air silhouette bridging artifacts ("flying pixels") via vectorized 3x3 8-neighbor
    depth support and optional differential-geometry grazing-angle filtering.
    """

    def __init__(
        self,
        max_neighbor_step_mm: float = 28.0,
        min_consistent_neighbors: int = 3,
        max_grazing_deg: float = 78.0,
    ) -> None:
        if max_neighbor_step_mm <= 0.0:
            raise ValueError(f"max_neighbor_step_mm must be > 0, got {max_neighbor_step_mm}")
        if not (1 <= int(min_consistent_neighbors) <= 8):
            raise ValueError(
                f"min_consistent_neighbors must be in [1, 8], got {min_consistent_neighbors}"
            )
        if not (10.0 <= float(max_grazing_deg) <= 89.5):
            raise ValueError(f"max_grazing_deg must be in [10, 89.5], got {max_grazing_deg}")

        self.max_neighbor_step_mm = float(max_neighbor_step_mm)
        self.min_consistent_neighbors = int(min_consistent_neighbors)
        self.max_grazing_deg = float(max_grazing_deg)

    def purify_flying_pixels(
        self,
        depth_mm: NDArray[np.float32],
        intrinsics: CameraIntrinsics | None = None,
    ) -> tuple[NDArray[np.float32], int]:
        """Remove silhouette flying pixels via 8-neighbor support and optional grazing-angle check.

        Args:
            depth_mm: 2D metric depth map in millimeters (0.0 where invalid).
            intrinsics: Optional camera intrinsics enabling 3D surface-normal grazing-angle filtering.

        Returns:
            ``(cleaned_depth_mm, n_purged)`` where ``cleaned_depth_mm`` is float32 ``(H, W)``
            and ``n_purged`` is the number of valid pixels rejected as flying/grazing artifacts.
        """
        z = np.asarray(depth_mm, dtype=np.float32)
        if z.ndim != 2:
            raise ValueError(f"depth_mm must be 2D (H, W), got shape {z.shape}")

        h, w = z.shape
        valid = (z > 0.0) & np.isfinite(z)
        if not np.any(valid):
            return np.zeros((h, w), dtype=np.float32), 0

        z_clean_in = np.where(valid, z, np.float32(0.0))

        # Distance-adaptive depth-step tolerance
        step_thresh = np.float32(self.max_neighbor_step_mm) * np.maximum(
            np.float32(1.0), z_clean_in * np.float32(1.0 / 1200.0)
        )

        # Pad by 1 pixel for vectorized 8-neighbor comparison
        z_pad = np.pad(z_clean_in, ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
        v_pad = np.pad(valid, ((1, 1), (1, 1)), mode="constant", constant_values=False)

        consistent = np.zeros((h, w), dtype=np.uint8)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                zn = z_pad[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
                vn = v_pad[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
                match = vn & (np.abs(zn - z_clean_in) <= step_thresh)
                consistent += match.astype(np.uint8)

        # Respect image border neighbor counts (corners have 3, edges have 5, interior has 8)
        if self.min_consistent_neighbors <= 3:
            support_ok = consistent >= self.min_consistent_neighbors
        else:
            avail = np.full((h, w), 8, dtype=np.uint8)
            avail[0, :] = 5
            avail[-1, :] = 5
            avail[:, 0] = 5
            avail[:, -1] = 5
            avail[0, 0] = avail[0, -1] = avail[-1, 0] = avail[-1, -1] = 3
            req = np.minimum(avail, np.uint8(self.min_consistent_neighbors))
            support_ok = consistent >= req

        grazing_bad = np.zeros((h, w), dtype=np.bool_)
        if intrinsics is not None and h >= 3 and w >= 3:
            intr = _match_intrinsics(intrinsics, w, h)
            # One-sided minmod finite differences prevent eroding real object silhouettes
            # while still exposing steep multi-pixel flying-pixel ramps.
            z_l = z_pad[1 : 1 + h, 0:w]
            v_l = v_pad[1 : 1 + h, 0:w]
            z_r = z_pad[1 : 1 + h, 2 : 2 + w]
            v_r = v_pad[1 : 1 + h, 2 : 2 + w]
            z_u = z_pad[0:h, 1 : 1 + w]
            v_u = v_pad[0:h, 1 : 1 + w]
            z_d = z_pad[2 : 2 + h, 1 : 1 + w]
            v_d = v_pad[2 : 2 + h, 1 : 1 + w]

            dz_l = z_clean_in - z_l
            dz_r = z_r - z_clean_in
            has_u = v_l | v_r
            pick_l = v_l & (~v_r | (np.abs(dz_l) <= np.abs(dz_r)))
            dz_u = np.where(pick_l, dz_l, np.where(v_r, dz_r, np.float32(0.0)))

            dz_up = z_clean_in - z_u
            dz_dn = z_d - z_clean_in
            has_v = v_u | v_d
            pick_up = v_u & (~v_d | (np.abs(dz_up) <= np.abs(dz_dn)))
            dz_v = np.where(pick_up, dz_up, np.where(v_d, dz_dn, np.float32(0.0)))

            both_axes = valid & support_ok & has_u & has_v
            if np.any(both_axes):
                inv_fx = np.float32(1.0 / intr.fx)
                inv_fy = np.float32(1.0 / intr.fy)
                u_norm = (np.arange(w, dtype=np.float32) - np.float32(intr.cx)) * inv_fx
                v_norm = (np.arange(h, dtype=np.float32) - np.float32(intr.cy)) * inv_fy
                ux = u_norm[None, :]
                vy = v_norm[:, None]

                # Tangent vectors dP/du and dP/dv in metric mm/pixel
                pu_x = z_clean_in * inv_fx + ux * dz_u
                pu_y = vy * dz_u
                pu_z = dz_u

                pv_x = ux * dz_v
                pv_y = z_clean_in * inv_fy + vy * dz_v
                pv_z = dz_v

                # Surface normal N = dP/du x dP/dv
                nx = pu_y * pv_z - pu_z * pv_y
                ny = pu_z * pv_x - pu_x * pv_z
                nz = pu_x * pv_y - pu_y * pv_x
                n_norm = np.sqrt(nx * nx + ny * ny + nz * nz)

                # View direction V = P / ||P|| = (ux, vy, 1) / sqrt(ux^2 + vy^2 + 1)
                v_len = np.sqrt(ux * ux + vy * vy + np.float32(1.0))
                dot_nv = np.abs(nx * ux + ny * vy + nz)
                cos_angle = dot_nv / np.maximum(n_norm * v_len, np.float32(1e-6))

                min_cos = np.float32(math.cos(math.radians(self.max_grazing_deg)))
                grazing_bad = both_axes & (n_norm > np.float32(1e-3)) & (cos_angle < min_cos)

        keep = valid & support_ok & (~grazing_bad)
        n_purged = int(np.count_nonzero(valid & (~keep)))
        cleaned = np.where(keep, z_clean_in, np.float32(0.0)).astype(np.float32, copy=False)
        return cleaned, n_purged

    @staticmethod
    def _ir_confidence_weight(ir_u16: NDArray[np.uint16], target_hw: tuple[int, int]) -> NDArray[np.float32]:
        """Map raw 16-bit IR intensity to exposure confidence weight in [0.02, 1.0]."""
        ir_aligned = align_ir_to_depth_grid(ir_u16, target_hw)
        ir_f = ir_aligned.astype(np.float32, copy=False)

        # Peak confidence in unsaturated mid-range [40..960]
        w_mid = np.float32(0.85) + np.float32(0.15) * np.exp(
            np.float32(-0.5) * ((ir_f - np.float32(420.0)) * np.float32(1.0 / 320.0)) ** 2
        )
        # Transition down to low weight in dark zone (< 40) and near-dark (< 25)
        w_dark_ramp = np.float32(0.25) + np.float32(0.60) * np.clip(
            (ir_f - np.float32(25.0)) * np.float32(1.0 / 15.0), 0.0, 1.0
        )
        w_very_dark = np.float32(0.02) + np.float32(0.23) * (
            np.clip(ir_f * np.float32(1.0 / 25.0), 0.0, 1.0) ** 2
        )
        # Transition down in high-exposure saturation zone (> 960, > 980)
        w_sat_ramp = np.float32(0.85) - np.float32(0.60) * np.clip(
            (ir_f - np.float32(960.0)) * np.float32(1.0 / 20.0), 0.0, 1.0
        )
        w_sat = np.maximum(
            np.float32(0.02),
            np.float32(0.15) * np.exp(-(np.maximum(ir_f - np.float32(980.0), np.float32(0.0))) * np.float32(0.05)),
        )

        weight = np.where(
            ir_f < np.float32(25.0),
            w_very_dark,
            np.where(
                ir_f < np.float32(40.0),
                w_dark_ramp,
                np.where(
                    ir_f <= np.float32(960.0),
                    w_mid,
                    np.where(ir_f <= np.float32(980.0), w_sat_ramp, w_sat),
                ),
            ),
        )
        return weight.astype(np.float32, copy=False)

    @staticmethod
    def _local_variance_weight(z: NDArray[np.float32]) -> NDArray[np.float32]:
        """Inverse local 3x3 depth-variance confidence weight for IR-free fusion."""
        valid_f = (z > 0.0).astype(np.float32)
        cnt = cv2.boxFilter(valid_f, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
        safe_cnt = np.maximum(cnt, np.float32(1.0))
        sum_z = cv2.boxFilter(z, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
        sum_z2 = cv2.boxFilter(z * z, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
        mean_z = sum_z / safe_cnt
        var_z = np.maximum(sum_z2 / safe_cnt - mean_z * mean_z, np.float32(0.0))
        return (np.float32(1.0) / (np.float32(1.0) + var_z * np.float32(1.0 / 144.0))).astype(
            np.float32, copy=False
        )

    def fuse_brackets(
        self,
        depth_frames: list[DepthFrame],
        ir_frames: list[IRFrame] | None = None,
        nominal_index: int = 0,
    ) -> HDRDepthResult:
        """Purify and fuse multiple exposure brackets into a sub-millimeter HDR depth map."""
        t0 = time.perf_counter()
        if not depth_frames:
            raise ValueError("depth_frames must contain at least one DepthFrame")
        if ir_frames is not None and len(ir_frames) != len(depth_frames):
            raise ValueError(
                f"ir_frames length ({len(ir_frames)}) must match depth_frames ({len(depth_frames)})"
            )
        if not (0 <= nominal_index < len(depth_frames)):
            raise ValueError(
                f"nominal_index {nominal_index} out of range for {len(depth_frames)} brackets"
            )

        k_count = len(depth_frames)
        nom_raw = np.asarray(depth_frames[nominal_index].depth_mm, dtype=np.float32)
        h, w = nom_raw.shape
        n_total = float(h * w)
        nom_raw_valid = (nom_raw > 0.0) & np.isfinite(nom_raw)
        single_nominal_valid_ratio = float(np.count_nonzero(nom_raw_valid)) / max(n_total, 1.0)

        clean_stack = np.empty((k_count, h, w), dtype=np.float32)
        total_purged = 0
        for idx, df in enumerate(depth_frames):
            if df.depth_mm.shape != (h, w):
                raise ValueError(
                    f"Bracket {idx} shape {df.depth_mm.shape} does not match nominal {(h, w)}"
                )
            cleaned, n_purged = self.purify_flying_pixels(df.depth_mm, intrinsics=df.intrinsics)
            clean_stack[idx] = cleaned
            total_purged += n_purged

        valid_stack = clean_stack > 0.0
        valid_counts = np.sum(valid_stack, axis=0, dtype=np.int32)

        weight_stack = np.zeros((k_count, h, w), dtype=np.float32)
        if ir_frames is not None:
            for idx, irf in enumerate(ir_frames):
                w_ir = self._ir_confidence_weight(irf.ir_u16, (h, w))
                weight_stack[idx] = np.where(valid_stack[idx], w_ir, np.float32(0.0))
        else:
            # Compute cross-bracket median for consistency weighting
            if k_count >= 2:
                masked_nan = np.where(valid_stack, clean_stack, np.nan)
                with np.errstate(all="ignore"):
                    z_med = np.nanmedian(masked_nan, axis=0).astype(np.float32)
                z_med = np.where(np.isfinite(z_med), z_med, np.float32(0.0))
            else:
                z_med = clean_stack[0]

            for idx in range(k_count):
                zk = clean_stack[idx]
                vk = valid_stack[idx]
                w_var = self._local_variance_weight(zk)
                if k_count >= 2:
                    tol = np.maximum(np.float32(20.0), np.float32(0.02) * z_med)
                    diff = np.abs(zk - z_med)
                    w_cons = np.where(
                        valid_counts >= 2,
                        np.exp(np.float32(-0.5) * (diff / tol) ** 2),
                        np.float32(0.85),
                    )
                else:
                    w_cons = np.float32(1.0)
                weight_stack[idx] = np.where(vk, w_var * w_cons, np.float32(0.0))

        # Anchor on highest-confidence bracket at each pixel to prevent blending depth outliers
        best_idx = np.argmax(weight_stack, axis=0)
        z_best = np.take_along_axis(clean_stack, best_idx[None, :, :], axis=0)[0]
        w_max = np.take_along_axis(weight_stack, best_idx[None, :, :], axis=0)[0]

        agree_tol = np.maximum(np.float32(35.0), np.float32(0.03) * z_best)
        agree_mask = valid_stack & (np.abs(clean_stack - z_best[None, :, :]) <= agree_tol[None, :, :])
        eff_weights = np.where(agree_mask, weight_stack, np.float32(0.0))

        w_sum = np.sum(eff_weights, axis=0)
        z_weighted = np.sum(eff_weights * clean_stack, axis=0)
        fused_valid = w_sum > np.float32(0.0)
        fused_depth_mm = np.where(fused_valid, z_weighted / np.maximum(w_sum, np.float32(1e-6)), np.float32(0.0)).astype(
            np.float32, copy=False
        )

        agree_count = np.sum(agree_mask, axis=0, dtype=np.float32)
        support_bonus = np.float32(0.75) + np.float32(0.25) * np.minimum(
            agree_count, np.float32(k_count)
        ) / np.float32(max(k_count, 1))
        confidence_map = np.where(
            fused_valid,
            np.clip(w_max * support_bonus, np.float32(0.0), np.float32(1.0)),
            np.float32(0.0),
        ).astype(np.float32, copy=False)

        hdr_fused_valid_ratio = float(np.count_nonzero(fused_valid)) / max(n_total, 1.0)
        coverage_gain_pct = (hdr_fused_valid_ratio - single_nominal_valid_ratio) * 100.0

        # Classify newly recovered pixels (invalid in raw nominal, valid in fused HDR)
        recovered_mask = fused_valid & (~nom_raw_valid)
        if np.any(recovered_mask):
            if ir_frames is not None:
                nom_ir = align_ir_to_depth_grid(
                    ir_frames[nominal_index].ir_u16, (h, w)
                ).astype(np.float32, copy=False)
                is_bright = (nom_ir >= np.float32(920.0)) | (
                    (nom_ir > np.float32(60.0))
                    & ((best_idx < nominal_index) | (fused_depth_mm < np.float32(750.0)))
                )
            else:
                if nominal_index > 0:
                    is_bright = (best_idx < nominal_index) | (
                        (best_idx == nominal_index) & (fused_depth_mm < np.float32(750.0))
                    )
                else:
                    is_bright = fused_depth_mm < np.float32(750.0)

            bright_rec = int(np.count_nonzero(recovered_mask & is_bright))
            dark_rec = int(np.count_nonzero(recovered_mask & (~is_bright)))
        else:
            bright_rec = 0
            dark_rec = 0

        return HDRDepthResult(
            brackets_fused=k_count,
            fused_depth_mm=fused_depth_mm,
            confidence_map=confidence_map,
            single_nominal_valid_ratio=single_nominal_valid_ratio,
            hdr_fused_valid_ratio=hdr_fused_valid_ratio,
            coverage_gain_pct=coverage_gain_pct,
            flying_pixels_purged=total_purged,
            recovered_dark_or_far_pixels=dark_rec,
            recovered_bright_close_pixels=bright_rec,
            processing_ms=(time.perf_counter() - t0) * 1000.0,
            nominal_depth_frame=depth_frames[nominal_index],
        )

    def capture_live_hdr_burst(
        self,
        cam: Any,
        brackets: tuple[tuple[int, int], ...] = ((48, 350), (96, 1049), (96, 3800)),
        settle_frames: int = 4,
    ) -> tuple[HDRDepthResult, DepthFrame]:
        """Step a live AstraProCamera through IR (gain, exposure) brackets and fuse HDR depth.

        Always restores the camera's original ``(ir_gain, ir_exposure)`` in ``finally:``,
        even if an error occurs mid-burst.
        """
        if not brackets:
            raise ValueError("brackets must contain at least one (gain, exposure) tuple")

        orig_gain = cam.get_ir_gain() if hasattr(cam, "get_ir_gain") else None
        orig_exp = cam.get_ir_exposure() if hasattr(cam, "get_ir_exposure") else None

        depth_frames: list[DepthFrame] = []
        ir_frames_opt: list[IRFrame | None] = []
        n_settle = max(0, int(settle_frames))

        try:
            for gain, exp in brackets:
                cam.set_ir_gain(int(gain))
                cam.set_ir_exposure(int(exp))
                for _ in range(n_settle):
                    cam.read_synced()
                bundle: SyncedFrameBundle = cam.read_synced()
                depth_frames.append(bundle.depth)
                ir_frames_opt.append(bundle.ir)
        finally:
            if orig_gain is not None and hasattr(cam, "set_ir_gain"):
                try:
                    cam.set_ir_gain(int(orig_gain))
                except Exception:
                    pass
            if orig_exp is not None and hasattr(cam, "set_ir_exposure"):
                try:
                    cam.set_ir_exposure(int(orig_exp))
                except Exception:
                    pass

        ir_frames = (
            [f for f in ir_frames_opt if f is not None]
            if all(f is not None for f in ir_frames_opt)
            else None
        )
        nominal_idx = len(brackets) // 2
        hdr_result = self.fuse_brackets(
            depth_frames=depth_frames,
            ir_frames=ir_frames,
            nominal_index=nominal_idx,
        )

        ref_df = depth_frames[nominal_idx]
        if ref_df.precision == DepthPrecision.UM_100:
            raw_u16 = np.clip(np.rint(hdr_result.fused_depth_mm * 10.0), 0.0, 65535.0).astype(
                np.uint16
            )
        else:
            raw_u16 = np.clip(np.rint(hdr_result.fused_depth_mm), 0.0, 65535.0).astype(np.uint16)

        synthesized = DepthFrame(
            raw=raw_u16,
            depth_mm=hdr_result.fused_depth_mm.copy(),
            precision=ref_df.precision,
            timestamp_ns=time.monotonic_ns(),
            device_timestamp_us=ref_df.device_timestamp_us,
            frame_index=ref_df.frame_index,
            intrinsics=ref_df.intrinsics,
        )
        return hdr_result, synthesized

    def render_hdr_hud(
        self,
        nominal_depth: DepthFrame | None,
        result: HDRDepthResult,
    ) -> NDArray[np.uint8]:
        """Render a 1280x480 side-by-side Nominal vs Purified HDR Depth comparison HUD (BGR)."""
        pw, ph = 640, 480
        fused_z = np.asarray(result.fused_depth_mm, dtype=np.float32)
        if result.nominal_depth_frame is not None and (
            nominal_depth is None
            or result.nominal_depth_frame.depth_mm.shape == fused_z.shape
        ):
            nom_df = result.nominal_depth_frame
        elif nominal_depth is not None:
            nom_df = nominal_depth
        else:
            raise ValueError(
                "render_hdr_hud requires nominal_depth or result.nominal_depth_frame"
            )
        nom_z = np.asarray(nom_df.depth_mm, dtype=np.float32)

        # Left panel: Nominal single-exposure depth with purged flying pixels in bright magenta
        left_raw = colorize_depth(nom_df, min_mm=350.0, max_mm=3500.0)
        clean_nom, nom_purged = self.purify_flying_pixels(nom_z, intrinsics=nom_df.intrinsics)
        purged_mask = (nom_z > 0.0) & (clean_nom <= 0.0)
        if np.any(purged_mask):
            # 1px dilation makes sparse 1px silhouette flying pixels crisp and visible
            purged_vis = cv2.dilate(
                purged_mask.astype(np.uint8) * 255,
                np.ones((3, 3), dtype=np.uint8),
                iterations=1,
            ) > 0
            left_raw[purged_vis] = _MAGENTA_BGR

        # Right panel: Purified multi-bracket HDR depth with recovered pixels outlined in emerald/cyan
        synth_df = DepthFrame(
            raw=np.zeros(fused_z.shape, dtype=np.uint16),
            depth_mm=fused_z,
            precision=nom_df.precision,
            timestamp_ns=nom_df.timestamp_ns,
            device_timestamp_us=nom_df.device_timestamp_us,
            frame_index=nom_df.frame_index,
            intrinsics=nom_df.intrinsics,
        )
        right_raw = colorize_depth(synth_df, min_mm=350.0, max_mm=3500.0)
        if fused_z.shape == nom_z.shape:
            recovered_mask = (fused_z > 0.0) & (nom_z <= 0.0)
            if np.any(recovered_mask):
                rec_u8 = recovered_mask.astype(np.uint8) * 255
                # Subtle emerald highlight inside newly recovered zones
                tint = np.full_like(right_raw, _EMERALD_BGR)
                blended = cv2.addWeighted(right_raw, 0.78, tint, 0.22, 0.0)
                right_raw[recovered_mask] = blended[recovered_mask]
                # Crisp bright cyan/emerald contours around recovered objects
                contours, _ = cv2.findContours(rec_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(right_raw, contours, -1, _CYAN_BGR, 2, cv2.LINE_AA)

        left = (
            left_raw
            if left_raw.shape[:2] == (ph, pw)
            else cv2.resize(left_raw, (pw, ph), interpolation=cv2.INTER_AREA)
        )
        right = (
            right_raw
            if right_raw.shape[:2] == (ph, pw)
            else cv2.resize(right_raw, (pw, ph), interpolation=cv2.INTER_AREA)
        )

        # Panel HUD banners
        _draw_hud_pill(
            left,
            f"NOMINAL SINGLE-EXP | Valid: {result.single_nominal_valid_ratio * 100.0:.1f}% | "
            f"Purged: {nom_purged} (Total {result.flying_pixels_purged})",
            (8, 8),
            border=_MAGENTA_BGR,
            font_scale=0.39,
        )
        _draw_hud_pill(
            left,
            "MAGENTA = Purged Silhouette Flying Pixels",
            (8, ph - 30),
            fg=_MAGENTA_BGR,
            border=_MAGENTA_BGR,
            font_scale=0.37,
        )

        _draw_hud_pill(
            right,
            f"HDR FUSED ({result.brackets_fused}x) | Valid: {result.hdr_fused_valid_ratio * 100.0:.1f}% "
            f"({result.coverage_gain_pct:+.1f} pp) | {result.processing_ms:.1f}ms",
            (8, 8),
            border=_EMERALD_BGR,
            font_scale=0.39,
        )
        _draw_hud_pill(
            right,
            f"RECOVERED: Dark/Far +{result.recovered_dark_or_far_pixels:,} | "
            f"Bright/Close +{result.recovered_bright_close_pixels:,}",
            (8, ph - 30),
            fg=_CYAN_BGR,
            border=_CYAN_BGR,
            font_scale=0.37,
        )

        canvas = np.hstack((left, right))
        cv2.line(canvas, (pw, 0), (pw, ph - 1), (80, 95, 110), 2)
        return canvas


# ============================================================================
# 2. VolumetricSafetyFence3D — ISO/TS 15066 Cobot 3D Safety Fence & TTC Guard
# ============================================================================


@dataclass
class SafetyZoneStatus:
    """Real-time ISO/TS 15066 volumetric safety zone & Time-To-Collision assessment."""

    zone_state: str
    speed_override_scale: float
    nearest_intruder_mm: float | None
    intruder_centroid_xyz_mm: tuple[float, float, float] | None
    intruder_point_count: int
    velocity_xyz_mm_s: tuple[float, float, float] | None
    closing_speed_mm_s: float
    ttc_sec: float | None
    processing_ms: float


class VolumetricSafetyFence3D:
    """ISO/TS 15066 3D volumetric light-curtain with approach velocity & predictive TTC E-STOP.

    Operates purely on metric 3D structured-light depth (works in 0-lux total darkness),
    tracking the nearest foreground intruder cluster inside the protected corridor
    ``[-lateral_half_width_mm, +lateral_half_width_mm] x vertical_band_mm x [150, warning_distance_mm]``.
    """

    def __init__(
        self,
        estop_distance_mm: float = 650.0,
        warning_distance_mm: float = 1300.0,
        lateral_half_width_mm: float = 650.0,
        vertical_band_mm: tuple[float, float] = (-550.0, 550.0),
        min_intruder_points: int = 40,
    ) -> None:
        if estop_distance_mm <= 0.0 or warning_distance_mm <= estop_distance_mm:
            raise ValueError(
                f"Expected 0 < estop_distance_mm ({estop_distance_mm}) < "
                f"warning_distance_mm ({warning_distance_mm})"
            )
        if lateral_half_width_mm <= 0.0:
            raise ValueError(f"lateral_half_width_mm must be > 0, got {lateral_half_width_mm}")
        if vertical_band_mm[1] <= vertical_band_mm[0]:
            raise ValueError(f"Invalid vertical_band_mm {vertical_band_mm}")

        self.estop_distance_mm = float(estop_distance_mm)
        self.warning_distance_mm = float(warning_distance_mm)
        self.lateral_half_width_mm = float(lateral_half_width_mm)
        self.vertical_band_mm = (float(vertical_band_mm[0]), float(vertical_band_mm[1]))
        self.min_intruder_points = max(5, int(min_intruder_points))

        # Sliding window of (timestamp_s, centroid_xyz_mm, nearest_mm)
        self._history: deque[tuple[float, NDArray[np.float64], float]] = deque(maxlen=5)
        self._predictive_estop_ttc_sec: float = 0.60
        self._zero_speed_ttc_sec: float = 0.65

    def reset(self) -> None:
        """Clear temporal tracking history."""
        self._history.clear()

    def evaluate(self, depth: DepthFrame) -> SafetyZoneStatus:
        """Evaluate one DepthFrame against the 3D virtual safety corridor and update velocity/TTC."""
        t0 = time.perf_counter()
        z = np.asarray(depth.depth_mm, dtype=np.float32)
        h, w = z.shape
        intr = _match_intrinsics(depth.intrinsics, w, h)

        # Stage 1: Fast vectorized depth-band filter before 3D back-projection
        z_in_band = (z >= np.float32(150.0)) & (z <= np.float32(self.warning_distance_mm)) & np.isfinite(z)
        v_idx, u_idx = np.nonzero(z_in_band)
        if v_idx.size < self.min_intruder_points:
            self._history.clear()
            return SafetyZoneStatus(
                zone_state="SAFE_GREEN",
                speed_override_scale=1.0,
                nearest_intruder_mm=None,
                intruder_centroid_xyz_mm=None,
                intruder_point_count=0,
                velocity_xyz_mm_s=None,
                closing_speed_mm_s=0.0,
                ttc_sec=None,
                processing_ms=(time.perf_counter() - t0) * 1000.0,
            )

        z_cand = z[v_idx, u_idx]
        x_cand = (u_idx.astype(np.float32) - np.float32(intr.cx)) * z_cand * np.float32(1.0 / intr.fx)
        y_cand = (v_idx.astype(np.float32) - np.float32(intr.cy)) * z_cand * np.float32(1.0 / intr.fy)

        in_corr = (
            (np.abs(x_cand) <= np.float32(self.lateral_half_width_mm))
            & (y_cand >= np.float32(self.vertical_band_mm[0]))
            & (y_cand <= np.float32(self.vertical_band_mm[1]))
        )
        n_corr = int(np.count_nonzero(in_corr))
        if n_corr < self.min_intruder_points:
            self._history.clear()
            return SafetyZoneStatus(
                zone_state="SAFE_GREEN",
                speed_override_scale=1.0,
                nearest_intruder_mm=None,
                intruder_centroid_xyz_mm=None,
                intruder_point_count=0,
                velocity_xyz_mm_s=None,
                closing_speed_mm_s=0.0,
                ttc_sec=None,
                processing_ms=(time.perf_counter() - t0) * 1000.0,
            )

        v_c = v_idx[in_corr]
        u_c = u_idx[in_corr]
        x_c = x_cand[in_corr]
        y_c = y_cand[in_corr]
        z_c = z_cand[in_corr]

        # Stage 2: Isolate nearest foreground cluster (immune to sparse stray noise spikes)
        k_front = min(max(8, self.min_intruder_points // 3), z_c.size - 1)
        z_front = float(np.partition(z_c, k_front)[k_front])
        slab_sel = z_c <= np.float32(z_front + 220.0)

        slab_mask = np.zeros((h, w), dtype=np.uint8)
        slab_mask[v_c[slab_sel], u_c[slab_sel]] = 1

        num_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(slab_mask, connectivity=8)
        valid_lbls = [
            lbl for lbl in range(1, num_lbl) if int(stats[lbl, cv2.CC_STAT_AREA]) >= self.min_intruder_points
        ]

        if valid_lbls:
            # Pick nearest connected component inside the foreground slab
            best_lbl = valid_lbls[0]
            best_z_p05 = float("inf")
            for lbl in valid_lbls:
                comp_z = z[lbl_map == lbl]
                z_p05 = float(np.percentile(comp_z, 5.0))
                if z_p05 < best_z_p05:
                    best_z_p05 = z_p05
                    best_lbl = lbl
            cl_sel = lbl_map[v_c, u_c] == best_lbl
            cl_x, cl_y, cl_z = x_c[cl_sel], y_c[cl_sel], z_c[cl_sel]
        elif int(np.count_nonzero(slab_sel)) >= self.min_intruder_points:
            cl_x, cl_y, cl_z = x_c[slab_sel], y_c[slab_sel], z_c[slab_sel]
        else:
            cl_x, cl_y, cl_z = x_c, y_c, z_c

        intruder_point_count = int(cl_z.size)
        nearest_mm = float(np.percentile(cl_z, 5.0))
        centroid_arr = np.array(
            [float(cl_x.mean()), float(cl_y.mean()), float(cl_z.mean())], dtype=np.float64
        )
        centroid_tuple = (float(centroid_arr[0]), float(centroid_arr[1]), float(centroid_arr[2]))

        # Stage 3: Temporal sliding-window OLS 3D velocity & closing speed
        t_sec = float(depth.timestamp_ns) * 1e-9
        if self._history:
            prev_t, prev_c, _ = self._history[-1]
            dt_last = t_sec - prev_t
            if dt_last <= 1e-5 or dt_last > 1.0:
                self._history.clear()
            else:
                # Reject discontinuous object teleport (> 5000 mm/s jump)
                jump_speed = float(np.linalg.norm(centroid_arr - prev_c)) / dt_last
                if jump_speed > 5000.0:
                    self._history.clear()

        self._history.append((t_sec, centroid_arr, nearest_mm))

        velocity_tuple: tuple[float, float, float] | None = None
        closing_speed_mm_s = 0.0

        if len(self._history) >= 2:
            ts = np.array([item[0] for item in self._history], dtype=np.float64)
            ts = ts - ts[0]
            if ts[-1] > 1e-4:
                cs = np.vstack([item[1] for item in self._history])  # (K, 3)
                ns = np.array([item[2] for item in self._history], dtype=np.float64)
                t_mean = float(ts.mean())
                dt_vec = ts - t_mean
                denom = float(np.dot(dt_vec, dt_vec))
                if denom > 1e-10:
                    vel = (dt_vec @ (cs - cs.mean(axis=0))) / denom  # (3,) mm/s
                    d_near_dt = float(np.dot(dt_vec, ns - ns.mean()) / denom)
                    velocity_tuple = (float(vel[0]), float(vel[1]), float(vel[2]))

                    # Positive closing speed when approaching camera / E-STOP boundary
                    axial_closing = max(-float(vel[2]), -d_near_dt)
                    dist_norm = max(float(np.linalg.norm(centroid_arr)), 1e-6)
                    radial_closing = -float(np.dot(vel, centroid_arr / dist_norm))
                    closing_speed_mm_s = max(0.0, axial_closing, radial_closing)

        # Stage 4: ISO/TS 15066 Zone Classification, TTC & Speed Override Scale
        if nearest_mm <= self.estop_distance_mm:
            ttc_sec: float | None = 0.0
            zone_state = "CRITICAL_ESTOP"
            speed_override_scale = 0.0
        else:
            dist_to_estop = nearest_mm - self.estop_distance_mm
            if closing_speed_mm_s > 25.0:
                ttc_sec = float(dist_to_estop / closing_speed_mm_s)
            else:
                ttc_sec = None

            if ttc_sec is not None and ttc_sec < self._predictive_estop_ttc_sec:
                zone_state = "CRITICAL_ESTOP"
                speed_override_scale = 0.0
            else:
                zone_state = "WARNING_SLOWDOWN"
                if ttc_sec is not None and ttc_sec < self._zero_speed_ttc_sec:
                    speed_override_scale = 0.0
                else:
                    span = max(self.warning_distance_mm - self.estop_distance_mm, 1.0)
                    alpha = float(np.clip((nearest_mm - self.estop_distance_mm) / span, 0.0, 1.0))
                    dist_scale = 0.15 + 0.70 * alpha
                    if ttc_sec is not None and ttc_sec < 1.5:
                        ttc_alpha = float(
                            np.clip((ttc_sec - self._zero_speed_ttc_sec) / 0.85, 0.0, 1.0)
                        )
                        speed_override_scale = min(dist_scale, 0.15 + 0.70 * ttc_alpha)
                    else:
                        speed_override_scale = dist_scale

        return SafetyZoneStatus(
            zone_state=zone_state,
            speed_override_scale=float(speed_override_scale),
            nearest_intruder_mm=nearest_mm,
            intruder_centroid_xyz_mm=centroid_tuple,
            intruder_point_count=intruder_point_count,
            velocity_xyz_mm_s=velocity_tuple,
            closing_speed_mm_s=float(closing_speed_mm_s),
            ttc_sec=ttc_sec,
            processing_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def evaluate_sequence(self, frames: list[DepthFrame]) -> SafetyZoneStatus:
        """Reset state and evaluate a chronological burst of DepthFrames to measure live velocity/TTC."""
        self.reset()
        if not frames:
            return SafetyZoneStatus(
                zone_state="SAFE_GREEN",
                speed_override_scale=1.0,
                nearest_intruder_mm=None,
                intruder_centroid_xyz_mm=None,
                intruder_point_count=0,
                velocity_xyz_mm_s=None,
                closing_speed_mm_s=0.0,
                ttc_sec=None,
                processing_ms=0.0,
            )
        status: SafetyZoneStatus | None = None
        for frame in frames:
            status = self.evaluate(frame)
        assert status is not None
        return status

    def _draw_3d_cage(
        self,
        canvas: NDArray[np.uint8],
        z_front: float,
        z_back: float,
        color_bgr: tuple[int, int, int],
        intr: CameraIntrinsics,
        ext: StereoExtrinsics | None,
        fill_alpha: float = 0.14,
        label: str = "",
    ) -> None:
        """Project a 3D translucent virtual light-curtain cage onto canvas."""
        hw = self.lateral_half_width_mm
        y0, y1 = self.vertical_band_mm
        corners = np.array(
            [
                [-hw, y0, z_front],
                [+hw, y0, z_front],
                [+hw, y1, z_front],
                [-hw, y1, z_front],
                [-hw, y0, z_back],
                [+hw, y0, z_back],
                [+hw, y1, z_back],
                [-hw, y1, z_back],
            ],
            dtype=np.float64,
        )
        us, vs, zs = _project_points_3d(corners, intr, ext)
        if not np.all(zs > 60.0):
            return

        h_img, w_img = canvas.shape[:2]
        pts_2d = np.column_stack((np.rint(us), np.rint(vs))).astype(np.int32)

        # Translucent front & back light-curtain planes
        overlay = canvas.copy()
        for face in ((4, 5, 6, 7), (0, 1, 2, 3)):
            poly = pts_2d[list(face)]
            cv2.fillConvexPoly(overlay, poly, color_bgr, cv2.LINE_AA)
        cv2.addWeighted(overlay, fill_alpha, canvas, 1.0 - fill_alpha, 0.0, dst=canvas)

        edges = (
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        )
        for i0, i1 in edges:
            cv2.line(
                canvas,
                (int(pts_2d[i0, 0]), int(pts_2d[i0, 1])),
                (int(pts_2d[i1, 0]), int(pts_2d[i1, 1])),
                color_bgr,
                2 if i0 >= 4 and i1 >= 4 else 1,
                cv2.LINE_AA,
            )

        if label:
            lx = int(np.clip(pts_2d[4, 0] + 4, 8, max(8, w_img - 170)))
            ly = int(np.clip(pts_2d[4, 1] + 4, 42, max(42, h_img - 60)))
            _draw_hud_pill(canvas, label, (lx, ly), fg=color_bgr, border=color_bgr, font_scale=0.36)

    def render_safety_hud(
        self,
        bundle: SyncedFrameBundle,
        status: SafetyZoneStatus,
    ) -> NDArray[np.uint8]:
        """Render 3D safety light-curtain cages, intruder vector, TTC, and speed override banner."""
        use_rgb = bundle.rgb is not None and float(bundle.rgb.bgr.mean()) > 8.0
        if use_rgb and bundle.rgb is not None:
            canvas = bundle.rgb.bgr.copy()
            h_img, w_img = canvas.shape[:2]
            intr = _match_intrinsics(bundle.rgb.intrinsics, w_img, h_img)
            ext: StereoExtrinsics | None = (
                None
                if bundle.rgb.intrinsics == bundle.depth.intrinsics
                else StereoExtrinsics.astra_pro_nominal()
            )
        else:
            canvas = colorize_depth(bundle.depth, min_mm=300.0, max_mm=2500.0)
            h_img, w_img = canvas.shape[:2]
            intr = _match_intrinsics(bundle.depth.intrinsics, w_img, h_img)
            ext = None

        # 1. Translucent 3D WARNING cage & E-STOP cage
        self._draw_3d_cage(
            canvas,
            z_front=self.estop_distance_mm,
            z_back=self.warning_distance_mm,
            color_bgr=_AMBER_BGR,
            intr=intr,
            ext=ext,
            fill_alpha=0.10 if status.zone_state != "WARNING_SLOWDOWN" else 0.18,
            label=f"WARNING <= {self.warning_distance_mm:.0f}mm",
        )
        self._draw_3d_cage(
            canvas,
            z_front=max(260.0, self.estop_distance_mm - 220.0),
            z_back=self.estop_distance_mm,
            color_bgr=_RED_BGR,
            intr=intr,
            ext=ext,
            fill_alpha=0.14 if status.zone_state != "CRITICAL_ESTOP" else 0.28,
            label=f"E-STOP <= {self.estop_distance_mm:.0f}mm",
        )

        state_color = {
            "SAFE_GREEN": _GREEN_BGR,
            "WARNING_SLOWDOWN": _AMBER_BGR,
            "CRITICAL_ESTOP": _RED_BGR,
        }.get(status.zone_state, _CYAN_BGR)

        # 2. Intruder centroid crosshair + 3D velocity vector arrow
        if status.intruder_centroid_xyz_mm is not None:
            c3 = np.array([status.intruder_centroid_xyz_mm], dtype=np.float64)
            cu, cv_p, cz = _project_points_3d(c3, intr, ext)
            if cz[0] > 60.0:
                px = int(np.clip(round(float(cu[0])), 8, w_img - 9))
                py = int(np.clip(round(float(cv_p[0])), 8, h_img - 9))
                cv2.circle(canvas, (px, py), 10, state_color, 2, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), 3, _TEXT_WHITE_BGR, -1, cv2.LINE_AA)
                cv2.line(canvas, (px - 16, py), (px + 16, py), state_color, 1, cv2.LINE_AA)
                cv2.line(canvas, (px, py - 16), (px, py + 16), state_color, 1, cv2.LINE_AA)

                if status.velocity_xyz_mm_s is not None:
                    v3 = np.array(status.velocity_xyz_mm_s, dtype=np.float64)
                    if float(np.linalg.norm(v3)) > 30.0:
                        # Project 250ms forward motion tip (clamped safely in front of camera)
                        p_tip = c3[0] + 0.25 * v3
                        if p_tip[2] < 120.0:
                            scale_t = max(0.05, (c3[0, 2] - 120.0) / max(-v3[2], 1.0))
                            p_tip = c3[0] + scale_t * v3
                        tu, tv, tz = _project_points_3d(p_tip[None, :], intr, ext)
                        if tz[0] > 60.0:
                            tx = int(np.clip(round(float(tu[0])), 6, w_img - 7))
                            ty = int(np.clip(round(float(tv[0])), 6, h_img - 7))
                            cv2.arrowedLine(
                                canvas, (px, py), (tx, ty), _CYAN_BGR, 3, cv2.LINE_AA, tipLength=0.25
                            )

                ttc_str = f"{status.ttc_sec:.2f}s" if status.ttc_sec is not None else "N/A"
                near_str = (
                    f"{status.nearest_intruder_mm:.0f}mm"
                    if status.nearest_intruder_mm is not None
                    else "N/A"
                )
                info = (
                    f"INTRUDER {near_str} | Vclose={status.closing_speed_mm_s:.0f}mm/s | "
                    f"TTC={ttc_str} ({status.intruder_point_count}pts)"
                )
                _draw_hud_pill(
                    canvas,
                    info,
                    (max(8, min(px - 120, w_img - 320)), max(36, py - 34)),
                    border=state_color,
                    font_scale=0.38,
                )

        # 3. Top telemetry header & bold industrial SPEED OVERRIDE banner
        ttc_hdr = f"{status.ttc_sec:.2f}s" if status.ttc_sec is not None else "--"
        _draw_hud_pill(
            canvas,
            f"ISO/TS 15066 3D SAFETY FENCE | {status.zone_state} | TTC: {ttc_hdr} | "
            f"{status.processing_ms:.1f}ms",
            (8, 8),
            border=state_color,
            font_scale=0.41,
        )

        banner_h = 44
        y_top = h_img - banner_h
        roi = canvas[y_top:h_img, :]
        bg_bar = np.full_like(roi, _BG_DARK_BGR)
        cv2.addWeighted(bg_bar, 0.82, roi, 0.18, 0.0, dst=roi)
        cv2.line(canvas, (0, y_top), (w_img - 1, y_top), state_color, 2)

        pct = int(round(status.speed_override_scale * 100.0))
        banner_txt = f"SPEED OVERRIDE: {pct:3d}%  [{status.zone_state}]"
        cv2.putText(
            canvas,
            banner_txt,
            (14, h_img - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            state_color,
            2,
            cv2.LINE_AA,
        )

        # Speed bar gauge on right half of banner
        bar_x1 = max(360, w_img - 220)
        bar_x2 = w_img - 16
        bar_y1 = y_top + 13
        bar_y2 = h_img - 13
        if bar_x2 > bar_x1 + 20:
            cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x2, bar_y2), (75, 85, 95), 1)
            fill_w = int(round((bar_x2 - bar_x1 - 2) * float(np.clip(status.speed_override_scale, 0.0, 1.0))))
            if fill_w > 0:
                cv2.rectangle(
                    canvas,
                    (bar_x1 + 1, bar_y1 + 1),
                    (bar_x1 + 1 + fill_w, bar_y2 - 1),
                    state_color,
                    -1,
                )

        return canvas


# ============================================================================
# 3. VolumetricMetrologyInspector3D — Solid Volume Cubing & Planarity Defect QA
# ============================================================================


@dataclass
class CubedItemMetrology:
    """Metric 3D parcel / bulk-object shipping dimensions and true Riemann solid volume."""

    item_id: int
    obb_lwh_mm: tuple[float, float, float]
    obb_volume_cm3: float
    integrated_volume_cm3: float
    fill_factor: float
    shipping_dim_weight_kg: float
    peak_height_mm: float
    centroid_xyz_mm: tuple[float, float, float]


@dataclass
class PlanarityQAResult:
    """Sub-millimeter reference surface flatness & localized bulge/dent defect QA."""

    plane_distance_mm: float
    tilt_deg: float
    flatness_rms_mm: float
    peak_to_valley_mm: float
    max_bulge_mm: float
    max_dent_mm: float
    defect_rois_xywh: list[tuple[int, int, int, int]]
    qa_grade: str
    bulge_defect_count: int = 0
    dent_defect_count: int = 0
    iso_pass: bool = True


@dataclass
class MetrologyInspectionResult:
    """Combined logistics cubing + surface planarity QA inspection result."""

    items: list[CubedItemMetrology]
    total_integrated_volume_cm3: float
    planarity: PlanarityQAResult | None
    processing_ms: float


class VolumetricMetrologyInspector3D:
    """Tilt-invariant 2.5D Riemann solid volume cubing & sub-millimeter planarity QA engine.

    Uses 2-stage robust RANSAC + core-MAD least-squares plane fitting so localized surface
    bulges/dents never bias the reference plane, followed by:
      1. In-plane 3D clustering and exact projected-triangle Divergence-Theorem Riemann
         volume integration (eliminating oblique-camera shadow overestimation on tilted tables).
      2. Sub-millimeter signed height-deviation mapping for flatness RMS, peak-to-valley,
         and localized bulge/dent defect ROI extraction.
    """

    def __init__(
        self,
        min_item_height_mm: float = 18.0,
        max_item_height_mm: float = 650.0,
        min_item_pixels: int = 120,
        min_defect_pixels: int = 20,
        ransac_iters: int = 100,
    ) -> None:
        self.min_item_height_mm = float(min_item_height_mm)
        self.max_item_height_mm = float(max_item_height_mm)
        self.min_item_pixels = max(25, int(min_item_pixels))
        self.min_defect_pixels = max(6, int(min_defect_pixels))
        self.ransac_iters = int(ransac_iters)
        self._last_viz: dict[str, Any] | None = None

    @staticmethod
    def _integrate_cluster_volume_cm3(
        cluster_mask: NDArray[np.bool_],
        x_map: NDArray[np.float32],
        y_map: NDArray[np.float32],
        z_map: NDArray[np.float32],
        h_map: NDArray[np.float32],
        plane_normal: NDArray[np.float64],
    ) -> float:
        """Compute tilt-invariant 2.5D solid volume (cm^3) via projected-triangle Divergence Theorem.

        For each 2x2 valid pixel quad inside the object cluster (split into two triangles
        oriented outward toward the camera), the projected area onto the reference plane is:
            A_proj(T) = (0.5 * (P_down - P_0) x (P_right - P_0)) . n
        Vertical side walls project to zero area, eliminating oblique-view shadow bias, while
        boundary pixels receive exact quarter-quad dual-cell compensation.
        """
        ys, xs = np.nonzero(cluster_mask)
        if ys.size < 4:
            return 0.0

        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        if (y1 - y0) < 2 or (x1 - x0) < 2:
            return 0.0

        m = cluster_mask[y0:y1, x0:x1]
        x = x_map[y0:y1, x0:x1].astype(np.float64)
        y = y_map[y0:y1, x0:x1].astype(np.float64)
        z = z_map[y0:y1, x0:x1].astype(np.float64)
        h = np.maximum(h_map[y0:y1, x0:x1].astype(np.float64), 0.0)

        # Valid 2x2 quads inside the ROI (reject internal depth discontinuities > 45 mm)
        q_mask = m[:-1, :-1] & m[:-1, 1:] & m[1:, :-1] & m[1:, 1:]
        if not np.any(q_mask):
            return 0.0

        z00, z01 = z[:-1, :-1], z[:-1, 1:]
        z10, z11 = z[1:, :-1], z[1:, 1:]
        max_dz = np.maximum(
            np.maximum(np.abs(z01 - z00), np.abs(z10 - z00)),
            np.maximum(np.abs(z11 - z01), np.abs(z11 - z10)),
        )
        q_mask = q_mask & (max_dz <= 45.0)
        if not np.any(q_mask):
            return 0.0

        nx, ny, nz = float(plane_normal[0]), float(plane_normal[1]), float(plane_normal[2])

        def _tri_vol_mm3(
            ax: NDArray[np.float64], ay: NDArray[np.float64], az: NDArray[np.float64], ah: NDArray[np.float64],
            bx: NDArray[np.float64], by: NDArray[np.float64], bz: NDArray[np.float64], bh: NDArray[np.float64],
            cx: NDArray[np.float64], cy: NDArray[np.float64], cz: NDArray[np.float64], ch: NDArray[np.float64],
        ) -> NDArray[np.float64]:
            # Vector cross product (B - A) x (C - A); for camera-facing (A=00, B=10, C=01),
            # (down) x (right) = (+Y) x (+X) = -Z (outward toward camera).
            ux, uy, uz = bx - ax, by - ay, bz - az
            vx, vy, vz = cx - ax, cy - ay, cz - az
            cross_x = uy * vz - uz * vy
            cross_y = uz * vx - ux * vz
            cross_z = ux * vy - uy * vx
            proj_area = 0.5 * (cross_x * nx + cross_y * ny + cross_z * nz)
            return proj_area * ((ah + bh + ch) / 3.0)

        x00, x01, x10, x11 = x[:-1, :-1], x[:-1, 1:], x[1:, :-1], x[1:, 1:]
        y00, y01, y10, y11 = y[:-1, :-1], y[:-1, 1:], y[1:, :-1], y[1:, 1:]
        h00, h01, h10, h11 = h[:-1, :-1], h[:-1, 1:], h[1:, :-1], h[1:, 1:]

        # Split each quad into two consistent outward-oriented triangles:
        # T1 = (p00, p10, p01) and T2 = (p11, p01, p10)
        v1 = _tri_vol_mm3(x00, y00, z00, h00, x10, y10, z10, h10, x01, y01, z01, h01)
        v2 = _tri_vol_mm3(x11, y11, z11, h11, x01, y01, z01, h01, x10, y10, z10, h10)
        q_vol = np.where(q_mask, v1 + v2, 0.0)

        # Dual-cell boundary compensation: distribute 1/4 of each quad to its 4 corner pixels,
        # then scale boundary pixels (with 1..3 incident quads) by 4 / k_q to restore exact
        # half-pixel perimeter area while preserving exact zero area on vertical walls.
        rh, rw = m.shape
        px_vol = np.zeros((rh, rw), dtype=np.float64)
        px_qcnt = np.zeros((rh, rw), dtype=np.int32)
        quarter = 0.25 * q_vol
        q_int = q_mask.astype(np.int32)

        px_vol[:-1, :-1] += quarter
        px_vol[:-1, 1:] += quarter
        px_vol[1:, :-1] += quarter
        px_vol[1:, 1:] += quarter

        px_qcnt[:-1, :-1] += q_int
        px_qcnt[:-1, 1:] += q_int
        px_qcnt[1:, :-1] += q_int
        px_qcnt[1:, 1:] += q_int

        active = px_qcnt > 0
        total_mm3 = float(np.sum(px_vol[active] * (4.0 / px_qcnt[active])))
        return max(0.0, total_mm3 / 1000.0)

    def _compute_item_obb(
        self,
        c_pts: NDArray[np.float64],
        c_h: NDArray[np.float64],
        n: NDArray[np.float64],
        d: float,
        e1: NDArray[np.float64],
        e2: NDArray[np.float64],
    ) -> tuple[tuple[float, float, float], float, tuple[float, float, float]] | None:
        """Compute OBB (L, W, H) mm, peak height, and 3D centroid for one item cluster."""
        u1 = c_pts @ e1
        u2 = c_pts @ e2
        uv_2d = np.column_stack((u1, u2))

        # Uniform 3mm in-plane cell sampling for unbiased 2D orientation PCA
        cell_res = 3.0
        qx = np.floor(u1 / cell_res).astype(np.int64)
        qy = np.floor(u2 / cell_res).astype(np.int64)
        qx0, qy0 = int(qx.min()), int(qy.min())
        packed = ((qx - qx0) << 32) | (qy - qy0)
        uniq = np.unique(packed)
        if uniq.size >= 8:
            ux = ((uniq >> 32) + qx0).astype(np.float64)
            uy = ((uniq & 0xFFFFFFFF) + qy0).astype(np.float64)
            pca_pts = np.column_stack(((ux + 0.5) * cell_res, (uy + 0.5) * cell_res))
        else:
            pca_pts = uv_2d

        centered = pca_pts - pca_pts.mean(axis=0)
        _, eigvecs = np.linalg.eigh(centered.T @ centered)
        v_maj = eigvecs[:, 1]
        v_min = eigvecs[:, 0]

        def _extents(va: NDArray[np.float64], vb: NDArray[np.float64]) -> tuple[float, float, float, float, float, float]:
            sa = uv_2d @ va
            sb = uv_2d @ vb
            a_lo, a_hi = np.percentile(sa, [0.3, 99.7])
            b_lo, b_hi = np.percentile(sb, [0.3, 99.7])
            return float(a_lo), float(a_hi), float(b_lo), float(b_hi), float(max(a_hi - a_lo, 1.0)), float(max(b_hi - b_lo, 1.0))

        a_lo, a_hi, b_lo, b_hi, length_mm, width_mm = _extents(v_maj, v_min)

        # Refine near-square / round footprints with minimum-area bounding rectangle
        if length_mm / max(width_mm, 1e-3) < 1.45 and uniq.size >= 8:
            rect = cv2.minAreaRect(pca_pts.astype(np.float32))
            ang = math.radians(float(rect[2]))
            ca, sa = math.cos(ang), math.sin(ang)
            rv1 = np.array([ca, sa], dtype=np.float64)
            rv2 = np.array([-sa, ca], dtype=np.float64)
            r_ext = _extents(rv1, rv2)
            if r_ext[4] * r_ext[5] < length_mm * width_mm * 0.98:
                v_maj, v_min = rv1, rv2
                a_lo, a_hi, b_lo, b_hi, length_mm, width_mm = r_ext

        if width_mm > length_mm:
            v_maj, v_min = v_min, -v_maj
            a_lo, a_hi, b_lo, b_hi = b_lo, b_hi, -a_hi, -a_lo
            length_mm, width_mm = width_mm, length_mm

        peak_h = float(np.percentile(c_h, 99.2))
        if length_mm < 12.0 or width_mm < 10.0 or peak_h < 10.0 or length_mm > 1200.0:
            return None

        axis_maj = v_maj[0] * e1 + v_maj[1] * e2
        axis_maj /= max(float(np.linalg.norm(axis_maj)), 1e-12)
        axis_min = v_min[0] * e1 + v_min[1] * e2
        axis_min /= max(float(np.linalg.norm(axis_min)), 1e-12)

        s_maj_mid = 0.5 * (a_lo + a_hi)
        s_min_mid = 0.5 * (b_lo + b_hi)
        centroid = s_maj_mid * axis_maj + s_min_mid * axis_min + (0.5 * peak_h - d) * n
        return (
            (float(length_mm), float(width_mm), float(peak_h)),
            float(peak_h),
            (float(centroid[0]), float(centroid[1]), float(centroid[2])),
        )

    def inspect(
        self,
        bundle: SyncedFrameBundle,
        defect_thresh_mm: float = 5.0,
    ) -> MetrologyInspectionResult:
        """Perform 2.5D solid volume cubing and sub-millimeter surface planarity/defect QA."""
        t0 = time.perf_counter()
        defect_thresh_mm = max(0.5, float(defect_thresh_mm))

        z_map = np.asarray(bundle.depth.depth_mm, dtype=np.float32)
        h_img, w_img = z_map.shape
        intr = _match_intrinsics(bundle.depth.intrinsics, w_img, h_img)

        valid = (z_map >= np.float32(250.0)) & (z_map <= np.float32(3800.0)) & np.isfinite(z_map)
        if int(np.count_nonzero(valid)) < 400:
            self._last_viz = None
            return MetrologyInspectionResult(
                items=[],
                total_integrated_volume_cm3=0.0,
                planarity=None,
                processing_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Full-resolution metric 3D coordinate maps (X, Y, Z) in mm
        u_grid = np.arange(w_img, dtype=np.float32)[None, :]
        v_grid = np.arange(h_img, dtype=np.float32)[:, None]
        x_map = (u_grid - np.float32(intr.cx)) * z_map * np.float32(1.0 / intr.fx)
        y_map = (v_grid - np.float32(intr.cy)) * z_map * np.float32(1.0 / intr.fy)

        # Stage 1: Coarse RANSAC on stride-2 cloud to find dominant reference plane
        z_sub = z_map[::2, ::2]
        v_sub = valid[::2, ::2]
        vs, us = np.nonzero(v_sub)
        pts_sub = np.column_stack(
            (x_map[::2, ::2][vs, us], y_map[::2, ::2][vs, us], z_sub[vs, us])
        ).astype(np.float32, copy=False)

        plane_fit = _fit_plane_ransac_svd(
            pts_sub,
            iters=self.ransac_iters,
            thresh_mm=12.0,
            seed=77,
            min_inliers=200,
            min_ratio=0.10,
        )
        if plane_fit is None:
            self._last_viz = None
            return MetrologyInspectionResult(
                items=[],
                total_integrated_volume_cm3=0.0,
                planarity=None,
                processing_ms=(time.perf_counter() - t0) * 1000.0,
            )

        n, d, inlier_mask_sub = plane_fit

        # Stage 2: Tight MAD-gated least-squares plane refinement (immune to bulges/dents!)
        signed_sub = pts_sub @ n.astype(np.float32) + np.float32(d)
        core_res = signed_sub[inlier_mask_sub]
        med_res = float(np.median(core_res))
        mad = float(np.median(np.abs(core_res - med_res)))
        tight_thresh = float(np.clip(max(2.5, 3.0 * 1.4826 * mad), 2.5, 8.0))
        tight_mask = np.abs(signed_sub - med_res) <= tight_thresh
        if int(np.count_nonzero(tight_mask)) >= 200:
            tight_pts = pts_sub[tight_mask].astype(np.float64)
            if tight_pts.shape[0] > 12000:
                tight_pts = tight_pts[:: max(1, tight_pts.shape[0] // 12000)]
            centroid_p = tight_pts.mean(axis=0)
            centered_p = tight_pts - centroid_p
            _, eigvecs = np.linalg.eigh(centered_p.T @ centered_p)
            n = eigvecs[:, 0]
            n = n / max(float(np.linalg.norm(n)), 1e-12)
            d = -float(np.dot(n, centroid_p))
            if d < 0.0 or (abs(d) < 1e-6 and n[2] > 0.0):
                n = -n
                d = -d

        # Compute full-res signed orthogonal height map h(v, u) = n . P(v, u) + d
        h_map = (
            x_map * np.float32(n[0])
            + y_map * np.float32(n[1])
            + z_map * np.float32(n[2])
            + np.float32(d)
        )
        h_map = np.where(valid, h_map, np.float32(0.0))

        # Light 3x3 median filter suppresses single-pixel depth spikes while preserving true peaks
        h_med = cv2.medianBlur(h_map.astype(np.float32), 3)

        e1, e2 = _plane_orthonormal_basis(n)

        # Stage 3: Segment elevated items above the reference plane & integrate true 2.5D solid volume
        fg_mask = (
            valid
            & (h_map >= np.float32(self.min_item_height_mm))
            & (h_map <= np.float32(self.max_item_height_mm))
        )
        items: list[CubedItemMetrology] = []
        item_bboxes_uv: list[tuple[int, int, int, int]] = []
        item_pixel_mask = np.zeros((h_img, w_img), dtype=np.bool_)

        fg_v, fg_u = np.nonzero(fg_mask)
        if fg_v.size >= self.min_item_pixels:
            fg_pts = np.column_stack(
                (x_map[fg_v, fg_u], y_map[fg_v, fg_u], z_map[fg_v, fg_u])
            ).astype(np.float64)
            fg_u1 = fg_pts @ e1
            fg_u2 = fg_pts @ e2

            # In-plane 8mm grid connected components separate disjoint items even under oblique tilt
            grid_mm = 8.0
            u1_min, u2_min = float(fg_u1.min()), float(fg_u2.min())
            gx = np.floor((fg_u1 - u1_min) / grid_mm).astype(np.int32)
            gy = np.floor((fg_u2 - u2_min) / grid_mm).astype(np.int32)
            nx_g, ny_g = int(gx.max()) + 1, int(gy.max()) + 1
            if nx_g * ny_g > 4_000_000:
                p1_lo = float(np.percentile(fg_u1, 0.5))
                p2_lo = float(np.percentile(fg_u2, 0.5))
                gx = np.clip(np.floor((fg_u1 - p1_lo) / grid_mm).astype(np.int32), 0, 1500)
                gy = np.clip(np.floor((fg_u2 - p2_lo) / grid_mm).astype(np.int32), 0, 1500)
                nx_g, ny_g = int(gx.max()) + 1, int(gy.max()) + 1

            occ = np.zeros((ny_g, nx_g), dtype=np.uint8)
            occ[gy, gx] = 1
            grid_labels, n_comp = ndimage.label(occ, structure=np.ones((3, 3), dtype=np.int32))
            pt_labels = grid_labels[gy, gx]

            uniq_lbls, lbl_cnts = np.unique(pt_labels, return_counts=True)
            valid_item_lbls = uniq_lbls[(uniq_lbls > 0) & (lbl_cnts >= self.min_item_pixels)]

            raw_items: list[tuple[CubedItemMetrology, tuple[int, int, int, int]]] = []
            for lbl in valid_item_lbls:
                sel = pt_labels == lbl
                iv, iu = fg_v[sel], fg_u[sel]
                c_mask = np.zeros((h_img, w_img), dtype=np.bool_)
                c_mask[iv, iu] = True
                c_pts = fg_pts[sel]
                c_h = h_med[iv, iu].astype(np.float64)

                obb_out = self._compute_item_obb(c_pts, c_h, n, d, e1, e2)
                if obb_out is None:
                    continue
                obb_lwh, peak_h, centroid = obb_out
                obb_vol_cm3 = (obb_lwh[0] * obb_lwh[1] * obb_lwh[2]) / 1000.0
                if obb_vol_cm3 < 2.0:
                    continue

                int_vol_cm3 = self._integrate_cluster_volume_cm3(
                    cluster_mask=c_mask,
                    x_map=x_map,
                    y_map=y_map,
                    z_map=z_map,
                    h_map=h_map,
                    plane_normal=n,
                )
                if int_vol_cm3 <= 0.0:
                    continue

                fill_factor = float(np.clip(int_vol_cm3 / max(obb_vol_cm3, 1e-6), 0.0, 1.15))
                dim_wt_kg = float(obb_vol_cm3 / 5000.0)

                item_pixel_mask |= c_mask
                bbox = (int(iu.min()), int(iv.min()), int(iu.max() - iu.min() + 1), int(iv.max() - iv.min() + 1))
                raw_items.append(
                    (
                        CubedItemMetrology(
                            item_id=0,
                            obb_lwh_mm=obb_lwh,
                            obb_volume_cm3=float(obb_vol_cm3),
                            integrated_volume_cm3=float(int_vol_cm3),
                            fill_factor=fill_factor,
                            shipping_dim_weight_kg=dim_wt_kg,
                            peak_height_mm=float(peak_h),
                            centroid_xyz_mm=centroid,
                        ),
                        bbox,
                    )
                )

            raw_items.sort(key=lambda pair: pair[0].integrated_volume_cm3, reverse=True)
            for idx, (itm, bbox) in enumerate(raw_items, start=1):
                itm.item_id = idx
                items.append(itm)
                item_bboxes_uv.append(bbox)

        total_integrated_vol = float(sum(i.integrated_volume_cm3 for i in items))

        # Stage 4: Sub-millimeter Surface Planarity & Localized Bulge/Dent Defect QA
        # Exclude tall item footprints (slightly dilated so item base skirts aren't misread as surface bulges)
        if np.any(item_pixel_mask):
            item_excl = (
                cv2.dilate(
                    item_pixel_mask.astype(np.uint8) * 255,
                    np.ones((9, 9), dtype=np.uint8),
                    iterations=1,
                )
                > 0
            )
        else:
            item_excl = np.zeros((h_img, w_img), dtype=np.bool_)

        qa_band_mm = max(self.min_item_height_mm, defect_thresh_mm * 3.0)
        surface_mask = valid & (~item_excl) & (np.abs(h_map) < np.float32(qa_band_mm))

        planarity: PlanarityQAResult | None = None
        if int(np.count_nonzero(surface_mask)) >= 200:
            h_surf = h_med[surface_mask].astype(np.float64)
            flatness_rms = float(np.sqrt(np.mean(h_surf * h_surf)))
            max_bulge = float(max(0.0, float(h_surf.max())))
            max_dent = float(max(0.0, -float(h_surf.min())))
            peak_to_valley = float(h_surf.max() - h_surf.min())

            # Detect localized bulge and dent defect ROIs
            bulge_mask = (surface_mask & (h_med >= np.float32(defect_thresh_mm))).astype(np.uint8)
            dent_mask = (surface_mask & (h_med <= np.float32(-defect_thresh_mm))).astype(np.uint8)

            defect_rois: list[tuple[int, int, int, int]] = []
            bulge_cnt = 0
            dent_cnt = 0
            for mask_u8, is_bulge in ((bulge_mask, True), (dent_mask, False)):
                n_cc, _, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
                for lbl in range(1, n_cc):
                    if int(stats[lbl, cv2.CC_STAT_AREA]) >= self.min_defect_pixels:
                        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
                        by = int(stats[lbl, cv2.CC_STAT_TOP])
                        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                        defect_rois.append((bx, by, bw, bh))
                        if is_bulge:
                            bulge_cnt += 1
                        else:
                            dent_cnt += 1

            # Plane distance along optical axis (or median Z of surface if steep)
            surf_z = z_map[surface_mask]
            z_lo_s, z_hi_s = float(surf_z.min()), float(surf_z.max())
            if n[2] < -0.15:
                z_opt = float(-d / n[2])
                plane_dist = z_opt if (z_lo_s <= z_opt <= z_hi_s) else float(np.median(surf_z))
            else:
                plane_dist = float(np.median(surf_z))

            # Tilt angle relative to camera image plane (0 deg = fronto-parallel plane)
            tilt_deg = float(math.degrees(math.acos(float(np.clip(-n[2], -1.0, 1.0)))))

            has_local_defect = (
                (max_bulge > defect_thresh_mm)
                or (max_dent > defect_thresh_mm)
                or (len(defect_rois) > 0)
            )
            if flatness_rms >= 3.5 or has_local_defect:
                qa_grade = "DEFECT_WARPED"
                iso_pass = False
            elif flatness_rms < 1.5:
                qa_grade = "GRADE_A_PRECISION"
                iso_pass = True
            else:
                qa_grade = "GRADE_B_STANDARD"
                iso_pass = True

            planarity = PlanarityQAResult(
                plane_distance_mm=plane_dist,
                tilt_deg=tilt_deg,
                flatness_rms_mm=flatness_rms,
                peak_to_valley_mm=peak_to_valley,
                max_bulge_mm=max_bulge,
                max_dent_mm=max_dent,
                defect_rois_xywh=defect_rois,
                qa_grade=qa_grade,
                bulge_defect_count=bulge_cnt,
                dent_defect_count=dent_cnt,
                iso_pass=iso_pass,
            )

        self._last_viz = {
            "h_med": h_med,
            "surface_mask": surface_mask,
            "defect_thresh_mm": defect_thresh_mm,
            "item_bboxes_uv": item_bboxes_uv,
            "shape": (h_img, w_img),
        }

        return MetrologyInspectionResult(
            items=items,
            total_integrated_volume_cm3=total_integrated_vol,
            planarity=planarity,
            processing_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def render_metrology_hud(
        self,
        bundle: SyncedFrameBundle,
        result: MetrologyInspectionResult,
        extrinsics: StereoExtrinsics | None = None,
    ) -> NDArray[np.uint8]:
        """Render sub-millimeter planarity contour heatmap, defect ROIs, and item cubing overlays."""
        h_d, w_d = bundle.depth.depth_mm.shape[:2]
        use_rgb = bundle.rgb is not None and float(bundle.rgb.bgr.mean()) > 8.0
        if use_rgb and bundle.rgb is not None:
            rgb = bundle.rgb
            rgb_h, rgb_w = rgb.bgr.shape[:2]
            if extrinsics is not None:
                ext_use = extrinsics
            elif rgb.intrinsics == bundle.depth.intrinsics and (rgb_h, rgb_w) == (h_d, w_d):
                ext_use = StereoExtrinsics(
                    rotation=np.eye(3, dtype=np.float64),
                    translation_mm=np.zeros(3, dtype=np.float64),
                )
            else:
                ext_use = StereoExtrinsics.astra_pro_nominal()
            aligned = align_rgb_to_depth(bundle.depth, rgb, extrinsics=ext_use)
            if (rgb_h, rgb_w) == (h_d, w_d):
                rgb_fallback = rgb.bgr
            else:
                interp = cv2.INTER_AREA if (rgb_w > w_d or rgb_h > h_d) else cv2.INTER_LINEAR
                rgb_fallback = cv2.resize(rgb.bgr, (w_d, h_d), interpolation=interp)
            valid_depth = (bundle.depth.depth_mm > 0.0) & np.isfinite(bundle.depth.depth_mm)
            has_aligned = valid_depth & np.any(aligned > 0, axis=2)
            canvas = rgb_fallback.copy()
            canvas[has_aligned] = aligned[has_aligned]
        else:
            canvas = colorize_depth(bundle.depth, min_mm=300.0, max_mm=3200.0)

        h_img, w_img = canvas.shape[:2]
        intr = _match_intrinsics(bundle.depth.intrinsics, w_img, h_img)
        ext: StereoExtrinsics | None = None

        # 1. Sub-millimeter planarity deviation contour heatmap (Blue=Dent, Green=Flat, Red=Bulge)
        viz = self._last_viz
        if viz is not None and viz.get("shape") == (h_img, w_img):
            h_med: NDArray[np.float32] = viz["h_med"]
            surf_mask: NDArray[np.bool_] = viz["surface_mask"]
            scale_mm = max(float(viz["defect_thresh_mm"]) * 1.4, 6.0)

            if np.any(surf_mask):
                norm = np.clip(h_med / np.float32(scale_mm), np.float32(-1.0), np.float32(1.0))
                heat = np.zeros((h_img, w_img, 3), dtype=np.uint8)

                # Smooth diverging Blue (-) -> Green (0) -> Red (+) color ramp in BGR
                pos = np.maximum(norm, np.float32(0.0))
                neg = np.maximum(-norm, np.float32(0.0))
                flat = np.float32(1.0) - np.abs(norm)

                b_ch = np.clip(flat * 70.0 + neg * 245.0 + pos * 40.0, 0, 255).astype(np.uint8)
                g_ch = np.clip(flat * 215.0 + neg * 115.0 + pos * 65.0, 0, 255).astype(np.uint8)
                r_ch = np.clip(flat * 75.0 + neg * 45.0 + pos * 245.0, 0, 255).astype(np.uint8)
                heat[:, :, 0] = b_ch
                heat[:, :, 1] = g_ch
                heat[:, :, 2] = r_ch

                # Subtle 2.0 mm iso-height contour lines
                contour_line = surf_mask & (np.abs(np.mod(h_med + 1.0, 2.0) - 1.0) < 0.14)
                heat[contour_line] = (235, 240, 245)

                blended = cv2.addWeighted(canvas, 0.56, heat, 0.44, 0.0)
                canvas[surf_mask] = blended[surf_mask]

        # 2. Localized defect ROI bounding boxes
        if result.planarity is not None:
            for d_idx, (bx, by, bw, bh) in enumerate(result.planarity.defect_rois_xywh, start=1):
                col = _RED_BGR
                tag = f"DEFECT #{d_idx}"
                if viz is not None and viz.get("shape") == (h_img, w_img):
                    patch = viz["h_med"][by : by + bh, bx : bx + bw]
                    if patch.size > 0 and float(np.mean(patch)) < 0.0:
                        col = _BLUE_DENT_BGR
                        tag = f"DENT #{d_idx} ({float(patch.min()):+.1f}mm)"
                    elif patch.size > 0:
                        tag = f"BULGE #{d_idx} ({float(patch.max()):+.1f}mm)"
                cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), col, 2, cv2.LINE_AA)
                _draw_hud_pill(
                    canvas,
                    tag,
                    (bx, max(34, by - 22)),
                    fg=col,
                    border=col,
                    font_scale=0.35,
                )

        # 3. Cubed item overlays
        bboxes = viz.get("item_bboxes_uv", []) if viz is not None else []
        for idx, item in enumerate(result.items):
            if idx < len(bboxes):
                ix, iy, iw, ih = bboxes[idx]
                cv2.rectangle(canvas, (ix, iy), (ix + iw, iy + ih), _CYAN_BGR, 2, cv2.LINE_AA)
                anchor_x, anchor_y = ix, max(34, iy - 24)
            else:
                cu, cv_p, cz = _project_points_3d(
                    np.array([item.centroid_xyz_mm], dtype=np.float64), intr, ext
                )
                anchor_x = int(np.clip(round(float(cu[0])) - 90, 8, max(8, w_img - 300)))
                anchor_y = int(np.clip(round(float(cv_p[0])) - 20, 34, max(34, h_img - 36)))

            l_mm, w_mm, h_mm = item.obb_lwh_mm
            lbl = (
                f"#{item.item_id} {l_mm:.0f}x{w_mm:.0f}x{h_mm:.0f}mm | "
                f"True Vol: {item.integrated_volume_cm3:.0f}cm3 (Fill {item.fill_factor * 100.0:.0f}%) | "
                f"DimWt: {item.shipping_dim_weight_kg:.2f}kg"
            )
            _draw_hud_pill(
                canvas,
                lbl,
                (max(6, min(anchor_x, w_img - 340)), anchor_y),
                border=_CYAN_BGR,
                font_scale=0.34,
            )

        # 4. Top header & legend
        if result.planarity is not None:
            p = result.planarity
            grade_col = (
                _GREEN_BGR
                if p.qa_grade == "GRADE_A_PRECISION"
                else (_AMBER_BGR if p.qa_grade == "GRADE_B_STANDARD" else _RED_BGR)
            )
            hdr = (
                f"3D METROLOGY | {p.qa_grade} | RMS={p.flatness_rms_mm:.2f}mm "
                f"P-V={p.peak_to_valley_mm:.1f}mm (B+{p.max_bulge_mm:.1f}/D-{p.max_dent_mm:.1f}) | "
                f"Items:{len(result.items)} Vol:{result.total_integrated_volume_cm3:.0f}cm3 | "
                f"{result.processing_ms:.1f}ms"
            )
        else:
            grade_col = _AMBER_BGR
            hdr = f"3D METROLOGY | NO REFERENCE SURFACE | {result.processing_ms:.1f}ms"

        _draw_hud_pill(canvas, hdr, (8, 8), border=grade_col, font_scale=0.38)
        _draw_hud_pill(
            canvas,
            "PLANARITY MAP: BLUE=Dent(-) | GREEN=Flat(0mm) | RED=Bulge(+)",
            (8, h_img - 28),
            border=_TEXT_MUTED_BGR,
            font_scale=0.35,
        )
        return canvas


__all__ = [
    "CubedItemMetrology",
    "HDRDepthFusionEngine",
    "HDRDepthResult",
    "MetrologyInspectionResult",
    "PlanarityQAResult",
    "SafetyZoneStatus",
    "VolumetricMetrologyInspector3D",
    "VolumetricSafetyFence3D",
]
