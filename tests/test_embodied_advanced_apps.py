"""Rigorous metric torture tests for next-gen industrial & embodied-AI 3D apps.

Tests ``HDRDepthFusionEngine``, ``VolumetricSafetyFence3D``, and
``VolumetricMetrologyInspector3D`` using exact analytical pinhole ray-casting
(no physical USB camera hardware opened).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from orbbec_pro.embodied_advanced_apps import (
    CubedItemMetrology,
    HDRDepthFusionEngine,
    HDRDepthResult,
    MetrologyInspectionResult,
    PlanarityQAResult,
    SafetyZoneStatus,
    VolumetricMetrologyInspector3D,
    VolumetricSafetyFence3D,
)
from orbbec_pro.types import (
    CameraIntrinsics,
    DEFAULT_DEPTH_INTRINSICS_640X480,
    DEFAULT_RGB_INTRINSICS_640X480,
    DepthFrame,
    DepthPrecision,
    IRFrame,
    RGBFrame,
    SyncedFrameBundle,
)


def _make_depth_frame(
    depth_mm: np.ndarray,
    *,
    timestamp_ns: int = 1_000_000_000,
    frame_index: int = 0,
    intrinsics: CameraIntrinsics = DEFAULT_DEPTH_INTRINSICS_640X480,
    precision: DepthPrecision = DepthPrecision.UM_100,
) -> DepthFrame:
    z = np.asarray(depth_mm, dtype=np.float32)
    scale = 10.0 if precision == DepthPrecision.UM_100 else 1.0
    raw = np.clip(np.rint(z * scale), 0.0, 65535.0).astype(np.uint16)
    return DepthFrame(
        raw=raw,
        depth_mm=z,
        precision=precision,
        timestamp_ns=timestamp_ns,
        device_timestamp_us=timestamp_ns // 1000,
        frame_index=frame_index,
        intrinsics=intrinsics,
    )


def _make_ir_frame(
    ir_u16: np.ndarray,
    *,
    timestamp_ns: int = 1_000_000_000,
    frame_index: int = 0,
) -> IRFrame:
    return IRFrame(
        ir_u16=np.asarray(ir_u16, dtype=np.uint16),
        laser_enabled=True,
        timestamp_ns=timestamp_ns,
        device_timestamp_us=timestamp_ns // 1000,
        frame_index=frame_index,
    )


def _make_rgb_frame(
    shape_hw: tuple[int, int] = (480, 640),
    intrinsics: CameraIntrinsics = DEFAULT_DEPTH_INTRINSICS_640X480,
) -> RGBFrame:
    h, w = shape_hw
    bgr = np.full((h, w, 3), (48, 54, 62), dtype=np.uint8)
    return RGBFrame(
        bgr=bgr,
        timestamp_ns=1_000_000_000,
        frame_index=0,
        intrinsics=intrinsics,
    )


def _ray_cast_tilted_tabletop_scene(
    *,
    intr: CameraIntrinsics = DEFAULT_DEPTH_INTRINSICS_640X480,
    tilt_deg: float = 15.0,
    plane_z_center_mm: float = 1050.0,
    hemi_center_s12: tuple[float, float] | None = None,
    hemi_radius_mm: float = 90.0,
    box_center_s12: tuple[float, float] | None = None,
    box_lwh_mm: tuple[float, float, float] = (160.0, 120.0, 70.0),
    box_yaw_deg: float = 18.0,
) -> np.ndarray:
    """Exact analytical pinhole ray-caster for a tilted plane + hemisphere dome + rotated OBB box."""
    h, w = intr.height, intr.width
    u = np.arange(w, dtype=np.float64)[None, :]
    v = np.arange(h, dtype=np.float64)[:, None]
    rx = np.broadcast_to((u - intr.cx) / intr.fx, (h, w))
    ry = np.broadcast_to((v - intr.cy) / intr.fy, (h, w))
    rz = np.ones((h, w), dtype=np.float64)
    # Ray direction per pixel: P(z) = z * (rx, ry, 1) -> parameter t == metric Z_mm!

    theta = math.radians(tilt_deg)
    # Plane normal facing camera: n = (0, -sin(theta), -cos(theta)), passing through (0, 0, Z0)
    n = np.array([0.0, -math.sin(theta), -math.cos(theta)], dtype=np.float64)
    d = -float(n[2]) * plane_z_center_mm  # n . (0, 0, Z0) + d = 0 => d = cos(theta) * Z0 > 0
    e1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e2 = np.array([0.0, math.cos(theta), -math.sin(theta)], dtype=np.float64)
    p0_plane = np.array([0.0, 0.0, plane_z_center_mm], dtype=np.float64)

    # 1. Ray-plane intersection: z * (n . r) + d = 0 => z = -d / (n . r)
    n_dot_r = n[0] * rx + n[1] * ry + n[2] * rz
    z_best = np.where(n_dot_r < -1e-6, -d / n_dot_r, np.inf)

    # 2. Ray-hemisphere intersection: ||z*r - C||^2 = R^2 with (z*r) . n + d >= 0
    if hemi_center_s12 is not None:
        c_hemi = p0_plane + hemi_center_s12[0] * e1 + hemi_center_s12[1] * e2
        # (r.r) z^2 - 2 (r.C) z + (C.C - R^2) = 0
        a = rx * rx + ry * ry + 1.0
        b = -2.0 * (rx * c_hemi[0] + ry * c_hemi[1] + c_hemi[2])
        c_val = float(np.dot(c_hemi, c_hemi) - hemi_radius_mm * hemi_radius_mm)
        disc = b * b - 4.0 * a * c_val
        hit = disc >= 0.0
        sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
        z_near = (-b - sqrt_disc) / (2.0 * a)
        # Check point is above the tabletop plane (hemisphere upper half)
        px = z_near * rx
        py = z_near * ry
        pz = z_near
        h_pt = n[0] * px + n[1] * py + n[2] * pz + d
        valid_hemi = hit & (z_near > 100.0) & (h_pt >= -1e-4) & (z_near < z_best)
        z_best = np.where(valid_hemi, z_near, z_best)

    # 3. Ray-OBB slab intersection for rectangular parcel resting on the tabletop
    if box_center_s12 is not None:
        bl, bw, bh = box_lwh_mm
        yaw = math.radians(box_yaw_deg)
        b1 = math.cos(yaw) * e1 + math.sin(yaw) * e2
        b2 = -math.sin(yaw) * e1 + math.cos(yaw) * e2
        b3 = n
        c_box = p0_plane + box_center_s12[0] * e1 + box_center_s12[1] * e2 + (0.5 * bh) * n

        t_min = np.full((h, w), -np.inf, dtype=np.float64)
        t_max = np.full((h, w), np.inf, dtype=np.float64)
        for axis, half_ext in ((b1, 0.5 * bl), (b2, 0.5 * bw), (b3, 0.5 * bh)):
            r_dot_a = rx * axis[0] + ry * axis[1] + rz * axis[2]
            c_dot_a = float(np.dot(c_box, axis))
            # |z * r_dot_a - c_dot_a| <= half_ext
            safe_r = np.where(np.abs(r_dot_a) > 1e-9, r_dot_a, 1e-9)
            t1 = (c_dot_a - half_ext) / safe_r
            t2 = (c_dot_a + half_ext) / safe_r
            t_lo = np.minimum(t1, t2)
            t_hi = np.maximum(t1, t2)
            parallel_miss = (np.abs(r_dot_a) <= 1e-9) & (abs(c_dot_a) > half_ext)
            t_min = np.where(parallel_miss, np.inf, np.maximum(t_min, t_lo))
            t_max = np.where(parallel_miss, -np.inf, np.minimum(t_max, t_hi))

        box_hit = (t_max >= t_min) & (t_min > 100.0) & (t_min < z_best)
        z_best = np.where(box_hit, t_min, z_best)

    return np.where(np.isfinite(z_best), z_best, 0.0).astype(np.float32)


# ============================================================================
# 1. HDRDepthFusionEngine Torture Tests
# ============================================================================


def test_hdr_fusion_recovers_shiny_and_dark_and_purges_flying_pixels() -> None:
    """Workbench with saturated close shiny box, black absorptive tool, and 120 flying pixels."""
    h, w = 480, 640
    intr = DEFAULT_DEPTH_INTRINSICS_640X480

    # Base workbench surface at 1200 mm
    base_z = np.full((h, w), 1200.0, dtype=np.float32)

    # Shiny close box ROI: 180 x 200 = 36,000 px (~11.7% of frame) at Z = 520 mm
    shiny_slice = (slice(130, 310), slice(60, 260))
    # Dark absorptive tool ROI: 180 x 210 = 37,800 px (~12.3% of frame) at Z = 1520 mm
    dark_slice = (slice(130, 310), slice(370, 580))

    # Bracket 0: Low exposure -> shiny box valid (IR=340), dark tool dead (IR=10, Z=0)
    z_low = base_z.copy()
    z_low[shiny_slice] = 520.0
    z_low[dark_slice] = 0.0
    ir_low = np.full((h, w), 220, dtype=np.uint16)
    ir_low[shiny_slice] = 340
    ir_low[dark_slice] = 10

    # Bracket 1: Nominal exposure -> BOTH shiny box (IR=1022 saturated) & dark tool (IR=15) drop out!
    z_nom = base_z.copy()
    z_nom[shiny_slice] = 0.0
    z_nom[dark_slice] = 0.0
    ir_nom = np.full((h, w), 410, dtype=np.uint16)
    ir_nom[shiny_slice] = 1022
    ir_nom[dark_slice] = 15

    # Inject 120 artificial silhouette flying-pixel bridges along the shiny box outer perimeter
    # (1-pixel mid-air bridge at Z = 860 mm bridging 520 mm <-> 1200 mm)
    flying_coords = [(140 + k, 260) for k in range(120)]
    for fv, fu in flying_coords:
        z_nom[fv, fu] = 860.0

    # Bracket 2: High exposure -> dark tool valid (IR=320), shiny box saturated (IR=1023, Z=0)
    z_high = base_z.copy()
    z_high[shiny_slice] = 0.0
    z_high[dark_slice] = 1520.0
    ir_high = np.full((h, w), 780, dtype=np.uint16)
    ir_high[shiny_slice] = 1023
    ir_high[dark_slice] = 320

    depth_frames = [
        _make_depth_frame(z_low, frame_index=0, intrinsics=intr),
        _make_depth_frame(z_nom, frame_index=1, intrinsics=intr),
        _make_depth_frame(z_high, frame_index=2, intrinsics=intr),
    ]
    ir_frames = [
        _make_ir_frame(ir_low, frame_index=0),
        _make_ir_frame(ir_nom, frame_index=1),
        _make_ir_frame(ir_high, frame_index=2),
    ]

    engine = HDRDepthFusionEngine()
    result = engine.fuse_brackets(depth_frames, ir_frames=ir_frames, nominal_index=1)

    assert isinstance(result, HDRDepthResult)
    assert result.brackets_fused == 3
    assert result.flying_pixels_purged >= 100
    assert result.hdr_fused_valid_ratio > result.single_nominal_valid_ratio + 0.15
    assert result.coverage_gain_pct > 15.0
    assert result.recovered_bright_close_pixels >= 30_000
    assert result.recovered_dark_or_far_pixels >= 30_000

    # Verify recovered depths are metric-accurate and confidence map is well-formed
    shiny_fused = result.fused_depth_mm[shiny_slice]
    dark_fused = result.fused_depth_mm[dark_slice]
    assert np.allclose(shiny_fused[shiny_fused > 0], 520.0, atol=1.0)
    assert np.allclose(dark_fused[dark_fused > 0], 1520.0, atol=1.0)
    assert float(result.confidence_map.min()) >= 0.0
    assert float(result.confidence_map.max()) <= 1.0

    # Flying pixels on nominal were purged (replaced by clean 1200 mm background from other brackets, NOT 860 mm!)
    for fv, fu in flying_coords:
        assert abs(float(result.fused_depth_mm[fv, fu]) - 860.0) > 100.0

    # Verify HUD rendering produces 1280x480 BGR comparison canvas (both explicit and nominal=None)
    assert result.nominal_depth_frame is depth_frames[1]
    hud = engine.render_hdr_hud(depth_frames[1], result)
    assert hud.shape == (480, 1280, 3)
    assert hud.dtype == np.uint8
    assert int(hud.max()) > 100

    hud_auto = engine.render_hdr_hud(None, result)
    assert hud_auto.shape == (480, 1280, 3)
    np.testing.assert_array_equal(hud_auto, hud)


def test_hdr_purify_grazing_ramp_preserves_tilted_plane() -> None:
    """Grazing-angle filter rejects >82-deg silhouette ramps while preserving 35-deg real planes."""
    intr = DEFAULT_DEPTH_INTRINSICS_640X480
    tilted = _ray_cast_tilted_tabletop_scene(intr=intr, tilt_deg=35.0, plane_z_center_mm=1100.0)
    engine = HDRDepthFusionEngine(max_neighbor_step_mm=28.0, min_consistent_neighbors=3, max_grazing_deg=78.0)

    cleaned_plane, purged_plane = engine.purify_flying_pixels(tilted, intrinsics=intr)
    assert purged_plane == 0
    assert np.allclose(cleaned_plane, tilted)

    # Inject a steep 4-pixel-wide grazing ramp jumping 25 mm/pixel (~86 deg grazing angle)
    ramp = np.full((240, 320), 1200.0, dtype=np.float32)
    ramp[60:180, 40:140] = 600.0
    for dx, z_val in enumerate((625.0, 650.0, 675.0, 700.0)):
        ramp[60:180, 140 + dx] = z_val
    # Adjacent background starts at 1200 mm -> 4 cols x 120 rows = 480 grazing/bridge pixels
    cleaned_ramp, purged_ramp = engine.purify_flying_pixels(ramp, intrinsics=intr.scaled(320, 240))
    assert purged_ramp >= 400
    assert float(np.count_nonzero(cleaned_ramp[65:175, 140:144])) == 0.0


def test_hdr_fuse_without_ir_frames_uses_variance_consensus() -> None:
    """IR-free bracket fusion recovers missing areas and rejects single-bracket depth outliers."""
    h, w = 240, 320
    intr = DEFAULT_DEPTH_INTRINSICS_640X480.scaled(w, h)

    z0 = np.full((h, w), 1000.0, dtype=np.float32)
    z0[50:150, 200:280] = 0.0  # missing dark patch

    z1 = np.full((h, w), 1000.0, dtype=np.float32)
    z1[50:150, 200:280] = 1350.0  # recovered dark patch

    z2 = np.full((h, w), 1000.0, dtype=np.float32)
    z2[50:150, 200:280] = 1352.0

    frames = [_make_depth_frame(z, intrinsics=intr) for z in (z0, z1, z2)]
    engine = HDRDepthFusionEngine()
    res = engine.fuse_brackets(frames, ir_frames=None, nominal_index=0)
    assert res.hdr_fused_valid_ratio > res.single_nominal_valid_ratio + 0.08
    assert np.allclose(res.fused_depth_mm[60:140, 210:270], 1351.0, atol=2.0)


def test_hdr_capture_live_burst_restores_camera_state_and_handles_exception() -> None:
    """capture_live_hdr_burst steps brackets, drains settle frames, and restores (gain, exp) even on error."""

    class _MockAstraCam:
        def __init__(self, fail_on_call: int | None = None) -> None:
            self.gain = 96
            self.exposure = 1049
            self.calls = 0
            self.fail_on_call = fail_on_call
            self.history: list[tuple[int, int]] = []

        def get_ir_gain(self) -> int:
            return self.gain

        def set_ir_gain(self, gain: int) -> bool:
            self.gain = int(gain)
            return True

        def get_ir_exposure(self) -> int:
            return self.exposure

        def set_ir_exposure(self, exposure: int) -> bool:
            self.exposure = int(exposure)
            return True

        def read_synced(self) -> SyncedFrameBundle:
            self.calls += 1
            self.history.append((self.gain, self.exposure))
            if self.fail_on_call is not None and self.calls >= self.fail_on_call:
                raise RuntimeError("Simulated USB transfer stall")
            h, w = 120, 160
            intr = DEFAULT_DEPTH_INTRINSICS_640X480.scaled(w, h)
            z = np.full((h, w), 1100.0, dtype=np.float32)
            ir = np.full((h, w), 350, dtype=np.uint16)
            if self.exposure < 500:
                z[20:60, 20:60] = 520.0
            elif self.exposure > 2000:
                z[60:100, 90:140] = 1600.0
            return SyncedFrameBundle(
                depth=_make_depth_frame(z, intrinsics=intr, frame_index=self.calls),
                ir=_make_ir_frame(ir, frame_index=self.calls),
            )

    engine = HDRDepthFusionEngine()

    # 1. Normal burst execution
    cam_ok = _MockAstraCam()
    hdr_res, synth_df = engine.capture_live_hdr_burst(
        cam_ok,
        brackets=((64, 380), (96, 1049), (192, 2600)),
        settle_frames=2,
    )
    assert hdr_res.brackets_fused == 3
    assert synth_df.depth_mm.shape == (120, 160)
    assert cam_ok.calls == 3 * (2 + 1)
    assert cam_ok.get_ir_gain() == 96
    assert cam_ok.get_ir_exposure() == 1049

    # 2. Exception mid-burst MUST restore original (gain, exp)
    cam_err = _MockAstraCam(fail_on_call=5)
    with pytest.raises(RuntimeError, match="Simulated USB transfer stall"):
        engine.capture_live_hdr_burst(
            cam_err,
            brackets=((64, 380), (96, 1049), (192, 2600)),
            settle_frames=2,
        )
    assert cam_err.get_ir_gain() == 96
    assert cam_err.get_ir_exposure() == 1049


# ============================================================================
# 2. VolumetricSafetyFence3D Torture Tests
# ============================================================================


def _make_intruder_frame(
    z_obj_mm: float | None,
    *,
    x_center_mm: float = 0.0,
    y_center_mm: float = 0.0,
    obj_radius_mm: float = 110.0,
    bg_mm: float = 2400.0,
    timestamp_ns: int = 1_000_000_000,
    frame_index: int = 0,
    intr: CameraIntrinsics = DEFAULT_DEPTH_INTRINSICS_640X480,
) -> DepthFrame:
    """Synthesize a depth frame with a metric circular hand/body target at (x, y, z) in mm."""
    h, w = intr.height, intr.width
    z = np.full((h, w), bg_mm, dtype=np.float32)
    if z_obj_mm is not None:
        u = np.arange(w, dtype=np.float32)[None, :]
        v = np.arange(h, dtype=np.float32)[:, None]
        x_at_z = (u - np.float32(intr.cx)) * np.float32(z_obj_mm / intr.fx)
        y_at_z = (v - np.float32(intr.cy)) * np.float32(z_obj_mm / intr.fy)
        mask = ((x_at_z - x_center_mm) ** 2 + (y_at_z - y_center_mm) ** 2) <= (obj_radius_mm ** 2)
        z[mask] = np.float32(z_obj_mm)
    return _make_depth_frame(z, timestamp_ns=timestamp_ns, frame_index=frame_index, intrinsics=intr)


def test_safety_fence_predictive_estop_warning_and_safe() -> None:
    """Verify predictive TTC E-STOP at 1500 mm/s approach, stationary WARNING, and SAFE_GREEN."""
    fence = VolumetricSafetyFence3D(
        estop_distance_mm=650.0,
        warning_distance_mm=1300.0,
        lateral_half_width_mm=650.0,
        vertical_band_mm=(-550.0, 550.0),
        min_intruder_points=40,
    )

    # 1. Clear scene -> SAFE_GREEN, speed_override_scale == 1.0
    clear_frame = _make_intruder_frame(None, bg_mm=2400.0, timestamp_ns=1_000_000_000)
    st_clear = fence.evaluate(clear_frame)
    assert isinstance(st_clear, SafetyZoneStatus)
    assert st_clear.zone_state == "SAFE_GREEN"
    assert st_clear.speed_override_scale == pytest.approx(1.0)
    assert st_clear.nearest_intruder_mm is None
    assert st_clear.ttc_sec is None

    # 2. Lateral object outside protected corridor (X = +950 mm, Z = 550 mm) -> SAFE_GREEN
    outside_frame = _make_intruder_frame(550.0, x_center_mm=950.0, timestamp_ns=2_000_000_000)
    st_out = fence.evaluate(outside_frame)
    assert st_out.zone_state == "SAFE_GREEN"
    assert st_out.speed_override_scale == pytest.approx(1.0)

    # 3. Stationary intruder at 1000 mm (5 frames @ 30fps) -> WARNING_SLOWDOWN, 0.15 < scale < 0.85
    dt_ns = int(round(1e9 / 30.0))
    stat_frames = [
        _make_intruder_frame(1000.0, timestamp_ns=3_000_000_000 + k * dt_ns, frame_index=k)
        for k in range(5)
    ]
    st_stat = fence.evaluate_sequence(stat_frames)
    assert st_stat.zone_state == "WARNING_SLOWDOWN"
    assert 0.15 < st_stat.speed_override_scale < 0.85
    assert st_stat.nearest_intruder_mm is not None
    assert abs(st_stat.nearest_intruder_mm - 1000.0) < 5.0
    assert st_stat.closing_speed_mm_s < 25.0
    assert st_stat.ttc_sec is None

    # 4. 8-frame sequence approaching along -Z from 1250 mm -> 850 mm at 1500 mm/s
    #    (at final frame Z=850 mm, 200 mm outside static 650 mm E-STOP line, TTC = 0.133 s < 0.5 s!)
    z_seq = np.linspace(1250.0, 850.0, 8)
    dt_approach_ns = int(round(((1250.0 - 850.0) / 7.0) / 1500.0 * 1e9))
    approach_frames = [
        _make_intruder_frame(
            float(zk),
            timestamp_ns=5_000_000_000 + k * dt_approach_ns,
            frame_index=k,
        )
        for k, zk in enumerate(z_seq)
    ]
    st_fast = fence.evaluate_sequence(approach_frames)
    assert st_fast.zone_state == "CRITICAL_ESTOP"
    assert st_fast.speed_override_scale == pytest.approx(0.0)
    assert st_fast.velocity_xyz_mm_s is not None
    assert st_fast.velocity_xyz_mm_s[2] < -1380.0
    assert abs(st_fast.closing_speed_mm_s - 1500.0) <= 120.0
    assert st_fast.ttc_sec is not None
    assert 0.05 < st_fast.ttc_sec < 0.50

    # 5. Also verify exact 30fps rapid approach burst (1200 mm -> 850 mm @ 50 mm/frame = 1500 mm/s)
    fps30_frames = [
        _make_intruder_frame(
            1200.0 - 50.0 * k,
            timestamp_ns=8_000_000_000 + k * dt_ns,
            frame_index=k,
        )
        for k in range(8)
    ]
    st_30fps = fence.evaluate_sequence(fps30_frames)
    assert st_30fps.zone_state == "CRITICAL_ESTOP"
    assert st_30fps.speed_override_scale == pytest.approx(0.0)
    assert abs(st_30fps.closing_speed_mm_s - 1500.0) <= 120.0

    # 6. Receding intruder (850 mm -> 1150 mm) -> WARNING_SLOWDOWN, no TTC alarm
    recede_frames = [
        _make_intruder_frame(
            850.0 + 50.0 * k,
            timestamp_ns=9_000_000_000 + k * dt_ns,
            frame_index=k,
        )
        for k in range(7)
    ]
    st_rec = fence.evaluate_sequence(recede_frames)
    assert st_rec.zone_state == "WARNING_SLOWDOWN"
    assert st_rec.closing_speed_mm_s == pytest.approx(0.0)
    assert st_rec.ttc_sec is None
    assert st_rec.speed_override_scale > 0.15

    # 7. HUD rendering check
    bundle = SyncedFrameBundle(depth=approach_frames[-1], rgb=_make_rgb_frame())
    hud = fence.render_safety_hud(bundle, st_fast)
    assert hud.shape == (480, 640, 3)
    assert hud.dtype == np.uint8


# ============================================================================
# 3. VolumetricMetrologyInspector3D Torture Tests
# ============================================================================


def test_metrology_riemann_volume_invariance_on_15deg_tilted_tabletop() -> None:
    """Hemisphere (R=90mm) + Box (160x120x70mm) on 15-deg tilted tabletop: exact volume & fill factor."""
    intr = DEFAULT_DEPTH_INTRINSICS_640X480
    hemi_r = 90.0
    box_lwh = (160.0, 120.0, 70.0)

    true_hemi_vol_cm3 = (2.0 / 3.0) * math.pi * (hemi_r ** 3) / 1000.0  # 1526.814 cm^3
    true_box_vol_cm3 = (box_lwh[0] * box_lwh[1] * box_lwh[2]) / 1000.0  # 1344.0 cm^3

    depth_mm = _ray_cast_tilted_tabletop_scene(
        intr=intr,
        tilt_deg=15.0,
        plane_z_center_mm=1050.0,
        hemi_center_s12=(-155.0, 0.0),
        hemi_radius_mm=hemi_r,
        box_center_s12=(+155.0, 0.0),
        box_lwh_mm=box_lwh,
        box_yaw_deg=22.0,
    )

    bundle = SyncedFrameBundle(
        depth=_make_depth_frame(depth_mm, intrinsics=intr),
        rgb=_make_rgb_frame(intrinsics=intr),
    )

    inspector = VolumetricMetrologyInspector3D()
    result = inspector.inspect(bundle)

    assert isinstance(result, MetrologyInspectionResult)
    assert result.planarity is not None
    assert abs(result.planarity.tilt_deg - 15.0) < 1.0
    assert len(result.items) == 2

    # Identify hemisphere (x < 0) and rectangular parcel (x > 0) by 3D centroid X
    hemi_item = min(result.items, key=lambda it: it.centroid_xyz_mm[0])
    box_item = max(result.items, key=lambda it: it.centroid_xyz_mm[0])

    assert isinstance(hemi_item, CubedItemMetrology)
    assert isinstance(box_item, CubedItemMetrology)

    # Verify integrated solid volumes within +/-7% of true analytical volumes!
    hemi_err_pct = abs(hemi_item.integrated_volume_cm3 - true_hemi_vol_cm3) / true_hemi_vol_cm3 * 100.0
    box_err_pct = abs(box_item.integrated_volume_cm3 - true_box_vol_cm3) / true_box_vol_cm3 * 100.0
    assert hemi_err_pct <= 7.0, (
        f"Hemisphere vol={hemi_item.integrated_volume_cm3:.1f} cm3 vs true {true_hemi_vol_cm3:.1f} "
        f"(err {hemi_err_pct:.2f}%)"
    )
    assert box_err_pct <= 7.0, (
        f"Box vol={box_item.integrated_volume_cm3:.1f} cm3 vs true {true_box_vol_cm3:.1f} "
        f"(err {box_err_pct:.2f}%)"
    )

    # Clearly distinguish dome fill_factor (~0.524 < 0.65) vs rectangular parcel (> 0.88)
    assert hemi_item.fill_factor < 0.65, f"Expected hemisphere fill_factor < 0.65, got {hemi_item.fill_factor:.3f}"
    assert box_item.fill_factor > 0.88, f"Expected box fill_factor > 0.88, got {box_item.fill_factor:.3f}"

    # Verify shipping volumetric weight contract & total volume consistency
    assert box_item.shipping_dim_weight_kg == pytest.approx(box_item.obb_volume_cm3 / 5000.0, rel=1e-4)
    assert result.total_integrated_volume_cm3 == pytest.approx(
        hemi_item.integrated_volume_cm3 + box_item.integrated_volume_cm3, rel=1e-4
    )

    # Verify HUD rendering
    hud = inspector.render_metrology_hud(bundle, result)
    assert hud.shape == (480, 640, 3)
    assert hud.dtype == np.uint8


def test_metrology_surface_planarity_bulge_and_dent_defect_qa() -> None:
    """Flat panel with +7.5mm localized bulge and -6.8mm localized dent."""
    intr = DEFAULT_DEPTH_INTRINSICS_640X480
    h, w = intr.height, intr.width
    rng = np.random.default_rng(1234)

    # Start from a precision 8-deg tilted flat panel at Z = 1000 mm
    base_z = _ray_cast_tilted_tabletop_scene(intr=intr, tilt_deg=8.0, plane_z_center_mm=1000.0)
    theta = math.radians(8.0)
    cos_t = math.cos(theta)

    # Inject subtle 0.2mm noise + localized +7.5mm bulge (toward camera = -dz/cos_t)
    # and -6.8mm dent (away from camera = +dz/cos_t)
    u = np.arange(w, dtype=np.float32)[None, :]
    v = np.arange(h, dtype=np.float32)[:, None]

    # Smooth plateau-topped Gaussian bulge (+7.5 mm) and dent (-6.8 mm)
    r2_bulge = (u - 200.0) ** 2 + (v - 240.0) ** 2
    r2_dent = (u - 440.0) ** 2 + (v - 240.0) ** 2
    bulge_h = np.float32(7.5) * np.exp(-0.5 * (r2_bulge / (18.0 ** 2)) ** 2)
    dent_h = np.float32(-6.8) * np.exp(-0.5 * (r2_dent / (18.0 ** 2)) ** 2)

    # Orthogonal height shift dh along plane normal n=(0, -sin_t, -cos_t) shifts depth by -dh / cos_t
    noise = rng.normal(0.0, 0.2, size=(h, w)).astype(np.float32)
    z_panel = base_z - (bulge_h + dent_h) / np.float32(cos_t) + noise

    bundle = SyncedFrameBundle(
        depth=_make_depth_frame(z_panel, intrinsics=intr),
        rgb=_make_rgb_frame(intrinsics=intr),
    )

    inspector = VolumetricMetrologyInspector3D()
    result = inspector.inspect(bundle, defect_thresh_mm=5.0)

    assert result.planarity is not None
    qa: PlanarityQAResult = result.planarity
    assert len(qa.defect_rois_xywh) == 2
    assert qa.bulge_defect_count == 1
    assert qa.dent_defect_count == 1
    assert abs(qa.max_bulge_mm - 7.5) <= 1.0, f"max_bulge_mm={qa.max_bulge_mm:.2f} expected 7.5+/-1.0"
    assert abs(qa.max_dent_mm - 6.8) <= 1.0, f"max_dent_mm={qa.max_dent_mm:.2f} expected 6.8+/-1.0"
    assert qa.qa_grade == "DEFECT_WARPED"
    assert qa.iso_pass is False

    # Also verify a clean Grade-A precision panel passes with 0 defects
    z_clean = base_z + rng.normal(0.0, 0.3, size=(h, w)).astype(np.float32)
    clean_bundle = SyncedFrameBundle(depth=_make_depth_frame(z_clean, intrinsics=intr))
    clean_res = inspector.inspect(clean_bundle, defect_thresh_mm=5.0)
    assert clean_res.planarity is not None
    assert clean_res.planarity.qa_grade == "GRADE_A_PRECISION"
    assert clean_res.planarity.flatness_rms_mm < 1.5
    assert len(clean_res.planarity.defect_rois_xywh) == 0
    assert clean_res.planarity.iso_pass is True

    # Also verify GRADE_B_STANDARD gentle warp (~2.2mm RMS, max deviation < 5.0mm)
    warp_h = np.float32(3.1) * np.cos(u * np.float32(4.0 * math.pi / w))
    z_grade_b = base_z - warp_h / np.float32(cos_t)
    res_b = inspector.inspect(SyncedFrameBundle(depth=_make_depth_frame(z_grade_b, intrinsics=intr)), defect_thresh_mm=5.0)
    assert res_b.planarity is not None
    assert res_b.planarity.qa_grade == "GRADE_B_STANDARD"
    assert 1.5 <= res_b.planarity.flatness_rms_mm < 3.5
    assert res_b.planarity.iso_pass is True


def test_edge_cases_empty_frames_sxga_ir_and_static_estop() -> None:
    """Verify graceful resilience on all-zero frames, SXGA IR mismatch, static E-STOP, and depth-only HUDs."""
    intr = DEFAULT_DEPTH_INTRINSICS_640X480
    empty_df = _make_depth_frame(np.zeros((480, 640), dtype=np.float32), intrinsics=intr)
    empty_bundle = SyncedFrameBundle(depth=empty_df, rgb=None)

    # 1. HDR with all-zero frame + SXGA (1280x1024) IR mismatch
    hdr_eng = HDRDepthFusionEngine()
    sxga_ir = _make_ir_frame(np.full((1024, 1280), 350, dtype=np.uint16))
    empty_hdr = hdr_eng.fuse_brackets([empty_df], ir_frames=[sxga_ir], nominal_index=0)
    assert empty_hdr.hdr_fused_valid_ratio == 0.0
    assert empty_hdr.flying_pixels_purged == 0
    assert hdr_eng.render_hdr_hud(empty_df, empty_hdr).shape == (480, 1280, 3)

    # 2. SafetyFence static E-STOP (inside 650mm) & empty frame
    fence = VolumetricSafetyFence3D()
    st_empty = fence.evaluate(empty_df)
    assert st_empty.zone_state == "SAFE_GREEN"
    assert st_empty.speed_override_scale == pytest.approx(1.0)
    assert fence.render_safety_hud(empty_bundle, st_empty).shape == (480, 640, 3)

    static_estop_df = _make_intruder_frame(560.0, timestamp_ns=2_000_000_000)
    st_estop = fence.evaluate(static_estop_df)
    assert st_estop.zone_state == "CRITICAL_ESTOP"
    assert st_estop.speed_override_scale == pytest.approx(0.0)
    assert st_estop.ttc_sec == pytest.approx(0.0)

    # 3. Metrology inspector on empty frame + depth-only HUD
    insp = VolumetricMetrologyInspector3D()
    empty_met = insp.inspect(empty_bundle)
    assert empty_met.planarity is None
    assert empty_met.items == []
    assert empty_met.total_integrated_volume_cm3 == 0.0
    assert insp.render_metrology_hud(empty_bundle, empty_met).shape == (480, 640, 3)


def test_metrology_hud_cross_res_1280x720_rgb_renders_planarity_heatmap() -> None:
    """AUD-02 regression: 1280x720 RGB + 640x480 Depth renders 480x640 pixel-locked planarity HUD."""
    intr_d = DEFAULT_DEPTH_INTRINSICS_640X480
    h, w = intr_d.height, intr_d.width
    base_z = _ray_cast_tilted_tabletop_scene(intr=intr_d, tilt_deg=8.0, plane_z_center_mm=1000.0)
    cos_t = math.cos(math.radians(8.0))

    u = np.arange(w, dtype=np.float32)[None, :]
    v = np.arange(h, dtype=np.float32)[:, None]
    bulge_h = np.float32(7.5) * np.exp(-0.5 * (((u - 200.0) ** 2 + (v - 240.0) ** 2) / (18.0 ** 2)) ** 2)
    dent_h = np.float32(-6.8) * np.exp(-0.5 * (((u - 440.0) ** 2 + (v - 240.0) ** 2) / (18.0 ** 2)) ** 2)
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 0.35, size=(h, w)).astype(np.float32)
    z_panel = base_z - (bulge_h + dent_h) / np.float32(cos_t) + noise

    rgb_720 = _make_rgb_frame(
        shape_hw=(720, 1280),
        intrinsics=DEFAULT_RGB_INTRINSICS_640X480.scaled_square_pixels(1280, 720),
    )
    bundle = SyncedFrameBundle(
        depth=_make_depth_frame(z_panel, intrinsics=intr_d),
        rgb=rgb_720,
    )

    inspector = VolumetricMetrologyInspector3D()
    result = inspector.inspect(bundle, defect_thresh_mm=5.0)
    assert result.planarity is not None
    assert len(result.planarity.defect_rois_xywh) == 2

    hud = inspector.render_metrology_hud(bundle, result)
    assert hud.shape == (480, 640, 3)
    assert hud.dtype == np.uint8

    # Verify planarity heatmap actually rendered onto the neutral gray RGB canvas:
    # - Flat region patch mean turns green (G > R and G > B)
    # - Bulge peak (200, 240) turns red (R > B)
    # - Dent valley (440, 240) turns blue (B > R)
    flat_patch = hud[210:270, 290:350].astype(np.float32).mean(axis=(0, 1))
    bulge_px = hud[240, 200].astype(np.int32)
    dent_px = hud[240, 440].astype(np.int32)
    assert flat_patch[1] > flat_patch[0] + 10.0 and flat_patch[1] > flat_patch[2] + 10.0
    assert bulge_px[2] > bulge_px[0] + 30
    assert dent_px[0] > dent_px[2] + 30

