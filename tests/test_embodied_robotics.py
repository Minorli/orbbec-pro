"""Rigorous metric 3D ray-traced torture tests for embodied_robotics.py.

Uses exact pinhole ray-plane and ray-OBB (Kay-Kajiya slab) intersections in metric
millimeters with Z-buffering to verify:
1. Tilted tabletop RANSAC + SVD plane fitting, 3D OBB accuracy (±8 mm), width gating,
   and bilateral parallel-jaw finger collision pockets (side-by-side & front-behind).
2. Dual-mode (floor-aware & horizontal ray-cast) 2.5D BEV occupancy grid, 120-ray
   virtual LiDAR, robot-width corridor planning, overhang hazards, acoustic DOA
   3D grounding, and Emergency Stop safety gating.
3. HUD rendering (RGB + depth fallback, BEV radar) and VLA scene graph JSON export.
"""

from __future__ import annotations

import json
import math
from dataclasses import fields

import numpy as np
import pytest

from orbbec_pro.embodied_robotics import (
    BEV_FREE_SPACE,
    BEV_OBSTACLE,
    BEV_OVERHANG_HAZARD,
    AudioGroundedTarget3D,
    GraspCandidate6DoF,
    MobileNavigationEngine3D,
    NavigationBEVResult,
    SupportPlane3D,
    TabletopGraspPlanner3D,
    TabletopGraspResult,
    build_vla_scene_graph,
)
from orbbec_pro.types import (
    DEFAULT_DEPTH_INTRINSICS_640X480,
    DepthFrame,
    DepthPrecision,
    DeviceTelemetry,
    RGBFrame,
    SoundDOA,
    SyncedFrameBundle,
)


# ---------------------------------------------------------------------------
# Exact Vectorized Pinhole Ray-Tracing Scene Synthesizer (Metric Millimeters)
# ---------------------------------------------------------------------------


def _camera_rays(
    width: int = 640,
    height: int = 480,
) -> tuple[np.ndarray, object]:
    """Return unit-Z camera rays D(v, u) = [(u-cx)/fx, (v-cy)/fy, 1.0] of shape (H, W, 3)."""
    intr = DEFAULT_DEPTH_INTRINSICS_640X480
    u = np.arange(width, dtype=np.float64)
    v = np.arange(height, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)
    rays = np.stack(
        (
            (uu - intr.cx) / intr.fx,
            (vv - intr.cy) / intr.fy,
            np.ones_like(uu),
        ),
        axis=-1,
    )
    return rays, intr


def _raytrace_plane(
    rays: np.ndarray,
    normal: np.ndarray,
    d_mm: float,
    z_min: float = 250.0,
    z_max: float = 3950.0,
) -> np.ndarray:
    """Intersect camera rays (H, W, 3) with plane n·P + d = 0; returns Z depth (inf if miss)."""
    denom = rays @ normal
    valid_dir = np.abs(denom) > 1e-6
    t = np.where(valid_dir, -d_mm / np.where(valid_dir, denom, 1.0), np.inf)
    t = np.where((t >= z_min) & (t <= z_max), t, np.inf)
    return t


def _raytrace_obb(
    rays: np.ndarray,
    center: np.ndarray,
    axes_cols: np.ndarray,
    half_extents: np.ndarray,
    z_min: float = 250.0,
    z_max: float = 3950.0,
) -> np.ndarray:
    """Exact vectorized ray-OBB intersection via slab method; returns hit Z (inf if miss).

    Args:
        rays: (H, W, 3) rays with z == 1.0 so ray parameter t equals metric depth Z.
        center: (3,) OBB center in camera frame (mm).
        axes_cols: (3, 3) orthonormal columns [e_x, e_y, e_z] of OBB orientation.
        half_extents: (3,) half sizes [hx, hy, hz] in mm.
    """
    # Transform camera origin (0,0,0) and ray directions into OBB local coordinates
    # Local origin o_loc = -axes_cols.T @ center
    # Local dir d_loc = rays @ axes_cols
    o_loc = -(axes_cols.T @ center)  # (3,)
    d_loc = rays @ axes_cols         # (H, W, 3)

    t_near = np.full(rays.shape[:2], -np.inf, dtype=np.float64)
    t_far = np.full(rays.shape[:2], np.inf, dtype=np.float64)

    for k in range(3):
        dk = d_loc[:, :, k]
        ok = o_loc[k]
        hk = half_extents[k]
        parallel = np.abs(dk) < 1e-9
        safe_dk = np.where(parallel, 1.0, dk)
        t1 = (-hk - ok) / safe_dk
        t2 = (hk - ok) / safe_dk
        t_lo = np.minimum(t1, t2)
        t_hi = np.maximum(t1, t2)
        # If parallel and outside slab, force miss (t_near > t_far)
        outside_par = parallel & ((ok < -hk) | (ok > hk))
        t_lo = np.where(parallel, np.where(outside_par, np.inf, -np.inf), t_lo)
        t_hi = np.where(parallel, np.where(outside_par, -np.inf, np.inf), t_hi)

        t_near = np.maximum(t_near, t_lo)
        t_far = np.minimum(t_far, t_hi)

    hit = (t_far >= np.maximum(t_near, z_min)) & (t_near <= z_max)
    t_hit = np.where(t_near >= z_min, t_near, t_far)
    return np.where(hit & (t_hit >= z_min) & (t_hit <= z_max), t_hit, np.inf)


def _make_bundle(
    depth_z: np.ndarray,
    bgr: np.ndarray | None = None,
    noise_mm: float = 0.0,
    seed: int = 7,
) -> SyncedFrameBundle:
    """Wrap a float64 Z-buffer (inf = invalid) into a SyncedFrameBundle."""
    intr = DEFAULT_DEPTH_INTRINSICS_640X480
    valid = np.isfinite(depth_z) & (depth_z > 0.0)
    z_mm = np.where(valid, depth_z, 0.0).astype(np.float32)
    if noise_mm > 0.0:
        rng = np.random.default_rng(seed)
        z_mm[valid] += rng.normal(0.0, noise_mm, size=int(np.count_nonzero(valid))).astype(np.float32)
        z_mm[valid] = np.clip(z_mm[valid], 1.0, 6000.0)
    raw = np.rint(z_mm).astype(np.uint16)
    depth_frame = DepthFrame(
        raw=raw,
        depth_mm=z_mm,
        precision=DepthPrecision.MM_1,
        timestamp_ns=1_000_000_000,
        device_timestamp_us=1_000_000,
        frame_index=1,
        intrinsics=intr,
    )
    rgb_frame = (
        RGBFrame(
            bgr=bgr,
            timestamp_ns=1_000_000_000,
            frame_index=1,
            intrinsics=intr,
        )
        if bgr is not None
        else None
    )
    return SyncedFrameBundle(depth=depth_frame, rgb=rgb_frame)


def _build_tilted_tabletop_scene(
    *,
    wall_behind_c: bool = False,
) -> tuple[SyncedFrameBundle, dict[str, tuple[float, float, float]]]:
    """Synthesize a 20°-pitched tabletop at Z≈850mm with Boxes A, B, C + blocking wall."""
    rays, _ = _camera_rays(640, 480)
    tilt_rad = math.radians(20.0)
    n_table = np.array([0.0, -math.cos(tilt_rad), -math.sin(tilt_rad)], dtype=np.float64)
    p0_table = np.array([0.0, 0.0, 850.0], dtype=np.float64)
    d_table = -float(np.dot(n_table, p0_table))

    # Table orthonormal basis (e1 = right, e2 = table-away, n_table = table-up)
    e1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e2 = np.cross(n_table, e1)

    z_buf = _raytrace_plane(rays, n_table, d_table, z_min=350.0, z_max=2200.0)
    bgr = np.full((480, 640, 3), (54, 48, 42), dtype=np.uint8)

    def _add_table_box(
        u1_c: float,
        u2_c: float,
        l_mm: float,
        w_mm: float,
        h_mm: float,
        yaw_deg: float,
        color_bgr: tuple[int, int, int],
    ) -> tuple[float, float, float]:
        nonlocal z_buf
        yr = math.radians(yaw_deg)
        a_l = math.cos(yr) * e1 + math.sin(yr) * e2
        a_w = -math.sin(yr) * e1 + math.cos(yr) * e2
        axes = np.column_stack((a_l, a_w, n_table))
        center = p0_table + u1_c * e1 + u2_c * e2 + (0.5 * h_mm) * n_table
        half_ext = np.array([0.5 * l_mm, 0.5 * w_mm, 0.5 * h_mm], dtype=np.float64)
        z_box = _raytrace_obb(rays, center, axes, half_ext, z_min=350.0, z_max=2200.0)
        closer = z_box < z_buf
        z_buf = np.where(closer, z_box, z_buf)
        bgr[closer] = color_bgr
        return (float(center[0]), float(center[1]), float(center[2]))

    # Box A: 110 x 52 x 65 mm (graspable, isolated, rotated 12° on tabletop)
    pos_a = _add_table_box(-210.0, -10.0, 110.0, 52.0, 65.0, yaw_deg=12.0, color_bgr=(60, 210, 80))

    # Box B: 140 x 130 x 80 mm (wider than 95 mm gripper -> not graspable)
    pos_b = _add_table_box(-10.0, -10.0, 140.0, 130.0, 80.0, yaw_deg=5.0, color_bgr=(70, 90, 235))

    if not wall_behind_c:
        # Box C: 80 x 45 x 60 mm with minor (45mm) axis along e1 (X), tall bulky wall 8mm beside it
        pos_c = _add_table_box(165.0, -15.0, 80.0, 45.0, 60.0, yaw_deg=90.0, color_bgr=(240, 190, 50))
        # Box C minor half-width = 22.5mm -> right face at u1 = 187.5mm
        # Blocking wall left face at u1 = 187.5 + 8.0 = 195.5mm, thickness = 110mm -> center u1 = 250.5mm
        _add_table_box(250.5, -15.0, 120.0, 110.0, 145.0, yaw_deg=90.0, color_bgr=(130, 130, 145))
    else:
        # Box C: 80 x 45 x 60 mm with minor (45mm) axis along e2 (depth), tall wall 8mm behind it
        pos_c = _add_table_box(195.0, -40.0, 80.0, 45.0, 60.0, yaw_deg=0.0, color_bgr=(240, 190, 50))
        # Box C back face at u2 = -40 + 22.5 = -17.5mm -> wall front at -9.5mm, thickness 110mm -> u2 = +45.5mm
        _add_table_box(195.0, 45.5, 120.0, 110.0, 150.0, yaw_deg=0.0, color_bgr=(130, 130, 145))

    bundle = _make_bundle(z_buf, bgr=bgr, noise_mm=0.6, seed=42)
    return bundle, {"A": pos_a, "B": pos_b, "C": pos_c}


def _build_mobile_hallway_scene(
    *,
    include_floor: bool = True,
    near_obstacle_z_mm: float = 900.0,
    near_obstacle_az_deg: float = -15.0,
    include_overhang: bool = True,
) -> SyncedFrameBundle:
    """Synthesize a mobile robot hallway with floor, left obstacle, clear right corridor & overhang."""
    rays, _ = _camera_rays(640, 480)
    z_buf = np.full((480, 640), np.inf, dtype=np.float64)

    # Camera mounted at height 950mm above floor, pitched slightly downward (7°) if floor enabled
    cam_height_mm = 950.0
    pitch_rad = math.radians(7.0) if include_floor else 0.0
    n_floor = np.array([0.0, -math.cos(pitch_rad), -math.sin(pitch_rad)], dtype=np.float64)
    d_floor = cam_height_mm  # floor at n_floor · P + d_floor = 0 -> origin is +950mm above floor

    e_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e_z = np.cross(n_floor, e_x)  # forward along floor

    if include_floor:
        z_floor = _raytrace_plane(rays, n_floor, d_floor, z_min=250.0, z_max=3950.0)
        z_buf = np.minimum(z_buf, z_floor)

    # Far hallway back wall at Z = 3500 mm (so right corridor is clearly open to ~3500 mm)
    z_back = _raytrace_plane(
        rays,
        np.array([0.0, 0.0, -1.0], dtype=np.float64),
        3500.0,
        z_min=250.0,
        z_max=3950.0,
    )
    z_buf = np.minimum(z_buf, z_back)

    # Left obstacle pillar positioned at near_obstacle_z_mm along near_obstacle_az_deg
    az_rad = math.radians(near_obstacle_az_deg)
    obs_dist = near_obstacle_z_mm
    obs_x = obs_dist * math.sin(az_rad)
    obs_z = obs_dist * math.cos(az_rad)
    obs_axes = np.column_stack((e_x, -n_floor, e_z)) if include_floor else np.eye(3, dtype=np.float64)

    if include_floor:
        # Pillar resting on floor, height 820mm (inside 35..1200mm obstacle band), width 240mm, depth 160mm
        p_floor_obs = obs_x * e_x + obs_z * e_z - d_floor * n_floor
        obs_center = p_floor_obs + 410.0 * n_floor
        obs_half = np.array([120.0, 410.0, 80.0], dtype=np.float64)
    else:
        obs_center = np.array([obs_x, 0.0, obs_z], dtype=np.float64)
        obs_half = np.array([120.0, 320.0, 80.0], dtype=np.float64)

    # Align front face of obstacle at obs_dist by shifting center back by half-depth
    obs_center = obs_center + np.array([80.0 * math.sin(az_rad), 0.0, 80.0 * math.cos(az_rad)])
    z_obs = _raytrace_obb(rays, obs_center, obs_axes, obs_half, z_min=250.0, z_max=3950.0)
    z_buf = np.minimum(z_buf, z_obs)

    # Overhanging tabletop at Z = 1200 mm (above 1200mm floor height or Y < -500mm in horizontal mode)
    if include_overhang:
        if include_floor:
            # Shelf centered at X=-80mm, Z=1200mm, spanning height 1250..1370mm above floor
            p_floor_ov = -80.0 * e_x + 1200.0 * e_z - d_floor * n_floor
            ov_center = p_floor_ov + 1310.0 * n_floor
            ov_half = np.array([260.0, 60.0, 140.0], dtype=np.float64)
        else:
            # Horizontal camera at Z=1500mm, Y=-580mm (< -500mm clearance band)
            ov_center = np.array([-80.0, -560.0, 1500.0], dtype=np.float64)
            ov_half = np.array([260.0, 55.0, 140.0], dtype=np.float64)
        z_ov = _raytrace_obb(rays, ov_center, obs_axes, ov_half, z_min=250.0, z_max=3950.0)
        z_buf = np.minimum(z_buf, z_ov)

    return _make_bundle(z_buf, bgr=None, noise_mm=1.0, seed=99)


def _find_closest_candidate(
    objects: list[GraspCandidate6DoF],
    target_xyz: tuple[float, float, float],
) -> GraspCandidate6DoF:
    assert objects, "Expected at least one detected object"
    t = np.asarray(target_xyz, dtype=np.float64)
    return min(
        objects,
        key=lambda o: float(np.linalg.norm(np.asarray(o.centroid_xyz_mm, dtype=np.float64) - t)),
    )


# ---------------------------------------------------------------------------
# Test 1: Tabletop 6-DoF Grasp Planner Torture Tests
# ---------------------------------------------------------------------------


def test_tabletop_grasp_planner_three_boxes_and_clearance() -> None:
    """Verify tilted tabletop fit, ±8 mm OBB accuracy, width gating, and bilateral finger clearance."""
    bundle, truth = _build_tilted_tabletop_scene(wall_behind_c=False)
    planner = TabletopGraspPlanner3D(max_gripper_mm=95.0)
    res = planner.analyze(bundle)

    assert isinstance(res, TabletopGraspResult)
    assert res.plane is not None
    assert res.plane.normal_xyz[2] < 0.0, "Plane normal must point toward camera (nz < 0)"
    assert abs(res.plane.camera_tilt_deg - 20.0) < 1.5
    assert abs(res.plane.plane_distance_mm - 850.0) < 40.0
    assert res.plane.inlier_rms_mm < 3.0
    assert res.plane.inlier_ratio > 0.35

    # Expect at least 4 segmented objects (Boxes A, B, C + blocking wall)
    assert len(res.objects) >= 4
    # Must be sorted by quality_score descending
    scores = [o.quality_score for o in res.objects]
    assert scores == sorted(scores, reverse=True)

    # Box A: 110 x 52 x 65 mm -> isolated, graspable, accurate within ±8 mm
    cand_a = _find_closest_candidate(res.objects, truth["A"])
    assert np.linalg.norm(np.array(cand_a.centroid_xyz_mm) - np.array(truth["A"])) < 20.0
    la, wa, ha = cand_a.dimensions_lwh_mm
    assert la >= wa
    assert abs(la - 110.0) <= 8.0, f"Box A length error: {la:.2f} vs 110"
    assert abs(wa - 52.0) <= 8.0, f"Box A width error: {wa:.2f} vs 52"
    assert abs(ha - 65.0) <= 8.0, f"Box A height error: {ha:.2f} vs 65"
    assert abs(cand_a.jaw_opening_mm - 68.0) <= 8.0
    assert cand_a.clearance_ok is True
    assert cand_a.graspable is True
    assert res.best_grasp_id == cand_a.object_id
    assert len(cand_a.obb_corners_xyz_mm) == 8

    # Verify Box A bottom 4 OBB corners rest directly on the support plane
    n_vec = np.asarray(res.plane.normal_xyz, dtype=np.float64)
    for corner in cand_a.obb_corners_xyz_mm[:4]:
        h_corner = float(np.dot(n_vec, np.asarray(corner, dtype=np.float64)) + res.plane.offset_d_mm)
        assert abs(h_corner) < 6.0

    # Verify grasp approach points along -n (into object/table) and jaw_axis is perpendicular
    app = np.asarray(cand_a.approach_vector_xyz, dtype=np.float64)
    jaw = np.asarray(cand_a.jaw_axis_xyz, dtype=np.float64)
    assert abs(float(np.linalg.norm(app)) - 1.0) < 1e-4
    assert abs(float(np.linalg.norm(jaw)) - 1.0) < 1e-4
    assert abs(float(np.dot(app, jaw))) < 1e-4
    assert float(np.dot(app, n_vec)) < -0.99

    # Box B: 140 x 130 x 80 mm -> wider than 95 mm gripper -> graspable is False
    cand_b = _find_closest_candidate(res.objects, truth["B"])
    assert np.linalg.norm(np.array(cand_b.centroid_xyz_mm) - np.array(truth["B"])) < 25.0
    lb, wb, hb = cand_b.dimensions_lwh_mm
    assert abs(lb - 140.0) <= 10.0
    assert abs(wb - 130.0) <= 10.0
    assert abs(hb - 80.0) <= 8.0
    assert cand_b.jaw_opening_mm > 95.0
    assert cand_b.graspable is False

    # Box C: 80 x 45 x 60 mm sandwiched 8 mm next to tall blocking wall -> clearance_ok is False
    cand_c = _find_closest_candidate(res.objects, truth["C"])
    assert np.linalg.norm(np.array(cand_c.centroid_xyz_mm) - np.array(truth["C"])) < 20.0
    lc, wc, hc = cand_c.dimensions_lwh_mm
    assert abs(lc - 80.0) <= 8.0, f"Box C length error: {lc:.2f} vs 80"
    assert abs(wc - 45.0) <= 8.0, f"Box C width error: {wc:.2f} vs 45"
    assert abs(hc - 60.0) <= 8.0, f"Box C height error: {hc:.2f} vs 60"
    assert cand_c.jaw_opening_mm <= 95.0
    assert cand_c.clearance_ok is False, "Bilateral finger clearance must detect blocking wall 8mm away"
    assert cand_c.graspable is False


def test_tabletop_grasp_planner_occluded_back_wall_clearance() -> None:
    """Verify height-cliff separation when tall blocking wall sits 8 mm behind Box C along sightline."""
    bundle, truth = _build_tilted_tabletop_scene(wall_behind_c=True)
    planner = TabletopGraspPlanner3D(max_gripper_mm=95.0)
    res = planner.analyze(bundle)

    assert res.plane is not None
    assert len(res.objects) >= 4
    cand_c = _find_closest_candidate(res.objects, truth["C"])
    assert np.linalg.norm(np.array(cand_c.centroid_xyz_mm) - np.array(truth["C"])) < 25.0
    assert cand_c.jaw_opening_mm <= 95.0
    assert cand_c.clearance_ok is False
    assert cand_c.graspable is False


# ---------------------------------------------------------------------------
# Test 2: Mobile Navigation Engine, Virtual LiDAR, DOA Grounding & E-Stop
# ---------------------------------------------------------------------------


def test_mobile_navigation_hallway_corridor_overhang_and_doa() -> None:
    """Verify floor-aware BEV map, right corridor selection, overhang hazard, and -15° DOA lock."""
    bundle = _build_mobile_hallway_scene(
        include_floor=True,
        near_obstacle_z_mm=900.0,
        near_obstacle_az_deg=-15.0,
        include_overhang=True,
    )
    doa = SoundDOA(
        azimuth_deg=-15.0,
        tdoa_us=-112.0,
        confidence=0.85,
        rms_left_dbfs=-18.0,
        rms_right_dbfs=-22.5,
        peak_dbfs=-11.0,
        dominant_freq_hz=1250.0,
    )
    nav_engine = MobileNavigationEngine3D()
    res = nav_engine.analyze(bundle, doa=doa)

    assert isinstance(res, NavigationBEVResult)
    assert res.grid_size_cells == (160, 160)
    assert res.cell_size_mm == 25.0
    assert res.occupancy_grid.shape == (160, 160)
    assert res.occupancy_grid.dtype == np.uint8
    assert len(res.virtual_lidar_angles_deg) == 120
    assert len(res.virtual_lidar_ranges_mm) == 120

    # Left obstacle at 900 mm (-15°), clear right corridor (+14° open to 3500 mm)
    assert res.min_obstacle_distance_mm is not None
    assert abs(res.min_obstacle_distance_mm - 900.0) < 55.0, (
        f"Expected min obstacle ~900mm, got {res.min_obstacle_distance_mm:.1f}mm"
    )
    assert res.safety_status == "CAUTION"
    assert res.best_heading_deg > 5.0, f"Expected right corridor heading > +5°, got {res.best_heading_deg:.2f}°"
    assert res.max_clear_corridor_mm > 2800.0
    assert res.free_area_m2 > 0.5

    # Occupancy grid must classify FREE_SPACE, OBSTACLE, and OVERHANG_HAZARD
    assert int(np.count_nonzero(res.occupancy_grid == BEV_FREE_SPACE)) > 200
    assert int(np.count_nonzero(res.occupancy_grid == BEV_OBSTACLE)) > 20
    assert int(np.count_nonzero(res.occupancy_grid == BEV_OVERHANG_HAZARD)) > 15

    # Acoustic DOA ray at -15° must lock onto the -15° obstacle at ~900 mm
    assert res.audio_target is not None
    assert isinstance(res.audio_target, AudioGroundedTarget3D)
    assert res.audio_target.matched_xyz_mm is not None
    mx, _, mz = res.audio_target.matched_xyz_mm
    matched_rng = math.hypot(mx, mz)
    matched_az = math.degrees(math.atan2(mx, mz))
    assert abs(matched_az - (-15.0)) < 5.0
    assert abs(matched_rng - 900.0) < 120.0
    assert res.audio_target.angular_error_deg is not None
    assert res.audio_target.angular_error_deg < 5.0


def test_mobile_navigation_horizontal_no_floor_raycast_and_estop() -> None:
    """Verify horizontal camera mode (no visible floor) ray-casts free space and triggers E-STOP < 550mm."""
    # Mode B (no floor visible): obstacle at 900mm -> raycast FREE_SPACE must still populate
    bundle_horiz = _build_mobile_hallway_scene(
        include_floor=False,
        near_obstacle_z_mm=900.0,
        near_obstacle_az_deg=-15.0,
        include_overhang=True,
    )
    nav_engine = MobileNavigationEngine3D()
    res_horiz = nav_engine.analyze(bundle_horiz)
    assert res_horiz.free_area_m2 > 0.5
    assert res_horiz.best_heading_deg > 5.0
    assert int(np.count_nonzero(res_horiz.occupancy_grid == BEV_OVERHANG_HAZARD)) > 10

    # Emergency Stop: obstacle placed at 450 mm (< 550 mm threshold)
    bundle_estop = _build_mobile_hallway_scene(
        include_floor=True,
        near_obstacle_z_mm=450.0,
        near_obstacle_az_deg=0.0,
        include_overhang=False,
    )
    res_estop = nav_engine.analyze(bundle_estop)
    assert res_estop.min_obstacle_distance_mm is not None
    assert res_estop.min_obstacle_distance_mm < 500.0
    assert res_estop.safety_status == "EMERGENCY_STOP"


def test_mobile_navigation_doa_matches_grasp_object_id() -> None:
    """Verify acoustic DOA locks onto a segmented 6-DoF grasp object ID when within ±8°."""
    bundle, truth = _build_tilted_tabletop_scene(wall_behind_c=False)
    planner = TabletopGraspPlanner3D()
    grasp_res = planner.analyze(bundle)
    cand_a = _find_closest_candidate(grasp_res.objects, truth["A"])
    az_a = math.degrees(math.atan2(cand_a.centroid_xyz_mm[0], cand_a.centroid_xyz_mm[2]))

    doa = SoundDOA(
        azimuth_deg=az_a + 1.5,
        tdoa_us=-95.0,
        confidence=0.90,
        rms_left_dbfs=-15.0,
        rms_right_dbfs=-20.0,
        peak_dbfs=-9.0,
        dominant_freq_hz=900.0,
    )
    nav_engine = MobileNavigationEngine3D()
    nav_res = nav_engine.analyze(bundle, doa=doa, grasp_objects=grasp_res.objects)

    assert nav_res.audio_target is not None
    assert nav_res.audio_target.matched_object_id == cand_a.object_id
    assert nav_res.audio_target.matched_xyz_mm == cand_a.centroid_xyz_mm
    assert nav_res.audio_target.angular_error_deg is not None
    assert nav_res.audio_target.angular_error_deg < 3.0


# ---------------------------------------------------------------------------
# Test 3: HUD Rendering & VLA Scene Graph JSON Serializability
# ---------------------------------------------------------------------------


def test_hud_renderers_and_vla_scene_graph_json() -> None:
    """Verify render_grasp_hud, render_bev_hud, dataclass fields, and VLA scene graph JSON output."""
    table_bundle, _ = _build_tilted_tabletop_scene(wall_behind_c=False)
    planner = TabletopGraspPlanner3D()
    grasp_res = planner.analyze(table_bundle)

    # Render with RGB canvas and with depth fallback (rgb=None)
    hud_rgb = planner.render_grasp_hud(table_bundle, grasp_res)
    assert hud_rgb.shape == (480, 640, 3)
    assert hud_rgb.dtype == np.uint8
    assert not np.array_equal(hud_rgb, table_bundle.rgb.bgr)

    depth_only_bundle = SyncedFrameBundle(depth=table_bundle.depth, rgb=None)
    hud_depth = planner.render_grasp_hud(depth_only_bundle, grasp_res)
    assert hud_depth.shape == (480, 640, 3)
    assert hud_depth.dtype == np.uint8
    assert int(hud_depth.sum()) > 0

    # Render BEV radar HUD
    hallway_bundle = _build_mobile_hallway_scene(include_floor=True, near_obstacle_z_mm=900.0)
    doa = SoundDOA(
        azimuth_deg=-15.0,
        tdoa_us=-110.0,
        confidence=0.80,
        rms_left_dbfs=-19.0,
        rms_right_dbfs=-23.0,
        peak_dbfs=-12.0,
        dominant_freq_hz=1100.0,
    )
    nav_engine = MobileNavigationEngine3D()
    nav_res = nav_engine.analyze(hallway_bundle, doa=doa)
    bev_hud = nav_engine.render_bev_hud(nav_res, width=640, height=480)
    assert bev_hud.shape == (480, 640, 3)
    assert bev_hud.dtype == np.uint8
    assert int(bev_hud.std()) > 5.0

    # Dataclass field introspection contract
    assert {f.name for f in fields(SupportPlane3D)} == {
        "normal_xyz",
        "offset_d_mm",
        "inlier_count",
        "inlier_ratio",
        "inlier_rms_mm",
        "camera_tilt_deg",
        "plane_distance_mm",
    }
    assert len(fields(GraspCandidate6DoF)) == 15
    assert len(fields(NavigationBEVResult)) == 12

    # VLA scene graph JSON round-trip
    telemetry = DeviceTelemetry(
        uri="2bc5/0403@1/2",
        vendor="Orbbec",
        name="Astra Pro",
        serial_number="SN-TEST-001",
        firmware_version="5.8.22",
        usb_vid=0x2BC5,
        usb_pid=0x0403,
        rgb_device_path="/dev/video0",
        audio_alsa_device="hw:2,0",
        laser_enabled=True,
        ldp_enabled=True,
        ir_gain=100,
        ir_exposure=200,
        registration_supported=True,
    )
    sg = build_vla_scene_graph(telemetry, grasp_res, nav_res)
    encoded = json.dumps(sg)
    decoded = json.loads(encoded)

    assert decoded["coordinate_frame"] == "camera_metric_mm_X_right_Y_down_Z_forward"
    assert decoded["support_plane"] is not None
    assert isinstance(decoded["manipulable_objects_6dof"], list)
    assert len(decoded["manipulable_objects_6dof"]) >= 4
    assert decoded["navigation_corridor"]["safety_status"] == "CAUTION"
    assert decoded["acoustic_attention_3d"] is not None
    assert any(r["action"] == "EXECUTE_TOP_GRASP" for r in decoded["action_recommendations"])
    assert any(r["action"] == "ORIENT_TO_ACOUSTIC_SOURCE" for r in decoded["action_recommendations"])

    # Verify E-STOP recommendation when safety_status == EMERGENCY_STOP
    estop_bundle = _build_mobile_hallway_scene(include_floor=True, near_obstacle_z_mm=430.0, near_obstacle_az_deg=0.0)
    estop_nav = nav_engine.analyze(estop_bundle)
    sg_estop = build_vla_scene_graph(None, grasp_res, estop_nav)
    assert json.loads(json.dumps(sg_estop))["navigation_corridor"]["safety_status"] == "EMERGENCY_STOP"
    assert any(r["action"] == "EMERGENCY_STOP" for r in sg_estop["action_recommendations"])


def test_empty_depth_frame_graceful_handling() -> None:
    """Verify zero-depth / invalid frames return safe empty structures without crashing."""
    empty_z = np.full((480, 640), np.inf, dtype=np.float64)
    bundle = _make_bundle(empty_z)

    grasp_res = TabletopGraspPlanner3D().analyze(bundle)
    assert grasp_res.plane is None
    assert grasp_res.objects == []
    assert grasp_res.best_grasp_id is None

    nav_res = MobileNavigationEngine3D().analyze(bundle)
    assert nav_res.min_obstacle_distance_mm is None
    assert nav_res.safety_status == "CLEAR"
    assert nav_res.free_area_m2 == 0.0

    sg = build_vla_scene_graph(None, grasp_res, nav_res)
    assert json.loads(json.dumps(sg))["support_plane"] is None


def test_determinism_dark_rgb_fallback_and_low_conf_doa() -> None:
    """Verify deterministic RANSAC output, dark-RGB HUD fallback, and low-confidence DOA gating."""
    bundle, _ = _build_tilted_tabletop_scene(wall_behind_c=False)
    planner = TabletopGraspPlanner3D()
    r1 = planner.analyze(bundle)
    r2 = planner.analyze(bundle)

    assert r1.plane is not None and r2.plane is not None
    assert r1.plane.normal_xyz == pytest.approx(r2.plane.normal_xyz, abs=1e-6)
    assert r1.best_grasp_id == r2.best_grasp_id
    assert len(r1.objects) == len(r2.objects)

    # Dark RGB frame must fall back to Turbo depth visualization instead of black canvas
    dark_rgb = RGBFrame(
        bgr=np.zeros((480, 640, 3), dtype=np.uint8),
        timestamp_ns=1_000_000_000,
        frame_index=1,
        intrinsics=DEFAULT_DEPTH_INTRINSICS_640X480,
    )
    dark_bundle = SyncedFrameBundle(depth=bundle.depth, rgb=dark_rgb)
    hud_fallback = planner.render_grasp_hud(dark_bundle, r1)
    assert hud_fallback.shape == (480, 640, 3)
    assert float(hud_fallback.mean()) > 25.0

    # Low-confidence DOA (< 0.25) must not produce a spurious audio target
    low_doa = SoundDOA(
        azimuth_deg=-15.0,
        tdoa_us=-110.0,
        confidence=0.10,
        rms_left_dbfs=-50.0,
        rms_right_dbfs=-52.0,
        peak_dbfs=-42.0,
        dominant_freq_hz=400.0,
    )
    nav_res = MobileNavigationEngine3D().analyze(
        _build_mobile_hallway_scene(include_floor=True, near_obstacle_z_mm=900.0),
        doa=low_doa,
    )
    assert nav_res.audio_target is None
