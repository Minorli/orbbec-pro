"""Torture tests for 3D spatial body/gesture tracking & 3D face anti-spoofing."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from orbbec_pro.perception_3d import (
    BodyGestureTracker3D,
    FaceLivenessEngine3D,
    OneEuroFilter3D,
    analyze_pose_geometry,
    compute_joint_angle_3d,
    map_rgb_pixel_to_depth_3d,
)
from orbbec_pro.types import (
    DEFAULT_DEPTH_INTRINSICS_640X480,
    DEFAULT_RGB_INTRINSICS_640X480,
    DepthFrame,
    DepthPrecision,
    IRFrame,
    Joint3D,
    RGBFrame,
    StereoExtrinsics,
    SyncedFrameBundle,
)

MODEL_CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "models"


def _make_bundle(
    depth_mm: np.ndarray,
    *,
    ir_u16: np.ndarray | None = None,
    with_rgb: bool = True,
    ts_ns: int = 1_000_000_000,
) -> SyncedFrameBundle:
    depth_f32 = depth_mm.astype(np.float32)
    raw_u16 = np.clip(np.rint(depth_f32 * 10.0), 0, 65535).astype(np.uint16)
    depth = DepthFrame(
        raw=raw_u16,
        depth_mm=depth_f32,
        precision=DepthPrecision.UM_100,
        timestamp_ns=ts_ns,
        device_timestamp_us=ts_ns // 1000,
        frame_index=1,
        intrinsics=DEFAULT_DEPTH_INTRINSICS_640X480,
    )
    rgb = (
        RGBFrame(
            bgr=np.full((480, 640, 3), 120, dtype=np.uint8),
            timestamp_ns=ts_ns,
            frame_index=1,
            intrinsics=DEFAULT_RGB_INTRINSICS_640X480,
        )
        if with_rgb
        else None
    )
    ir = (
        IRFrame(
            ir_u16=ir_u16.astype(np.uint16),
            laser_enabled=True,
            timestamp_ns=ts_ns,
            device_timestamp_us=ts_ns // 1000,
            frame_index=1,
        )
        if ir_u16 is not None
        else None
    )
    return SyncedFrameBundle(depth=depth, rgb=rgb, ir=ir, rgb_depth_skew_ms=0.0)


def _synthetic_face_setup(
    surface_fn,
    *,
    z_base_mm: float = 620.0,
    noise_mm: float = 0.3,
    baseline_x_mm: float = -25.0,
    bg_wall_mm: float = 2400.0,
    valid_keep_prob: float = 1.0,
    seed: int = 42,
) -> tuple[SyncedFrameBundle, StereoExtrinsics, tuple[int, int, int, int]]:
    """Render a synthetic face depth map with Astra Pro stereo parallax and RGB bbox."""
    rng = np.random.default_rng(seed)
    d_intr = DEFAULT_DEPTH_INTRINSICS_640X480
    r_intr = DEFAULT_RGB_INTRINSICS_640X480
    ext = StereoExtrinsics.astra_pro_nominal(baseline_x_mm=baseline_x_mm)

    vv, uu = np.mgrid[0:480, 0:640].astype(np.float64)
    x_mm = (uu - d_intr.cx) * z_base_mm / d_intr.fx
    y_mm = (vv - d_intr.cy) * z_base_mm / d_intr.fy

    # Face cranial oval (~170 mm wide x 210 mm tall) over a 2400 mm background wall
    face_mask = (x_mm / 85.0) ** 2 + (y_mm / 105.0) ** 2 <= 1.0
    depth_mm = np.full((480, 640), bg_wall_mm, dtype=np.float64)
    z_face = surface_fn(x_mm, y_mm, z_base_mm)
    if noise_mm > 0.0:
        z_face = z_face + rng.normal(0.0, noise_mm, size=z_face.shape)
    depth_mm[face_mask] = z_face[face_mask]

    if valid_keep_prob < 1.0:
        drop_mask = rng.random(size=depth_mm.shape) > valid_keep_prob
        depth_mm[face_mask & drop_mask] = 0.0

    # Exact RGB bbox projected from the 3D face center (0, 0, z_base_mm) with -25 mm baseline
    p_rgb_c = np.array([baseline_x_mm, 0.0, z_base_mm], dtype=np.float64)
    u_rgb_c = r_intr.fx * (p_rgb_c[0] / p_rgb_c[2]) + r_intr.cx
    v_rgb_c = r_intr.fy * (p_rgb_c[1] / p_rgb_c[2]) + r_intr.cy
    bw = int(round(150.0 * r_intr.fx / z_base_mm))
    bh = int(round(190.0 * r_intr.fy / z_base_mm))
    bbox = (int(round(u_rgb_c - bw / 2.0)), int(round(v_rgb_c - bh / 2.0)), bw, bh)

    return _make_bundle(depth_mm), ext, bbox


# ---------------------------------------------------------------------------
# FaceLivenessEngine3D Torture Tests (Tests 1 - 6 + IR & Range Gates)
# ---------------------------------------------------------------------------


def test_liveness_real_3d_face_passes() -> None:
    """Test 1: Realistic synthetic 3D face (Z=620mm, ellipsoid + 18mm nose + 0.3mm noise + -25mm parallax)."""

    def real_face(x: np.ndarray, y: np.ndarray, z0: float) -> np.ndarray:
        cranial = (x ** 2) / (2.0 * 90.0) + (y ** 2) / (2.0 * 125.0)
        nose = 18.0 * np.exp(-((x ** 2) / (2.0 * 14.0 ** 2) + ((y - 3.0) ** 2) / (2.0 * 18.0 ** 2)))
        return z0 + cranial - nose

    bundle, ext, bbox = _synthetic_face_setup(real_face, z_base_mm=620.0, noise_mm=0.3)
    with FaceLivenessEngine3D(model_dir=MODEL_CACHE_DIR, allow_download=False) as engine:
        verdict = engine.evaluate(bundle, extrinsics=ext, face_bbox_override=bbox)
        annotated = engine.annotate(bundle, verdict)

    assert verdict.face_detected is True
    assert verdict.is_live_3d_face is True, f"Unexpected rejections: {verdict.reject_reasons}"
    assert verdict.reject_reasons == []
    assert verdict.confidence >= 0.75
    assert verdict.valid_depth_coverage >= 0.90
    assert verdict.plane_fit_rms_residual_mm is not None and verdict.plane_fit_rms_residual_mm >= 4.0
    assert verdict.nose_to_cheek_relief_mm is not None and 12.0 <= verdict.nose_to_cheek_relief_mm <= 40.0
    assert verdict.nose_tip_depth_mm is not None and abs(verdict.nose_tip_depth_mm - 602.0) < 6.0
    assert annotated.shape == (480, 640, 3) and annotated.dtype == np.uint8


def test_liveness_rejects_flat_printed_photo() -> None:
    """Test 2: Flat printed photo attack (Z=620mm + 0.4mm noise) -> FLAT_SURFACE_SPOOF."""

    def flat_photo(x: np.ndarray, y: np.ndarray, z0: float) -> np.ndarray:
        return np.full_like(x, z0)

    bundle, ext, bbox = _synthetic_face_setup(flat_photo, z_base_mm=620.0, noise_mm=0.4)
    with FaceLivenessEngine3D(model_dir=MODEL_CACHE_DIR, allow_download=False) as engine:
        verdict = engine.evaluate(bundle, extrinsics=ext, face_bbox_override=bbox)

    assert verdict.face_detected is True
    assert verdict.is_live_3d_face is False
    assert "FLAT_SURFACE_SPOOF" in verdict.reject_reasons
    assert verdict.plane_fit_rms_residual_mm is not None and verdict.plane_fit_rms_residual_mm < 1.5
    assert verdict.confidence < 0.5


def test_liveness_rejects_35_deg_tilted_tablet_spoof() -> None:
    """Test 3: 35-deg tilted iPad/smartphone attack (80+ mm raw Z tilt, <2.0 mm SVD plane residual)."""

    def tilted_ipad(x: np.ndarray, y: np.ndarray, z0: float) -> np.ndarray:
        # tan(35 deg) ~= 0.70 -> spans > 100 mm raw Z across the 150 mm face width
        return z0 + 0.70 * x + 0.25 * y

    bundle, ext, bbox = _synthetic_face_setup(tilted_ipad, z_base_mm=620.0, noise_mm=0.4)
    # Confirm raw depth tilt across the face exceeds 80 mm
    face_vals = bundle.depth.depth_mm[(bundle.depth.depth_mm > 400.0) & (bundle.depth.depth_mm < 900.0)]
    assert float(face_vals.max() - face_vals.min()) > 80.0

    with FaceLivenessEngine3D(model_dir=MODEL_CACHE_DIR, allow_download=False) as engine:
        verdict = engine.evaluate(bundle, extrinsics=ext, face_bbox_override=bbox)

    assert verdict.face_detected is True
    assert verdict.is_live_3d_face is False
    assert "FLAT_SURFACE_SPOOF" in verdict.reject_reasons
    assert verdict.plane_fit_rms_residual_mm is not None
    assert verdict.plane_fit_rms_residual_mm < 2.0


def test_liveness_rejects_bent_paper_cylinder_spoof() -> None:
    """Test 4: Horizontally bent paper cylinder (22mm center bulge, flat vertically) -> CYLINDRICAL_BENT_PHOTO_SPOOF."""

    def bent_cylinder(x: np.ndarray, y: np.ndarray, z0: float) -> np.ndarray:
        # Curves toward camera along X (22 mm bulge across the core face half-width ~56 mm),
        # completely flat vertically along Y — defeats Cue 2 (plane RMS) & Cue 3 (nose relief),
        # so Cue 4 bi-axial convexity MUST catch it!
        return z0 - 22.0 * (1.0 - (x / 56.0) ** 2)

    bundle, ext, bbox = _synthetic_face_setup(bent_cylinder, z_base_mm=620.0, noise_mm=0.3)
    with FaceLivenessEngine3D(model_dir=MODEL_CACHE_DIR, allow_download=False) as engine:
        verdict = engine.evaluate(bundle, extrinsics=ext, face_bbox_override=bbox)

    assert verdict.face_detected is True
    assert verdict.is_live_3d_face is False
    # Passes SVD plane residual (non-planar!) AND nose-to-cheek relief, caught by Cue 4 bi-axial convexity gate
    assert verdict.plane_fit_rms_residual_mm is not None and verdict.plane_fit_rms_residual_mm >= 4.0
    assert verdict.nose_to_cheek_relief_mm is not None and verdict.nose_to_cheek_relief_mm >= 8.0
    assert "CYLINDRICAL_BENT_PHOTO_SPOOF" in verdict.reject_reasons


def test_liveness_rejects_concave_hollow_mask() -> None:
    """Test 5: Concave hollow mask (inverted -18 mm nose relief) -> rejected."""

    def hollow_mask(x: np.ndarray, y: np.ndarray, z0: float) -> np.ndarray:
        inv_cranial = -((x ** 2) / (2.0 * 90.0) + (y ** 2) / (2.0 * 125.0))
        inv_nose = 18.0 * np.exp(-((x ** 2) / (2.0 * 14.0 ** 2) + ((y - 3.0) ** 2) / (2.0 * 18.0 ** 2)))
        return z0 + inv_cranial + inv_nose

    bundle, ext, bbox = _synthetic_face_setup(hollow_mask, z_base_mm=620.0, noise_mm=0.3)
    with FaceLivenessEngine3D(model_dir=MODEL_CACHE_DIR, allow_download=False) as engine:
        verdict = engine.evaluate(bundle, extrinsics=ext, face_bbox_override=bbox)

    assert verdict.face_detected is True
    assert verdict.is_live_3d_face is False
    assert "INSUFFICIENT_NOSE_RELIEF" in verdict.reject_reasons
    assert verdict.nose_to_cheek_relief_mm is not None and verdict.nose_to_cheek_relief_mm < -10.0


def test_liveness_rejects_low_coverage_oled_spoof() -> None:
    """Test 6: Glossy/black OLED screen spoof with only 30% valid depth coverage -> rejected."""

    def real_face(x: np.ndarray, y: np.ndarray, z0: float) -> np.ndarray:
        cranial = (x ** 2) / (2.0 * 90.0) + (y ** 2) / (2.0 * 125.0)
        nose = 18.0 * np.exp(-((x ** 2) / (2.0 * 14.0 ** 2) + ((y - 3.0) ** 2) / (2.0 * 18.0 ** 2)))
        return z0 + cranial - nose

    bundle, ext, bbox = _synthetic_face_setup(
        real_face, z_base_mm=620.0, noise_mm=0.3, valid_keep_prob=0.30
    )
    with FaceLivenessEngine3D(model_dir=MODEL_CACHE_DIR, allow_download=False) as engine:
        verdict = engine.evaluate(bundle, extrinsics=ext, face_bbox_override=bbox)

    assert verdict.face_detected is True
    assert verdict.is_live_3d_face is False
    assert "LOW_DEPTH_COVERAGE" in verdict.reject_reasons
    assert verdict.valid_depth_coverage < 0.45


def test_liveness_ir_cue_pass_dead_black_and_glare() -> None:
    """Cue 5: 850nm IR cue passes realistic NIR skin, rejects dead-black and specular glare."""

    def real_face(x: np.ndarray, y: np.ndarray, z0: float) -> np.ndarray:
        cranial = (x ** 2) / (2.0 * 90.0) + (y ** 2) / (2.0 * 125.0)
        nose = 18.0 * np.exp(-((x ** 2) / (2.0 * 14.0 ** 2) + ((y - 3.0) ** 2) / (2.0 * 18.0 ** 2)))
        return z0 + cranial - nose

    base_bundle, ext, bbox = _synthetic_face_setup(real_face, z_base_mm=620.0, noise_mm=0.3)

    with FaceLivenessEngine3D(model_dir=MODEL_CACHE_DIR, allow_download=False) as engine:
        # Healthy 10-bit Astra Pro NIR skin reflectance (range ~180..480)
        good_ir = np.full((480, 640), 320, dtype=np.uint16)
        v_good = engine.evaluate(
            _make_bundle(base_bundle.depth.depth_mm, ir_u16=good_ir),
            extrinsics=ext,
            face_bbox_override=bbox,
        )
        assert v_good.is_live_3d_face is True
        assert v_good.ir_skin_reflectance_ok is True

        # Dead-black OLED / non-IR-reflective surface (p90 < 15)
        black_ir = np.full((480, 640), 5, dtype=np.uint16)
        v_black = engine.evaluate(
            _make_bundle(base_bundle.depth.depth_mm, ir_u16=black_ir),
            extrinsics=ext,
            face_bbox_override=bbox,
        )
        assert v_black.is_live_3d_face is False
        assert v_black.ir_skin_reflectance_ok is False
        assert "IR_DEAD_BLACK_SPOOF" in v_black.reject_reasons

        # Clipped specular glare (> 60% pixels saturated at 10-bit max 1023)
        glare_ir = np.full((480, 640), 1023, dtype=np.uint16)
        v_glare = engine.evaluate(
            _make_bundle(base_bundle.depth.depth_mm, ir_u16=glare_ir),
            extrinsics=ext,
            face_bbox_override=bbox,
        )
        assert v_glare.is_live_3d_face is False
        assert v_glare.ir_skin_reflectance_ok is False
        assert "IR_SPECULAR_GLARE_SPOOF" in v_glare.reject_reasons


# ---------------------------------------------------------------------------
# OneEuroFilter3D, Stereo Parallax Lifting, BodyGestureTracker3D & MediaPipe
# ---------------------------------------------------------------------------


def test_one_euro_filter_3d_attenuates_jitter_and_tracks_fast_motion() -> None:
    """Test 7a: OneEuroFilter3D significantly attenuates stationary jitter while preserving fast motion."""
    rng = np.random.default_rng(7)
    flt = OneEuroFilter3D(min_cutoff=1.2, beta=0.015, d_cutoff=1.0)

    # Stationary point with +-5 mm Gaussian noise at 30 Hz
    true_pt = np.array([120.0, -40.0, 950.0])
    raw_samples = []
    filt_samples = []
    for i in range(90):
        t = i / 30.0
        noisy = true_pt + rng.normal(0.0, 5.0, size=3)
        raw_samples.append(noisy)
        filt_samples.append(np.array(flt.filter(noisy, t)))

    raw_std = float(np.std(np.array(raw_samples)[15:] - true_pt))
    filt_std = float(np.std(np.array(filt_samples)[15:] - true_pt))
    assert filt_std < 0.55 * raw_std, f"Expected strong jitter attenuation: filt={filt_std:.2f}, raw={raw_std:.2f}"

    # Fast step/ramp motion (1000 mm/s in X) should track with low lag
    flt.reset()
    t0 = 10.0
    for i in range(30):
        t = t0 + i / 30.0
        target = np.array([1000.0 * (i / 30.0), 0.0, 800.0])
        out = np.array(flt.filter(target, t))
    lag_mm = abs(out[0] - target[0])
    assert lag_mm < 25.0, f"Fast motion lag too high: {lag_mm:.2f} mm"


def test_two_step_stereo_parallax_lifting_accuracy() -> None:
    """Test 7b: 2-step stereo inverse lookup recovers narrow wrist 3D position within <3 mm at -25 mm baseline."""
    d_intr = DEFAULT_DEPTH_INTRINSICS_640X480
    r_intr = DEFAULT_RGB_INTRINSICS_640X480
    ext = StereoExtrinsics.astra_pro_nominal(baseline_x_mm=-25.0)

    # Narrow 36px-diameter wrist cylinder at true 3D depth-frame position P_depth = (40, -30, 600) mm
    # over a distant 2200 mm background wall.
    p_true = np.array([40.0, -30.0, 600.0], dtype=np.float64)
    u_d_true = d_intr.fx * (p_true[0] / p_true[2]) + d_intr.cx
    v_d_true = d_intr.fy * (p_true[1] / p_true[2]) + d_intr.cy

    p_rgb_true = ext.rotation @ p_true + ext.translation_mm
    u_rgb = r_intr.fx * (p_rgb_true[0] / p_rgb_true[2]) + r_intr.cx
    v_rgb = r_intr.fy * (p_rgb_true[1] / p_rgb_true[2]) + r_intr.cy

    # Verify parallax shift is ~23 pixels (naive lookup would completely miss an 18px-radius wrist!)
    assert abs(u_d_true - u_rgb) > 20.0

    vv, uu = np.mgrid[0:480, 0:640].astype(np.float64)
    depth_mm = np.full((480, 640), 2200.0, dtype=np.float32)
    wrist_mask = ((uu - u_d_true) ** 2 + (vv - v_d_true) ** 2) <= 18.0 ** 2
    depth_mm[wrist_mask] = 600.0
    bundle = _make_bundle(depth_mm)

    u_d_est, v_d_est, x_mm, y_mm, z_mm, ok = map_rgb_pixel_to_depth_3d(
        u_rgb, v_rgb, bundle.depth, rgb_intrinsics=r_intr, extrinsics=ext
    )
    assert ok is True
    err_mm = float(np.linalg.norm(np.array([x_mm, y_mm, z_mm]) - p_true))
    assert err_mm < 3.0, f"3D lifting error {err_mm:.2f} mm >= 3.0 mm (u_d={u_d_est:.1f} vs {u_d_true:.1f})"
    assert abs(v_d_est - v_d_true) < 1.5


def test_body_pose_3d_angles_and_spatial_gestures() -> None:
    """Test 7c: Exact 90.0 deg 3D elbow angle + all spatial 3D gestures."""

    def _jt(name: str, x: float, y: float, z: float, u: float = 320.0, v: float = 240.0) -> Joint3D:
        return Joint3D(
            name=name,
            u_px=u,
            v_px=v,
            x_mm=x,
            y_mm=y,
            z_mm=z,
            visibility=0.95,
            depth_valid=True,
        )

    # Exact 90.0 deg left elbow: shoulder=(200, -100, 1000), elbow=(200, 100, 1000), wrist=(200, 100, 700)
    # Notice wrist pushes 300 mm toward camera -> also triggers VIRTUAL_TOUCH_LEFT!
    l_sh = _jt("left_shoulder", 200.0, -100.0, 1000.0, 420.0, 190.0)
    l_el = _jt("left_elbow", 200.0, 100.0, 1000.0, 420.0, 290.0)
    l_wr = _jt("left_wrist", 200.0, 100.0, 700.0, 420.0, 290.0)
    assert math.isclose(compute_joint_angle_3d(l_sh, l_el, l_wr), 90.0, abs_tol=1e-6)

    # Both hands raised (smaller y_mm = physically higher in pinhole Y-down frame)
    # and torso close (< 700 mm) for CLOSE_PROXIMITY_ALERT
    joints = {
        "nose": _jt("nose", 0.0, -220.0, 620.0, 320.0, 120.0),
        "left_shoulder": _jt("left_shoulder", 180.0, -100.0, 650.0, 410.0, 190.0),
        "right_shoulder": _jt("right_shoulder", -180.0, -100.0, 650.0, 230.0, 190.0),
        "left_elbow": _jt("left_elbow", 220.0, -100.0, 650.0, 440.0, 190.0),
        "right_elbow": _jt("right_elbow", -220.0, -100.0, 650.0, 200.0, 190.0),
        "left_wrist": _jt("left_wrist", 220.0, -260.0, 380.0, 440.0, 100.0),   # raised + 270 mm forward!
        "right_wrist": _jt("right_wrist", -220.0, -260.0, 390.0, 200.0, 100.0), # raised + 260 mm forward!
        "left_hip": _jt("left_hip", 140.0, 200.0, 650.0, 390.0, 340.0),
        "right_hip": _jt("right_hip", -140.0, 200.0, 650.0, 250.0, 340.0),
    }
    pose = analyze_pose_geometry(joints, timestamp_ns=123_456_789)
    assert pose.torso_distance_mm == pytest.approx(650.0)
    # hip-shoulder=(-40,300,0), elbow-shoulder=(40,0,0) -> obtuse angle 97.595 deg
    assert pose.joint_angles_deg["left_shoulder_deg"] == pytest.approx(97.595, abs=0.1)
    assert "HAND_RAISED_LEFT" in pose.active_gestures
    assert "HAND_RAISED_RIGHT" in pose.active_gestures
    assert "BOTH_HANDS_UP" in pose.active_gestures
    assert "VIRTUAL_TOUCH_LEFT" in pose.active_gestures
    assert "VIRTUAL_TOUCH_RIGHT" in pose.active_gestures
    assert "CLOSE_PROXIMITY_ALERT" in pose.active_gestures


def test_real_mediapipe_tasks_models_initialize_and_process() -> None:
    """Test 7d: Real MediaPipe Tasks PoseLandmarker & FaceLandmarker initialize from cached .task models."""
    assert (MODEL_CACHE_DIR / "pose_landmarker_lite.task").is_file()
    assert (MODEL_CACHE_DIR / "face_landmarker.task").is_file()

    bundle = _make_bundle(np.full((480, 640), 1000.0, dtype=np.float32))

    with BodyGestureTracker3D(model_dir=MODEL_CACHE_DIR, allow_download=False) as tracker:
        assert tracker.backend_name == "mediapipe_tasks"
        assert tracker.model_path == MODEL_CACHE_DIR / "pose_landmarker_lite.task"
        pose = tracker.process(bundle)
        vis_rgb = tracker.annotate(bundle, pose)
        assert vis_rgb.shape == (480, 640, 3) and vis_rgb.dtype == np.uint8

        # Depth-only fallback annotation path
        depth_only = _make_bundle(bundle.depth.depth_mm, with_rgb=False)
        vis_depth = tracker.annotate(depth_only, pose)
        assert vis_depth.shape == (480, 640, 3) and vis_depth.dtype == np.uint8

    with FaceLivenessEngine3D(model_dir=MODEL_CACHE_DIR, allow_download=False) as liveness:
        assert liveness.backend_name == "mediapipe_tasks"
        assert liveness.model_path == MODEL_CACHE_DIR / "face_landmarker.task"
        verdict = liveness.evaluate(bundle)
        assert verdict.face_detected is False
        assert verdict.is_live_3d_face is False
        vis = liveness.annotate(bundle, verdict)
        assert vis.shape == (480, 640, 3) and vis.dtype == np.uint8


def test_liveness_pose_invariant_tilted_real_face_and_range_and_offline(tmp_path: Path) -> None:
    """Pose-invariant real face (tilted ~15 deg), out-of-range rejection, and offline fallback."""

    def tilted_real_face(x: np.ndarray, y: np.ndarray, z0: float) -> np.ndarray:
        cranial = (x ** 2) / (2.0 * 90.0) + (y ** 2) / (2.0 * 125.0)
        nose = 18.0 * np.exp(-((x ** 2) / (2.0 * 14.0 ** 2) + ((y - 3.0) ** 2) / (2.0 * 18.0 ** 2)))
        tilt = 0.25 * x - 0.15 * y
        return z0 + tilt + cranial - nose

    # Offline fallback (empty model_dir, allow_download=False) must still work cleanly
    with (
        FaceLivenessEngine3D(model_dir=tmp_path, allow_download=False) as offline_face,
        BodyGestureTracker3D(model_dir=tmp_path, allow_download=False) as offline_body,
    ):
        assert offline_face.backend_name == "opencv_haar"
        assert offline_body.backend_name == "depth_fallback"

        bundle, ext, bbox = _synthetic_face_setup(tilted_real_face, z_base_mm=650.0, noise_mm=0.3)
        verdict = offline_face.evaluate(bundle, extrinsics=ext, face_bbox_override=bbox)
        assert verdict.is_live_3d_face is True, f"Tilted real face rejected: {verdict.reject_reasons}"

        # Out-of-range distant cutout (2500 mm > 2200 mm max)
        far_bundle, far_ext, far_bbox = _synthetic_face_setup(
            tilted_real_face, z_base_mm=2500.0, noise_mm=0.3, bg_wall_mm=3500.0
        )
        far_verdict = offline_face.evaluate(far_bundle, extrinsics=far_ext, face_bbox_override=far_bbox)
        assert far_verdict.is_live_3d_face is False
        assert "OUT_OF_RANGE" in far_verdict.reject_reasons

        # Depth-only fallback pose processing executes cleanly without raising
        pose = offline_body.process(_make_bundle(bundle.depth.depth_mm, with_rgb=False))
        assert pose.timestamp_ns == bundle.depth.timestamp_ns


def test_liveness_cross_res_sxga_1280x1024_ir_alignment() -> None:
    """AUD-01/AUD-10 regression: 1280x1024 SXGA IR with dead-black top-left 640x480 quadrant passes."""

    def real_face(x: np.ndarray, y: np.ndarray, z0: float) -> np.ndarray:
        cranial = (x ** 2) / (2.0 * 90.0) + (y ** 2) / (2.0 * 125.0)
        nose = 18.0 * np.exp(-((x ** 2) / (2.0 * 14.0 ** 2) + ((y - 3.0) ** 2) / (2.0 * 18.0 ** 2)))
        return z0 + cranial - nose

    base_bundle, ext, bbox = _synthetic_face_setup(real_face, z_base_mm=620.0, noise_mm=0.3)

    # Place realistic 850nm skin reflectance in the center of 1280x1024 SXGA IR
    # while leaving the entire top-left 640x480 quadrant dead-black (0)!
    # Unaligned 640x480 indexing would read 100% zeros and falsely flag IR_DEAD_BLACK_SPOOF.
    ir_sxga = np.zeros((1024, 1280), dtype=np.uint16)
    ir_sxga[300:724, 440:840] = 320
    ir_sxga[:480, :640] = 0

    bundle = _make_bundle(base_bundle.depth.depth_mm, ir_u16=ir_sxga)
    with FaceLivenessEngine3D(model_dir=MODEL_CACHE_DIR, allow_download=False) as engine:
        verdict = engine.evaluate(bundle, extrinsics=ext, face_bbox_override=bbox)

    assert verdict.face_detected is True
    assert verdict.ir_skin_reflectance_ok is True, f"IR cue failed: {verdict.reject_reasons}"
    assert verdict.is_live_3d_face is True, f"Unexpected rejections: {verdict.reject_reasons}"

    # Also verify bbox_fallback scaling when depth is empty and RGB is 1280x720
    rgb_720 = RGBFrame(
        bgr=np.full((720, 1280, 3), 120, dtype=np.uint8),
        timestamp_ns=1_000_000_000,
        frame_index=1,
        intrinsics=DEFAULT_RGB_INTRINSICS_640X480.scaled_square_pixels(1280, 720),
    )
    empty_depth = DepthFrame(
        raw=np.zeros((480, 640), dtype=np.uint16),
        depth_mm=np.zeros((480, 640), dtype=np.float32),
        precision=DepthPrecision.UM_100,
        timestamp_ns=1_000_000_000,
        device_timestamp_us=1_000_000,
        frame_index=1,
        intrinsics=DEFAULT_DEPTH_INTRINSICS_640X480,
    )
    ir_sxga_center = np.zeros((1024, 1280), dtype=np.uint16)
    ir_sxga_center[360:700, 480:800] = 340
    ir_sxga_center[:480, :640] = 0
    fb_bundle = SyncedFrameBundle(
        depth=empty_depth,
        rgb=rgb_720,
        ir=IRFrame(
            ir_u16=ir_sxga_center,
            laser_enabled=True,
            timestamp_ns=1_000_000_000,
            device_timestamp_us=1_000_000,
            frame_index=1,
        ),
    )
    with FaceLivenessEngine3D(model_dir=MODEL_CACHE_DIR, allow_download=False) as engine:
        fb_verdict = engine.evaluate(
            fb_bundle,
            extrinsics=ext,
            face_bbox_override=(480, 220, 320, 320),
        )
    assert fb_verdict.ir_skin_reflectance_ok is True
    assert "IR_DEAD_BLACK_SPOOF" not in fb_verdict.reject_reasons
