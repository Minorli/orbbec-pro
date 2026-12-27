"""Rigorous physics & spatial-sensing torture tests for advanced_optics.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from orbbec_pro.advanced_optics import (
    CLASS_CARBON_IR_ABSORPTIVE_DARK,
    CLASS_HIGH_NIR_BIO_OR_FOLIAGE,
    CLASS_NIR_TRANSPARENT_DARK_DYE,
    CLASS_SPECULAR_OR_GLASS_HAZARD,
    CLASS_STANDARD_DIFFUSE_MATTE,
    CLASS_UNCLASSIFIED,
    CrossSpectralMaterialScanner,
    MultiFrameMeshReconstructor3D,
    OpticalMicroMotionVibrometer,
)
from orbbec_pro.types import (
    DEFAULT_DEPTH_INTRINSICS_640X480,
    DEFAULT_RGB_INTRINSICS_640X480,
    DepthFrame,
    DepthPrecision,
    IRFrame,
    RGBFrame,
    StereoExtrinsics,
    SyncedFrameBundle,
)


def _make_depth_frame(
    depth_mm: np.ndarray,
    frame_index: int = 0,
    timestamp_ns: int = 0,
    precision: DepthPrecision = DepthPrecision.UM_100,
) -> DepthFrame:
    depth_f32 = np.asarray(depth_mm, dtype=np.float32)
    scale = 10.0 if precision == DepthPrecision.UM_100 else 1.0
    raw = np.clip(np.rint(depth_f32 * scale), 0, 65535).astype(np.uint16)
    quantized_mm = (raw.astype(np.float32) / np.float32(scale))
    h, w = depth_f32.shape
    intr = DEFAULT_DEPTH_INTRINSICS_640X480.scaled(w, h)
    return DepthFrame(
        raw=raw,
        depth_mm=quantized_mm,
        precision=precision,
        timestamp_ns=timestamp_ns,
        device_timestamp_us=timestamp_ns // 1000,
        frame_index=frame_index,
        intrinsics=intr,
    )


def _raytrace_hemisphere_over_wall(
    width: int = 640,
    height: int = 480,
    sphere_center_z_mm: float = 800.0,
    radius_mm: float = 180.0,
    wall_z_mm: float = 1600.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact pinhole ray-traced convex hemisphere (rim at Z=800mm) over flat Z=1600mm wall."""
    intr = DEFAULT_DEPTH_INTRINSICS_640X480.scaled(width, height)
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dx = (u - intr.cx) / intr.fx
    dy = (v - intr.cy) / intr.fy

    a = dx * dx + dy * dy + 1.0
    b = -2.0 * sphere_center_z_mm
    c = sphere_center_z_mm * sphere_center_z_mm - radius_mm * radius_mm
    disc = b * b - 4.0 * a * c
    hit = disc >= 0.0

    z_gt = np.full((height, width), wall_z_mm, dtype=np.float32)
    t_hit = (-b - np.sqrt(np.maximum(disc, 0.0))) / (2.0 * a)
    z_gt[hit] = t_hit[hit].astype(np.float32)

    # Exact outward unit normals (toward camera -Z)
    normals_gt = np.zeros((height, width, 3), dtype=np.float32)
    normals_gt[:, :, 2] = -1.0
    x_hit = (dx[hit] * t_hit[hit]).astype(np.float64)
    y_hit = (dy[hit] * t_hit[hit]).astype(np.float64)
    z_rel = (t_hit[hit] - sphere_center_z_mm).astype(np.float64)
    n_len = np.sqrt(x_hit * x_hit + y_hit * y_hit + z_rel * z_rel)
    normals_gt[hit, 0] = (x_hit / n_len).astype(np.float32)
    normals_gt[hit, 1] = (y_hit / n_len).astype(np.float32)
    normals_gt[hit, 2] = (z_rel / n_len).astype(np.float32)

    return z_gt, hit, normals_gt


def test_multiframe_mesh_reconstructor_hemisphere_fusion_and_step_culling(tmp_path: Path) -> None:
    """Torture test 1: 16 noisy 100um frames + 2% 90mm spikes -> sub-mm fusion, radial normals, clean OBJ."""
    rng = np.random.default_rng(2026)
    h, w = 480, 640
    z_gt, sphere_mask, normals_gt = _raytrace_hemisphere_over_wall(
        width=w, height=h, sphere_center_z_mm=800.0, radius_mm=180.0, wall_z_mm=1600.0
    )

    noise_sigma_mm = 2.4
    recon = MultiFrameMeshReconstructor3D(
        outlier_jump_mm=30.0,
        min_valid_count=3,
        max_edge_step_mm=35.0,
    )

    rgb_bgr = np.zeros((h, w, 3), dtype=np.uint8)
    rgb_bgr[:, :] = (160, 140, 120)
    rgb_bgr[sphere_mask] = (60, 180, 220)
    identity_ext = StereoExtrinsics(
        rotation=np.eye(3, dtype=np.float64),
        translation_mm=np.zeros(3, dtype=np.float64),
    )

    single_frame_rmses: list[float] = []
    for i in range(16):
        noisy = z_gt + rng.normal(0.0, noise_sigma_mm, size=(h, w)).astype(np.float32)
        # Inject 2% random ±90 mm spike flyers
        spike_mask = rng.random((h, w)) < 0.02
        spike_signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(h, w))
        noisy[spike_mask] += spike_signs[spike_mask] * 90.0

        single_frame_rmses.append(float(np.sqrt(np.mean((noisy - z_gt) ** 2))))
        df = _make_depth_frame(noisy, frame_index=i, timestamp_ns=i * 33_333_333)
        rgb = RGBFrame(
            bgr=rgb_bgr,
            timestamp_ns=i * 33_333_333,
            frame_index=i,
            intrinsics=DEFAULT_RGB_INTRINSICS_640X480,
        )
        recon.push_frame(df, rgb=rgb, extrinsics=identity_ext)

    res = recon.finalize(mesh_stride=2)

    assert res.frames_integrated == 16
    assert res.valid_ratio > 0.995
    assert res.fused_depth_mm.dtype == np.float32
    assert res.sigma_map_mm.dtype == np.float32
    assert res.normal_map_xyz.shape == (h, w, 3)
    assert res.normal_map_bgr.shape == (h, w, 3)
    assert res.normal_map_bgr.dtype == np.uint8

    # 1. Verify per-pixel temporal uncertainty accuracy (~2.4 mm true Gaussian sigma, spikes rejected!)
    assert 2.10 <= res.median_sigma_mm <= 2.65, f"Unexpected median_sigma_mm={res.median_sigma_mm:.3f}"

    # 2. Verify fused surface error drops by > 3x (< 0.8 mm) relative to single-frame noise
    valid = res.fused_depth_mm > 0.0
    fused_rmse = float(np.sqrt(np.mean((res.fused_depth_mm[valid] - z_gt[valid]) ** 2)))
    assert fused_rmse < 0.80, f"Fused RMSE too high: {fused_rmse:.3f} mm"
    assert noise_sigma_mm / fused_rmse > 3.0, (
        f"Expected >3x error reduction over {noise_sigma_mm}mm noise, got {noise_sigma_mm / fused_rmse:.2f}x"
    )

    # 3. Verify hemisphere normal map points radially outward & nz < -0.95 at apex
    cy, cx = h // 2, w // 2
    apex_nz = float(np.mean(res.normal_map_xyz[cy - 3 : cy + 4, cx - 3 : cx + 4, 2]))
    assert apex_nz < -0.95, f"Apex nz should point toward camera (<-0.95), got {apex_nz:.4f}"

    # Interior of hemisphere (eroded slightly from silhouette rim) aligns closely with analytic radial normals
    interior_sphere = sphere_mask.copy()
    interior_sphere &= (z_gt < 775.0)
    cos_sim = np.sum(res.normal_map_xyz[interior_sphere] * normals_gt[interior_sphere], axis=1)
    assert float(np.median(cos_sim)) > 0.985, f"Radial normal alignment too low: {np.median(cos_sim):.4f}"
    # Check normal_map_bgr encoding at apex: nz=-1 => B~255, G~128, R~128
    apex_bgr = res.normal_map_bgr[cy, cx]
    assert apex_bgr[0] >= 248 and 115 <= apex_bgr[1] <= 140 and 115 <= apex_bgr[2] <= 140

    # 4. Export .OBJ and verify ZERO rubber-sheet triangles spanning the 800 -> 1600 mm jump!
    obj_path = tmp_path / "meshes" / "hemisphere.obj"
    saved_path, n_verts, n_tris = recon.export_obj(obj_path, mesh_stride=2)
    assert saved_path == obj_path
    assert obj_path.exists()
    assert n_verts == res.vertex_count and n_verts > 50_000
    assert n_tris == res.triangle_count and n_tris > 100_000

    # Parse OBJ vertices, normals, and faces to audit every triangle edge in Z
    vert_z: list[float] = []
    vn_count = 0
    face_count = 0
    max_tri_dz = 0.0
    spanning_jump_tris = 0

    with obj_path.open("r", encoding="ascii") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                assert len(parts) == 7, f"Expected 'v X Y Z R G B', got {line!r}"
                vert_z.append(float(parts[3]))
                r, g, b = float(parts[4]), float(parts[5]), float(parts[6])
                assert 0.0 <= r <= 1.0 and 0.0 <= g <= 1.0 and 0.0 <= b <= 1.0
            elif line.startswith("vn "):
                vn_count += 1
            elif line.startswith("f "):
                parts = line.split()[1:]
                assert len(parts) == 3
                idxs = [int(p.split("//")[0]) - 1 for p in parts]
                zs = [vert_z[k] for k in idxs]
                dz = max(zs) - min(zs)
                if dz > max_tri_dz:
                    max_tri_dz = dz
                if min(zs) < 1000.0 and max(zs) > 1300.0:
                    spanning_jump_tris += 1
                face_count += 1

    assert len(vert_z) == n_verts
    assert vn_count == n_verts
    assert face_count == n_tris
    assert spanning_jump_tris == 0, f"Found {spanning_jump_tris} rubber-sheet triangles across 800->1600mm jump!"
    assert max_tri_dz <= 35.01, f"Triangle Z-span exceeded max_edge_step_mm=35mm: {max_tri_dz:.2f} mm"

    # Verify reset() clears state cleanly
    recon.reset()
    with pytest.raises(RuntimeError):
        recon.finalize()


def _generate_vibrometer_sequence(
    rng: np.random.Generator,
    n_frames: int,
    fps: float,
    base_z_mm: float,
    noise_sigma_mm: float,
    amp_mm: float,
    freq_hz: float,
    roi_xywh: tuple[int, int, int, int] = (290, 210, 60, 60),
    jitter_ms: float = 0.0,
) -> list[DepthFrame]:
    """Generate synthetic 100um depth frames with sub-mm sinusoidal motion inside chest ROI."""
    h, w = 480, 640
    rx, ry, rw, rh = roi_xywh
    frames: list[DepthFrame] = []
    dt_ns = int(round(1e9 / fps))

    for i in range(n_frames):
        jitter_ns = int(rng.uniform(-jitter_ms, jitter_ms) * 1e6) if (jitter_ms > 0 and i > 0) else 0
        t_ns = i * dt_ns + jitter_ns
        t_sec = t_ns * 1e-9

        # Static background wall at 1800 mm, foreground torso at base_z_mm
        depth = np.full((h, w), 1800.0, dtype=np.float32)
        depth[ry - 20 : ry + rh + 20, rx - 20 : rx + rw + 20] = base_z_mm

        # Moving closer to camera reduces Z: Z(t) = base_z - amp * sin(2*pi*f*t)
        if amp_mm > 0.0 and freq_hz > 0.0:
            dz_closer = amp_mm * np.sin(2.0 * np.pi * freq_hz * t_sec)
            depth[ry - 10 : ry + rh + 10, rx - 10 : rx + rw + 10] -= np.float32(dz_closer)

        depth += rng.normal(0.0, noise_sigma_mm, size=(h, w)).astype(np.float32)
        frames.append(_make_depth_frame(depth, frame_index=i, timestamp_ns=t_ns))

    return frames


def test_optical_vibrometer_respiration_mechanical_and_static() -> None:
    """Torture test 2: recover 0.30Hz respiration & 4.0Hz vibration buried in 1.8mm pixel noise."""
    vib = OpticalMicroMotionVibrometer()
    roi = (290, 210, 60, 60)

    # --- Case A: 0.30 Hz (18.0 BPM) respiration, 0.60 mm amp (1.20 mm p2p), 1.8 mm per-pixel noise ---
    rng_resp = np.random.default_rng(101)
    resp_frames = _generate_vibrometer_sequence(
        rng=rng_resp,
        n_frames=90,
        fps=30.0,
        base_z_mm=950.0,
        noise_sigma_mm=1.8,
        amp_mm=0.60,
        freq_hz=0.30,
        roi_xywh=roi,
        jitter_ms=1.5,
    )
    res_resp = vib.analyze_sequence(resp_frames, roi_xywh=roi)

    assert res_resp.frame_count == 90
    assert abs(res_resp.effective_fps - 30.0) < 0.5
    assert abs(res_resp.mean_distance_mm - 950.0) < 2.0
    assert abs(res_resp.rate_bpm - 18.0) <= 1.5, f"Expected 18.0 ± 1.5 BPM, got {res_resp.rate_bpm:.2f} BPM"
    assert abs(res_resp.peak_to_peak_mm - 1.20) <= 0.25, (
        f"Expected 1.20 ± 0.25 mm p2p, got {res_resp.peak_to_peak_mm:.3f} mm"
    )
    assert res_resp.spectral_snr_db > 10.0, f"Expected SNR > 10 dB, got {res_resp.spectral_snr_db:.2f} dB"
    assert res_resp.motion_regime == "RESPIRATION_BAND"

    # Also check auto_select_roi locks onto the 950mm foreground chest patch
    auto_roi = vib.auto_select_roi(resp_frames[0].depth_mm, roi_size=60)
    ax, ay, aw, ah = auto_roi
    auto_patch_med = float(np.median(resp_frames[0].depth_mm[ay : ay + ah, ax : ax + aw]))
    assert abs(auto_patch_med - 950.0) < 20.0, f"auto_select_roi missed foreground chest: {auto_patch_med:.1f}mm"

    # Render HUD and check valid BGR image dimensions
    hud = vib.render_vibrometer_hud(res_resp, ref_depth=resp_frames[0], width=800, height=460)
    assert hud.shape == (460, 800, 3)
    assert hud.dtype == np.uint8

    # --- Case B: 4.0 Hz mechanical vibration, 0.20 mm amp (0.40 mm p2p) ---
    rng_mech = np.random.default_rng(202)
    mech_frames = _generate_vibrometer_sequence(
        rng=rng_mech,
        n_frames=90,
        fps=30.0,
        base_z_mm=950.0,
        noise_sigma_mm=1.8,
        amp_mm=0.20,
        freq_hz=4.0,
        roi_xywh=roi,
    )
    res_mech = vib.analyze_sequence(mech_frames, roi_xywh=roi)
    assert abs(res_mech.dominant_freq_hz - 4.0) <= 0.20, f"Expected ~4.0 Hz, got {res_mech.dominant_freq_hz:.3f} Hz"
    assert abs(res_mech.peak_to_peak_mm - 0.40) <= 0.12, f"Expected ~0.40 mm p2p, got {res_mech.peak_to_peak_mm:.3f} mm"
    assert res_mech.spectral_snr_db > 10.0
    assert res_mech.motion_regime == "MECHANICAL_VIBRATION"

    # --- Case C: Pure static noise floor (zero motion, 1.8 mm per-pixel noise) ---
    rng_static = np.random.default_rng(303)
    static_frames = _generate_vibrometer_sequence(
        rng=rng_static,
        n_frames=90,
        fps=30.0,
        base_z_mm=950.0,
        noise_sigma_mm=1.8,
        amp_mm=0.0,
        freq_hz=0.0,
        roi_xywh=roi,
    )
    res_static = vib.analyze_sequence(static_frames, roi_xywh=roi)
    assert res_static.peak_to_peak_mm < 0.15, f"Static noise floor too high: {res_static.peak_to_peak_mm:.3f} mm"
    assert res_static.motion_regime == "STATIC_NOISE_FLOOR"


def test_cross_spectral_material_scanner_glass_and_dark_materials() -> None:
    """Torture test 3: 1280x1024 IR + 640x480 Depth + 640x480 RGB multi-zone material & glass scan."""
    rng = np.random.default_rng(404)
    dh, dw = 480, 640
    ih, iw = 1024, 1280

    # Base scene: standard diffuse matte wall at Z=1500 mm, neutral gray RGB=(140,140,140), moderate 850nm IR
    depth_mm = np.full((dh, dw), 1500.0, dtype=np.float32)
    rgb_bgr = np.full((dh, dw, 3), 140, dtype=np.uint8)
    ir_u16 = np.full((ih, iw), 520, dtype=np.uint16)

    def _to_ir_slice(y1: int, y2: int, x1: int, x2: int) -> tuple[slice, slice]:
        sy = ih / dh
        sx = iw / dw
        return slice(int(round(y1 * sy)), int(round(y2 * sy))), slice(int(round(x1 * sx)), int(round(x2 * sx)))

    # Zone 1: Transparent glass pane at x=[60..200], y=[80..240] (140x160 px):
    # depth == 0 (850nm speckles pass right through), visible textured scene behind in RGB!
    gx1, gy1, gx2, gy2 = 60, 80, 200, 240
    depth_mm[gy1:gy2, gx1:gx2] = 0.0
    # Rich checkerboard/textured visible scene seen through the glass pane
    yy, xx = np.mgrid[gy1:gy2, gx1:gx2]
    checker = (((xx // 12) + (yy // 12)) % 2 == 0)
    rgb_bgr[gy1:gy2, gx1:gx2] = np.where(checker[:, :, None], (190, 170, 110), (75, 95, 165)).astype(np.uint8)
    ir_sy, ir_sx = _to_ir_slice(gy1, gy2, gx1, gx2)
    ir_u16[ir_sy, ir_sx] = 120

    # Zone 1b: Thin 6-pixel stereo occlusion shadow next to a depth step -> MUST NOT trigger glass hazard!
    depth_mm[100:300, 580:586] = 0.0
    rgb_bgr[100:300, 580:586] = (180, 180, 180)

    # Zone 2: Black dyed cotton cloth at x=[240..360], y=[80..220]:
    # Visually very dark in RGB (luma ~22), strongly reflective in 850nm IR (~950/1023 -> ir_norm ~0.95)
    fx1, fy1, fx2, fy2 = 240, 80, 360, 220
    rgb_bgr[fy1:fy2, fx1:fx2] = (24, 22, 20)
    ir_sy, ir_sx = _to_ir_slice(fy1, fy2, fx1, fx2)
    ir_u16[ir_sy, ir_sx] = 950

    # Zone 3: Carbon-black anodized metal at x=[400..520], y=[80..220]:
    # Visually dark in RGB (luma ~22) AND strongly absorptive in 850nm IR (~55 -> ir_norm ~0.06)
    cx1, cy1, cx2, cy2 = 400, 80, 520, 220
    rgb_bgr[cy1:cy2, cx1:cx2] = (22, 22, 22)
    ir_sy, ir_sx = _to_ir_slice(cy1, cy2, cx1, cx2)
    ir_u16[ir_sy, ir_sx] = 55

    # Zone 4: Foliage / biological leaf patch at x=[240..360], y=[280..400]:
    # Moderate green/warm RGB (B=65, G=115, R=80 -> luma~98, bg_norm~0.35), strong 850nm NIR (~860 -> ir_norm~0.90)
    bx1, by1, bx2, by2 = 240, 280, 360, 400
    rgb_bgr[by1:by2, bx1:bx2] = (65, 115, 80)
    ir_sy, ir_sx = _to_ir_slice(by1, by2, bx1, bx2)
    ir_u16[ir_sy, ir_sx] = 860

    # Add realistic slight sensor noise to IR
    ir_noisy = np.clip(ir_u16.astype(np.int32) + rng.integers(-6, 7, size=(ih, iw)), 0, 1023).astype(np.uint16)

    bundle = SyncedFrameBundle(
        depth=_make_depth_frame(depth_mm, frame_index=0, timestamp_ns=1_000_000),
        rgb=RGBFrame(
            bgr=rgb_bgr,
            timestamp_ns=1_000_000,
            frame_index=0,
            intrinsics=DEFAULT_RGB_INTRINSICS_640X480,
        ),
        ir=IRFrame(
            ir_u16=ir_noisy,
            laser_enabled=True,
            timestamp_ns=1_000_000,
            device_timestamp_us=1000,
            frame_index=0,
        ),
    )

    # Use identity extrinsics to match exact synthetic zone coordinates cleanly
    identity_ext = StereoExtrinsics(
        rotation=np.eye(3, dtype=np.float64),
        translation_mm=np.zeros(3, dtype=np.float64),
    )
    scanner = CrossSpectralMaterialScanner()
    res = scanner.analyze(bundle, extrinsics=identity_ext)

    assert res.class_map.shape == (dh, dw)
    assert res.class_map.dtype == np.uint8
    assert abs(sum(res.class_ratios.values()) - 1.0) < 1e-6
    assert res.nir_rgb_ratio_mean > 0.0

    # 1. Verify glass hazard detected & accurately localized, while 6px stereo shadow is ignored!
    assert res.glass_hazard_detected is True
    assert len(res.glass_hazard_bboxes) == 1, f"Expected exactly 1 glass bbox, got {res.glass_hazard_bboxes}"
    bx, by, bw, bh = res.glass_hazard_bboxes[0]
    assert abs(bx - gx1) <= 3 and abs(by - gy1) <= 3
    assert abs(bw - (gx2 - gx1)) <= 6 and abs(bh - (gy2 - gy1)) <= 6

    glass_zone = res.class_map[gy1 + 6 : gy2 - 6, gx1 + 6 : gx2 - 6]
    assert float(np.mean(glass_zone == CLASS_SPECULAR_OR_GLASS_HAZARD)) > 0.98

    # Thin 6px occlusion strip must remain UNCLASSIFIED (not misclassified as glass hazard!)
    shadow_strip = res.class_map[105:295, 580:586]
    assert float(np.mean(shadow_strip == CLASS_UNCLASSIFIED)) == 1.0

    # 2. Verify black dyed cotton cloth vs carbon-black metal cleanly separated!
    fabric_zone = res.class_map[fy1 + 4 : fy2 - 4, fx1 + 4 : fx2 - 4]
    carbon_zone = res.class_map[cy1 + 4 : cy2 - 4, cx1 + 4 : cx2 - 4]
    assert float(np.mean(fabric_zone == CLASS_NIR_TRANSPARENT_DARK_DYE)) > 0.98
    assert float(np.mean(carbon_zone == CLASS_CARBON_IR_ABSORPTIVE_DARK)) > 0.98

    # 3. Verify foliage/bio zone and matte diffuse wall classified cleanly
    bio_zone = res.class_map[by1 + 4 : by2 - 4, bx1 + 4 : bx2 - 4]
    wall_zone = res.class_map[300:440, 420:560]
    assert float(np.mean(bio_zone == CLASS_HIGH_NIR_BIO_OR_FOLIAGE)) > 0.98
    assert float(np.mean(wall_zone == CLASS_STANDARD_DIFFUSE_MATTE)) > 0.98

    # 4. Verify HUD rendering succeeds with valid BGR output
    hud = scanner.render_material_hud(bundle, res)
    assert hud.ndim == 3 and hud.shape[2] == 3 and hud.shape[1] == dw and hud.shape[0] > dh
    assert hud.dtype == np.uint8


def test_advanced_optics_edge_cases(tmp_path: Path) -> None:
    """Verify edge cases: depth-only OBJ, posture drift + ROI boundary bleed, dark IR glare & RGB-D only."""
    rng = np.random.default_rng(777)

    # 1. MultiFrameMeshReconstructor3D: depth-only export + initial frame spike recovery
    recon = MultiFrameMeshReconstructor3D(outlier_jump_mm=30.0, min_valid_count=3, max_edge_step_mm=35.0)
    base = np.full((120, 160), 1000.0, dtype=np.float32)
    for i in range(6):
        z = base + rng.normal(0.0, 1.0, size=base.shape).astype(np.float32)
        if i == 0:
            # Corrupt entire left half on frame 0 with +120 mm spike -> count==1 reset must recover it!
            z[:, :80] += 120.0
        recon.push_frame(_make_depth_frame(z, frame_index=i, timestamp_ns=i * 33_333_333))

    res = recon.finalize(mesh_stride=2)
    assert res.valid_ratio == 1.0
    assert abs(float(np.median(res.fused_depth_mm[:, :80])) - 1000.0) < 1.5
    obj_path, nv, nt = recon.export_obj(tmp_path / "depth_only.obj", mesh_stride=2)
    assert obj_path.exists() and nv > 0 and nt > 0

    # 2. OpticalMicroMotionVibrometer: strong linear posture drift + ROI edge background bleed + phase=pi/2
    vib = OpticalMicroMotionVibrometer()
    h, w = 240, 320
    roi = (120, 90, 60, 60)
    frames: list[DepthFrame] = []
    for i in range(90):
        t_sec = i / 30.0
        z = np.full((h, w), 1850.0, dtype=np.float32)
        # Chest patch with 2.0 mm linear posture lean + 0.60 mm cosine breathing at 0.30 Hz
        chest_z = 920.0 + 0.67 * t_sec - 0.60 * np.cos(2.0 * np.pi * 0.30 * t_sec)
        z[90:150, 120:174] = chest_z
        # Deliberate 6px background wall bleed inside right edge of ROI + 10% dropout holes!
        z += rng.normal(0.0, 1.5, size=(h, w)).astype(np.float32)
        z[rng.random((h, w)) < 0.10] = 0.0
        frames.append(_make_depth_frame(z, frame_index=i, timestamp_ns=int(round(t_sec * 1e9))))

    vres = vib.analyze_sequence(frames, roi_xywh=roi)
    assert abs(vres.rate_bpm - 18.0) <= 1.5, f"Drift+bleed BPM error: {vres.rate_bpm:.2f}"
    assert abs(vres.peak_to_peak_mm - 1.20) <= 0.25, f"Drift+bleed p2p error: {vres.peak_to_peak_mm:.3f}"
    assert vres.motion_regime == "RESPIRATION_BAND"
    hud_no_ref = vib.render_vibrometer_hud(vres, ref_depth=None, width=640, height=400)
    assert hud_no_ref.shape == (400, 640, 3)

    # 3. CrossSpectralMaterialScanner: pitch-dark (rgb=None) specular IR glare & RGB-D only (ir=None)
    scanner = CrossSpectralMaterialScanner()
    dh, dw = 240, 320
    depth_mm = np.full((dh, dw), 1200.0, dtype=np.float32)
    depth_mm[60:140, 80:160] = 0.0  # Specular mirror / glass dropout

    ir_glare = np.full((480, 640), 300, dtype=np.uint16)
    ir_glare[120:280, 160:320] = 1020  # Bright 850nm specular reflection hotspot
    dark_bundle = SyncedFrameBundle(
        depth=_make_depth_frame(depth_mm),
        rgb=None,
        ir=IRFrame(ir_u16=ir_glare, laser_enabled=True, timestamp_ns=0, device_timestamp_us=0, frame_index=0),
    )
    dark_res = scanner.analyze(dark_bundle)
    assert dark_res.glass_hazard_detected is True
    assert len(dark_res.glass_hazard_bboxes) == 1
    dark_hud = scanner.render_material_hud(dark_bundle, dark_res)
    assert dark_hud.shape[1] == dw and dark_hud.shape[2] == 3

    # RGB-D only (ir=None) with default Astra Pro nominal extrinsics
    rgb_bgr = np.full((dh, dw, 3), 130, dtype=np.uint8)
    rgb_bgr[60:140, 80:160] = (180, 120, 90)
    rgbd_bundle = SyncedFrameBundle(
        depth=_make_depth_frame(depth_mm),
        rgb=RGBFrame(
            bgr=rgb_bgr,
            timestamp_ns=0,
            frame_index=0,
            intrinsics=DEFAULT_RGB_INTRINSICS_640X480.scaled(dw, dh),
        ),
        ir=None,
    )
    rgbd_res = scanner.analyze(rgbd_bundle, extrinsics=None)
    assert rgbd_res.glass_hazard_detected is True
    rgbd_hud = scanner.render_material_hud(rgbd_bundle, rgbd_res)
    assert rgbd_hud.shape[1] == dw and rgbd_hud.shape[2] == 3

